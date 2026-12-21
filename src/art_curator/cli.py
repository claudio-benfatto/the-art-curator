"""Command-line entry point: `python -m art_curator.cli <command>`."""

import asyncio
import re
import tempfile
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.settings import ModelSettings
from sqlalchemy import func, select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from art_curator.agent import admission, limits
from art_curator.agent.location import Point
from art_curator.agent.loop import Turn, curator_for
from art_curator.agent.prompt import local_today
from art_curator.agent.store import ConversationStore, StoredConversation
from art_curator.agent.tools import to_json
from art_curator.api.auth import key_hash, new_key
from art_curator.clients.api import (
    BudgetExhausted,
    ChatFailed,
    CuratorApi,
    DailyLimitReached,
    NotAdmitted,
    ReplyDone,
    TextChunk,
    ToolStatus,
)
from art_curator.config import CLIENT_NAME, Effort, get_settings
from art_curator.contract import Batch
from art_curator.db.models import LlmCall
from art_curator.db.session import get_engine, get_sessionmaker
from art_curator.eval import curation, curation_runner, retrieval, retrieval_runner
from art_curator.eval import extraction as evaluation
from art_curator.eval import runner as eval_runner
from art_curator.ingest import crawl as crawling
from art_curator.ingest import embedding, extraction, graf, places, seeds
from art_curator.ingest.http import FetchError, RobotsPolicy, open_client
from art_curator.ingest.load import ContentPolicyError, LoadPolicy, LoadReport, report_lines
from art_curator.ingest.load import load as load_batch
from art_curator.ingest.sync import (
    GrafSnapshot,
    SyncPlan,
    SyncResult,
    plan_sync,
    report,
    write_graf,
)
from art_curator.llm.client import EMBED_DIMENSIONS, RequestPacer, db_history, get_llm_client
from art_curator.llm.pricing import UnknownModelError, Usage, cost_usd, price_for
from art_curator.llm.spec import (
    CHAT_PROVIDERS,
    ModelSpec,
    ModelSpecError,
    Provider,
    chat_model_problem,
)
from art_curator.obs import telemetry
from art_curator.obs.turn_traces import erase_forgotten, trace_recorder

app = typer.Typer(no_args_is_help=True)
invite_app = typer.Typer(no_args_is_help=True, help="Invites to the HTTP API (ADR 0003).")
user_app = typer.Typer(no_args_is_help=True, help="Who the HTTP API admits (ADR 0003).")
app.add_typer(invite_app, name="invite")
app.add_typer(user_app, name="user")

SMOKE_PROMPT = "Reply with the single word: ok"


class SmokeVia(StrEnum):
    """How `smoke` reaches the model: the client method each kind of call goes through. The
    spec's provider picks the transport."""

    request = "request"  # one call: chat on the Messages API, extraction and judge on Converse
    stream = "stream"  # one streamed call (/chat): InvokeModelWithResponseStream for a profile
    embed = "embed"  # InvokeModel with an embedding model's own body


# The providers each client method can reach. Only the chat model is granted streaming.
SMOKE_PROVIDERS: dict[SmokeVia, tuple[Provider, ...]] = {
    SmokeVia.request: (*CHAT_PROVIDERS, "bedrock-converse"),
    SmokeVia.stream: CHAT_PROVIDERS,
    SmokeVia.embed: ("bedrock-embed",),
}

# A Messages-API model is asked the way chat asks it, with adaptive thinking and the cache
# settings the client adds, so a green leg proves the endpoint takes chat's request shape. Haiku
# 4.5 over Converse takes no adaptive thinking (CLAUDE.md § 5), so it is asked plainly.
SMOKE_CHAT_SETTINGS: dict[str, Any] = {"thinking": "low"}


def _model_option(text: str) -> ModelSpec:
    """`--model`'s parser: a spec, `provider:model_id`, as the *_MODEL settings take."""
    try:
        return ModelSpec.parse(text)
    except ModelSpecError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def config() -> None:
    """Print the effective configuration."""
    settings = get_settings().model_dump()
    settings["database_url"] = make_url(settings["database_url"]).render_as_string(
        hide_password=True
    )
    for key, value in settings.items():
        typer.echo(f"{key}={value if value is not None else ''}")


@app.command()
def smoke(
    model: Annotated[
        ModelSpec | None,
        typer.Option(
            parser=_model_option,
            metavar="PROVIDER:MODEL_ID",
            help="The model, as the *_MODEL settings name one. Defaults to EXTRACT_MODEL.",
        ),
    ] = None,
    via: Annotated[
        SmokeVia, typer.Option(help="The client method to call the model through.")
    ] = SmokeVia.request,
) -> None:
    """Make one real, recorded model call and check its llm_calls row. Costs a fraction of a cent.

    Passes when the call succeeds and its row carries tokens, a trace id, and a cost that
    matches pricing.yaml for the recorded tokens; an embedding must also be EMBED_DIMENSIONS long.
    """
    model = model or get_settings().extract_model
    if model.provider not in SMOKE_PROVIDERS[via]:
        typer.echo(
            f"FAIL: --via {via} reaches {' or '.join(SMOKE_PROVIDERS[via])} models, not {model}."
        )
        raise typer.Exit(1)
    result = asyncio.run(_smoke(model, via=via))
    row, error = result.row, result.error

    if row is None:
        typer.echo(f"FAIL: no llm_calls row for the call ({error or 'no error raised'})")
        raise typer.Exit(1)

    typer.echo(
        f"{row.provider} {row.model}\n"
        f"  tokens    in={row.input_tokens} out={row.output_tokens} "
        f"cache_write={row.cache_creation_input_tokens} cache_read={row.cache_read_input_tokens}\n"
        f"  cost      ${row.cost_usd}\n"
        f"  latency   {row.latency_ms} ms\n"
        f"  trace     {row.trace_id} span {row.span_id}\n"
        f"  request   {row.request_id}"
    )
    if error is not None:
        typer.echo(f"FAIL: call raised {error} (recorded as error_type={row.error_type})")
        raise typer.Exit(1)

    # No cache TTL on the row, so this assumes 5-minute writes — true for a one-shot call.
    expected = cost_usd(
        row.model,
        Usage(
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            cache_write_5m_tokens=row.cache_creation_input_tokens,
            cache_read_tokens=row.cache_read_input_tokens,
        ),
    )
    # An embedding has no output tokens: its whole cost is the input.
    if via is SmokeVia.embed:
        checks = [
            (row.input_tokens > 0, "no input tokens recorded"),
            (
                result.dimensions == EMBED_DIMENSIONS,
                f"embedding has {result.dimensions} dimensions, not {EMBED_DIMENSIONS}",
            ),
        ]
    else:
        checks = [(row.output_tokens > 0, "no output tokens recorded")]
    checks += [
        (row.trace_id is not None, "no trace id on the row"),
        (row.cost_usd == expected, f"cost {row.cost_usd} != {expected} from pricing.yaml"),
    ]
    problems = [msg for ok, msg in checks if not ok]
    if problems:
        typer.echo("FAIL: " + "; ".join(problems))
        raise typer.Exit(1)
    typer.echo("OK")


@dataclass
class SmokeResult:
    row: LlmCall | None
    error: str | None
    dimensions: int | None = None  # an embedding's length; None for the other calls


async def _smoke(model: ModelSpec, *, via: SmokeVia) -> SmokeResult:
    client = get_llm_client()
    error: str | None = None
    dimensions: int | None = None
    messages = [ModelRequest(parts=[UserPromptPart(SMOKE_PROMPT)])]
    settings: dict[str, Any] = {"max_tokens": 16}
    if model.provider in CHAT_PROVIDERS:
        settings |= SMOKE_CHAT_SETTINGS
    try:
        with client.tracer.start_as_current_span("smoke") as span:
            trace_id, _ = telemetry.span_ids(span)
            try:
                match via:
                    case SmokeVia.request:
                        await client.request(
                            purpose="smoke",
                            model=model,
                            messages=messages,
                            settings=ModelSettings(**settings),
                        )
                    case SmokeVia.stream:
                        async with client.stream(
                            purpose="smoke",
                            model=model,
                            messages=messages,
                            settings=ModelSettings(**settings),
                        ):
                            pass  # the client reads the stream to its end for the row
                    case SmokeVia.embed:
                        vector = await client.embed(
                            purpose="smoke",
                            model=model,
                            text=SMOKE_PROMPT,
                            input_type="query",
                        )
                        dimensions = len(vector)
            except Exception as exc:  # the client has already recorded it
                error = f"{type(exc).__name__}: {exc}"

        async with get_sessionmaker()() as session:
            row = await session.scalar(select(LlmCall).where(LlmCall.trace_id == trace_id))
        return SmokeResult(row, error, dimensions)
    finally:
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


@app.command()
def load(
    file: Annotated[Path, typer.Argument(help="A batch: JSON in the shape `contract.py` defines.")],
    dry_run: Annotated[
        bool, typer.Option(help="Run every write, print the report, then roll back.")
    ] = False,
) -> None:
    """Load one batch into the canonical tables (ADR 0004). No model is called.

    A batch that does not parse, or that carries text the deployment takes none of
    (OWNER_DESCRIPTIONS), fails without writing anything. An item whose venue or parent is not
    loaded is left out and named: the rest is committed, and the exit code is 1, so a scheduled
    run cannot swallow it.
    """
    try:
        batch = Batch.model_validate_json(file.read_bytes())
    except (OSError, ValueError) as exc:
        typer.echo(f"FAIL: {file}: {exc}\nNothing written.")
        raise typer.Exit(1) from exc
    settings = get_settings()
    policy = LoadPolicy(owner_descriptions=settings.owner_descriptions, currency=settings.currency)
    try:
        result = asyncio.run(_load(batch, policy, dry_run=dry_run))
    except ContentPolicyError as exc:
        typer.echo(f"FAIL: {exc}")
        raise typer.Exit(1) from exc

    typer.echo(f"Load {file.name} (dry run, rolled back)" if dry_run else f"Load {file.name}")
    for line in report_lines(result):
        typer.echo(f"  {line}")
    if result.errors:
        raise typer.Exit(1)


async def _load(batch: Batch, policy: LoadPolicy, *, dry_run: bool) -> LoadReport:
    try:
        async with get_sessionmaker()() as session:
            result = await load_batch(session, batch, policy)
            await (session.rollback() if dry_run else session.commit())
            return result
    finally:
        await get_engine().dispose()


@app.command("sync-graf")
def sync_graf(
    dry_run: Annotated[
        bool, typer.Option(help="Run every write, print the report, then roll back.")
    ] = False,
    deep_occurrences: Annotated[
        bool,
        typer.Option(help="Also ask /events/{id}/occurrences for each post: one request per post."),
    ] = False,
    min_venues: Annotated[
        int,
        typer.Option(
            help="Fail without writing if GRAF serves fewer venue terms. A blocked or truncated "
            "fetch would otherwise unjoin every venue it missed."
        ),
    ] = 500,
    record: Annotated[
        Path | None,
        typer.Option(metavar="DIR", help="Also write the scrubbed capture to DIR as fixtures."),
    ] = None,
    allow_unmatched_pilots: Annotated[
        bool, typer.Option(help="Exit 0 even if a PLAN.md § 7 pilot matches no venue term.")
    ] = False,
) -> None:
    """Pull GRAF facts into Postgres: venue terms, their profile URLs, live events.

    An unmatched pilot exits 1 *after* committing: the facts are still worth having, and the exit
    code means a scheduled run cannot swallow it.
    """
    settings = get_settings()
    capture = asyncio.run(_fetch_graf(settings.graf_base_url, deep_occurrences=deep_occurrences))
    snapshot = GrafSnapshot.parse(capture)
    plan = plan_sync(snapshot)

    if len(plan.venues) < min_venues:
        typer.echo(
            f"FAIL: GRAF served {len(plan.venues)} venue terms, expected at least {min_venues}. "
            "Nothing written."
        )
        raise typer.Exit(1)
    if record is not None:
        for path in graf.record(capture, record):
            typer.echo(f"recorded {path}")

    result = asyncio.run(_write_graf(snapshot, plan, dry_run=dry_run))

    typer.echo("GRAF sync (dry run, rolled back)" if dry_run else "GRAF sync")
    for line in report(snapshot, plan, result):
        typer.echo(f"  {line}")
    for name in plan.unmatched_pilots:
        typer.echo(f"PILOT UNMATCHED: {name}")
    if plan.unmatched_pilots and not allow_unmatched_pilots:
        raise typer.Exit(1)


async def _fetch_graf(base_url: str, *, deep_occurrences: bool) -> graf.Capture:
    async with open_client() as client:
        return await graf.fetch(client, base_url, deep_occurrences=deep_occurrences)


async def _write_graf(snapshot: GrafSnapshot, plan: SyncPlan, *, dry_run: bool) -> SyncResult:
    try:
        async with get_sessionmaker()() as session:
            result = await write_graf(session, snapshot, plan.venues)
            await (session.rollback() if dry_run else session.commit())
            return result
    finally:
        await get_engine().dispose()


@app.command("load-places")
def load_places(
    dry_run: Annotated[
        bool, typer.Option(help="Download and write everything, print the report, then roll back.")
    ] = False,
) -> None:
    """Load Barcelona's barris and districts and Catalonia's municipalities into `places`, from
    open data, so `search_events` can measure from a place name. No model is called.

    The table is replaced whole. A download that is short, broken or not where Catalonia is fails
    without writing anything.
    """
    try:
        records = asyncio.run(_fetch_places())
    except (FetchError, places.PlacesError) as exc:
        typer.echo(f"FAIL: {exc}. Nothing written.")
        raise typer.Exit(1) from exc
    if problems := places.problems(records):
        typer.echo("FAIL: " + "; ".join(problems) + ". Nothing written.")
        raise typer.Exit(1)

    written = asyncio.run(_write_places(records, dry_run=dry_run))
    typer.echo("Load places (dry run, rolled back)" if dry_run else "Load places")
    for line in places.report(records):
        typer.echo(f"  {line}")
    typer.echo(f"  {'written':<13} {written} places")


async def _fetch_places() -> list[places.PlaceRecord]:
    async with open_client() as client:
        return await places.fetch(client)


async def _write_places(records: list[places.PlaceRecord], *, dry_run: bool) -> int:
    try:
        async with get_sessionmaker()() as session:
            written = await places.write_places(session, records)
            await (session.rollback() if dry_run else session.commit())
            return written
    finally:
        await get_engine().dispose()


@app.command()
def discover(
    venue: Annotated[
        str | None,
        typer.Option(help="Only this venue, by name. Case and accents do not matter."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            help="Run every fetch and model call, print the report, then roll back the seeds. "
            "The model calls are still made, paid for and recorded."
        ),
    ] = False,
) -> None:
    """Find where each crawlable pilot's site lists its exhibitions. Calls a model: about two
    cents per site.

    Sites the model is sure about are accepted. The rest are printed as ambiguous, for a person
    to settle in `ingest/seeds.yaml`; a venue pinned there is not sent to the model.
    """
    try:
        overrides = seeds.load_overrides()
    except ValidationError as exc:
        typer.echo(f"FAIL: ingest/seeds.yaml is invalid.\n{exc}")
        raise typer.Exit(1) from exc

    run = asyncio.run(_discover(overrides, venue, dry_run=dry_run))
    if run is None:
        typer.echo("FAIL: no crawlable pilot venues. Run sync-graf first.")
        raise typer.Exit(1)
    if not run.results:
        typer.echo(f"FAIL: no crawlable pilot venue is named {venue!r}. Known: {run.known}")
        raise typer.Exit(1)

    typer.echo("Discover (dry run, rolled back)" if dry_run else "Discover")
    for line in seeds.report(run.results, run.unmatched_overrides):
        typer.echo(f"  {line}")
    typer.echo(f"  {'written':<11} {run.written} seeds")
    typer.echo(f"  {'cost':<11} ${run.cost_usd}   {run.calls} model calls")


@dataclass(frozen=True)
class _DiscoverRun:
    results: list[seeds.SiteResult]
    known: str  # every crawlable pilot's name, for the `--venue` error
    unmatched_overrides: list[str]
    written: int = 0
    calls: int = 0
    cost_usd: Decimal = Decimal(0)


async def _discover(
    overrides: seeds.SeedOverrides, venue: str | None, *, dry_run: bool
) -> _DiscoverRun | None:
    model = get_settings().extract_model
    llm = get_llm_client()
    try:
        # Three short transactions rather than one held open across minutes of fetching.
        async with get_sessionmaker()() as session:
            sites = await seeds.load_sites(session, overrides)
        if not sites:
            return None
        names = [site.name for site in sites]
        unmatched = overrides.unmatched(names)
        selected = seeds.select_sites(sites, venue)
        if not selected:
            return _DiscoverRun([], ", ".join(sorted(names)), unmatched)

        with llm.tracer.start_as_current_span("discover") as span:
            trace_id, _ = telemetry.span_ids(span)
            async with open_client() as client:
                robots = RobotsPolicy(client)
                results = [
                    await seeds.discover_site(client, robots, llm, model, site) for site in selected
                ]

        async with get_sessionmaker()() as session:
            written = await seeds.write_seeds(session, results, model.model_id)
            await (session.rollback() if dry_run else session.commit())
            # Spend is recorded in its own transactions, so a dry run's rollback leaves it.
            calls, cost = (
                await session.execute(
                    select(func.count(), func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(
                        LlmCall.trace_id == trace_id
                    )
                )
            ).one()
        return _DiscoverRun(results, "", unmatched, written, calls, cost)
    finally:
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


@app.command()
def crawl(
    pilot: Annotated[
        bool, typer.Option(help="Crawl the crawlable pilot venues. The only scope there is so far.")
    ] = False,
    venue: Annotated[
        str | None,
        typer.Option(help="Only this venue, by name. Case and accents do not matter."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            help="Fetch every page, print the report, then roll back the pages. The purge of "
            "expired text is still committed: the TTL is not optional."
        ),
    ] = False,
) -> None:
    """Fetch each pilot site's listing pages into venue_pages. No model is called.

    Pages come from `ingest/seeds.yaml` pins, else from the seeds `discover` accepted. Text older
    than 7 days is purged first, every run. A broken seed exits 1 *after* committing, so a
    scheduled run cannot swallow it.
    """
    if not pilot:
        typer.echo("FAIL: only the pilot venues can be crawled so far. Pass --pilot.")
        raise typer.Exit(1)
    try:
        overrides = seeds.load_overrides()
    except ValidationError as exc:
        typer.echo(f"FAIL: ingest/seeds.yaml is invalid.\n{exc}")
        raise typer.Exit(1) from exc

    run = asyncio.run(_crawl(overrides, venue, dry_run=dry_run))
    if run is None:
        typer.echo("FAIL: no crawlable pilot venues. Run sync-graf first.")
        raise typer.Exit(1)
    if not run.crawls:
        typer.echo(f"FAIL: no crawlable pilot venue is named {venue!r}. Known: {run.known}")
        raise typer.Exit(1)

    typer.echo("Crawl (dry run, rolled back)" if dry_run else "Crawl")
    typer.echo(f"  {'purged':<11} {_purged(run.purged)}")
    for line in crawling.report(run.crawls):
        typer.echo(f"  {line}")
    typer.echo(f"  {'written':<11} {run.written} pages")
    if crawling.broken_seeds(run.crawls):
        raise typer.Exit(1)


@dataclass(frozen=True)
class _CrawlRun:
    crawls: list[crawling.SiteCrawl]
    known: str  # every crawlable pilot's name, for the `--venue` error
    purged: int
    written: int = 0


async def _crawl(
    overrides: seeds.SeedOverrides, venue: str | None, *, dry_run: bool
) -> _CrawlRun | None:
    try:
        # Short transactions rather than one held open across minutes of fetching.
        async with get_sessionmaker()() as session:
            purged = await crawling.purge_pages(session)
            await session.commit()
            targets = await crawling.load_targets(session, overrides)
        if not targets:
            return None
        selected = crawling.select_targets(targets, venue)
        if not selected:
            return _CrawlRun([], ", ".join(sorted(t.site.name for t in targets)), purged)

        async with open_client() as client:
            robots = RobotsPolicy(client)
            crawls = [await crawling.crawl_site(client, robots, target) for target in selected]

        async with get_sessionmaker()() as session:
            written = await crawling.write_pages(session, crawls)
            await (session.rollback() if dry_run else session.commit())
        return _CrawlRun(crawls, "", purged, written)
    finally:
        await get_engine().dispose()


@app.command()
def extract(
    venue: Annotated[
        str | None,
        typer.Option(help="Only this venue, by name. Case and accents do not matter."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Send at most this many pages to the model; the rest wait."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            help="Run every model call, print the report, then roll back what was written. The "
            "calls are still made, paid for and recorded, and the purge is still committed."
        ),
    ] = False,
) -> None:
    """Read exhibitions and events off the crawled pages. Calls a model: a few cents a page
    (PLAN.md § 6 has the measured cost).

    Only a page whose text, prompt version or model changed since its last extraction is sent.
    Text older than 7 days is purged first, as in `crawl`. A page that failed, a listing that
    found items last time and none now, or a call the endpoint refused, exits 1 *after*
    committing what was extracted.
    """
    run = asyncio.run(_extract(venue, limit, dry_run=dry_run))
    if run is None:
        typer.echo("FAIL: no crawled pages. Run crawl --pilot first.")
        raise typer.Exit(1)
    if run.known:
        typer.echo(f"FAIL: no crawled page belongs to a venue named {venue!r}. Known: {run.known}")
        raise typer.Exit(1)

    typer.echo("Extract (dry run, rolled back)" if dry_run else "Extract")
    typer.echo(f"  {'purged':<11} {_purged(run.purged)}")
    for line in extraction.report(run.plan, run.results, run.stopped):
        typer.echo(f"  {line}")
    typer.echo(
        f"  {'written':<11} {run.written.exhibitions} exhibitions   {run.written.events} events"
        f"   {run.written.pages} pages marked"
    )
    per_page = f"   ${run.cost_usd / len(run.results):.6f} a page" if run.results else ""
    typer.echo(f"  {'cost':<11} ${run.cost_usd}   {run.calls} model calls{per_page}")
    if run.stopped or any(r.extraction is None or r.broken for r in run.results):
        raise typer.Exit(1)


@dataclass(frozen=True)
class _ExtractRun:
    purged: int
    plan: extraction.PagePlan = extraction.PagePlan()
    results: list[extraction.PageResult] = field(default_factory=list)
    known: str = ""  # set only when `--venue` matched nothing: every venue with a crawled page
    written: extraction.Written = extraction.Written()
    calls: int = 0
    cost_usd: Decimal = Decimal(0)
    stopped: str = ""  # the endpoint refused a call: the pages after it were not sent


async def _extract(venue: str | None, limit: int | None, *, dry_run: bool) -> _ExtractRun | None:
    spec = get_settings().extract_model
    model = spec.model_id  # what a page's extraction is marked with
    llm = get_llm_client()
    try:
        # Short transactions rather than one held open across minutes of model calls.
        async with get_sessionmaker()() as session:
            purged = await crawling.purge_pages(session)
            await session.commit()
            everything = await extraction.load_pages(session, model)
        if not everything.venue_names:
            return None
        plan = extraction.select_pages(everything, venue)
        if not plan.venue_names:
            return _ExtractRun(purged, known=", ".join(everything.venue_names))

        with llm.tracer.start_as_current_span("extract") as span:
            trace_id, _ = telemetry.span_ids(span)
            extracted = await extraction.extract_pages(llm, spec, plan.to_extract[:limit])

        async with get_sessionmaker()() as session:
            written = await extraction.write_results(session, extracted.results, model)
            await (session.rollback() if dry_run else session.commit())
            # Spend is recorded in its own transactions, so a dry run's rollback leaves it.
            calls, cost = (
                await session.execute(
                    select(func.count(), func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(
                        LlmCall.trace_id == trace_id
                    )
                )
            ).one()
        return _ExtractRun(
            purged, plan, extracted.results, "", written, calls, cost, extracted.stopped
        )
    finally:
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


# Bedrock refuses calls past a per-model requests-a-minute quota, and botocore's retries are off
# (`RUNTIME_CONFIG`), so a command that makes many calls in a row paces itself instead: Opus 4.6
# is allowed 5 a minute on this account, and on 2026-11-29 Titan V2 was refused after ~70 calls
# in 13 s and Cohere v4 after ~10.
PerMinute = Annotated[
    int | None,
    typer.Option(
        min=0,
        help="Calls a minute to any one model: one that would be one too many waits for the "
        "minute to pass, instead of being refused. Default: REQUESTS_PER_MINUTE, Bedrock's "
        "quota. 0: no waiting.",
    ),
]


def _pacer(per_minute: int | None) -> RequestPacer | None:
    """The pacer for a command's `--per-minute`: unset, REQUESTS_PER_MINUTE; 0, none. It counts
    the calls of the last minute that `llm_calls` holds too, so a run started straight after
    another waits for the quota instead of being refused."""
    if per_minute is None:
        per_minute = get_settings().requests_per_minute
    if not per_minute:
        return None
    return RequestPacer(per_minute, history=db_history(get_sessionmaker()))


@app.command()
def embed(per_minute: PerMinute = None) -> None:
    """Embed the summaries extraction wrote, for semantic ranking (`search_events`'s `query`), with
    EMBED_MODEL. Calls the embedding model: one call an item, a fraction of a cent for the pilots.
    Paced to REQUESTS_PER_MINUTE (`--per-minute`): at 5, the pilots' ~66 items take ~13 minutes.

    Only an item whose summary, themes or media changed since it was embedded, or that was
    embedded by another model, is sent. A call the endpoint refuses exits 1 *after* committing
    what was embedded before it.
    """
    spec = get_settings().embed_model
    if spec is None:
        typer.echo("FAIL: EMBED_MODEL is not set. eval-retrieval is what chooses it.")
        raise typer.Exit(1)
    model = spec.model_id
    try:
        price_for(model)
    except UnknownModelError as exc:
        typer.echo(f"FAIL: {model} has no price in pricing.yaml, so its cost is unknown.")
        raise typer.Exit(1) from exc
    planned, run, calls, cost = asyncio.run(_embed(spec, _pacer(per_minute)))
    typer.echo("Embed")
    for line in embedding.report(model, planned, run):
        typer.echo(f"  {line}")
    typer.echo(f"  {'cost':<11} ${cost}   {calls} model calls")
    if run.stopped:
        raise typer.Exit(1)


async def _embed(
    spec: ModelSpec, pacer: RequestPacer | None
) -> tuple[embedding.Plan, embedding.EmbedRun, int, Decimal]:
    model = spec.model_id  # what the stored vectors are marked with
    llm = get_llm_client()
    llm.pacer = pacer
    try:
        async with get_sessionmaker()() as session:
            planned = embedding.plan(await embedding.load_items(session), model)
        with llm.tracer.start_as_current_span("embed") as span:
            trace_id, _ = telemetry.span_ids(span)
            run = await embedding.embed_items(llm, spec, planned.to_embed)
        async with get_sessionmaker()() as session:
            await embedding.write_embeddings(session, model, run.embedded)
            await session.commit()
            calls, cost = (
                await session.execute(
                    select(func.count(), func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(
                        LlmCall.trace_id == trace_id
                    )
                )
            ).one()
        return planned, run, calls, cost
    finally:
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


@app.command("eval-retrieval")
def eval_retrieval(
    model: Annotated[
        list[ModelSpec] | None,
        typer.Option(
            parser=_model_option,
            metavar="bedrock-embed:MODEL_ID",
            help="Only this embedding model; repeat it for more than one. Default: every "
            "candidate the app role may call.",
        ),
    ] = None,
    draft: Annotated[
        Path | None,
        typer.Option(
            metavar="FILE",
            help="Also write the unconfirmed queries to FILE, each with every model's top items "
            "as candidate labels, for a person to check.",
        ),
    ] = None,
    per_minute: PerMinute = None,
) -> None:
    """Score the embedding candidates on the queries in eval/gold/retrieval.yaml: each ranks every
    item that has a summary against each query, and the report gives recall@5, recall@10 and MRR
    against the labels. Calls each model once an item and once a query: well under a cent a model.
    Paced to REQUESTS_PER_MINUTE a model (`--per-minute`): at 5, ~17 minutes a model.

    Writes nothing but the cost of the calls: the vectors `embed` keeps are left alone. Exits 1 if
    the gold set is invalid, there is nothing to embed, or the endpoint refused a call.
    """
    try:
        gold = retrieval.load_gold()
    except ValidationError as exc:
        typer.echo(f"FAIL: eval/gold/retrieval.yaml is invalid.\n{exc}")
        raise typer.Exit(1) from exc
    specs = model or [ModelSpec("bedrock-embed", candidate) for candidate in retrieval.CANDIDATES]
    if wrong := [str(spec) for spec in specs if spec.provider != "bedrock-embed"]:
        typer.echo(f"FAIL: {', '.join(wrong)}: an embedding model's provider is bedrock-embed.")
        raise typer.Exit(1)
    for spec in specs:
        try:
            price_for(spec.model_id)
        except UnknownModelError as exc:
            typer.echo(
                f"FAIL: {spec.model_id} has no price in pricing.yaml, so its cost is unknown."
            )
            raise typer.Exit(1) from exc

    pool, runs = asyncio.run(_eval_retrieval(gold, specs, _pacer(per_minute)))
    if not pool:
        typer.echo("FAIL: no exhibition or event has a summary. Run extract first.")
        raise typer.Exit(1)
    typer.echo("Eval retrieval")
    for line in retrieval.report(gold, pool, runs):
        typer.echo(f"  {line}")
    if draft is not None:
        draft.write_text(retrieval.draft(gold, pool, runs), encoding="utf-8")
        typer.echo(f"  {'draft':<12} {draft}")
    if any(run.stopped for run in runs):
        raise typer.Exit(1)


async def _eval_retrieval(
    gold: retrieval.RetrievalGold, specs: list[ModelSpec], pacer: RequestPacer | None
) -> tuple[list[embedding.Item], list[retrieval.ModelRun]]:
    llm = get_llm_client()
    llm.pacer = pacer
    sessions = get_sessionmaker()
    try:
        async with sessions() as session:
            pool = await embedding.load_items(session)
        if not pool:
            return [], []
        runs = [await retrieval_runner.run_model(llm, sessions, spec, gold, pool) for spec in specs]
        return pool, runs
    finally:
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


@app.command("eval-extraction")
def eval_extraction(
    venue: Annotated[
        str | None,
        typer.Option(help="Only this venue, by name. Case and accents do not matter."),
    ] = None,
    draft: Annotated[
        Path | None,
        typer.Option(
            metavar="FILE",
            help="Instead of scoring, extract every crawled page the gold set does not label yet "
            "and write what was found to FILE as unconfirmed labels, for a person to check "
            "against the live page.",
        ),
    ] = None,
    judge: Annotated[
        bool,
        typer.Option(
            "--judge",
            help="Also have JUDGE_MODEL check every summary extraction wrote against its page: "
            "supported or not. About five cents a show's own page on Opus.",
        ),
    ] = False,
) -> None:
    """Score extraction against the hand-checked gold set, and discovery against its labelled
    listings. Calls a model: about two cents a labelled page (PLAN.md § 6).

    A page is scored only if its text is still the one it was labelled against, stored or fetched
    again; otherwise it is reported stale. Text older than 7 days is purged first, as in `crawl`;
    beyond that nothing is written but the cost of the calls. The scores are a baseline, not a
    gate: the run exits 1 only if the gold set is invalid or the endpoint refused a call.
    """
    if draft is not None and judge:
        typer.echo("FAIL: --judge scores a run, and --draft does not score: use one or the other.")
        raise typer.Exit(1)
    try:
        everything = evaluation.load_gold()
    except ValidationError as exc:
        typer.echo(f"FAIL: eval/gold/extraction.yaml is invalid.\n{exc}")
        raise typer.Exit(1) from exc
    gold = everything.for_venue(venue)

    if draft is not None:
        _eval_draft(gold, venue, draft)
        return

    if not gold.pages and not gold.listings:
        known = ", ".join(everything.venues) or "none"
        typer.echo(f"FAIL: the gold set labels nothing for {venue or 'any venue'}. Known: {known}")
        raise typer.Exit(1)
    run = asyncio.run(_eval(gold, venue, judge))

    typer.echo("Eval extraction")
    for line in evaluation.report(
        gold,
        run.today,
        run.scores,
        run.skipped,
        run.discovery,
        judged=run.judged,
        stopped=run.stopped,
    ):
        typer.echo(f"  {line}")
    cost = f"  {'cost':<11} ${run.cost_usd}   {run.calls} model calls"
    if run.judged is not None:
        cost += f"   judge ${run.judge_cost_usd} in {run.judge_calls}"
    typer.echo(cost)
    if run.stopped:
        raise typer.Exit(1)


@dataclass(frozen=True)
class _EvalRun:
    today: date
    scores: list[evaluation.PageScore]
    skipped: list[evaluation.Skipped]
    discovery: evaluation.DiscoveryScore
    judged: list[evaluation.JudgedPage] | None = None  # None when the judge was not asked
    calls: int = 0
    cost_usd: Decimal = Decimal(0)
    judge_calls: int = 0
    judge_cost_usd: Decimal = Decimal(0)
    stopped: str = ""


async def _eval(gold: evaluation.GoldSet, venue: str | None, judge: bool) -> _EvalRun:
    settings = get_settings()
    llm = get_llm_client()
    try:
        async with get_sessionmaker()() as session:
            await crawling.purge_pages(session)
            await session.commit()
            today = await eval_runner.today(session)
            stored = await eval_runner.load_stored(session)
            verdicts = await eval_runner.load_verdicts(session, venue)

        with llm.tracer.start_as_current_span("eval-extraction") as span:
            trace_id, _ = telemetry.span_ids(span)
            async with open_client() as client:
                ready, skipped = await eval_runner.find_texts(
                    client, RobotsPolicy(client), gold.pages, stored, today
                )
            extracted = await eval_runner.extract_all(
                llm, settings.extract_model, [text for _, text in ready]
            )
            stopped = extracted.stopped
            judged = None
            # A run the endpoint stopped is run again anyway: judging half of it is money spent
            # twice.
            if judge and not stopped:
                judging = await eval_runner.judge_all(llm, settings.judge_model, extracted.results)
                judged, stopped = judging.pages, judging.stopped

        # `zip` stops where the run did: the pages after a refused call are not scored.
        scores = [
            evaluation.score_page(page, result.extraction, result.error)
            for (page, _), result in zip(ready, extracted.results, strict=False)
        ]
        discovery = evaluation.score_discovery(gold.listings, verdicts)
        async with get_sessionmaker()() as session:
            calls, cost = await _spend(session, trace_id)
            judge_calls, judge_cost = await _spend(session, trace_id, purpose="judge")
        return _EvalRun(
            today,
            scores,
            skipped,
            discovery,
            judged=judged,
            calls=calls,
            cost_usd=cost,
            judge_calls=judge_calls,
            judge_cost_usd=judge_cost,
            stopped=stopped,
        )
    finally:
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


def _eval_draft(gold: evaluation.GoldSet, venue: str | None, path: Path) -> None:
    if path.exists():
        typer.echo(f"FAIL: {path} exists. Draft to a new file: a half-checked draft is work.")
        raise typer.Exit(1)
    model = get_settings().extract_model
    run = asyncio.run(_draft(gold, venue, model))
    if not run.results and not run.stopped:
        typer.echo("FAIL: no crawled page with text is left to label. Run crawl --pilot first.")
        raise typer.Exit(1)

    path.write_text(
        eval_runner.draft_yaml(run.results, model.model_id, run.today), encoding="utf-8"
    )
    drafted = [r for r in run.results if r.extraction is not None]
    typer.echo("Eval extraction (draft)")
    typer.echo(f"  {'drafted':<11} {len(drafted)} pages to {path}, every one unconfirmed")
    for result in run.results:
        if result.extraction is None:
            typer.echo(f"  {'failed':<11} {result.page.url}   {result.error}")
    if run.stopped:
        typer.echo(f"  {'stopped':<11} the endpoint refused a call: {run.stopped}")
    typer.echo(f"  {'cost':<11} ${run.cost_usd}   {run.calls} model calls")
    if run.stopped:
        raise typer.Exit(1)


@dataclass(frozen=True)
class _DraftRun:
    today: date
    results: list[eval_runner.Result]
    calls: int = 0
    cost_usd: Decimal = Decimal(0)
    stopped: str = ""


async def _draft(gold: evaluation.GoldSet, venue: str | None, model: ModelSpec) -> _DraftRun:
    llm = get_llm_client()
    try:
        async with get_sessionmaker()() as session:
            await crawling.purge_pages(session)
            await session.commit()
            today = await eval_runner.today(session)
            pages = eval_runner.draft_pages(await eval_runner.load_stored(session), gold, venue)
        if not pages:
            return _DraftRun(today, [])

        with llm.tracer.start_as_current_span("eval-extraction") as span:
            trace_id, _ = telemetry.span_ids(span)
            extracted = await eval_runner.extract_all(llm, model, pages)
        async with get_sessionmaker()() as session:
            calls, cost = await _spend(session, trace_id)
        return _DraftRun(today, extracted.results, calls, cost, extracted.stopped)
    finally:
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


async def _spend(
    session: AsyncSession, trace_id: str | None, purpose: str | None = None
) -> tuple[int, Decimal]:
    """Model calls made under `trace_id`, for `purpose` if given, and what they cost."""
    query = select(func.count(), func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(
        LlmCall.trace_id == trace_id
    )
    if purpose is not None:
        query = query.where(LlmCall.purpose == purpose)
    calls, cost = (await session.execute(query)).one()
    return calls, cost


@app.command("eval-curation")
def eval_curation(
    scenario: Annotated[
        list[str] | None,
        typer.Option(help="Only this scenario, by id. Repeat it for more than one."),
    ] = None,
    model: Annotated[
        ModelSpec | None,
        typer.Option(
            parser=_model_option,
            metavar="PROVIDER:MODEL_ID",
            help="The chat model to run instead of CHAT_MODEL, named as CHAT_MODEL is. It needs a "
            "price in pricing.yaml and a grant in the app role's IAM.",
        ),
    ] = None,
    effort: Annotated[
        Effort | None, typer.Option(help="The chat effort to run instead of CHAT_EFFORT.")
    ] = None,
    semantic: Annotated[
        bool | None,
        typer.Option(
            "--semantic/--filters",
            help="Run the curator with semantic ranking (search_events takes a query, ranked by "
            "EMBED_MODEL's vectors) or with the filters alone. Default: semantic when EMBED_MODEL "
            "is set, as the chat would be.",
        ),
    ] = None,
    arm: Annotated[
        str | None,
        typer.Option(
            help="A name for this run, printed in the report and the transcript's name: one arm "
            "of an A/B or a sweep. Default: semantic or filters.",
        ),
    ] = None,
    today: Annotated[
        datetime | None,
        typer.Option(
            formats=["%Y-%m-%d"],
            help="Run as if today were this day (YYYY-MM-DD): the scenarios' dates and the "
            "calendar start here.",
        ),
    ] = None,
    judge: Annotated[
        bool,
        typer.Option(
            "--judge/--no-judge",
            help="Have JUDGE_MODEL read each conversation for taste fit and for claims nothing on "
            "record supports. About five cents a scenario on Opus.",
        ),
    ] = True,
    transcript: Annotated[
        Path | None,
        typer.Option(
            metavar="FILE",
            help="Where to write the conversations, for a person to judge. Default: a new file "
            "in the system's temporary directory, outside the repo.",
        ),
    ] = None,
    per_minute: PerMinute = None,
) -> None:
    """Run the scripted conversations in eval/gold/curation.yaml through the curator and score
    them. Calls the chat model: about two dollars a run with the judge, under one and a half
    without it (PLAN.md § 8, P3). Paced to Bedrock's requests-per-minute quota, so a run takes
    at least a minute for every REQUESTS_PER_MINUTE calls.

    Each scenario runs as a throwaway user that is deleted afterwards, so nothing is left but the
    cost of the calls. The scores are a baseline, not a gate: the run exits 1 only if the
    scenarios are invalid, a place they name cannot be resolved, or the endpoint refused a call.
    """
    settings = get_settings()
    try:
        everything = curation.load_scenarios()
    except ValidationError as exc:
        typer.echo(f"FAIL: eval/gold/curation.yaml is invalid.\n{exc}")
        raise typer.Exit(1) from exc
    try:
        scenarios = everything.select(scenario or [])
    except ValueError as exc:
        typer.echo(f"FAIL: {exc}")
        raise typer.Exit(1) from exc
    chat = model or settings.chat_model
    if problem := chat_model_problem(chat):
        typer.echo(f"FAIL: {problem}.")
        raise typer.Exit(1)
    # The run is reported, and the stored vectors are matched, by the bare IDs.
    model_id = chat.model_id
    judge_model = settings.judge_model.model_id if judge else None
    if semantic is None:
        semantic = settings.embed_model is not None
    if semantic and settings.embed_model is None:
        typer.echo("FAIL: --semantic needs EMBED_MODEL, and the summaries embedded with it.")
        raise typer.Exit(1)
    embed_model = settings.embed_model if semantic else None
    arm = arm or ("semantic" if semantic else "filters")
    for priced in filter(None, (model_id, judge_model)):
        try:
            price_for(priced)
        except UnknownModelError as exc:
            typer.echo(f"FAIL: {priced} has no price in pricing.yaml, so its cost is unknown.")
            raise typer.Exit(1) from exc

    day = today.date() if today else local_today()
    if per_minute is None:
        per_minute = settings.requests_per_minute
    info = curation.RunInfo(
        day,
        model_id,
        effort or settings.chat_effort,
        arm,
        judge_model,
        embed_model,
        per_minute=per_minute or None,
    )
    if transcript is None:
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", arm)
        transcript = Path(tempfile.gettempdir()) / (
            f"eval-curation-{day}-{name}-{datetime.now():%H%M%S}.md"
        )

    typer.echo("Eval curation")
    runs, problems = asyncio.run(_eval_curation(scenarios, chat, info))
    if problems:
        typer.echo("FAIL: the scenarios cannot be run as asked.")
        for problem in problems:
            typer.echo(f"  {problem}")
        raise typer.Exit(1)
    for line in curation.report(info, runs):
        typer.echo(f"  {line}")
    transcript.write_text(curation.transcript(info, runs), encoding="utf-8")
    typer.echo(f"  {'transcript':<12} {transcript}")
    if any(run.stopped for run in runs):
        raise typer.Exit(1)


async def _eval_curation(
    scenarios: list[curation.Scenario], chat: ModelSpec, info: curation.RunInfo
) -> tuple[list[curation.ScenarioRun], list[str]]:
    """Every scenario's run with the curator on `chat`, or none and why not: a place the
    scenarios name that cannot be checked, or a semantic arm with nothing embedded by its model
    to rank."""
    llm = get_llm_client()
    sessions = get_sessionmaker()
    if info.per_minute is not None:
        llm.pacer = RequestPacer(info.per_minute, history=db_history(sessions))
    try:
        async with sessions() as session:
            problems = await curation_runner.unresolved_places(
                session, curation.scenario_places(scenarios)
            )
            if info.embed_model is not None:
                items = await embedding.load_items(session)
                if not any(item.embedded_with(info.embed_model.model_id) for item in items):
                    problems.append(
                        f"No summary is embedded with {info.embed_model}, so a query would rank "
                        "nothing: run embed first."
                    )
        if problems:
            return [], problems
        runs = []
        for scenario in scenarios:
            run = await curation_runner.run_scenario(
                llm,
                sessions,
                scenario,
                today=info.today,
                model=chat,
                effort=info.effort,
                embed_model=info.embed_model,
                # The report names the judge by its bare ID; the call needs its spec.
                judge_model=get_settings().judge_model if info.judge_model else None,
            )
            typer.echo(f"  {curation.progress_line(run)}")
            runs.append(run)
            if run.stopped:
                break
        return runs, []
    finally:
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


# What `users.client` says for people talking through `cli chat`. Over the API the key decides it,
# so CLI_API_KEY must be listed there under this name for a conversation to carry over.
CLI_CLIENT = "cli"


def _point(value: str) -> Point:
    """`--at LAT,LON`, in degrees: "41.4036,2.1940"."""
    try:
        lat, lon = (float(part) for part in value.split(","))
    except ValueError:
        raise typer.BadParameter(f"{value!r} is not LAT,LON in degrees") from None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise typer.BadParameter(f"{value!r} is off the map: LAT first, then LON")
    return Point(lat, lon)


def _shared(point: Point) -> str:
    return f"Location shared: {point.lat}, {point.lon}, until this conversation ends."


CHAT_HELP = (
    "/new starts a new conversation, /good and /bad rate the last reply, /profile shows what is "
    "remembered about you, /forget deletes it and every conversation, Ctrl-D quits."
)
FORGOTTEN = (
    "Forgotten: profile and conversations deleted. Their traces are deleted too, which can take a "
    "little longer."
)


@app.command()
def chat(
    today: Annotated[
        datetime | None,
        typer.Option(
            formats=["%Y-%m-%d"],
            help="Talk as if today were this day (YYYY-MM-DD): a conversation opened on another "
            "day ends, and the new one's calendar starts here.",
        ),
    ] = None,
    user: Annotated[
        str, typer.Option(help="Who is talking: each user has their own conversations.")
    ] = "local",
    api: Annotated[
        str | None,
        typer.Option(
            help="Talk through the HTTP API at this URL (http://127.0.0.1:8000) instead of "
            "in-process, with CLI_API_KEY. The reply streams as it is written.",
        ),
    ] = None,
    at: Annotated[
        Point | None,
        typer.Option(
            parser=_point,
            metavar="LAT,LON",
            help="Share this point as where you are, as a client with location would: the "
            "curator can search near it, without being told the coordinates. It lasts until the "
            "conversation ends.",
        ),
    ] = None,
) -> None:
    """Talk to the curator in the terminal. Calls the chat model: a few cents an exchange.

    The conversation is kept in the database: quitting (Ctrl-D) and coming back resumes it, until
    it has been idle 6 hours or its day is over. /new starts another; /good and /bad rate the last
    reply. What the curator remembers about you opens every new conversation: /profile lists it and
    /forget deletes it. After each reply, a line gives the tool calls, the tool rounds, and the
    turn's model calls, tokens (cache included) and cost.

    With --api, the same conversation goes through the HTTP API, as any other client's would: the
    same user, so a conversation begun in-process carries on over HTTP. The line after each reply
    then gives only the tool rounds and the reply's message id (costs stay on the server), and
    /good and /bad rate the last reply of this session. The API answers only users it has
    admitted: one who has talked in-process is, and `user admit cli NAME` admits another. /forget
    ends that too.

    With --at, the point is shared before the first message, so it is on the conversation that
    message joins: the open one, or a new one. /new and /forget end that conversation, and the
    point with it.
    """
    if api is not None:
        _chat_over_api(api, user, today.date() if today else None, at)
        return
    settings = get_settings()
    day = today.date() if today else local_today()
    store = ConversationStore(get_sessionmaker())
    typer.echo(
        f"The Art Curator · {settings.chat_model} · effort {settings.chat_effort} · today {day}"
        + (f" · semantic ranking {settings.embed_model}" if settings.embed_model else "")
        + f"\n{CHAT_HELP}"
    )
    # One event loop for the whole session: the database pool belongs to it. Input is read
    # outside it, so Ctrl-C at the prompt stops the program at once.
    with asyncio.Runner() as runner:
        try:
            # Whatever an earlier /forget could not delete from Langfuse.
            runner.run(erase_forgotten(get_sessionmaker(), settings))
            user_id = runner.run(store.user(CLI_CLIENT, user))
            if at is not None:
                runner.run(store.share_location(user_id, day, at))
                typer.echo(_shared(at))
            stored = runner.run(store.current(user_id, day))
            if stored.saved:
                typer.echo(f"Resuming conversation {stored.id} ({stored.saved} messages).")
            for text in _chat_input():
                if text.startswith("/"):
                    stored = runner.run(_chat_command(store, user, day, stored, text))
                    continue
                try:
                    # Replayed from the database every turn, as a server would, which also ends
                    # a conversation that went idle while the prompt waited. The user too:
                    # /forget deletes the one the last turn had.
                    opened = stored.id
                    user_id = runner.run(store.user(CLI_CLIENT, user))
                    stored = runner.run(store.current(user_id, day))
                    if stored.id != opened:
                        typer.echo("(the last conversation expired: this is a new one)")
                    turn = runner.run(_chat_turn(stored, user_id, text))
                    runner.run(store.save(stored, turn))
                except Exception as exc:  # model calls are recorded; nothing was saved
                    typer.echo(f"error: {type(exc).__name__}: {exc}")
                    continue
                typer.echo(f"\n{turn.reply or f'(no reply: {turn.stop_reason})'}\n")
                typer.echo(runner.run(_turn_summary(turn)))
        finally:
            telemetry.setup_telemetry().force_flush()
            runner.run(get_engine().dispose())


async def _chat_turn(stored: StoredConversation, user_id: int, text: str) -> Turn:
    """One turn, in the conversation's Langfuse session. Opened inside the coroutine: the runner
    runs it in a context of its own, which an outer `with` would not reach."""
    settings = get_settings()
    curator = curator_for(
        get_llm_client(),
        get_sessionmaker(),
        user_id,
        model=settings.chat_model,
        effort=settings.chat_effort,
        embed_model=settings.embed_model,
        record_trace=trace_recorder(get_sessionmaker(), user_id, settings),
    )
    with telemetry.conversation_attributes(stored.id, user_id):
        return await curator.turn(stored.conversation, text, notes=stored.notes)


def _chat_input() -> Iterator[str]:
    """What the user types, a line at a time, blank lines skipped, until end of input."""
    while True:
        try:
            text = input("\nyou> ").strip()
        except EOFError:
            return
        if text:
            yield text


async def _chat_command(
    store: ConversationStore, user: str, day: date, stored: StoredConversation, command: str
) -> StoredConversation:
    """Run one of `cli chat`'s slash commands; returns the conversation to carry on with."""
    user_id = await store.user(CLI_CLIENT, user)
    if command == "/new":
        await store.close(user_id)
        stored = await store.current(user_id, day)
        typer.echo(f"New conversation {stored.id}.")
    elif command in ("/good", "/bad"):
        rated = await store.rate(stored.id, "good" if command == "/good" else "bad")
        typer.echo("Noted." if rated else "No reply to rate yet.")
    elif command == "/profile":
        facts = await store.remembered(user_id)
        typer.echo("\n".join(f"  [{f.id}] {f.topic}: {f.fact}" for f in facts) or "Nothing yet.")
    elif command == "/forget":
        await store.forget(user_id)
        stored = await store.current(await store.user(CLI_CLIENT, user), day)
        typer.echo(f"{FORGOTTEN} New conversation {stored.id}.")
        await erase_forgotten(get_sessionmaker(), get_settings())
    else:
        typer.echo(CHAT_HELP)
    return stored


def _chat_over_api(url: str, user: str, day: date | None, at: Point | None) -> None:
    """`cli chat --api`: each message and slash command is a request to the API at `url`."""
    key = get_settings().cli_api_key
    if key is None:
        raise typer.BadParameter("CLI_API_KEY is not set: the API refuses requests without a key")
    typer.echo(f"The Art Curator · {url}" + (f" · today {day}" if day else "") + f"\n{CHAT_HELP}")
    with asyncio.Runner() as runner:
        api = CuratorApi(url, key.get_secret_value())
        last_reply: int | None = None  # the message id of this session's last reply
        try:
            if at is not None:
                runner.run(api.share_location(user, at.lat, at.lon, today=day))
                typer.echo(_shared(at))
            for text in _chat_input():
                try:
                    if text.startswith("/"):
                        last_reply = runner.run(_api_command(api, user, last_reply, text))
                    else:
                        last_reply = runner.run(_api_turn(api, user, text, day))
                except NotAdmitted:
                    raise
                except DailyLimitReached:
                    typer.echo(f"The API has answered {user!r} as often as it may today.")
                except BudgetExhausted:
                    typer.echo("The API has spent its chat budget for today.")
                except Exception as exc:  # the server saved nothing of a failed turn
                    typer.echo(f"error: {type(exc).__name__}: {exc}")
        except NotAdmitted:
            typer.echo(
                f"The API does not admit {user!r}. To admit them: "
                f"`art_curator.cli user admit {CLI_CLIENT} {user}`",
                err=True,
            )
            raise typer.Exit(1) from None
        finally:
            runner.run(api.aclose())


async def _api_turn(api: CuratorApi, user: str, text: str, day: date | None) -> int:
    """Send one message and print the reply as it streams; returns the reply's message id."""
    typer.echo()
    line_open = False  # streamed text has started a line that nothing has ended yet
    async for event in api.chat(user, text, today=day):
        match event:
            case ToolStatus(tool):
                typer.echo(("\n" if line_open else "") + f"  · {tool}")
                line_open = False
            case TextChunk(chunk):
                typer.echo(chunk, nl=False)
                line_open = True
            case ReplyDone(message_id, rounds, stop_reason):
                if not line_open:
                    typer.echo(f"(no reply: {stop_reason})", nl=False)
                typer.echo(f"\n\n  [{rounds} tool rounds · message {message_id}]")
                return message_id
    raise ChatFailed("the stream ended before the turn did")


async def _api_command(
    api: CuratorApi, user: str, last_reply: int | None, command: str
) -> int | None:
    """`_chat_command` over the API; returns the reply a later /good or /bad would rate."""
    if command == "/new":
        await api.new_conversation(user)
        typer.echo("New conversation.")
        return None
    elif command in ("/good", "/bad"):
        if last_reply is None:
            typer.echo("No reply to rate yet.")
        else:
            await api.feedback(user, last_reply, "good" if command == "/good" else "bad")
            typer.echo("Noted.")
    elif command == "/profile":
        facts = await api.profile(user)
        typer.echo("\n".join(f"  [{f.id}] {f.topic}: {f.fact}" for f in facts) or "Nothing yet.")
    elif command == "/forget":
        await api.forget(user)
        typer.echo(f"{FORGOTTEN} The API no longer admits {user!r}.")
        return None
    else:
        typer.echo(CHAT_HELP)
    return last_reply


async def _turn_summary(turn: Turn) -> str:
    """The tool calls of `turn`, then what its model calls cost, from their llm_calls rows."""
    async with get_sessionmaker()() as session:
        calls, cost, fresh, read, written, out = (
            await session.execute(
                select(
                    func.count(),
                    func.coalesce(func.sum(LlmCall.cost_usd), 0),
                    func.coalesce(func.sum(LlmCall.input_tokens), 0),
                    func.coalesce(func.sum(LlmCall.cache_read_input_tokens), 0),
                    func.coalesce(func.sum(LlmCall.cache_creation_input_tokens), 0),
                    func.coalesce(func.sum(LlmCall.output_tokens), 0),
                ).where(LlmCall.trace_id == turn.trace_id)
            )
        ).one()
    lines = [
        f"  · {call.name} {to_json(call.input)}" + ("  → error" if call.is_error else "")
        for call in turn.tool_calls
    ]
    lines.append(
        f"  [{turn.iteration_count} tool rounds · {calls} model calls · input {fresh} + cache read "
        f"{read} + cache write {written} · output {out} · ${cost:.4f}]"
    )
    return "\n".join(lines)


@app.command("api-key")
def api_key(
    name: Annotated[
        str, typer.Argument(help='The client the key is for, as `users.client` names it: "cli".')
    ],
) -> None:
    """Make a key for one client of the HTTP API. Nothing is stored: the key is shown once."""
    if not CLIENT_NAME.fullmatch(name):
        raise typer.BadParameter(f"{name!r}: lower-case letters, digits, - and _ only")
    key = new_key()
    typer.echo(
        f"The key, for {name}'s own settings only:\n\n  {key}\n\n"
        "Its entry in the API's API_CLIENT_KEYS (comma-separated; replaces any entry of the same "
        f"name; restart the API after):\n\n  {name}:{key_hash(key)}"
    )


def _expiry(value: str) -> timedelta:
    """`--expires`: a number of days or hours, as `7d` or `12h`."""
    if not (match := re.fullmatch(r"([1-9]\d{0,2})([dh])", value)):
        raise typer.BadParameter(f"{value!r}: a number of days or hours, as 7d or 12h")
    number = int(match[1])
    return timedelta(days=number) if match[2] == "d" else timedelta(hours=number)


async def _in_transaction[T](work: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Run `work` in one transaction on a pool of its own, for a command that does only that."""
    try:
        async with get_sessionmaker()() as session, session.begin():
            return await work(session)
    finally:
        await get_engine().dispose()


@invite_app.command("create")
def invite_create(
    expires: Annotated[
        timedelta,
        typer.Option(parser=_expiry, metavar="7d|12h", help="How long the code works, unused."),
    ] = "7d",  # type: ignore[assignment]  # read by the parser, like an option typed in
    note: Annotated[
        str | None,
        typer.Option(help="A short reminder of who it is for, kept until they are forgotten."),
    ] = None,
) -> None:
    """Make an invite code, which admits one person, once, through any client of the HTTP API.
    Only its hash is stored: the code is shown once."""
    code = asyncio.run(_in_transaction(lambda s: admission.create_invite(s, expires, note)))
    until = datetime.now().astimezone() + expires
    typer.echo(f"The code, for one person, until {until:%Y-%m-%d %H:%M %Z}:\n\n  {code}")


ClientName = Annotated[
    str, typer.Argument(help="The client, as API_CLIENT_KEYS lists it: telegram, cli.")
]
ClientsUser = Annotated[str, typer.Argument(help="The client's own id for the person.")]


@user_app.command("admit")
def user_admit(client: ClientName, user: ClientsUser) -> None:
    """Admit someone without an invite, or again after `user revoke`."""
    if not CLIENT_NAME.fullmatch(client):
        raise typer.BadParameter(f"{client!r} is no client's name", param_hint="CLIENT")
    admitted = asyncio.run(_in_transaction(lambda s: admission.admit(s, client, user)))
    typer.echo(f"{client} {user}: " + ("was already admitted" if admitted is None else "admitted"))


@user_app.command("revoke")
def user_revoke(client: ClientName, user: ClientsUser) -> None:
    """Refuse someone from their next request on. What is stored about them stays, and they can
    still have it forgotten."""
    if not asyncio.run(_in_transaction(lambda s: admission.revoke(s, client, user))):
        typer.echo(f"{client} has no user {user}", err=True)
        raise typer.Exit(1)
    typer.echo(f"{client} {user}: revoked")


@user_app.command("limit")
def user_limit(
    client: ClientName,
    user: ClientsUser,
    cap: Annotated[
        str,
        typer.Argument(
            metavar="TURNS",
            help="Their turns a day, 0 for none, or default for USER_TURNS_PER_DAY.",
        ),
    ],
) -> None:
    """Give someone a daily cap on turns of their own, higher or lower than USER_TURNS_PER_DAY,
    from their next turn on. The day's chat budget still holds for them."""
    if not CLIENT_NAME.fullmatch(client):
        raise typer.BadParameter(f"{client!r} is no client's name", param_hint="CLIENT")
    if cap != "default" and not re.fullmatch(r"[0-9]{1,6}", cap):
        raise typer.BadParameter(
            f"{cap!r}: a number of turns, as 50, or default", param_hint="TURNS"
        )
    turns = None if cap == "default" else int(cap)
    if not asyncio.run(_in_transaction(lambda s: limits.set_turns_per_day(s, client, user, turns))):
        typer.echo(f"{client} has no user {user}", err=True)
        raise typer.Exit(1)
    typer.echo(f"{client} {user}: " + ("the default" if turns is None else f"{turns} turns a day"))


@app.command("purge-pages")
def purge_pages() -> None:
    """Drop venue-page text older than 7 days. `crawl` does this first on every run; this is the
    same purge on its own, for a scheduler or for a day nothing is crawled."""
    typer.echo(f"Purged {_purged(asyncio.run(_purge_pages()))}")


def _purged(count: int) -> str:
    return f"{count} pages of text older than {crawling.PAGE_TTL_DAYS} days"


async def _purge_pages() -> int:
    try:
        async with get_sessionmaker()() as session:
            purged = await crawling.purge_pages(session)
            await session.commit()
            return purged
    finally:
        await get_engine().dispose()


@app.callback()
def main() -> None:
    """The Art Curator."""


if __name__ == "__main__":
    app()
