"""CLAUDE.md § 1: what prose may be stored depends on who owns it (ADR 0005). Do not skip or
weaken these tests.

Ownership half (P5, PR 44): the canonical tables any source loads into hold facts, plus one
column of prose, `items.description`, which is the tenant's own text (`owner`) or a summary we
wrote (`generated`), never a third party's. The loader refuses `owner` text where the deployment
takes none, as Catalunya's does, and the contract has no other field a sentence could arrive in.
GRAF's working tables keep every rule below, now in the `graf` schema.

Schema half (P0): no source-fact table may carry a prose column, and third-party page text may
live only in `venue_pages.raw_text` and, for link text, `venue_pages.links`. Checked against the
models *and* the migrated database, so a hand-written migration cannot slip a column past the
models.

Repository half (P1): **third-party prose must not enter git either.** A recorded GRAF fixture is
the obvious way for it to happen — 45 of 158 venue profiles carry a `description` of up to 6330
characters, and every event carries `acf.desc_{ca,es,en}`. Fixtures are therefore scrubbed at
capture, and `test_fixtures_carry_no_third_party_prose` is the check that they stayed that way.
This one is not like a failing test elsewhere: once prose is in a pushed commit, removing it is a
history rewrite. That is why the scan landed in the same commit as the first fixture.

Crawl fixtures (P2): tests for discovery and crawling need HTML, and a recorded venue page is
third-party prose in git. Every HTML fixture is therefore hand-written, says so with a
`<!-- synthetic -->` marker on its first line, and stays small enough to read in review.

Gold set (P2): the extraction labels are committed (`pipelines/graf/gold/extraction.yaml`), so
they are facts only: URLs, a hash, titles, artists, dates and flags. The loader refuses any key it
does not know, and every field of its schema is listed here, so a field that could hold a sentence
fails until someone decides it may.

Extraction half (P2): `summary_en` is the only prose that outlives a venue page, so it has to be
ours. The prompt forbids reproducing ~25 consecutive words; `extract.longest_shared_run` enforces
20. A summary that copies is sent back once, and one that copies twice is dropped while the facts
are kept. The tests here plant a copied span and check each step.

Judge half (P2): the faithfulness judge reads the page and answers with claims the report prints,
so a claim must be a passage of *our* summary. One quoted from the page is refused, the retry is
told so without the quote, and a second one fails the page with nothing of it in the error.

Dev MCP half (P2): `mcp_server.py` puts query results into a Claude Code conversation, and a
transcript is one more place prose can be kept. No tool may return `raw_text` or link text: no
tool's output schema has a field for it, and a page whose text and links carry planted markers
is fetched through every tool to check that neither marker comes back. Since P5 PR 46 there are
two servers, the core's over the canonical tables and the GRAF pipeline's over its working
tables (`pipelines/graf/mcp_server.py`), and both are checked.

Agent half (P3): the curator's tools put the same query results into a chat, which goes on spans
(and to Langfuse, when it is on) and, since PR 29, into `messages`. The same page's items, loaded
into the canonical tables by the GRAF pipeline, are fetched through each of them.

Embedding half (P3, PR 35; P5 PR 46): a vector is a persistent store of the text it was made from,
so only text we may keep goes in: an item's description (our summary, or the tenant's own text,
ADR 0005), themes and media, never a title, a page or GRAF's prose. The retrieval labels, like
extraction's, are facts.

Pipeline half (P5, PR 45): the GRAF pipeline's batches are how its tables reach the canonical
ones, so a batch is one more place prose could travel. Built from a corpus whose page and link
text carry planted markers, no batch carries either, and every description in them is ours,
marked `generated`: the pipeline never marks text `owner`, and it never reads `venue_pages`.
"""

import ast
import asyncio
import inspect
import json
import re
from datetime import date
from pathlib import Path

import pytest
from mcp.types import TextContent
from pydantic_core import to_json
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from art_curator import contract, mcp_server
from art_curator.agent.tools import CuratorTools, ToolResult
from art_curator.db.models import Base
from art_curator.eval import retrieval
from art_curator.ingest import embedding
from art_curator.ingest.load import ContentPolicyError, LoadPolicy, check_policy
from art_curator.llm.spec import ModelSpec
from art_curator.pipelines.graf import batch, extract, judge
from art_curator.pipelines.graf import mcp_server as graf_mcp_server
from art_curator.pipelines.graf.api import DROP_KEYS, DROP_PREFIXES, banned_keys, scrub
from art_curator.pipelines.graf.eval_extraction import GoldItem, GoldPage, GoldSet, load_gold
from art_curator.pipelines.graf.extract import MAX_SHARED_WORDS, longest_shared_run
from art_curator.pipelines.graf.models import GrafBase
from art_curator.queries.events import MAX_HYDRATE
from art_curator.tenant import Tenant
from tests.corpus import LINK_MARKER, LISTING_URL, PAGE_MARKER, call_tools, event_id, list_tools
from tests.db import run_sql
from tests.llm_stub import StubLlm
from tests.tenants import CATALUNYA, TOOL_DEFINITIONS

TESTS = Path(__file__).parent
# Every `fixtures/` folder under tests/: the GRAF pipeline's today, a later pipeline's too.
FIXTURE_DIRS = sorted(p for p in TESTS.rglob("fixtures") if p.is_dir())

# Every table must be classified here, GRAF's under their `graf.` schema. A new table fails
# `test_every_table_is_classified` until someone decides which rules apply to it — that decision
# is the point.
# Facts only, ever. The canonical `venues`, `occurrences` and `places` (ADR 0004), whose
# `attributes` the contract holds to short values (`test_contract.py`); GRAF's venue terms and
# events; Catalunya's open-data places: names, codes and points (pipelines/graf/places.py).
SOURCE_TABLES = {
    "venues", "occurrences", "places",
    "graf.venues", "graf.event_snapshots", "graf.event_occurrences", "graf.places",
}  # fmt: skip
# Prose with an owner (ADR 0005): the tenant's own text, or our summary of text nobody gave us
# (`test_items_hold_no_sentence_but_their_description`). Never a third party's.
OWNED_PROSE = {"items": {"description"}}
# Third-party text, 7-day TTL, purged. `links` carries each link's text, and a CHECK ties it to
# `raw_text`, so one purge covers both (tests/pipelines/graf/test_crawl.py).
PROSE_CACHE = {"graf.venue_pages": {"raw_text", "links"}}
# Our data; no third-party text. `venue_seeds` is enums, counts and URLs
# (tests/pipelines/graf/test_seeds.py); `turn_traces` is ids and times (migration 0014);
# `invites` is hashes, ids, times and the admin's own `note` (migration 0015).
OWN_TABLES = {"llm_calls", "graf.venue_seeds", "turn_traces", "invites"}
# Facts read off a page, plus prose that is ours: `summary_en`, and nothing else that could hold
# a sentence, passed `longest_shared_run` before it was written (`test_extraction_tables_*`).
OWN_PROSE = {"graf.exhibitions": {"summary_en"}, "graf.art_events": {"summary_en"}}
# Conversations: the user's words, the curator's, and tool results, which are what the agent tools
# return (`test_no_agent_tool_returns_page_text`). `conversations.context` is our calendar block and
# the profile; `profile_facts.fact` is the curator's sentence about what the user said.
CONVERSATION_TABLES = {"users", "conversations", "messages", "feedback", "profile_facts"}

PROSE = re.compile(r"desc|summary|body|content|excerpt|abstract|prose|blurb|text|html", re.I)
THIRD_PARTY_TEXT = re.compile(r"raw|html|body|excerpt|page_text", re.I)
# Columns THIRD_PARTY_TEXT matches by accident, each named: the pattern stays a substring match.
NOT_TEXT = {"items": {"withdrawn_at"}}  # "withdrawn" contains "raw": it is a timestamp

# Base tables only: PostGIS adds views (geometry_columns, ...) and its own spatial_ref_sys. A
# `graf` table is named as the models name it, `graf.<table>`.
DB_COLUMNS = (
    "SELECT CASE c.table_schema WHEN 'public' THEN c.table_name "
    "ELSE c.table_schema || '.' || c.table_name END, c.column_name "
    "FROM information_schema.columns c "
    "JOIN information_schema.tables t USING (table_schema, table_name) "
    "WHERE c.table_schema IN ('public', 'graf') AND t.table_type = 'BASE TABLE' "
    "AND c.table_name NOT IN ('spatial_ref_sys', 'alembic_version')"
)
# Every table of both metadatas: the core's and GRAF's.
TABLES = {**Base.metadata.tables, **GrafBase.metadata.tables}


def _model_columns() -> dict[str, set[str]]:
    return {name: {c.name for c in table.columns} for name, table in TABLES.items()}


def _db_columns(url) -> dict[str, set[str]]:
    columns: dict[str, set[str]] = {}
    for table, column in run_sql(url, DB_COLUMNS)[0]:
        columns.setdefault(table, set()).add(column)
    return columns


def _violations(columns: dict[str, set[str]]) -> list[str]:
    found = []
    for table, names in columns.items():
        for name in names:
            if table in SOURCE_TABLES and PROSE.search(name):
                found.append(f"{table}.{name}: prose-like column on a source-fact table")
            elif (
                table not in SOURCE_TABLES
                and THIRD_PARTY_TEXT.search(name)
                and name not in PROSE_CACHE.get(table, set())
                and name not in NOT_TEXT.get(table, set())
            ):
                found.append(f"{table}.{name}: third-party text outside graf.venue_pages.raw_text")
    return found


def test_every_table_is_classified():
    classified = (
        SOURCE_TABLES
        | set(OWNED_PROSE)
        | set(PROSE_CACHE)
        | OWN_TABLES
        | set(OWN_PROSE)
        | CONVERSATION_TABLES
    )
    assert set(TABLES) == classified


# Every column that can hold free text the model wrote, beyond `summary_en`, is capped by the
# extraction schema at a title's length or less (`test_extract.py::test_only_the_summary_*`).
SHORT_TEXT = {"title", "title_key", "artists", "themes"}


@pytest.mark.parametrize("table", sorted(OWN_PROSE))
def test_extraction_tables_hold_no_sentence_but_our_summary(table):
    """Adding a column here is a copyright decision (CLAUDE.md § 1), not a refactor."""
    shared = {
        "id", "venue_id", "start_date", "end_date", "at_venue", "detail_url", "media",
        "confidence", "source_url", "content_hash", "model", "extract_version", "first_seen_at",
        "last_seen_at",
    }  # fmt: skip
    event_only = {"kind", "start_time", "exhibition_id"} if table == "graf.art_events" else set()
    # A vector of our own text (`test_only_our_own_text_is_embedded`), and its markers.
    embedded = {"embedding", "embed_model", "embedded_hash"}
    columns = set(TABLES[table].columns.keys())
    assert columns == shared | event_only | embedded | SHORT_TEXT | OWN_PROSE[table]


def test_items_hold_no_sentence_but_their_description():
    """Adding a column here is a copyright decision (ADR 0005), not a refactor. Every other
    column a source fills is a fact, an enum, a short label (`contract.Label`, ≤ 300 characters)
    or `attributes`, which the contract holds to short values."""
    facts = {
        "id", "source", "external_id", "venue_id", "kind", "is_free", "price_min", "price_max",
        "currency", "url", "source_url", "at_venue", "is_online", "parent_item_id",
        "withdrawn_at", "content_hash", "first_seen_at", "updated_at", "media", "attributes",
    }  # fmt: skip
    labels = {"category", "title", "title_en", "artists", "themes"}
    # Made from the description, themes and media (P5, PR 46), and its markers.
    embedded = {"embedding", "embed_model", "embedded_hash"}
    origin = {"description_origin"}
    columns = set(TABLES["items"].columns.keys())
    assert columns == facts | labels | embedded | origin | OWNED_PROSE["items"]


# Every field of the contract a source can send text in. A new one fails
# `test_the_contract_has_no_field_for_a_sentence_but_the_description` until someone decides it
# holds no sentence: any field a pipeline fills is a field third-party prose could arrive in.
CONTRACT_FIELDS = {
    contract.Batch: {"contract_version", "source", "mode", "venues", "items", "places"},
    contract.Venue: {
        "external_id", "name", "address", "city", "region", "postcode", "country", "latitude",
        "longitude", "website_url", "attributes",
    },
    contract.VenueRef: {"source", "external_id"},
    contract.Item: {
        "external_id", "venue", "kind", "category", "title", "title_en", "artists", "media",
        "themes", "description", "description_origin", "is_free", "price_min", "price_max",
        "currency", "url", "source_url", "at_venue", "is_online", "parent", "attributes",
        "occurrences",
    },
    contract.Occurrence: {"external_id", "starts_on", "ends_on", "start_time"},
    contract.Place: {
        "external_id", "name", "aliases", "kind", "rank", "within", "latitude", "longitude",
    },
}  # fmt: skip


@pytest.mark.parametrize("model", CONTRACT_FIELDS, ids=lambda model: model.__name__)
def test_the_contract_has_no_field_for_a_sentence_but_the_description(model):
    assert set(model.model_fields) == CONTRACT_FIELDS[model]
    assert model.model_config.get("extra") == "forbid"


def _owned(origin: str) -> contract.Batch:
    return contract.Batch.model_validate(
        {
            "contract_version": contract.CONTRACT_VERSION,
            "source": "graf",
            "mode": "upsert",
            "items": [
                {
                    "external_id": "1",
                    "kind": "exhibition",
                    "title": "Prova U",
                    "description": PASSAGE,
                    "description_origin": origin,
                }
            ],
        }
    )


def test_the_loader_refuses_owner_text_where_the_deployment_takes_none():
    """ADR 0005: the second line of defence behind a pipeline that mislabels third-party text."""
    with pytest.raises(ContentPolicyError, match="owner_descriptions is false"):
        check_policy(_owned("owner"), LoadPolicy(owner_descriptions=False, currency="EUR"))
    check_policy(_owned("owner"), LoadPolicy(owner_descriptions=True, currency="EUR"))
    check_policy(_owned("generated"), LoadPolicy(owner_descriptions=False, currency="EUR"))


def test_a_deployment_takes_no_owner_text_unless_it_says_so():
    """A tenant file that does not say so takes none (the safe default), and Catalunya's says
    false: its data is GRAF's and venue sites', not ours."""
    assert Tenant.model_fields["owner_descriptions"].default is False
    assert CATALUNYA.owner_descriptions is False


def test_models_carry_no_third_party_prose():
    assert not _violations(_model_columns())


def test_database_carries_no_third_party_prose(migrated_db):
    db = _db_columns(migrated_db)
    assert set(db) == set(TABLES), "database has tables the models don't declare"
    assert not _violations(db)


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("venues", "description"),
        ("graf.venues", "description"),
        ("graf.event_snapshots", "desc_en"),
        ("graf.event_snapshots", "summary"),
        ("venues", "body_html"),
        ("llm_calls", "response_body"),
        ("graf.venue_pages", "raw_html"),
        ("places", "description"),
        ("graf.places", "description"),
        ("occurrences", "description"),
        ("items", "raw_text"),
        ("items", "body_html"),
    ],
)
def test_planted_column_is_caught(table, column):
    assert _violations({table: {column}})


# --- Recorded fixtures: prose must not enter the repository ---------------------------------------


def _fixture_files() -> list[Path]:
    return sorted(p for d in FIXTURE_DIRS for p in d.rglob("*.json"))


def test_there_are_fixtures_to_scan():
    """A scan matching nothing would pass forever. Fail instead if the fixtures ever move."""
    assert _fixture_files(), f"no JSON fixtures under {TESTS}/**/fixtures/"


@pytest.mark.parametrize("path", _fixture_files(), ids=lambda p: p.name)
def test_fixtures_carry_no_third_party_prose(path: Path):
    found = banned_keys(json.loads(path.read_text()))
    assert not found, (
        f"{path.relative_to(TESTS)} carries {sorted(found)}. Re-record it with "
        f"`--record`, which scrubs; do not hand-edit, and do not push this."
    )


def test_fixtures_carry_no_long_third_party_text():
    """A second, key-blind pass: the length of the longest string in every fixture.

    `banned_keys` only catches prose in a key we already know about. Anything over ~400 characters
    in a facts-only payload is prose under some name we have not seen — a name, address, title or
    URL is nowhere near that long (the longest in the current fixtures is a 102-character address).
    """

    def longest(payload, path=()):
        if isinstance(payload, str):
            return [(len(payload), ".".join(path), payload[:80])]
        if isinstance(payload, dict):
            return [x for k, v in payload.items() for x in longest(v, (*path, str(k)))]
        if isinstance(payload, list):
            return [x for i, v in enumerate(payload) for x in longest(v, (*path, str(i)))]
        return []

    for path in _fixture_files():
        strings = longest(json.loads(path.read_text()))
        worst = max(strings, default=(0, "", ""))
        assert worst[0] <= 400, f"{path.name}: {worst[1]} holds {worst[0]} chars: {worst[2]!r}"


@pytest.mark.parametrize("key", sorted(DROP_KEYS))
def test_scrub_removes_planted_prose(key):
    """Like `test_planted_column_is_caught`, for the capture path rather than the schema."""
    planted = {"id": 1, "name": "keep", key: "third-party prose", "nested": [{key: "prose"}]}
    clean = scrub(planted)
    assert banned_keys(planted) == {key}
    assert banned_keys(clean) == set()
    assert clean == {"id": 1, "name": "keep", "nested": [{}]}


@pytest.mark.parametrize("prefix", DROP_PREFIXES)
def test_scrub_removes_planted_prose_by_prefix(prefix):
    for lang in ("ca", "es", "en"):
        planted = {"acf": {f"{prefix}{lang}": "prosa", "title_ca": "keep"}}
        assert scrub(planted) == {"acf": {"title_ca": "keep"}}


# --- HTML fixtures: synthetic only ----------------------------------------------------------------

SYNTHETIC_MARKER = "<!-- synthetic -->"
# A hand-written page has no reason to be long; a saved one is rarely under 50 KB.
MAX_HTML_FIXTURE_BYTES = 8_000


def _html_fixtures() -> list[Path]:
    return sorted(
        p for d in FIXTURE_DIRS for p in d.rglob("*") if p.suffix.lower() in (".html", ".htm")
    )


def _html_fixture_problem(content: bytes) -> str | None:
    if not content.startswith(SYNTHETIC_MARKER.encode()):
        return f"does not start with {SYNTHETIC_MARKER}"
    if len(content) > MAX_HTML_FIXTURE_BYTES:
        return f"is {len(content)} bytes, over the {MAX_HTML_FIXTURE_BYTES} cap"
    return None


def test_there_are_html_fixtures_to_scan():
    assert _html_fixtures(), f"no HTML fixtures under {TESTS}/**/fixtures/"


@pytest.mark.parametrize("path", _html_fixtures(), ids=lambda p: p.name)
def test_html_fixtures_are_synthetic(path: Path):
    problem = _html_fixture_problem(path.read_bytes())
    assert problem is None, (
        f"{path.relative_to(TESTS)} {problem}. HTML fixtures are written by hand, "
        f"never saved from a venue site; do not push a recorded page."
    )


@pytest.mark.parametrize(
    "content",
    [
        b"<!DOCTYPE html><html><body>a saved page</body></html>",
        b"<html><!-- synthetic --></html>",  # the marker leads the file or does not count
        SYNTHETIC_MARKER.encode() + b"x" * MAX_HTML_FIXTURE_BYTES,
    ],
)
def test_planted_html_fixture_is_caught(content):
    assert _html_fixture_problem(content)


# --- The gold set: labels are facts ---------------------------------------------------------------

# Every field a label can have. A new one fails `test_gold_set_schema_is_facts_only` until someone
# decides it holds no sentence.
GOLD_FIELDS = {
    GoldSet: {"listings", "pages"},
    GoldPage: {"url", "venue", "kind", "content_hash", "confirmed", "partial", "items"},
    GoldItem: {"kind", "title", "artists", "start", "end", "at_venue"},
}


@pytest.mark.parametrize("model", GOLD_FIELDS, ids=lambda model: model.__name__)
def test_gold_set_schema_is_facts_only(model):
    assert set(model.model_fields) == GOLD_FIELDS[model]
    assert model.model_config.get("extra") == "forbid"


def test_committed_gold_set_parses_under_that_schema():
    load_gold()


@pytest.mark.parametrize("key", ["summary_en", "description", "notes", "text"])
def test_planted_prose_in_the_gold_set_is_refused(key):
    page = (
        "pages:\n  - url: https://www.exemple.cat/ca/exposicions\n    venue: Galeria Exemple\n"
        f"    kind: listing\n    content_hash: {'0' * 64}\n    items:\n      - title: Prova U\n"
        f"        {key}: Una frase copiada de la pàgina.\n"
    )
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        load_gold(page)


# --- Extraction: the summary is ours --------------------------------------------------------------

# An invented page. `PASSAGE` is the sentence a lazy summary would lift.
PASSAGE = (
    "The exhibition gathers forty small paintings made on salvaged shutters during two winters "
    "in a village that the reservoir later covered, shown beside the notebooks in which the "
    "painter logged the weather of every single working day."
)
PAGE_TEXT = f"Galeria Exemple Exposicions Agenda Prova U Maria Exemple 12.09 – 30.11 {PASSAGE} Avís"
OWN_SUMMARY = (
    "Maria Exemple paints on reclaimed window shutters. The works remember a village drowned "
    "by a reservoir, and hang alongside her weather diaries."
)


def _span(words: int) -> str:
    """The first `words` words of `PASSAGE`."""
    return " ".join(PASSAGE.split()[:words])


def _answer(summary: str | None) -> dict:
    return {
        "exhibitions": [
            {
                "title": "Prova U",
                "artists": ["Maria Exemple"],
                "start": {"day": 12, "month": 9, "year": None},
                "end": {"day": 30, "month": 11, "year": None},
                "at_venue": True,
                "link": None,
                "summary_en": summary,
                "themes": ["memory"],
                "media": ["painting"],
                "confidence": "high",
            }
        ],
        "events": [],
    }


def _extract(stub: StubLlm) -> extract.Extraction:
    return asyncio.run(
        extract.extract_page(
            stub.client,
            ModelSpec("bedrock-converse", "global.anthropic.claude-haiku-4-5-20251001-v1:0"),
            venue_name="Galeria Exemple",
            url="https://www.exemple.cat/ca/exposicions",
            text=PAGE_TEXT,
            fetched_on=date(2026, 10, 10),
            listing=False,  # only a show's own page is described
        )
    )


def test_guard_is_stricter_than_the_prompt():
    assert MAX_SHARED_WORDS == 20  # PLAN.md § 8; the prompt says ~25
    assert len(PASSAGE.split()) > 25


def test_shared_run_is_counted_in_words():
    assert longest_shared_run(_span(21), PAGE_TEXT) == 21
    assert longest_shared_run(f"Our lead-in. {_span(12)} and our own ending.", PAGE_TEXT) == 12
    assert longest_shared_run(OWN_SUMMARY, PAGE_TEXT) <= 3
    assert longest_shared_run("", PAGE_TEXT) == 0
    assert longest_shared_run(OWN_SUMMARY, "") == 0


def test_shared_run_ignores_case_punctuation_and_line_breaks():
    disguised = _span(21).upper().replace(" ", ",\n", 5).replace("PAINTINGS", "«paintings»")
    assert longest_shared_run(disguised, PAGE_TEXT) == 21


def test_shared_run_is_the_longest_not_the_total():
    """Two short borrowings do not add up to a long one."""
    words = PASSAGE.split()
    stitched = f"{' '.join(words[:15])} — nothing of theirs here — {' '.join(words[15:30])}"
    assert longest_shared_run(stitched, PAGE_TEXT) == 15


def test_shared_run_finds_a_span_that_starts_late_in_a_repetitive_page():
    """The page repeats its opening words; the copy must still be matched from the right place."""
    page = f"The exhibition gathers. The exhibition gathers forty. {PASSAGE}"
    assert longest_shared_run(_span(25), page) == 25


@pytest.mark.parametrize(("words", "allowed"), [(20, True), (21, False), (33, False)])
def test_planted_copied_span_is_caught(words, allowed):
    """Like `test_planted_column_is_caught`, for what the model writes."""
    stub = StubLlm()
    stub.tool_reply(extract.TOOL, _answer(_span(words)))
    stub.tool_reply(extract.TOOL, _answer(_span(words)))

    result = _extract(stub)

    [exhibition] = result.exhibitions
    if allowed:
        assert exhibition.summary_en == _span(words)
        assert (result.summaries_dropped, len(stub.calls)) == (0, 1)
    else:
        assert exhibition.summary_en is None
        assert (result.summaries_dropped, len(stub.calls)) == (1, 2)
    # Either way the facts survive: a copied summary costs the summary, not the exhibition.
    assert (exhibition.title, exhibition.start_date) == ("Prova U", date(2026, 9, 12))


def test_copied_summary_is_sent_back_once_and_a_rewrite_is_kept():
    stub = StubLlm()
    stub.tool_reply(extract.TOOL, _answer(PASSAGE), tool_use_id="use_1")
    stub.tool_reply(extract.TOOL, _answer(OWN_SUMMARY))

    result = _extract(stub)

    assert result.exhibitions[0].summary_en == OWN_SUMMARY
    assert result.summaries_dropped == 0
    [feedback] = stub.sent[1].messages[2].parts
    assert (feedback.tool_call_id, feedback.outcome) == ("use_1", "retried")
    told = feedback.content
    assert "exhibitions.0.summary_en" in told
    assert f"repeats {len(PASSAGE.split())} consecutive words" in told
    assert _span(5) not in told  # where and how long, never the span


def test_summary_may_come_back_null_instead():
    stub = StubLlm()
    stub.tool_reply(extract.TOOL, _answer(PASSAGE))
    stub.tool_reply(extract.TOOL, _answer(None))

    result = _extract(stub)

    assert result.exhibitions[0].summary_en is None
    assert result.summaries_dropped == 0  # the model's own choice, not the guard's


@pytest.mark.parametrize("second", [{"exhibitions": "none"}, None])
def test_facts_survive_when_the_retry_after_a_copy_is_unusable(second):
    """The first answer was valid apart from its prose, so it is not thrown away."""
    stub = StubLlm()
    stub.tool_reply(extract.TOOL, _answer(PASSAGE))
    stub.tool_reply(extract.TOOL, second)

    result = _extract(stub)

    assert [e.title for e in result.exhibitions] == ["Prova U"]
    assert result.exhibitions[0].summary_en is None
    assert result.summaries_dropped == 1


def test_only_the_copied_summary_is_dropped():
    both = _answer(PASSAGE)
    both["exhibitions"].append(
        {**both["exhibitions"][0], "title": "Altra", "summary_en": OWN_SUMMARY}
    )
    stub = StubLlm()
    stub.tool_reply(extract.TOOL, both)
    stub.tool_reply(extract.TOOL, both)

    result = _extract(stub)

    assert [e.summary_en for e in result.exhibitions] == [None, OWN_SUMMARY]
    assert result.summaries_dropped == 1


def test_a_copy_after_an_invalid_answer_is_dropped_without_a_third_call():
    """One retry in all: validation and the guard share it."""
    stub = StubLlm()
    stub.tool_reply(extract.TOOL, {"exhibitions": "none"})
    stub.tool_reply(extract.TOOL, _answer(PASSAGE))

    result = _extract(stub)

    assert result.exhibitions[0].summary_en is None
    assert (result.summaries_dropped, len(stub.calls)) == (1, 2)


# --- Judge: a verdict carries no page text --------------------------------------------------------


def _verdicts(claim: str) -> dict:
    return {"verdicts": [{"summary": 1, "verdict": "unsupported", "unsupported_claims": [claim]}]}


def _judge(stub: StubLlm) -> list[judge.Judgement]:
    return asyncio.run(
        judge.judge_summaries(
            stub.client,
            ModelSpec("bedrock-converse", "global.anthropic.claude-opus-4-6-v1"),
            venue_name="Galeria Exemple",
            url="https://www.exemple.cat/ca/exposicions/prova-u",
            text=PAGE_TEXT,
            summaries=[judge.Summary("Prova U", OWN_SUMMARY)],
        )
    )


def test_a_claim_quoted_from_the_page_is_sent_back_without_the_quote():
    own_claim = "hang alongside her weather diaries"
    stub = StubLlm()
    stub.tool_reply(judge.TOOL, _verdicts(_span(12)), tool_use_id="use_1")
    stub.tool_reply(judge.TOOL, _verdicts(own_claim))

    [judgement] = _judge(stub)

    assert judgement.claims == (own_claim,)
    feedback = to_json(stub.sent[1].messages[2]).decode()  # the whole retry message
    assert "not copied from summary 1" in feedback
    assert _span(4) not in feedback


def test_a_page_quoted_twice_fails_with_nothing_of_it_in_the_error():
    stub = StubLlm()
    stub.tool_reply(judge.TOOL, _verdicts(_span(12)))
    stub.tool_reply(judge.TOOL, _verdicts(_span(12)))

    with pytest.raises(judge.JudgeError) as failed:
        _judge(stub)

    assert "not copied from summary 1" in str(failed.value)
    assert _span(4) not in str(failed.value)


# --- Dev MCP: page text never reaches a conversation ---------------------------------------------

# Every tool of each server, with arguments that reach the corpus's listing page. A new tool fails
# `test_every_mcp_tool_is_scanned` until it is added here.
# Everything the listing wrote, searched and then hydrated.
YEAR = {"date_from": "2026-01-01", "date_to": "2026-12-31", "limit": 100}
MCP_CALLS: dict[str, dict] = {
    "venues": {},
    "search_events": YEAR,
    "get_events": {},  # the ids the search lists: known once the corpus is loaded (`_mcp_calls`)
    "resolve_place": {"name": "Galeria Exemple"},
    # A show the listing wrote and an opening at the other space: ids as for get_events.
    "build_itinerary": {"day": "2026-11-07", "start_time": "16:00"},
    "llm_costs": {},
}
GRAF_MCP_CALLS: dict[str, dict] = {
    "venues": {"pilot_only": False},
    "seeds": {},
    "pages": {},
    "exhibitions": {},
    "art_events": {},
    "graf_events": {},
}
SERVERS = {"core": (mcp_server, MCP_CALLS), "graf": (graf_mcp_server, GRAF_MCP_CALLS)}
PAGE_TEXT_FIELDS = PROSE_CACHE["graf.venue_pages"] | {"text"}
# Whole words of a field name, not substrings: `crawl_enabled` is not raw, `text_held` is a flag.
PAGE_TEXT_WORDS = {"raw", "html", "body", "excerpt"}


def _is_page_text(name: str) -> bool:
    words = set(name.lower().split("_"))
    return name in PAGE_TEXT_FIELDS or name.endswith("_text") or bool(words & PAGE_TEXT_WORDS)


def _page_text_fields(schema: dict | list) -> set[str]:
    """Every field name anywhere in a JSON schema that could carry a page's text."""
    found: set[str] = set()
    if isinstance(schema, dict):
        found |= {name for name in schema.get("properties", {}) if _is_page_text(name)}
        for value in schema.values():
            found |= _page_text_fields(value)
    elif isinstance(schema, list):
        for value in schema:
            found |= _page_text_fields(value)
    return found


@pytest.mark.parametrize("server", SERVERS)
def test_every_mcp_tool_is_scanned(server):
    module, calls = SERVERS[server]
    assert {tool.name for tool in list_tools(module)} == set(calls)


@pytest.mark.parametrize(
    "tool",
    [tool for module, _ in SERVERS.values() for tool in list_tools(module)],
    ids=lambda tool: tool.name,
)
def test_no_mcp_tool_has_a_field_for_page_text(tool):
    assert tool.output_schema, f"{tool.name} has no output schema to check"
    assert not _page_text_fields(tool.output_schema)


@pytest.mark.parametrize(
    "name", ["raw_text", "links", "text", "page_text", "listing_text", "page_html", "body"]
)
def test_planted_page_text_field_is_caught(name):
    schema = {"$defs": {"Row": {"properties": {"url": {}, "text_held": {}, name: {}}}}}
    assert _page_text_fields(schema) == {name}


def _searched_ids(url) -> list[str]:
    """Every id the core's search lists over the corpus's year: what get_events is asked for."""
    [searched] = call_tools(url, [("search_events", YEAR)])
    ids = [row["id"] for row in searched.structured_content["events"]]
    assert 0 < len(ids) <= MAX_HYDRATE
    return ids


def _hydrated_and_visited(url) -> dict[str, list[str]]:
    """The ids each tool that takes them is called with, known once the corpus is loaded."""
    return {
        "get_events": _searched_ids(url),
        "build_itinerary": [event_id(url, "Prova U"), event_id(url, "Nit Oberta")],
    }


def _mcp_calls(url) -> dict[str, list[tuple[str, dict]]]:
    ids = _hydrated_and_visited(url)
    core = [(n, {**a, "ids": ids[n]} if n in ids else a) for n, a in MCP_CALLS.items()]
    return {"core": core, "graf": list(GRAF_MCP_CALLS.items())}


def test_no_mcp_tool_returns_page_text(corpus_db):
    """`corpus_db` holds the GRAF tables and the canonical rows loaded from them: both servers'."""
    results = {}
    for server, calls in _mcp_calls(corpus_db).items():
        module = SERVERS[server][0]
        for (name, _), result in zip(calls, call_tools(corpus_db, calls, module), strict=True):
            results[f"{server}.{name}"] = result

    for name, result in results.items():
        assert not result.is_error, f"{name}: {result.content}"
        returned = json.dumps(result.structured_content, ensure_ascii=False) + "".join(
            block.text for block in result.content if isinstance(block, TextContent)
        )
        assert PAGE_MARKER not in returned, f"{name} returned a page's text"
        assert LINK_MARKER not in returned, f"{name} returned a page's link text"
    # Not vacuous: the page holding both markers was returned, by its metadata, and the items it
    # wrote were hydrated.
    [listing] = [
        p for p in results["graf.pages"].structured_content["result"] if p["url"] == LISTING_URL
    ]
    assert listing["text_held"] and listing["link_count"] == 1
    hydrated = results["core.get_events"].structured_content["result"]
    assert LISTING_URL in {item["source_url"] for item in hydrated}


# --- Agent: page text never reaches a chat -------------------------------------------------------

# Every curator tool that reads, reaching the listing's items as MCP_CALLS does. A new tool fails
# `test_every_agent_tool_is_scanned` until it is added here or to WRITE_ONLY_TOOLS.
AGENT_CALLS: dict[str, dict] = {
    "search_events": YEAR,
    # The ids as in MCP_CALLS: what the search lists, then the show and the opening.
    "get_events": {},
    "build_itinerary": MCP_CALLS["build_itinerary"],
}
# Tools that read nothing: `remember` returns the id it wrote and the id it was given.
WRITE_ONLY_TOOLS = {"remember"}


def test_every_agent_tool_is_scanned():
    assert {tool.name for tool in TOOL_DEFINITIONS} == set(AGENT_CALLS) | WRITE_ONLY_TOOLS


def test_no_agent_tool_returns_page_text(corpus_db):
    ids = _hydrated_and_visited(corpus_db)
    calls = [(n, {**a, "ids": ids[n]} if n in ids else a) for n, a in AGENT_CALLS.items()]

    async def main() -> list[ToolResult]:
        engine = create_async_engine(corpus_db)
        tools = CuratorTools(async_sessionmaker(engine, expire_on_commit=False), 0, CATALUNYA)
        try:
            return [await tools(name, args) for name, args in calls]
        finally:
            await engine.dispose()

    results = dict(zip(AGENT_CALLS, asyncio.run(main()), strict=True))
    for name, result in results.items():
        assert not result.is_error, f"{name}: {result.content}"
        assert PAGE_MARKER not in result.content, f"{name} returned a page's text"
        assert LINK_MARKER not in result.content, f"{name} returned a page's link text"
    # Not vacuous: the listing's items came back, by their facts and our summaries, and its show
    # is a stop of the itinerary.
    assert '"source_url":"' + LISTING_URL in results["get_events"].content
    assert ids["build_itinerary"][0] in results["build_itinerary"].content


# --- Embeddings: only our own text becomes a vector ----------------------------------------------


def test_an_embedding_is_made_from_the_description_themes_and_media_alone():
    """Adding a parameter here is a copyright decision (CLAUDE.md § 1): whatever it carries is
    kept, as a vector, for as long as the item is. The description is the one prose column the
    canonical tables hold, our summary or the tenant's own text (ADR 0005)."""
    assert list(inspect.signature(embedding.document).parameters) == [
        "description",
        "themes",
        "media",
    ]


def test_only_our_own_text_is_embedded(corpus_db):
    async def main() -> list[embedding.Item]:
        engine = create_async_engine(corpus_db)
        try:
            async with async_sessionmaker(engine)() as session:
                return await embedding.load_items(session)
        finally:
            await engine.dispose()

    [item] = asyncio.run(main())  # the one item in the corpus with a description, our summary
    assert item.document == "Drawings on paper, made for this show."
    assert PAGE_MARKER not in item.document and LINK_MARKER not in item.document
    assert item.title not in item.document


RETRIEVAL_FIELDS = {
    retrieval.RetrievalGold: {"queries"},
    retrieval.Query: {"query", "confirmed", "relevant"},
    retrieval.Label: {"venue", "title"},
}


@pytest.mark.parametrize("model", RETRIEVAL_FIELDS, ids=lambda model: model.__name__)
def test_retrieval_labels_are_facts_only(model):
    assert set(model.model_fields) == RETRIEVAL_FIELDS[model]
    assert model.model_config.get("extra") == "forbid"


def test_committed_retrieval_labels_parse_under_that_schema():
    retrieval.load_gold()


def test_a_summary_planted_in_a_retrieval_label_is_refused():
    planted = (
        "queries:\n  - query: abstract painting\n    relevant:\n"
        "      - {venue: Galeria Exemple, title: Prova U, summary_en: Drawings on paper.}\n"
    )
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        retrieval.load_gold(planted)


# --- Pipeline batches (P5, PR 45) -----------------------------------------------------------------


def _graf_batches(url) -> list[contract.Batch]:
    async def build() -> list[contract.Batch]:
        engine = create_async_engine(url)
        try:
            async with async_sessionmaker(engine)() as session:
                return (await batch.build(session)).in_load_order()
        finally:
            await engine.dispose()

    return asyncio.run(build())


def test_no_graf_batch_carries_page_text(corpus_db):
    batches = _graf_batches(corpus_db)
    assert {b.source for b in batches} == {"open-data", "graf", "venue-sites"}
    for built in batches:
        sent = built.model_dump_json()
        assert PAGE_MARKER not in sent and LINK_MARKER not in sent, built.source


def test_every_description_the_pipeline_sends_is_our_summary(corpus_db):
    """`generated`, and word for word a stored `summary_en`: no other text becomes one."""
    summaries = {
        row[0]
        for row in run_sql(
            corpus_db,
            "SELECT summary_en FROM graf.exhibitions WHERE summary_en IS NOT NULL "
            "UNION SELECT summary_en FROM graf.art_events WHERE summary_en IS NOT NULL",
        )[0]
    }
    described = [i for b in _graf_batches(corpus_db) for i in b.items if i.description]
    assert described, "the corpus has a summary: the check would pass on nothing"
    assert {i.description_origin for i in described} == {"generated"}
    assert {i.description for i in described} <= summaries


def test_the_batch_builder_never_reads_page_text():
    """The cheapest guarantee: `batch.py`'s code, its docstrings aside, does not name the table
    page text waits in."""
    tree = ast.parse(inspect.getsource(batch))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        first = body[0] if isinstance(body, list) and body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            body.pop(0)  # a docstring: it may say what is not read
    assert not re.search(r"VenuePage|venue_pages|raw_text|\blinks\b", ast.unparse(tree))
