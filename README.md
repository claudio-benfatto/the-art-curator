# The Art Curator

An LLM art curator for Catalunya: it learns what you like from the conversation and answers with exhibitions and events nearby. A proof of concept. Scope and build order are in [PLAN.md](PLAN.md), what each phase built and measured is in [docs/phases/](docs/phases/), and the rules for working in the code are in [AGENTS.md](AGENTS.md), which also lists every command.

## Running the API locally

The HTTP API (`POST /chat` and the rest) is what every client talks to. Compose runs it beside the database, bound to `127.0.0.1:8000`.

1. **Settings.** Copy `.env.example` to `.env`. Each client of the API has a key of its own, and the API holds only the keys' hashes. Make one key for health checks and one for `cli chat`:

   ```bash
   uv run python -m art_curator.cli api-key ops   # the key goes in OPS_API_KEY
   uv run python -m art_curator.cli api-key cli   # the key goes in CLI_API_KEY
   ```

   Each command prints the key once, and its `NAME:SHA256` entry. Put both entries in `API_CLIENT_KEYS`, separated by a comma. The API will not start without it. To replace a key, make a new one under the same name, swap both values and restart.

   `TENANT_CONFIG` names whose deployment this is: `tenants/catalunya.yaml` for Catalunya. That file holds the curator's name and timezone, the text its prompt is rendered from, the bot's branding, and whether the tenant's own descriptions may be stored (`owner_descriptions`). Without it, chat, the API and loading refuse to run. A change to it is a change to what the model is sent.

   The container reads your `~/.aws` read-only: set `AWS_PROFILE` in `.env` if you don't use the default profile, and if it is an SSO profile run `aws sso login` on the host first.
2. **Database.** Start it and migrate from the host, since the image holds no migrations:

   ```bash
   docker compose up -d db
   uv run alembic upgrade heads
   ```

   `heads` is both branches: `core`, which every deployment has, and `graf`, the GRAF pipeline's working tables. A database migrated before P5 (at revision `0016`) is moved onto them in place, once, before this:

   ```bash
   uv run alembic -c migrations/legacy.ini upgrade 0017
   uv run alembic stamp --purge graf_0001
   uv run alembic upgrade heads
   ```

   The stamp records the two baselines, which 0017 left the schema at; `upgrade heads` then runs every revision after them. A database stamped at P5 PR 44 needs only the last line. Stop the API and the bot first (`docker compose stop api bot`): `core_0003` ends every open conversation, since those from before P5 hold ids the curator no longer takes.

   Catalunya's canonical tables are then filled by its pipeline, and checked against the pipeline's own tables. Every `ok` must be `t`:

   ```bash
   uv run python -m art_curator.cli pipeline graf load
   docker compose exec -T db psql -U art_curator -d art_curator < src/art_curator/pipelines/graf/reconcile.sql
   ```

3. **API.** Build and start it, then wait until Compose reports it `healthy`:

   ```bash
   docker compose up -d --build api
   docker compose ps api
   ```

   `healthy` means `GET /health` answered 200: the API is up and the database is migrated. To ask it yourself, with the `ops` key:

   ```bash
   curl -H "Authorization: Bearer <OPS_API_KEY>" http://127.0.0.1:8000/health
   ```

   It answers with the database's migration revision, the chat model and the requests-per-minute pace. A 503 names what is wrong: usually a database that needs `alembic upgrade heads`.

4. **Talk to it.** The API answers only people it has admitted, so admit yourself first: `local` is who `cli chat` says you are, unless you pass `--user`. Then `cli chat --api` sends each message to the API and prints the reply as it streams. Each exchange calls the chat model and costs a few cents:

   ```bash
   uv run python -m art_curator.cli user admit cli local
   uv run python -m art_curator.cli chat --api http://127.0.0.1:8000
   ```

5. **Check what it cost.** The API records every model call in `llm_calls`, the same as `cli chat` in-process:

   ```bash
   docker compose exec db psql -U art_curator -c \
     "SELECT created_at, purpose, model, input_tokens, output_tokens, cache_read_input_tokens, cost_usd, error_type FROM llm_calls ORDER BY id DESC LIMIT 5"
   ```

The API paces its model calls to `REQUESTS_PER_MINUTE` (5 for Opus 4.6 on this account). A turn that would be one call too many in a minute waits for the minute to make room. It takes longer, but it doesn't fail. After a code change, `docker compose up -d --build api` again; `docker compose logs -f api` shows its log.

## Running the Telegram bot

The bot is another client of the same API: each message you send it is one `POST /chat` turn, and the reply streams into the chat as it is written. It polls Telegram, so nothing needs to be reachable from outside. It answers only people who were sent an invite, and only in private chats.

1. **A bot.** Ask [@BotFather](https://t.me/BotFather) for a new bot (`/newbot`) and put its token in `.env` as `TELEGRAM_BOT_TOKEN`.
2. **Its key to the API.** `uv run python -m art_curator.cli api-key telegram`: the key goes in `CURATOR_API_KEY`, and its entry is added to `API_CLIENT_KEYS`. Keep the name `telegram`: the API finds the bot's users under it.
3. **Start it** with the API it talks to (the API steps above first, for `.env` and the migrated database):

   ```bash
   docker compose up -d --build bot
   docker compose logs -f bot
   ```

   Compose starts `bot` once `api` is `healthy`. To run it from the host instead, against the API on `127.0.0.1:8000`: `uv run python -m art_curator.clients.telegram_bot`.

   At startup the bot reads the tenant's branding from the API (`GET /about`) and sets its Telegram short description, description and command menu from it, so edit those in the tenant file, not in BotFather. Its `/start` and `/help` are the file's `welcome` and `help`. A bot whose API cannot answer `/about` does not start.

4. **Invite people**, yourself included. Anyone who talked to the bot before invites existed is admitted already.

   ```bash
   uv run python -m art_curator.cli invite create --note "who it is for"   # --expires 12h; 7d by default
   ```

   It prints a code once. Send the person `https://t.me/<your bot's username>?start=<code>`: opening the link and pressing Start lets them in. Each code admits one person; opening a used or expired link gets a line that says so. To take that back, `uv run python -m art_curator.cli user revoke telegram <their Telegram id>`; `user admit` with the same arguments lets someone in without a code.

   Two limits hold until midnight in the tenant's timezone: each person may send `USER_TURNS_PER_DAY` messages (20), and once everyone's chat has cost `CHAT_BUDGET_USD_PER_DAY` ($3, ~40 exchanges) the bot answers nobody. Either way the bot says to come back tomorrow, and no model is called. To give one person more or fewer turns, `uv run python -m art_curator.cli user limit telegram <their Telegram id> 50`, from their next message; `default` in place of the number puts them back on `USER_TURNS_PER_DAY`. The budget still holds for them. In-process `cli chat` spends the same budget without being stopped by it; `eval-curation` does not spend it.

`/new` starts a new conversation, `/profile` shows what the curator remembers about you and `/forget` deletes it and every conversation, after asking. It ends your access too: coming back takes a new invite. 👍/👎 under a reply rates it; pressing the other one changes the rating. Sharing a location (📎 → Location) lets the curator search near you until the conversation ends, without a model call. A live location keeps the point up to date as you move. Each exchange costs what one through `cli chat --api` does, and shows up in `llm_calls` the same way.

## A new tenant

One deployment serves one organisation: its own database, API and bot (ADR 0004). `examples/` holds a whole tenant to try and to copy: `tenant.yaml` (who the curator is), `batch.json` (its data) and `curation.yaml` (conversations to score it on). The Quillhaven Arts Trust and everything in those files are invented.

1. **A checkout of its own.** A deployment is a checkout and its `.env`, so clone the repository again for the new tenant and run everything below from there. Copy `.env.example` to `.env`, and give this deployment its own containers, volume and ports beside any other on the machine:

   ```bash
   COMPOSE_PROJECT_NAME=quillhaven
   ART_CURATOR_DB_PORT=5442
   ART_CURATOR_API_PORT=8010
   DATABASE_URL=postgresql+asyncpg://art_curator:art_curator@localhost:5442/art_curator
   CURATOR_API_URL=http://127.0.0.1:8010
   ```

2. **Its tenant file.** Set `TENANT_CONFIG=examples/tenant.yaml`. For a real tenant, copy that file into `tenants/` and edit it there: its comments say what each field does, and the image holds only `tenants/` and the example. `owner_descriptions: true` lets the tenant's own texts be stored and quoted. Set it only once the tenant has confirmed that it owns what it sends (ADR 0005). `travel_times` says where an itinerary's travel times come from: `estimate` calls no service, and `src/art_curator/queries/travel.py` says how to plug in a router.

3. **Its keys.** Make one with `uv run python -m art_curator.cli api-key NAME` for each of `ops`, `cli`, `telegram` and `crm`, and put the four entries in `API_CLIENT_KEYS`. `crm` stands for whatever sends the data: name it in `INGEST_CLIENTS=crm`, since only the clients listed there may load. Its key goes to that pipeline and nowhere in this `.env`.

4. **Its database**, on the `core` branch only, so it has no GRAF table:

   ```bash
   docker compose up -d --wait db
   uv run alembic upgrade core@head
   docker compose up -d --build --wait api
   ```

5. **Its data.** A pipeline, wherever it runs, sends batches in the shape of `src/art_curator/contract.py`:

   ```bash
   curl --fail-with-body -H "Authorization: Bearer <the crm key>" -H "Content-Type: application/json" \
     --data-binary @examples/batch.json http://127.0.0.1:8010/ingest/batches
   ```

   The answer says what changed. Sent again, `rows_changed` is 0. `?dry_run=true` runs every write and rolls it back.

   - **Read `report.errors` even after a 200.** It names each item left out because its venue or parent is not loaded. The rest was committed.
   - A **422** wrote nothing: the batch does not parse, and `detail` says where, or it carries owner text this tenant does not take. A **403** is a key that is not in `INGEST_CLIENTS`.
   - **Give every venue its `latitude` and `longitude`, and its `address`.** Itineraries and `near` need the point, and nothing here geocodes an address. An itinerary's Google Maps links find the venue by name and address: without one, Maps labels the stop with whatever is nearby. `report.venues_without_point` names the venues without: what is on there is still found and recommended, but never put in an itinerary.
   - `mode: snapshot` means "this is everything the source has": what it leaves out is withdrawn. `upsert` only adds and changes.
   - With `EMBED_MODEL` set, what changed is embedded after the answer, paced to `REQUESTS_PER_MINUTE`.

   `uv run python -m art_curator.cli load examples/batch.json` does the same from the host, with no key.

6. **Its bot.** Ask [@BotFather](https://t.me/BotFather) for a new one: two deployments cannot share a token. Then follow "Running the Telegram bot" above. The bot takes its name, welcome and commands from this tenant's file.

7. **Score it** on the example conversations. This calls the chat model and the judge, about $1.50 a run:

   ```bash
   uv run python -m art_curator.cli eval-curation --gold examples/curation.yaml --today 2027-01-13
   ```

   The example's dates do not move, so run it as the day they were written around. `cli chat --today 2027-01-13` talks to it as if on that day.
