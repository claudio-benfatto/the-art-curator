---
status: accepted (2026-12-19); stage 1 done (2026-12-20), see Plan; stage 2 in P7 (PLAN.md § 8); stage 3 if a web client comes
---

# Clients authenticate with their own key; people are admitted by invite

The API has one bearer token per deployment, `API_TOKEN`, and every route takes it. The request
names the user as `client` + `user`, two opaque strings (`users(client, external_id)`,
`ConversationStore.user` creates the row on first sight). So the token proves only "this caller
may use the API": whoever holds it can act as any user of any client, read their profile or forget
them. P4's bot adds a second gate in front of it, `TELEGRAM_ALLOWED_USERS`, a static list of
numeric Telegram ids in the bot's env. Anyone else gets a fixed line and nothing reaches the API.
That gate is needed because every exchange costs ~$0.078 (PLAN.md § 6), Opus 4.6 allows 5 requests
a minute on this account and one turn can make 5 calls, and the bot is findable by username.

The allowlist works for P4's sign-off on a laptop. It does not work for anyone Claudio cannot ask
for their numeric id, it needs a restart to change, it caps nobody's spend, and it lives in a
client, so a second client would need its own. This ADR decides two separate questions:

1. **Client ↔ API authentication.** We recommend **one key per client, and the key decides
   `client`**. The API keeps a map of client names to SHA-256 hashes of their keys; `client`
   leaves the request body and the paths. A key can act for any user of its own client and no
   other.
2. **Admission of people.** We recommend **single-use invite codes, redeemed through the API and
   stored in Postgres**, with a per-user daily turn cap and a global daily chat budget checked
   before every turn. For Telegram the code travels in a deep link (`t.me/<bot>?start=<code>`).
   The API learns a generic notion, "a client vouches for one of its external ids, and that id
   redeemed a code", and never what Telegram is (CLAUDE.md § 3).

Neither needs AWS, so both are enough for the PoC now. P7 adds private networking, secrets in
Secrets Manager and log retention around them, all in Terraform.

## What Telegram guarantees, and what the bot still decides

The bot receives updates by long polling (`getUpdates`), an HTTPS call to Telegram authenticated
by the bot token. The `from` of each message is set by Telegram's servers, not by the sender, so
the bot can take `from.id` as who the person is; it never needs to verify identity, only to decide
admission. This is the Bot API's trust model rather than a sentence the docs state outright. Two
limits do appear in the docs: `from` "may be empty for messages sent to channels" (the bot answers
private chats only), and with a webhook anyone who learns the URL can post fake updates unless the
bot checks the `X-Telegram-Bot-Api-Secret-Token` header it set with `setWebhook` (1–256
characters, `A-Z a-z 0-9 _ -`). Polling has no such exposure, which is one more reason P4 polls.

Telegram ids have "at most 52 significant bits" and never change; usernames can. The ids stay
the `external_id`, as P4 decided.

## Decision

### 1. Per-client keys

- **Keys.** A key is 32 random bytes, base64url. The API holds only hashes, in env:
  `API_CLIENT_KEYS=telegram:<sha256>,cli:<sha256>,ops:<sha256>`. A small `cli api-key NAME`
  prints a fresh key and the line to paste; the key itself goes only to that client's env
  (`CURATOR_API_KEY` in the bot's). Lookup is by hash, then `secrets.compare_digest`. A key with
  256 bits of entropy needs no slow hash.
- **In Compose, the bot gets only its own settings.** Today `api` and `bot` both load the whole
  `.env`, so the bot would hold every client's key. Its service lists the variables it needs
  instead of using `env_file`. `api` keeps `env_file`, with the other clients' keys blanked. On a
  laptop one `.env` holds all three: `CURATOR_API_KEY` (the bot's), `CLI_API_KEY` (`cli chat
  --api`) and `OPS_API_KEY` (the healthcheck), so no client can pick up another's by accident.
- **The key decides `client`.** A `Principal(client)` dependency replaces `require_token`.
  `ChatRequest.client` and `FeedbackRequest.client` go, and `/users/{client}/{user}/…` becomes
  `/users/{user}/…`. A telegram key cannot name a `cli` user, so a leaked bot key exposes the bot's
  users, not every user.
- **What a key still allows.** A client key vouches for any external id under its client: the bot
  is a trusted confidential client, and Telegram is what authenticated the person to it. That is
  the right trust for a server-side client and the wrong one for a browser, which cannot hold a
  key: see the web client below.
- **`/health`** takes any listed key. Compose's healthcheck and `api-image.yml` use the `ops` key.
- **Rotation and revocation** are an edit to `API_CLIENT_KEYS` and a restart: seconds in Compose,
  a redeploy in P7. With two or three clients that is rare enough not to need a table.

### Keeping OAuth2 possible

OAuth2 is not needed now (see the options below), but stage 1 must leave room for it. A token then
becomes a second way to produce a principal, and admission, the cap and the budget do not change.
Four rules keep it that way:

- **A principal may be bound to one user**: `Principal(client, user=None)`. A client key leaves
  `user` empty and may name anyone under its client. An end-user token sets it from `sub`, and a
  request whose `{user}`, in the path or the body, is someone else gets a 403. Without this check
  any logged-in person could read or forget another by naming them. One function resolves the
  user for every route, so stage 3 adds the check in one place.
- **Only the `principal` dependency reads the credential.** Keys and tokens both arrive as
  `Authorization: Bearer`. A key is base64url and has no dots, a signed JWT has two, so they cannot
  be confused.
- **`client` is our own stable name**, never a key's hash or an IdP's `client_id`. Moving the bot
  from a key to client credentials then keeps its `users` rows. A `sub` is unique only within its
  issuer, so each client name maps to one issuer.
- **User ids may be 255 characters.** OIDC allows a `sub` that long and the API stops at 200
  today (`Name`, `PathName`). The column is `text`, so this needs no migration.

### 2. Admission by invite

- **Admitted means a `users` row.** The API creates a user only when a code is redeemed (or an
  admin admits one). `/chat`, `/feedback`, `PUT …/location`, `GET …/profile` and
  `DELETE …/conversation` look the user up with `find_user` and refuse with **403 `not_admitted`**
  if there is no row or it is revoked. Today `/chat` and `PUT …/location` create a row for
  anyone; after this, a stranger leaves nothing in the database.
- **Invite codes.** 16 random bytes, base64url: 22 characters, inside the deep link's 64-character
  limit and its `A-Z a-z 0-9 _ -` alphabet. `cli invite create [--expires 7d] [--note TEXT]`
  stores the hash and prints the code once. A code is client-agnostic; it binds to the client
  whose key redeems it. Single use, expiring (default 7 days), so a forwarded link admits at most
  one person, and Claudio sees who.
- **Redemption.** `POST /users/{user}/admission {code}` creates the user and marks the code
  redeemed in one transaction. Unknown, used and expired codes get the same 403, so the route
  is no oracle. Someone already admitted who sends a code succeeds and the code stays unused; a
  revoked person who redeems a valid one is admitted again (`revoked_at` is cleared). For
  Telegram, Telegram sends the bot `/start <code>` when the person opens the link, and the bot
  forwards it. `/start` without a code, from someone not admitted, gets the refusal line: the bot
  sends an empty code, which admits nobody and so only asks whether the person is admitted.
- **Revocation.** `cli user revoke CLIENT USER` sets `users.revoked_at`; the next request is a 403.
  `cli user admit CLIENT USER` admits without a code (the `cli` client's users, bootstrapping
  Claudio's own Telegram id, moving the current allowlist over).
- **Forget deletes the `users` row too** (Plan, step 1; before it, `profile.forget` kept that row).
  `DELETE /users/{user}/profile` needs only the key, not admission, so a revoked person can still
  erase their data. Admission goes with the row: to come back, a person needs a new invite. The
  redeemed invite row goes too (it cascades from the user); its hash is then unknown, so the code
  stays dead.

### 3. Cost control

Admission limits who; these limit how much. Both are checked in the same dependency as
admission, before the stream starts, so they can still set a status code and no model is called.

- **Per-user daily cap**, `USER_TURNS_PER_DAY` (20 to start, ~$1.60 at § 6's rate). Two
  columns on `users`, `turns_day` and `turns_today`, raised by one atomic `UPDATE … WHERE
  turns_today < cap … RETURNING` as a turn starts, so a turn that fails still counts: it spent
  model calls. The day is the server's day in `SITE_TIMEZONE`, never the request's `today`,
  which a client could otherwise move. Over the cap: **429 `daily_limit`**, `Retry-After` to
  local midnight. `USER_TURNS_PER_DAY` is the default: `users.turns_per_day`, set by
  `cli user limit CLIENT USER TURNS` and cleared with `default`, gives one person a cap of their
  own, higher or lower, from their next turn. The budget still holds for them.
- **Global daily chat budget**, `CHAT_BUDGET_USD_PER_DAY` ($3 to start, ~40 exchanges):
  `SUM(cost_usd) FROM llm_calls WHERE purpose = 'chat' AND created_at >= <local midnight>`, on the
  existing `created_at` index. Over it: **503 `budget_exhausted`** for everyone until midnight,
  with a `Retry-After` there too. Only finished calls have a cost, so the turns already running
  when the budget is reached can each overshoot it by up to one turn. Without it, the 5-a-minute quota is the only
  ceiling, and at roughly $0.03 a call that is on the order of $200 a day (an estimate, not
  measured). Extraction, eval and judge runs are started by hand and are not counted. In-process
  `cli chat` is recorded as `chat`, so it spends the budget, but nothing stops it. For that,
  `eval-curation`'s turns need a purpose of their own, `eval_chat`: today they are recorded as
  `chat`, and one run's turns (~$1.75, the judge aside) would use over half the day's budget.
- **Per-user spend** for reporting comes from joining `llm_calls.trace_id` to `messages.trace_id`.
  A failed turn saves no messages, so its calls are unattributed; that is why the cap counts turns,
  not dollars.

## Considered options

**Client ↔ API**

| Option | Verdict |
|---|---|
| **Per-client keys, the key decides `client`** | Recommended. Smallest change that stops one holder acting as every user; generic, so a web backend needs only a key of its own |
| One shared token (today) | Any holder is every user. Fine for one laptop, not past it |
| Keys in a Postgres table (`api_clients`) | Revocation without a restart, at the cost of a migration and admin commands for something that changes a few times a year. Revisit if clients multiply |
| Signed short-lived tokens (JWT/HMAC per request) | The bot would sign them with a long-lived secret it holds anyway, so the threat is the same; adds clock skew and key handling. Worth it only when tokens carry a user, as in the web case |
| OAuth2 client credentials (an IdP issues the bot short-lived tokens) | The bot still holds a long-lived client secret, so a leak exposes the same users. Adds expiry, scopes and central revocation, at the cost of an IdP to run and a token fetch to depend on. Revisit if clients multiply, or once stage 3 brings an IdP anyway |
| mTLS between bot and API | Certificates to issue and rotate for two services. In P7 a private subnet and a security group give the same "only the bot can reach the API" without them |
| Private networking only | Necessary in P7, not sufficient: it says which host may call, not which client, and nothing locally |
| End-user tokens from an IdP (OAuth2 authorization code with PKCE, OIDC) | Right for a browser client, which cannot hold a key: `api/` verifies the access token and the principal is `(web, sub)`, or a web backend does the login and uses a key (stage 3). Not needed for the bot, where Telegram has already authenticated the person to a trusted client. Deferred to the web client |

**Admission**

| Option | Verdict |
|---|---|
| **Invite codes in deep links, stored in Postgres** | Recommended. No ids to collect by hand, no restart, revocable, client-agnostic, one table |
| Static allowlist in the bot's env (today) | Needs each person's numeric id, a restart per change, no cap, and every client its own copy |
| Waitlist with admin approval | `/start` records a request and Claudio approves. Keeps strangers' ids (personal data) and needs a way to tell the admin. A later step if invites prove too manual |
| Open signup with quotas and a budget | Can't serve more than a handful at 5 requests a minute; an open bot would hit the budget daily. Only after an AWS quota increase and a launch decision (PLAN.md § 10) |
| Telegram Login Widget / Mini App `initData` | Authentication for surfaces other than the chat: a web page or a Mini App. Not admission, and not needed for the bot. If a Mini App comes, its server lives in `clients/`, checks `initData` with the bot token, and calls the API with the telegram key |
| Linking a Telegram id to an IdP account | Makes one person out of two clients' users. Needs a "person" above `users` and is only useful once there is a second client. Deferred |

## Consequences

- **`api/`**: `require_token` becomes `principal` (key → client name) and `admitted_user`
  (principal + `{user}` → user id, admission, daily cap, budget). Routes lose `{client}`. New
  `POST /users/{user}/admission`. `/chat` and `PUT …/location` stop creating users. Nothing in
  `api/` names a client: the boundary tests hold as they are.
- **Forget**: `profile.forget` deletes the `users` row, and everything else cascades from it.
  In-process `cli chat` carries on after `/forget`, so it creates its user again.
- **Evals**: `eval-curation`'s turns are recorded as `eval_chat`, which joins `LLM_PURPOSES` and
  its CHECK. Whatever treats `chat` specially (the Claude-only check in `llm/client.py`,
  `BODY_PURPOSES`) treats `eval_chat` the same.
- **Schema** (two migrations, see Plan): `invites` (`code_sha256` unique, `note`, `created_at`,
  `expires_at`, `redeemed_at`, `user_id` → `users` ON DELETE CASCADE); `users.revoked_at`,
  `users.turns_day`, `users.turns_today`, `users.turns_per_day`. No Telegram column anywhere; `note` is for the admin and should stay
  short or empty, since it may name a person.
- **`clients/`**: `CuratorApi` sends the key, no `client`, and raises a typed error for 403
  `not_admitted`, 429 and 503. The bot drops `TELEGRAM_ALLOWED_USERS` and the refusal log of
  strangers' ids; `/start <code>` calls the admission route; the three errors become three fixed
  lines. It still keeps no state. `/help` and `/forget`'s question answer
  anyone, with no request, so a revoked person can find `/forget` and use it. A stranger's message now costs one API request and one indexed
  lookup instead of zero; if that is ever a problem, the bot can remember refusals in memory for
  a few minutes.
- **`cli`**: `api-key`, `invite create`, `user admit`, `user revoke`, `user limit`, run where the database is
  reachable, as `alembic upgrade` is. In-process `cli chat` and the evals are unaffected: they do
  not go through the API, apart from the forget and purpose changes above.
- **P4's done-when** stays as it is: P4 is signed off (PR 42) on the allowlist. Step 3 of the Plan
  then replaces "an unlisted user makes zero `/chat` requests" with "zero `llm_calls` rows and no
  `users` row".
- **Personal data.** A Telegram id is personal data. After this the database holds ids only of
  people who redeemed a code, `/forget` removes the id with everything else, and the bot stops
  logging strangers' ids. Langfuse, when it is on, holds what people type and the replies, under
  our internal ids (`user-<id>`, `conversation-<id>`; PR #98), and `/forget` deletes those traces
  too (`obs/turn_traces.py`, P4). It is not meant to hold the Telegram id, but until 2026-12-19
  the API's request spans carried it in their URL path; it is now blanked before export. A privacy
  notice, lawful basis and export stay in PLAN.md § 10, before any launch.

## Staged path

| Stage | When | What |
|---|---|---|
| 0 | P4, now | Shared `API_TOKEN` + `TELEGRAM_ALLOWED_USERS`, as built in PR 40. Acceptable for the sign-off: local, known people |
| 1 | After P4's sign-off, in the steps under Plan; enough for the PoC | Per-client keys; invites, revocation and admission in Postgres; daily cap and chat budget. No AWS |
| 2 | P7 | All Terraform (CLAUDE.md § 9): API and bot in private subnets, the API's security group open only to the bot's, no public listener (the bot keeps polling). Secrets Manager secrets for `TELEGRAM_BOT_TOKEN` and the bot's key, each readable only by its task's role; the secret resources in Terraform, their values put once as a numbered step in `infra/README.md`, so no key lands in state or the repo. CloudWatch log groups with a retention period. An AWS Budgets alarm on Bedrock spend as a lagging backstop to the in-app budget |
| 3 | A web client, if it comes | Two shapes. **With a web backend**: it logs the person in over OIDC, checks the ID token and calls the API with its own client key, so `api/` needs no OAuth2. Log In With Telegram fits only here: its ID token's `aud` is the bot, not this API. **Browser straight to the API**: an IdP such as Cognito issues access tokens for this API; `api/` verifies them (JWKS, `iss`, audience, `exp`) as a principal bound to one user, `(web, sub)`. This one also needs CORS and a public listener, which stage 2 does not have. Same admission and caps. Linking accounts across clients is its own ADR |

**Out of scope until P7:** networking, Secrets Manager, log retention, a webhook (it would need
public HTTPS and the secret-token check), and any quota increase. Out of scope until a launch:
open signup, the waitlist, account linking and the rest of GDPR.

## Plan

Stage 1, one PR a step. Step 1 goes before P4's sign-off (PR 42), whose done-when already asks for
zero rows in `users` after `/forget`; steps 2 to 5 go after it, in order. No invite is sent before
step 4 is live: until then nothing caps what an admitted person spends.

| # | PR | Done when |
|---|---|---|
| 0 | **Accept this ADR**, with this plan | merged |
| 1 | **Forget deletes the user.** `profile.forget` deletes the `users` row; in-process `cli chat` creates its user again after `/forget` | no rows of the user left in `users`, `conversations`, `messages`, `feedback` or `profile_facts`; in `cli chat`, `/forget` and then a message works |
| 2 | **Client keys.** `API_CLIENT_KEYS` replaces `API_TOKEN`; `cli api-key`; `Principal(client, user=None)` and the one function that resolves a request's user; `client` leaves bodies and paths; ids up to 255 characters. `CuratorApi`, the bot, `cli chat --api`, Compose and `api-image.yml` change in the same PR, since the routes do | one client's key cannot reach another's users; a principal bound to one user gets a 403 for any other; the bot's container holds no key but its own; `/health` is 401 without a key and 200 with `ops`'s |
| 3 | **Invites.** Migration 0015: `invites` (classified in `test_no_verbatim.py`) and `users.revoked_at`. The admission route and check; `cli invite create`, `user admit`, `user revoke`. The bot redeems `/start <code>` and drops `TELEGRAM_ALLOWED_USERS`; p4.md's allowlist check changes | two redemptions of one code at once admit one person; unknown, used and expired codes get the same 403; someone already admitted leaves the code unused; a stranger's message leaves no `users` and no `llm_calls` row; a revoked person gets a 403 from `/chat` and can still forget |
| 4 | **Limits.** Migration 0016: `users.turns_day`, `users.turns_today`, `users.turns_per_day`, `eval_chat` in the purpose CHECK; `cli user limit`. Admission, then the budget, then the cap, all before the stream starts; the bot's lines for 429 and 503 | parallel requests cannot pass the cap; a refusal is a real 429 or 503, not an `error` event in a 200, and makes no model call; a budget refusal does not use a turn; `eval_chat` rows do not count towards the budget |
| 5 | **Live check** (docs), on a phone: invite, chat, reach the cap, revoke, forget. Results recorded here | each works; ~10 exchanges, ~$0.80 at § 6's rate |

A `users` row means admitted, so everyone who has already talked to the curator stays admitted when
step 3 lands. Someone on the allowlist who never wrote to the bot needs `cli user admit`.

The cap and the budget start at 20 turns a person and $3 in total a day. $3 is ~40 exchanges, so two
people at their cap use it up; step 5 is the time to revisit both. One person's cap can be changed
without changing everyone's: `cli user limit`.

**Step 5, live (2026-12-20)**, on a phone through the bot, against the Compose stack at migration
0016 (step 4's build), Opus 4.6 at effort `medium`. Each step was checked in the database and the
API's log:

- **Invite.** A code from `cli invite create`, opened as a `t.me` link, admitted the person (first
  on step 3's build, then again below on step 4's).
- **Chat and the cap.** With `cli user limit telegram <id> 3`, three messages were answered and
  the fourth got a 429 and the bot's daily-limit line; `turns_today` stopped at 3 and no model call
  followed the refusal. The three turns made 6 chat calls, no errors, **$0.172**: $0.057 an
  exchange, under § 6's $0.078.
- **Revoke.** After `cli user revoke`, a message got a 403 and the refusal line, with no model call.
- **Forget.** `/forget` while revoked answered 204 and left no `users`, `invites`, conversation,
  profile or feedback row. Langfuse Cloud refused to delete the 6 traces (403): the project's key
  still lacks `traces:delete` (p4.md, PR 42). They stay queued until the key is replaced.
- **Coming back.** Opening the used link again got the same 403. The bot answered it with the
  private-bot line, which did not say the link was the problem, so a refused `/start <code>` now
  gets a line of its own (`INVITE_REFUSED`). It still cannot tell used, expired and unknown codes
  apart, because the API does not. A new code admitted the person again, with no turns counted.

Each works, which meets step 5's done-when, at 3 exchanges and $0.17 rather than the ~$0.80
estimated. One run of three exchanges does not justify changing the cap or the budget: at the
measured rate $3 is ~50 exchanges a day.

## Sources checked (2026-12-13)

Verified against core.telegram.org: deep-link `start` parameter (up to 64 characters,
`A-Z a-z 0-9 _ -`, base64url recommended; the bot receives `/start <payload>`); `setWebhook`'s
`secret_token` and its header; `User.id`'s 52 significant bits; `Message.from` empty for
channels; Mini App `initData` check (secret key `HMAC_SHA256(bot_token, "WebAppData")`, sorted
`key=value` lines, `auth_date` freshness optional, `initDataUnsafe` not to be trusted; an Ed25519
`signature` for third parties); the legacy Login Widget (secret key `SHA256(bot_token)`,
`/setdomain`). `core.telegram.org/widgets/login` now documents "Log In With Telegram" as OpenID
Connect (authorization code with PKCE, issuer `https://oauth.telegram.org`, client id and secret
from BotFather) and archives the widget at `widgets/login-legacy`; the Bot API is at 10.5
(2026-11-22).

Checked on 2026-12-19 for the OAuth2 rules: OpenID Connect Core (`sub` is unique within its
issuer and at most 255 ASCII characters); RFC 9068 (an API must reject an access token whose
`aud` does not name it); `core.telegram.org/widgets/login` (the ID token's `aud` is the bot id).

**Not verified:** that the OIDC `id` claim equals the Bot API's `User.id` (the page does not say,
and its example shows `sub` and `id` with different values), which matters only for stage 3's
linking; and a Bot API sentence stating that `from` is authenticated, which this ADR takes from
the update model instead. AWS services named for P7 (Secrets Manager, Cognito, Budgets) are
named, not designed: their Terraform is P7's.
