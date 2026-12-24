"""Who is calling the API, and which user a request may act as (ADR 0003).

Each client holds a key of its own, sent as `Authorization: Bearer`. The API holds only the keys'
SHA-256 hashes (`API_CLIENT_KEYS`), and the key decides the client: no request names one. So a key
reaches every user of its own client and nobody else's.

`principal` is the only code that reads the credential and `named_user` the only code that turns
the user a request names into the one it acts as. An end-user token (ADR 0003, stage 3) would be
another way to make a `Principal`, one bound to a single user, and no route would change.

Loading data is a right of its own (ADR 0004): `ingest_caller` lets through only the clients
`INGEST_CLIENTS` names, so a chat client's key cannot change what the curator recommends.
"""

import secrets
from dataclasses import dataclass
from hashlib import sha256
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from art_curator.config import Settings, get_settings

KEY_BYTES = 32


@dataclass(frozen=True)
class Principal:
    """The caller. `client` is the name its key is listed under, which is what `users.client`
    says. `user` is empty for a client's key, which may name any user of that client; set, it is
    the one user the caller may act as."""

    client: str
    user: str | None = None


@dataclass(frozen=True)
class NamedUser:
    """A user as `users` identifies one: the client, and that client's id for the person."""

    client: str
    external_id: str


def new_key() -> str:
    """A fresh client key: random bytes, base64url, so it has no dots (a JWT has two)."""
    return secrets.token_urlsafe(KEY_BYTES)


def key_hash(key: str) -> str:
    """What `API_CLIENT_KEYS` lists for `key`. No slow hash: a random key cannot be guessed."""
    return sha256(key.encode()).hexdigest()


_bearer = HTTPBearer(auto_error=False)


def principal(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Principal:
    """Every route's guard: the request carries a key listed in `API_CLIENT_KEYS`."""
    if not settings.api_client_keys:  # lifespan refuses to start; this covers an app without it
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API_CLIENT_KEYS is not set")
    if credentials is not None:
        sent = key_hash(credentials.credentials)
        for client, listed in settings.api_client_keys.items():
            if secrets.compare_digest(sent, listed):
                return Principal(client)
    raise HTTPException(
        status.HTTP_401_UNAUTHORIZED, "Bad or missing key", {"WWW-Authenticate": "Bearer"}
    )


Caller = Annotated[Principal, Depends(principal)]

# The `detail` of the 403 for a client that may not load data.
NOT_AN_INGEST_CLIENT = "not_an_ingest_client"


def ingest_caller(
    caller: Caller, settings: Annotated[Settings, Depends(get_settings)]
) -> Principal:
    """The guard of the routes that load data: a client listed in `INGEST_CLIENTS`, with a key of
    its own. A caller bound to one user is a person, so it loads nothing whatever its client."""
    if caller.user is not None or caller.client not in settings.ingest_clients:
        raise HTTPException(status.HTTP_403_FORBIDDEN, NOT_AN_INGEST_CLIENT)
    return caller


def named_user(caller: Principal, user: str) -> NamedUser:
    """The user `caller` acts as by naming `user`, in a path or a body. 403 if the caller is bound
    to someone else."""
    if caller.user is not None and caller.user != user:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not this caller's user")
    return NamedUser(caller.client, user)
