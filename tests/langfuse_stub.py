"""A stand-in for Langfuse's delete endpoint, over an httpx2 `MockTransport`. No test reaches a
real Langfuse (`conftest.py`): `LANGFUSE` stays off in the environment, so no span is exported,
and the code under test is handed settings that say otherwise."""

import json

import httpx2
import pytest

from art_curator.config import Settings
from art_curator.obs import turn_traces
from art_curator.obs.telemetry import LangfuseTarget


class LangfuseStub:
    """Takes the place of `turn_traces.langfuse_client`. `sent` holds the trace ids of each
    deletion it accepted; `down` makes it unreachable, `status` is what it answers."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sent: list[list[str]] = []
        self.attempts = 0
        self.down = False
        self.status = 200
        monkeypatch.setattr(turn_traces, "langfuse_client", self._client)

    def _client(self, target: LangfuseTarget) -> httpx2.AsyncClient:
        transport = httpx2.MockTransport(self._handle)
        return httpx2.AsyncClient(base_url=target.host, transport=transport)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.attempts += 1
        assert (request.method, request.url.path) == ("DELETE", "/api/public/traces")
        if self.down:
            raise httpx2.ConnectError("unreachable", request=request)
        if self.status == 200:
            self.sent.append(json.loads(request.content)["traceIds"])
        return httpx2.Response(self.status, json={"message": "stub"})


def exporting_to(settings: Settings, instance: str = "local") -> Settings:
    """`settings` with `LANGFUSE=instance`, for the code under test alone."""
    return settings.model_copy(update={"langfuse": instance})
