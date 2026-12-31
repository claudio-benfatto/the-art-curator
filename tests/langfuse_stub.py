"""Stand-ins for Langfuse's delete endpoint and its prompts API, over an httpx2 `MockTransport`.
No test reaches a real Langfuse (`conftest.py`): `LANGFUSE` stays off in the environment, so no
span is exported, and the code under test is handed settings, or a target, that say otherwise."""

import json
from typing import Any

import httpx2
import pytest

from art_curator.config import Settings
from art_curator.obs import prompt_store, turn_traces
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


class PromptStub:
    """Langfuse's prompts API for `curator-system`: the versions saved, in order, and which carries
    each label. Takes the place of `prompt_store.langfuse_client`. `down` makes it unreachable;
    `requests` holds every request it was sent, answered or not."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.versions: list[dict[str, Any]] = []  # version N is versions[N - 1]
        self.labels: dict[str, int] = {}
        self.down = False
        self.requests: list[httpx2.Request] = []
        monkeypatch.setattr(prompt_store, "langfuse_client", self._client)

    def save(self, prompt: Any, *labels: str, kind: str = "text") -> int:
        """A new version, as an editor would save it in Langfuse; `latest` moves to it."""
        self.versions.append({"type": kind, "prompt": prompt})
        version = len(self.versions)
        for label in (*labels, "latest"):
            self.labels[label] = version
        return version

    def label(self, label: str, version: int) -> None:
        """Move `label` to `version`, as a promotion or a rollback does."""
        self.labels[label] = version

    def _client(self, target: LangfuseTarget, *, timeout: float = 30.0) -> httpx2.AsyncClient:
        transport = httpx2.MockTransport(self._handle)
        return httpx2.AsyncClient(base_url=target.host, transport=transport, timeout=timeout)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.down:
            raise httpx2.ConnectError("unreachable", request=request)
        match request.method, request.url.path:
            case "GET", "/api/public/v2/prompts/curator-system":
                version = self.labels.get(request.url.params["label"])
                if version is None:
                    return httpx2.Response(404, json={"message": "Prompt not found"})
            case "POST", "/api/public/v2/prompts":
                body = json.loads(request.content)
                assert (body["name"], body["type"]) == ("curator-system", "text")
                version = self.save(body["prompt"], *body["labels"])
            case other:
                raise AssertionError(f"not a prompts request: {other}")
        return httpx2.Response(200, json=self._body(version))

    def _body(self, version: int) -> dict[str, Any]:
        """A version as Langfuse sends it back (`TextPrompt` or `ChatPrompt`)."""
        return {
            "name": "curator-system",
            "version": version,
            **self.versions[version - 1],
            "labels": sorted(label for label, at in self.labels.items() if at == version),
            "config": {},
            "tags": [],
            "commitMessage": None,
        }
