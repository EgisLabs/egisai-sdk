"""Test fixtures: a fake-backend httpx mock + reset of the SDK between tests.

Every test resets the global SDK config + cache so they don't leak.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest

#: Where the shared conformance corpus lives, when it is reachable.
#:
#: The corpus deliberately sits outside every implementation of the
#: policy engine so no single one becomes the definition of correct.
#: That also means it sits outside this package — and this package is
#: published to PyPI from a standalone mirror repo that contains only
#: ``egisai/``. There, the corpus is genuinely absent.
#:
#: The distinction that matters is *why* it is absent. Missing because
#: we are on the mirror is expected. Missing because someone renamed or
#: moved the directory in the monorepo is a broken gate wearing a green
#: badge, and the corpus tests fail loudly on it. So the check below
#: asks a question the corpus path cannot answer for itself: are the
#: monorepo's other trees here?
_REPO_ROOT = Path(__file__).resolve().parents[2]
IN_MONOREPO = (_REPO_ROOT / "backend").is_dir() and (
    _REPO_ROOT / "frontend"
).is_dir()
CONFORMANCE_ROOT = _REPO_ROOT / "conformance"

#: Applied by the corpus modules. Skips only off the monorepo.
skip_without_corpus = pytest.mark.skipif(
    not IN_MONOREPO,
    reason="conformance corpus lives in the monorepo, not the SDK mirror",
)


def _time_scale() -> float:
    raw = os.environ.get("EGISAI_TEST_TIME_SCALE", "").strip()
    if raw:
        try:
            return max(1.0, float(raw))
        except ValueError:
            pass
    if os.environ.get("CI") or sys.platform == "darwin":
        return 5.0
    return 1.0


#: How much wider wall-clock budgets are on this host.
#:
#: The budgets in this suite are written for a quiet developer machine.
#: Hosted CI runners, macOS ones above all, are shared and can stall a
#: single measurement for a second or more: a 1 s budget on a ~90 KB
#: injection scan failed on macOS / Python 3.11 at 1.098 s. So every
#: wall-clock assertion goes through :func:`time_budget`, which widens
#: it 5x on CI and on macOS. ``EGISAI_TEST_TIME_SCALE`` overrides that
#: (``1`` restores the tight budgets for a local perf check).
TIME_SCALE = _time_scale()


def time_budget(seconds: float, *, below: float | None = None) -> float:
    """``seconds``, widened by :data:`TIME_SCALE` on noisy hosts.

    ``below`` is the time a broken implementation would take: the sleep
    a timeout should have cut short, say. The widened budget is capped
    halfway between ``seconds`` and ``below``, so the assertion still
    tells a working implementation from a broken one on any host.
    """
    budget = seconds * TIME_SCALE
    if below is not None:
        budget = min(budget, (seconds + below) / 2)
    return budget


_T = TypeVar("_T")


def fastest_of(
    fn: Callable[[], _T], *, budget: float, runs: int = 3
) -> tuple[_T, float]:
    """Run ``fn`` up to ``runs`` times; return its result and best time.

    Stops at the first run inside ``budget``. Taking the fastest run
    filters out a one-off stall on a shared runner, while a real
    slowdown (backtracking, an accidental sleep) is slow on every run
    and still fails.
    """
    best = float("inf")
    result: _T
    for _ in range(runs):
        started = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - started)
        if best < budget:
            break
    return result, best


@pytest.fixture(autouse=True)
def _legacy_engine_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the suite to the legacy Phase-2 walk unless a test opts in.

    Fast governance became the production DEFAULT in 0.50.0, but most
    engine tests assert legacy-walk mechanics (one judge call per
    policy, per-policy payloads, fan-out counts). Pinning ``off`` here
    keeps those assertions meaningful; the fast path has its own
    dedicated suite (``test_fast_governance.py``) whose tests set
    ``on`` / ``shadow`` explicitly — including the equivalence sweep
    that proves the two walks agree.
    """
    monkeypatch.setenv("EGISAI_FAST_GOVERNANCE", "off")
    monkeypatch.setenv("EGISAI_SEMANTIC_ENGINE", "judge")
    monkeypatch.delenv("EGISAI_SEMANTIC_SHADOW", raising=False)


@pytest.fixture(autouse=True)
def reset_sdk() -> Iterator[None]:
    """Wipe the SDK between tests so they're independent."""
    # Make sure modules are loaded
    from egisai import _config, _logger, _policy_cache, _refresher  # noqa: F401

    # Stop background workers and reset state.
    try:
        from egisai import shutdown
        shutdown()
    except Exception:
        pass

    _config._CONFIG = None
    _policy_cache.clear()

    from egisai import _auto_agent, _context

    _context._agent_id_cache.clear()
    _context._ctx.set(_context.EgisaiContext())
    _auto_agent._id_cache.clear()
    # Identity v1: clear unified cache + identity stack so a test
    # that pushed a framework identity doesn't leak it into the next
    # test's resolver.
    _auto_agent._identity_cache.clear()
    _auto_agent._identity_stack.set(())
    # 0.47.3 — drop the registration backoff so a test that simulated
    # an unreachable backend doesn't suppress the next test's ensure.
    _auto_agent.reset_ensure_backoff()

    # 0.47.3 — zero the gateway outage-fallback tally so one test's
    # simulated outage isn't visible in the next test's diagnostics.
    from egisai import _gateway

    _gateway.reset_fallback_total()

    # 0.18.0 — clear any open Run that a previous test forgot to close.
    from egisai import _run

    _run.reset_for_tests()

    # 0.42.0 — Smart Model Routing: drop cached decisions + the
    # enablement hint so one test's routing state never leaks.
    from egisai import _routing

    _routing.reset()

    # 0.46.1 — rate_limit / budget_limit: stop the usage-sync worker
    # and wipe local counters + the backend snapshot.
    from egisai.policy import limits

    limits.clear()

    from egisai.policy import semantic_local

    semantic_local.reset_for_tests()

    # The init module also caches whether it's been called via _CONFIG; the
    # logger module's queue persists between tests, so we drain it.
    while not _logger._q.empty():
        try:
            _logger._q.get_nowait()
        except Exception:
            break

    yield

    try:
        from egisai import shutdown
        shutdown()
    except Exception:
        pass


@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeBackend]:
    """A drop-in fake of /v1/sdk/* endpoints — no real network."""
    fb = FakeBackend()

    def transport_handler(request: httpx.Request) -> httpx.Response:
        return fb.handle(request)

    transport = httpx.MockTransport(transport_handler)

    # Patch egisai._backend.get_client so it returns a client wired to our transport.
    from egisai import _backend

    def patched_get_client() -> httpx.Client:
        if _backend._client is None:
            from egisai._config import get_config
            cfg = get_config()
            _backend._client = httpx.Client(
                base_url=cfg.base_url.rstrip("/"),
                timeout=cfg.timeout_seconds,
                headers={
                    "Authorization": f"Bearer {cfg.api_key}",
                    "User-Agent": f"egisai-sdk/{cfg.sdk_version}",
                },
                transport=transport,
            )
        return _backend._client

    monkeypatch.setattr(_backend, "get_client", patched_get_client)

    yield fb

    # Cleanup the test client
    if _backend._client is not None:
        _backend._client.close()
        _backend._client = None


class FakeBackend:
    """Minimal in-memory backend for SDK tests."""

    def __init__(self) -> None:
        self.events_received: list[dict[str, Any]] = []
        self.rules: list[dict[str, Any]] = []
        # Per-agent state sets riding on the same /v1/sdk/policies
        # snapshot as the rules. Tests set these via ``set_rules``.
        self.paused_agent_ids: list[str] = []
        self.ungoverned_agent_ids: list[str] = []
        # MCP add-on enforcement directives riding the same snapshot:
        # stopped servers and operator-disapproved tools. Empty by
        # default so non-MCP tests see no change.
        self.paused_mcp_server_ids: list[str] = []
        self.ungoverned_mcp_server_ids: list[str] = []
        self.blocked_mcp_tools: list[str] = []
        # Custom (self-hosted) model hostnames shipped on the policy
        # feed for the SDK's raw-HTTP audit fallback. Empty by default.
        self.custom_model_hosts: list[str] = []
        self.etag: str = '"empty"'
        self.handshake_calls = 0
        # Tests set this to 401/503 to simulate a rejected/unreachable
        # control plane without standing up real HTTP.
        self.handshake_status: int = 200
        self.ensured_agents: list[dict[str, Any]] = []
        # Raw request bodies hitting /v1/sdk/agents/ensure — useful
        # for tests that need to assert what the SDK actually shipped
        # (e.g. that runtime fingerprint was included). Indexed in
        # call order; one entry per HTTP request.
        self.ensure_requests: list[dict[str, Any]] = []
        self.handshake_requests: list[dict[str, Any]] = []
        # Startup-warning telemetry — captured per request so tests
        # can pin both the payload shape and the no-payload-on-
        # privacy-exit cases without standing up real HTTP.
        self.startup_warnings: list[dict[str, Any]] = []
        # Handshake feature map (0.42.0 — carries
        # ``smart_model_routing``). Empty by default so routing stays
        # dormant in every test that doesn't opt in.
        self.features: dict[str, bool] = {}
        # Smart Model Routing decision endpoint — tests set
        # ``route_response`` to script the platform's answer; every
        # request body lands on ``route_requests``.
        self.route_response: dict[str, Any] = {"routed": False}
        self.route_requests: list[dict[str, Any]] = []
        # Usage snapshot for rate_limit / budget_limit (0.46.1).
        # ``None`` ⇒ the endpoint 404s, mimicking a backend that
        # pre-dates ``/v1/sdk/usage``. ``usage_calls`` counts hits so
        # tests can assert the sync worker's polling behavior.
        self.usage_response: dict[str, Any] | None = None
        self.usage_calls = 0
        # Remote governance decision endpoint (0.94.0). ``decision_status``
        # lets a test simulate an outage (503 / 500) or absence (404);
        # ``decision_response`` scripts the verdict; every request body
        # lands on ``decision_requests``.
        self.decision_status: int = 200
        self.decision_response: dict[str, Any] = {"verdict": "allow"}
        self.decision_requests: list[dict[str, Any]] = []
        self._next_agent_serial = 100

    def set_rules(
        self,
        rules: list[dict[str, Any]],
        etag: str = '"new"',
        paused_agent_ids: list[str] | None = None,
        ungoverned_agent_ids: list[str] | None = None,
        paused_mcp_server_ids: list[str] | None = None,
        ungoverned_mcp_server_ids: list[str] | None = None,
        blocked_mcp_tools: list[str] | None = None,
        custom_model_hosts: list[str] | None = None,
    ) -> None:
        self.rules = rules
        self.etag = etag
        if custom_model_hosts is not None:
            self.custom_model_hosts = custom_model_hosts
        if paused_agent_ids is not None:
            self.paused_agent_ids = paused_agent_ids
        if ungoverned_agent_ids is not None:
            self.ungoverned_agent_ids = ungoverned_agent_ids
        if paused_mcp_server_ids is not None:
            self.paused_mcp_server_ids = paused_mcp_server_ids
        if ungoverned_mcp_server_ids is not None:
            self.ungoverned_mcp_server_ids = ungoverned_mcp_server_ids
        if blocked_mcp_tools is not None:
            self.blocked_mcp_tools = blocked_mcp_tools

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/v1/sdk/handshake"):
            self.handshake_calls += 1
            try:
                import json

                if request.content:
                    self.handshake_requests.append(
                        json.loads(request.content.decode())
                    )
            except Exception:
                pass
            if self.handshake_status != 200:
                return httpx.Response(
                    self.handshake_status,
                    json={"detail": "unauthorized"},
                )
            return httpx.Response(
                200,
                json={
                    "org_id": "00000000-0000-0000-0000-000000000001",
                    "agent_id": "00000000-0000-0000-0000-000000000002",
                    "agent_name": "test-agent",
                    "api_key_name": "test-key",
                    "policy_etag": self.etag,
                    "server_time": "2026-01-01T00:00:00Z",
                    "features": self.features,
                },
            )
        if path.endswith("/v1/sdk/route"):
            import json

            try:
                self.route_requests.append(json.loads(request.content.decode()))
            except Exception:
                self.route_requests.append({})
            return httpx.Response(200, json=self.route_response)
        if path.endswith("/v1/sdk/usage"):
            self.usage_calls += 1
            if self.usage_response is None:
                return httpx.Response(404)
            return httpx.Response(200, json=self.usage_response)
        if path.endswith("/v1/sdk/policies"):
            if request.headers.get("if-none-match") == self.etag:
                return httpx.Response(304)
            return httpx.Response(
                200,
                json={
                    "etag": self.etag,
                    "rules": self.rules,
                    "paused_agent_ids": self.paused_agent_ids,
                    "ungoverned_agent_ids": self.ungoverned_agent_ids,
                    "paused_mcp_server_ids": self.paused_mcp_server_ids,
                    "ungoverned_mcp_server_ids": self.ungoverned_mcp_server_ids,
                    "blocked_mcp_tools": self.blocked_mcp_tools,
                    "custom_model_hosts": self.custom_model_hosts,
                },
            )
        if path.endswith("/v1/sdk/agents/ensure"):
            import json

            body = json.loads(request.content.decode())
            self.ensure_requests.append(body)
            name = body["name"]
            existing = next(
                (a for a in self.ensured_agents if a["name"] == name), None
            )
            if existing is not None:
                return httpx.Response(200, json={**existing, "created": False})
            self._next_agent_serial += 1
            agent = {
                "id": f"00000000-0000-0000-0000-{self._next_agent_serial:012d}",
                "name": name,
                "description": body.get("description") or "",
                "created_at": "2026-01-01T00:00:00Z",
            }
            self.ensured_agents.append(agent)
            return httpx.Response(200, json={**agent, "created": True})
        if path.endswith("/v1/sdk/decision"):
            import json

            try:
                self.decision_requests.append(
                    json.loads(request.content.decode())
                )
            except Exception:
                self.decision_requests.append({})
            if self.decision_status != 200:
                reason = (
                    "pii_engine_unavailable"
                    if self.decision_status == 503
                    else "error"
                )
                return httpx.Response(
                    self.decision_status, json={"reason": reason}
                )
            return httpx.Response(200, json=self.decision_response)
        if path.endswith("/v1/sdk/events"):
            import json

            self.events_received.extend(json.loads(request.content.decode())["events"])
            return httpx.Response(204)
        if path.endswith("/v1/sdk/telemetry/startup-warning"):
            import json

            try:
                self.startup_warnings.append(
                    json.loads(request.content.decode())
                )
            except Exception:
                self.startup_warnings.append({})
            return httpx.Response(204)
        if path.endswith("/v1/sdk/stream"):
            # We don't actually run SSE in unit tests — just return a non-streaming 200.
            return httpx.Response(200, content=b"event: ready\ndata: {}\n\n")
        return httpx.Response(404)
