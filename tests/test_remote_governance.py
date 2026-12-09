"""Remote governance (0.94.0) — client mapping, cache isolation, evaluator.

Covers the SDK side of ``governance="remote"``:

* ``RemoteGovernor`` maps the control plane's response to a
  ``PolicyDecision`` (allow / block / sanitize), treats 5xx / 404 /
  transport failures as an outage, and converts the 503
  ``pii_engine_unavailable`` into a hard block.
* the verdict cache is never reused across orgs or policy versions.
* the evaluator routes to the control plane when remote is active,
  falls back to the local-cache engine on an outage (loudly), and
  fails ``pii_scan`` CLOSED on an outage when the local NER model is
  absent.
* an older backend that doesn't advertise the capability keeps the SDK
  on the local engine (``_remote_active()`` is False).
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from egisai import _config, _evaluator, _policy_cache
from egisai._remote_governance import DecisionRequest, RemoteGovernor, RemoteOutage


def _cfg(**overrides: Any) -> _config.EgisaiConfig:
    base: dict[str, Any] = {
        "api_key": "egis_test_key",
        "app": "remote-gov-tests",
        "env": "test",
        "base_url": "https://app.egisai.co",
        "governance": "remote",
        "remote_governance_supported": True,
    }
    base.update(overrides)
    return _config.EgisaiConfig(**base)


def _governor_with(handler: Any, **kw: Any) -> RemoteGovernor:
    gov = RemoteGovernor(
        platform_api_key="egis_test_key",
        platform_base_url="https://app.egisai.co",
        org_id=kw.pop("org_id", "org-1"),
        **kw,
    )
    gov._http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return gov


def _req(text: str = "hello", **kw: Any) -> DecisionRequest:
    base = {
        "phase": "input",
        "model": "gpt-4o",
        "text": text,
        "surfaces": ("model",),
        "hook": "model",
    }
    base.update(kw)
    return DecisionRequest(**base)  # type: ignore[arg-type]


# ── RemoteGovernor response mapping ─────────────────────────────────


def test_allow_maps_to_allow() -> None:
    gov = _governor_with(
        lambda r: httpx.Response(200, json={"verdict": "allow"})
    )
    d = gov.decide(_req())
    assert d.verdict == "allow"


def test_block_maps_with_matched_rules() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "verdict": "block",
                "reason_code": "deny_regex_matched",
                "message": "blocked",
                "matched_rules": [
                    {
                        "name": "No secrets",
                        "type": "deny_regex",
                        "verdict": "block",
                        "reason_code": "deny_regex_matched",
                        "message": "blocked",
                    }
                ],
            },
        )

    gov = _governor_with(handler)
    d = gov.decide(_req())
    assert d.verdict == "block"
    assert d.matched_policy == "No secrets"
    assert d.matched_policies[0].type == "deny_regex"


def test_sanitize_maps_types_and_text() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "verdict": "sanitize",
                "reason_code": "pii_sanitized",
                "message": "masked",
                "sanitize_types": ["ssn"],
                "sanitized_text": "my ###-##-#### done",
            },
        )

    gov = _governor_with(handler)
    d = gov.decide(_req("my 123-45-6789 done"))
    assert d.verdict == "sanitize"
    assert d.sanitize_types == ["ssn"]
    assert d.sanitized_text == "my ###-##-#### done"


def test_404_is_outage() -> None:
    gov = _governor_with(lambda r: httpx.Response(404))
    with pytest.raises(RemoteOutage):
        gov.decide(_req())


def test_500_is_outage() -> None:
    gov = _governor_with(lambda r: httpx.Response(500, json={}))
    with pytest.raises(RemoteOutage):
        gov.decide(_req())
    assert gov.outage_total() == 1


def test_503_pii_unavailable_is_block_not_outage() -> None:
    gov = _governor_with(
        lambda r: httpx.Response(503, json={"reason": "pii_engine_unavailable"})
    )
    d = gov.decide(_req())
    assert d.verdict == "block"
    assert d.reason_code == "pii_engine_unavailable"


def test_200_pii_check_unavailable_is_plain_block_not_outage_or_cache() -> None:
    """Cloud transient fail-closed arrives as a NORMAL 200 block.

    The control plane returns the gateway's own ``pii_check_unavailable``
    reason as an ordinary 200 block (not a 503 outage). The SDK must
    enforce it like any policy block — verdict + reason surfaced to the
    caller — never count it as a control-plane outage, and (because the
    server marks it ``cacheable=False``) re-ask on every call so a
    recovered worker stops blocking immediately.
    """
    calls = {"n": 0}

    def handler(r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            json={
                "verdict": "block",
                "reason_code": "pii_check_unavailable",
                "message": "PII check temporarily unavailable",
                "cacheable": False,
            },
        )

    gov = _governor_with(handler)
    d = gov.decide(_req("same"))
    assert d.verdict == "block"
    assert d.reason_code == "pii_check_unavailable"
    assert gov.outage_total() == 0  # a plain block, not an outage
    gov.decide(_req("same"))
    assert calls["n"] == 2  # transient ⇒ not cached, re-asks each call


def test_transport_error_is_outage() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=r)

    gov = _governor_with(handler)
    with pytest.raises(RemoteOutage):
        gov.decide(_req())


# ── Verdict cache isolation ─────────────────────────────────────────


def test_cache_hit_skips_second_call() -> None:
    calls = {"n": 0}

    def handler(r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"verdict": "allow"})

    gov = _governor_with(handler)
    gov.decide(_req("same"))
    gov.decide(_req("same"))
    assert calls["n"] == 1  # second served from cache


def test_rate_budget_verdict_is_never_cached_sync() -> None:
    """A ``cacheable: false`` response (rate_limit / budget_limit in scope)
    must reach the server on EVERY call so it can be counted — the SDK
    must not serve a second identical call from its verdict cache."""
    calls = {"n": 0}

    def handler(r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"verdict": "allow", "cacheable": False})

    gov = _governor_with(handler)
    gov.decide(_req("same"))
    gov.decide(_req("same"))
    gov.decide(_req("same"))
    assert calls["n"] == 3  # every call counted, nothing served from cache


@pytest.mark.asyncio
async def test_rate_budget_verdict_is_never_cached_async() -> None:
    calls = {"n": 0}

    def handler(r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"verdict": "allow", "cacheable": False})

    gov = RemoteGovernor(
        platform_api_key="egis_test_key",
        platform_base_url="https://app.egisai.co",
        org_id="org-1",
    )
    gov._async_http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )
    await gov.adecide(_req("same"))
    await gov.adecide(_req("same"))
    assert calls["n"] == 2


def test_cacheable_true_still_caches() -> None:
    """A normal (non-metering) verdict is still cached — the metering
    bypass must not regress the steady-state dict-lookup fast path."""
    calls = {"n": 0}

    def handler(r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"verdict": "allow", "cacheable": True})

    gov = _governor_with(handler)
    gov.decide(_req("same"))
    gov.decide(_req("same"))
    assert calls["n"] == 1  # default-cacheable verdict served from cache


def test_cache_misses_on_different_etag() -> None:
    calls = {"n": 0}

    def handler(r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"verdict": "allow"})

    gov = _governor_with(handler)
    gov.decide(_req("same", policy_etag="v1"))
    gov.decide(_req("same", policy_etag="v2"))
    assert calls["n"] == 2  # a policy edit (new etag) is a cache miss


def test_cache_key_includes_org() -> None:
    g1 = _governor_with(
        lambda r: httpx.Response(200, json={"verdict": "allow"}), org_id="org-a"
    )
    g2 = _governor_with(
        lambda r: httpx.Response(200, json={"verdict": "allow"}), org_id="org-b"
    )
    k1 = g1._cache_key(_req("same"))
    k2 = g2._cache_key(_req("same"))
    assert k1 != k2  # a verdict can never cross tenants


def test_flush_cache_clears() -> None:
    calls = {"n": 0}

    def handler(r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"verdict": "allow"})

    gov = _governor_with(handler)
    gov.decide(_req("same"))
    gov.flush_cache()
    gov.decide(_req("same"))
    assert calls["n"] == 2


# ── Evaluator integration ───────────────────────────────────────────


class _FakeGovernor:
    def __init__(self, *, decision: Any = None, raise_outage: bool = False) -> None:
        self._decision = decision
        self._raise = raise_outage
        self.calls = 0

    def decide(self, req: DecisionRequest) -> Any:
        self.calls += 1
        if self._raise:
            raise RemoteOutage("simulated")
        return self._decision

    def close(self) -> None:  # pragma: no cover
        pass


def _set_rules(rules: list[dict[str, Any]]) -> None:
    _policy_cache.replace_rules('"etag-1"', rules)
    _policy_cache.mark_synced()


def test_remote_active_requires_capability() -> None:
    _config.set_config(_cfg(remote_governance_supported=False))
    assert _evaluator._remote_active() is False
    _config.set_config(_cfg(remote_governance_supported=True))
    assert _evaluator._remote_active() is True


def test_evaluate_uses_remote_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    from egisai.policy.engine import MatchedPolicyRecord, PolicyDecision

    _config.set_config(_cfg())
    _set_rules([{"name": "No secrets", "type": "deny_regex", "config": {"pattern": "zzz"}}])
    blocked = PolicyDecision.deny(
        reason_code="deny_regex_matched",
        message="blocked by remote",
        matched_policy="No secrets",
        matched_policies=(
            MatchedPolicyRecord(
                name="No secrets",
                type="deny_regex",
                verdict="block",
                reason_code="deny_regex_matched",
                message="blocked by remote",
            ),
        ),
    )
    fake = _FakeGovernor(decision=blocked)
    monkeypatch.setattr(_evaluator, "_get_remote_governor", lambda: fake)

    call = _evaluator.InputCall(
        source="openai",
        target="openai.chat.completions.create",
        model="gpt-4o",
        prompt_text="hello world",
    )
    decision = _evaluator.evaluate(call)
    assert decision.verdict == "block"
    assert decision.message == "blocked by remote"
    assert fake.calls == 1


def test_evaluate_falls_back_to_local_on_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _config.set_config(_cfg())
    # A local deny_regex rule the in-process engine will act on when the
    # remote call fails — proving the fallback engine actually ran.
    _set_rules(
        [{"name": "No secrets", "type": "deny_regex", "config": {"pattern": "secret"}}]
    )
    fake = _FakeGovernor(raise_outage=True)
    monkeypatch.setattr(_evaluator, "_get_remote_governor", lambda: fake)
    before = _evaluator.decision_fallback_total()

    call = _evaluator.InputCall(
        source="openai",
        target="openai.chat.completions.create",
        model="gpt-4o",
        prompt_text="my secret token",
    )
    decision = _evaluator.evaluate(call)
    assert decision.verdict == "block"  # local engine caught it
    assert _evaluator.decision_fallback_total() == before + 1


def test_fallback_telemetry_is_rate_limited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sustained outage reports the first fallback immediately, then at
    most once per gap — so the Admin Health signal stays fresh without a
    per-call flood (Task 3)."""
    sent: list[tuple[int, int]] = []

    def _fake_dispatch(detail: str, *, total: int = 1, since_last: int = 1) -> None:
        sent.append((total, since_last))

    monkeypatch.setattr(_evaluator, "_dispatch_fallback_telemetry", _fake_dispatch)
    # Reset the heartbeat state so the first call always reports.
    _evaluator._decision_fallback_last_sent = 0.0
    _evaluator._decision_fallback_last_count = 0
    monkeypatch.setenv("EGISAI_FALLBACK_TELEMETRY_SECONDS", "3600")

    _evaluator._note_decision_fallback("outage-1")
    _evaluator._note_decision_fallback("outage-2")
    _evaluator._note_decision_fallback("outage-3")

    # Only the first fired (the rest are inside the 1h gap).
    assert len(sent) == 1
    assert sent[0][0] >= 1  # cumulative total carried

    # Force the gap to elapse → the next fallback reports again, carrying
    # the count accrued since the last report.
    _evaluator._decision_fallback_last_sent = 0.0
    _evaluator._note_decision_fallback("outage-4")
    assert len(sent) == 2
    assert sent[1][1] >= 1  # "+N since last report"


def test_pii_fails_closed_on_outage_without_ner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _config.set_config(_cfg())
    _set_rules([{"name": "Mask PII", "type": "pii_scan", "config": {"action": "block"}}])
    fake = _FakeGovernor(raise_outage=True)
    monkeypatch.setattr(_evaluator, "_get_remote_governor", lambda: fake)
    # No local NER model in the default remote posture.
    monkeypatch.setattr(_evaluator, "_local_ner_available", lambda: False)

    call = _evaluator.InputCall(
        source="openai",
        target="openai.chat.completions.create",
        model="gpt-4o",
        prompt_text="my ssn is 123-45-6789",
    )
    decision = _evaluator.evaluate(call)
    assert decision.verdict == "block"
    assert decision.reason_code == "pii_engine_unavailable"


def test_remote_sanitize_needing_ner_keeps_sanitize_with_server_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from egisai.policy.engine import PolicyDecision

    _config.set_config(_cfg(local_pii=False))
    _set_rules([{"name": "Mask PII", "type": "pii_scan", "config": {}}])
    # Control plane asks to mask a model-backed (NER) type AND returns the
    # already-masked prompt. The SDK has no local NER model, but it can
    # replay the control plane's masking onto the payload — so it must
    # KEEP the sanitize verdict and mask+forward, never block.
    san = PolicyDecision(
        verdict="sanitize",
        reason_code="pii_sanitized",
        message="masked",
        matched_policy="Mask PII",
        sanitize_types=["person_name"],
        sanitized_text="hello [name-redacted]",
    )
    fake = _FakeGovernor(decision=san)
    monkeypatch.setattr(_evaluator, "_get_remote_governor", lambda: fake)

    call = _evaluator.InputCall(
        source="openai",
        target="openai.chat.completions.create",
        model="gpt-4o",
        prompt_text="hello Alice",
    )
    decision = _evaluator.evaluate(call)
    assert decision.verdict == "sanitize"
    assert decision.sanitize_types == ["person_name"]
    assert decision.sanitized_text == "hello [name-redacted]"


def test_remote_sanitize_needing_ner_blocks_only_without_server_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from egisai.policy.engine import PolicyDecision

    _config.set_config(_cfg(local_pii=False))
    _set_rules([{"name": "Mask PII", "type": "pii_scan", "config": {}}])
    # Model-backed type, but the control plane returned NO masked prompt
    # to apply — there is then no safe way to mask locally, so fail closed.
    san = PolicyDecision(
        verdict="sanitize",
        reason_code="pii_sanitized",
        message="masked",
        matched_policy="Mask PII",
        sanitize_types=["person_name"],
        sanitized_text=None,
    )
    fake = _FakeGovernor(decision=san)
    monkeypatch.setattr(_evaluator, "_get_remote_governor", lambda: fake)

    call = _evaluator.InputCall(
        source="openai",
        target="openai.chat.completions.create",
        model="gpt-4o",
        prompt_text="hello Alice",
    )
    decision = _evaluator.evaluate(call)
    # Cannot mask a name locally without NER and no server text → fail
    # closed, never leak.
    assert decision.verdict == "block"
    assert decision.reason_code == "pii_sanitize_requires_local_ner"


def test_remote_sanitize_deterministic_passes_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from egisai.policy.engine import PolicyDecision

    _config.set_config(_cfg(local_pii=False))
    _set_rules([{"name": "Mask PII", "type": "pii_scan", "config": {}}])
    san = PolicyDecision(
        verdict="sanitize",
        reason_code="pii_sanitized",
        message="masked",
        matched_policy="Mask PII",
        sanitize_types=["ssn"],
        sanitized_text="my ###-##-#### done",
    )
    fake = _FakeGovernor(decision=san)
    monkeypatch.setattr(_evaluator, "_get_remote_governor", lambda: fake)

    call = _evaluator.InputCall(
        source="openai",
        target="openai.chat.completions.create",
        model="gpt-4o",
        prompt_text="my 123-45-6789 done",
    )
    decision = _evaluator.evaluate(call)
    # Deterministic (regex) types mask locally in the patch → pass through.
    assert decision.verdict == "sanitize"
    assert decision.sanitize_types == ["ssn"]


def test_decision_client_uses_pooled_keepalive() -> None:
    """The decision client reuses one warm, pooled connection.

    Locks the connection-pool contract so a future edit can't silently
    drop back to httpx's short 5s keep-alive (which re-handshakes TLS
    between bursty agent turns and re-inflates per-call latency).
    """
    from egisai import _remote_governance as rg

    assert rg._HTTP_LIMITS.keepalive_expiry == 60.0
    assert rg._HTTP_LIMITS.max_keepalive_connections == 10
    assert rg._HTTP_LIMITS.max_connections == 20
    # HTTP/2 is opportunistic — a bool, never a hard requirement.
    assert isinstance(rg._HTTP2, bool)


def test_governor_constructs_sync_and_async_clients() -> None:
    from egisai._remote_governance import RemoteGovernor

    gov = RemoteGovernor(
        platform_api_key="egis_live_x",
        platform_base_url="https://app.egisai.co",
        org_id="org-1",
    )
    try:
        assert gov._http_client is not None
        client = gov._ensure_async_client()
        assert client is gov._ensure_async_client()  # reused, not rebuilt
    finally:
        gov.close()
