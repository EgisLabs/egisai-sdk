"""``semantic_on_outage="block"`` makes the semantic guard fail closed.

The default behavior is to fail open on judge outage (preserves
availability). Operators that consider semantic guard their primary
defense for a workload can opt into fail-closed mode at ``init()``.
"""

from __future__ import annotations

import httpx

from egisai.policy.semantic import SemanticBlocker


def _make_blocker(
    handler: callable,  # type: ignore[valid-type]
    *,
    on_outage: str = "allow",
) -> SemanticBlocker:
    blocker = SemanticBlocker(
        platform_api_key="egis_live_test",
        platform_base_url="http://fake-platform",
        on_outage=on_outage,
    )
    blocker._http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return blocker


def _outage_handler(_request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("simulated platform outage")


def _ok_no_match_handler(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={"match": False, "intent": "", "confidence": 0.0,
              "tokens_in": 0, "tokens_out": 0},
    )


def test_default_outage_behavior_is_allow() -> None:
    blocker = _make_blocker(_outage_handler)  # default: on_outage="allow"
    match = blocker.check(
        "Delete all users",
        {"intents": ["delete rows from a database table"]},
    )
    assert match is None  # fail-open


def test_block_on_outage_returns_synthetic_match() -> None:
    blocker = _make_blocker(_outage_handler, on_outage="block")
    match = blocker.check(
        "Delete all users",
        {"intents": ["delete rows from a database table"]},
    )
    assert match is not None
    assert match.intent == "<judge unavailable>"
    assert match.similarity == 0.0


def test_block_on_outage_does_not_affect_normal_match_path() -> None:
    """When the judge IS reachable, ``on_outage='block'`` is irrelevant —
    we behave exactly like the default."""
    blocker = _make_blocker(_ok_no_match_handler, on_outage="block")
    match = blocker.check(
        "What is the capital of France?",
        {"intents": ["delete rows from a database table"]},
    )
    assert match is None


def test_invalid_on_outage_value_raises() -> None:
    import pytest

    with pytest.raises(ValueError):
        SemanticBlocker(
            platform_api_key="egis_live_test",
            platform_base_url="http://fake-platform",
            on_outage="suspend",  # type: ignore[arg-type]
        )


# ── d5: per-policy fail_closed override (opt-in) ────────────────────


def test_per_policy_fail_closed_overrides_global_allow() -> None:
    # Global posture is "allow", but a critical-intent rule opts into
    # fail_closed and refuses on outage.
    blocker = _make_blocker(_outage_handler)  # on_outage="allow"
    match = blocker.check(
        "wire the money",
        {"intents": ["authorize a wire transfer"], "fail_closed": True},
    )
    assert match is not None
    assert match.intent == "<judge unavailable>"


def test_per_policy_fail_closed_off_by_default() -> None:
    # P1: without fail_closed, global "allow" still fails open on outage.
    blocker = _make_blocker(_outage_handler)
    match = blocker.check(
        "wire the money",
        {"intents": ["authorize a wire transfer"]},
    )
    assert match is None


def test_per_policy_fail_closed_irrelevant_when_judge_up() -> None:
    blocker = _make_blocker(_ok_no_match_handler)
    match = blocker.check(
        "what is the capital of France?",
        {"intents": ["authorize a wire transfer"], "fail_closed": True},
    )
    assert match is None


# ── d5: evaluator-level fail-closed when NO judge is configured ─────


def test_semantic_guard_no_blocker_fail_closed_blocks() -> None:
    from egisai.policy.engine import (
        PolicyContext,
        PolicyRule,
        evaluate_policies,
    )

    rule = PolicyRule(
        id=None, name="critical", type="semantic_guard", tenant=None,
        config={"intents": ["authorize a wire transfer"], "fail_closed": True},
        phase="request",
    )
    ctx = PolicyContext(
        tenant="t", model="m", prompt_text="wire the money",
        prompt_chars=14, stream=False,
    )
    # No semantic_blocker passed → judge unavailable → fail closed.
    d = evaluate_policies([rule], ctx, None, surfaces=("model",))
    assert d.verdict == "block"
    assert d.reason_code == "semantic_judge_unavailable"


def test_semantic_guard_no_blocker_off_by_default() -> None:
    from egisai.policy.engine import (
        PolicyContext,
        PolicyRule,
        evaluate_policies,
    )

    rule = PolicyRule(
        id=None, name="advisory", type="semantic_guard", tenant=None,
        config={"intents": ["authorize a wire transfer"]},
        phase="request",
    )
    ctx = PolicyContext(
        tenant="t", model="m", prompt_text="wire the money",
        prompt_chars=14, stream=False,
    )
    d = evaluate_policies([rule], ctx, None, surfaces=("model",))
    assert d.verdict == "allow"
