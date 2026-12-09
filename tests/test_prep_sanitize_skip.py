"""The Phase-2-prep PII masking pass is skipped when nothing reads it.

``evaluate_policies`` masks the prompt after a ``sanitize`` match only to
feed the Phase 2 consumers — the ``semantic_guard`` judge and the
prompt-injection smart tier. When the policy set has neither (the common
``pii_scan``-sanitize-only case), that masked copy is discarded, so the
pass is pure waste — and a whole offload round trip when PII runs on the
NER worker. These tests pin:

* the prep-sanitize does NOT run when there is no Phase 2 consumer,
* it DOES run when a ``semantic_guard`` rule or a wired injection smart
  tier is in scope,
* the verdict is ``sanitize`` either way (the optimisation is invisible),
* and when it runs, Phase 2 still receives MASKED text (no raw PII leak).
"""

from __future__ import annotations

from egisai.policy import pii as pii_mod
from egisai.policy.engine import PolicyContext, PolicyRule, evaluate_policies

SSN_TEXT = "Please help this customer. Their SSN is 123-45-6789, thanks."


def _ctx() -> PolicyContext:
    return PolicyContext(
        tenant="t",
        model="gpt-4o",
        prompt_text=SSN_TEXT,
        prompt_chars=len(SSN_TEXT),
        stream=False,
        agent_id="a1",
        hook="test",
    )


def _pii_sanitize_rule() -> PolicyRule:
    return PolicyRule(
        id=None,
        name="sanitize-ssn",
        type="pii_scan",
        tenant=None,
        config={"action": "sanitize", "kinds": ["ssn"], "threshold": 0.5},
        phase="request",
    )


def _semantic_rule() -> PolicyRule:
    return PolicyRule(
        id=None,
        name="guard",
        type="semantic_guard",
        tenant=None,
        config={"intents": ["delete all records"]},
        phase="request",
    )


def _injection_rule() -> PolicyRule:
    return PolicyRule(
        id=None,
        name="inj",
        type="injection_scan",
        tenant=None,
        config={"action": "flag"},
        phase="request",
    )


def _spy_sanitize(monkeypatch) -> list[str]:
    """Patch ``pii.sanitize`` to record the text it is asked to mask."""
    seen: list[str] = []
    orig = pii_mod.sanitize

    def wrapper(text, *a, **k):
        seen.append(text)
        return orig(text, *a, **k)

    monkeypatch.setattr(pii_mod, "sanitize", wrapper)
    return seen


def test_prep_sanitize_skipped_without_phase2_consumer(monkeypatch) -> None:
    seen = _spy_sanitize(monkeypatch)
    decision = evaluate_policies(
        [_pii_sanitize_rule()], _ctx(), None, surfaces=("model",)
    )
    assert decision.verdict == "sanitize"
    # No semantic judge, no injection tier → the prep mask is never run.
    assert seen == []


def test_prep_sanitize_runs_for_semantic_guard(monkeypatch) -> None:
    seen = _spy_sanitize(monkeypatch)
    decision = evaluate_policies(
        [_pii_sanitize_rule(), _semantic_rule()],
        _ctx(),
        None,  # no blocker → judge skipped, but the text is still prepped
        surfaces=("model",),
    )
    assert decision.verdict == "sanitize"
    # A Phase 2 (semantic_guard) rule is in scope → the prep mask runs.
    # (The masked text actually reaching a Phase 2 consumer is asserted
    # in the injection test below, which can observe what the tier got.)
    assert len(seen) == 1


def test_prep_sanitize_runs_for_injection_smart_tier(monkeypatch) -> None:
    seen = _spy_sanitize(monkeypatch)
    received: list[str] = []

    class _Blocker:
        def check(self, text, config):  # noqa: ANN001, ANN201
            received.append(text)
            return None

    decision = evaluate_policies(
        [_pii_sanitize_rule(), _injection_rule()],
        _ctx(),
        None,
        surfaces=("model",),
        injection_blocker=_Blocker(),
    )
    assert decision.verdict == "sanitize"
    # Injection smart tier is wired → prep mask runs and the classifier
    # sees MASKED text (security-and-compliance.mdc §1: no raw PII to a
    # Phase 2 consumer).
    assert len(seen) == 1
    assert received and "123-45-6789" not in received[0]
