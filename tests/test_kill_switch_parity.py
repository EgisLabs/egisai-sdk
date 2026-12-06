"""The kill switch must restore main's exact behaviour.

``EGISAI_POLICY_SNAPSHOT=0`` is the rollback lever: if an optimisation ever
misbehaves in production, an operator sets it and the engine must behave as
it did before this work. "As it did before" is only meaningful if it is
measured against the *previous* code, not against itself.

Two fixtures, because the PII engine has two legitimate steady states:

* ``corpus_baseline_main.json`` — captured with the analyzer **cold**, so
  detection runs on the regex/checksum fallback.
* ``corpus_baseline_main_warm.json`` — captured with the spaCy analyzer
  **warm**, which is the steady state of any long-lived process.

They differ on exactly one corpus case (``phone/one-word-of-context``), and
``main`` shows the same difference — a pre-existing cold-vs-warm behaviour of
the detector, unrelated to this work. Each test pins the state it runs in, so
neither can fail because a neighbouring test happened to warm the model.

If these fail, the kill switch is not a safe rollback and the branch must not
ship.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from conftest import skip_without_corpus

from egisai.policy import _block_memo, _singleflight, _snapshot

#: The baseline is a replay of ``conformance/``, which lives in the
#: monorepo and is deliberately absent from the PyPI mirror. Without it
#: ``_run_corpus()`` returns zero cases and the parity assertion fails on
#: a count mismatch — a red CI badge on the mirror that says nothing
#: about the SDK's correctness. Same marker, same reason, as
#: ``test_conformance_corpus.py`` / ``test_conformance_pii.py``: skip off
#: the monorepo, keep it a hard gate inside the monorepo.
pytestmark = skip_without_corpus

FIXTURES = Path(__file__).parent / "fixtures"
COLD_FIXTURE = FIXTURES / "corpus_baseline_main.json"
WARM_FIXTURE = FIXTURES / "corpus_baseline_main_warm.json"

OFF_ENV = {
    "EGISAI_POLICY_SNAPSHOT": "0",
    "EGISAI_INCREMENTAL_PHASE1": "0",
    "EGISAI_SINGLEFLIGHT": "0",
}


def _analyzer_warm() -> bool:
    from egisai.policy import _pii_loader

    return _pii_loader.try_get_analyzer() is not None


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def _run_corpus() -> list[dict]:
    """Run the corpus the same way the capture script did."""
    import sys

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        import capture_corpus_baseline as cap
    finally:
        sys.path.pop(0)
    cap.ROOT = Path(__file__).resolve().parents[2]
    cap.CORPORA = cap.ROOT / "conformance"
    return cap.run_policy_corpora() + cap.run_pii_corpus()


@pytest.fixture()
def clean_state():
    saved = {k: os.environ.get(k) for k in OFF_ENV}
    _snapshot.reset_for_tests()
    _block_memo.reset_for_tests()
    _singleflight.reset_for_tests()
    yield
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    _snapshot.reset_for_tests()
    _block_memo.reset_for_tests()
    _singleflight.reset_for_tests()


def _assert_matches(baseline: list[dict], actual: list[dict], label: str) -> None:
    assert len(actual) == len(baseline), "corpus case count changed"
    diffs = [
        (a, b)
        for a, b in zip(actual, baseline, strict=True)
        if a["got"] != b["got"]
    ]
    if diffs:
        detail = "\n".join(
            f"{a['corpus']}::{a['case']}\n"
            f"  now : {json.dumps(a['got'], sort_keys=True)[:300]}\n"
            f"  main: {json.dumps(b['got'], sort_keys=True)[:300]}"
            for a, b in diffs[:5]
        )
        pytest.fail(f"{label} diverged on {len(diffs)} case(s):\n{detail}")


def test_kill_switch_reproduces_main(clean_state) -> None:
    """Switch off ⇒ byte-identical to the pre-optimisation baseline."""
    baseline = _load(WARM_FIXTURE if _analyzer_warm() else COLD_FIXTURE)
    os.environ.update(OFF_ENV)
    _snapshot.reset_for_tests()
    _assert_matches(baseline, _run_corpus(), "kill switch")


def test_optimisations_on_also_reproduce_main(clean_state) -> None:
    """Switch on ⇒ also identical to main.

    This is the pairing that makes the switch meaningful: both states match
    the historical behaviour, so turning it off is a pure performance
    rollback rather than a behaviour change of its own.
    """
    baseline = _load(WARM_FIXTURE if _analyzer_warm() else COLD_FIXTURE)
    for key in OFF_ENV:
        os.environ.pop(key, None)
    _snapshot.reset_for_tests()
    _assert_matches(baseline, _run_corpus(), "optimised path")


def test_kill_switch_disables_the_ner_skip(clean_state) -> None:
    """The switch must reach the behaviour-changing paths, not just memos.

    The corpus exercises the regex fallback (no warm analyzer in CI), so it
    cannot see the NER-skip flag on its own. This pins the flag directly.
    """
    from egisai.policy import pii

    regex_only = ["ssn", "credit_card", "email"]

    os.environ.pop("EGISAI_POLICY_SNAPSHOT", None)
    assert pii._needs_ner(regex_only) is False, "NER should be skippable"

    os.environ["EGISAI_POLICY_SNAPSHOT"] = "0"
    assert pii._needs_ner(regex_only) is True, "kill switch must force NER"


def test_kill_switch_disables_block_memo(clean_state) -> None:
    """No Phase-1 memo entries may be written while the switch is off."""
    from egisai.policy.engine import PolicyContext, PolicyRule, evaluate_policies

    os.environ.update(OFF_ENV)
    _block_memo.reset_for_tests()

    rules = [
        PolicyRule(
            id="r", name="r", type="deny_regex", tenant=None,
            config={"pattern": r"\bforbidden\b"},
        )
    ]
    text = "a prompt long enough to be memoized " * 60
    evaluate_policies(
        rules,
        PolicyContext(
            tenant="t", model="m", prompt_text=text,
            prompt_chars=len(text), stream=False,
        ),
    )
    stats = _block_memo.stats()
    assert stats["bools"] == 0 and stats["types"] == 0, (
        f"kill switch left memo entries behind: {stats}"
    )
