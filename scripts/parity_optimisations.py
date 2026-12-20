"""Parity harness: optimisations ON vs OFF, against the shipped corpora.

This is the accuracy proof for the policy-engine speed work. It runs the
real conformance corpora through the real engine twice — once with every
optimisation active, once with them all switched off — and asserts the two
runs are byte-identical for verdicts, reason codes, matched policies,
sanitise types and PII findings.

It is intentionally NOT part of CI: it is a verification tool, invoked by
hand (and quoted in the release report). The unit tests in
``tests/test_policy_speed.py`` cover the same property on small fixtures.

Usage::

    python scripts/parity_optimisations.py
    python scripts/parity_optimisations.py --verbose

Exit code 0 means no difference on any corpus case.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from egisai.policy import _block_memo, _singleflight, _snapshot  # noqa: E402
from egisai.policy import pii as pii_scanner  # noqa: E402
from egisai.policy.engine import (  # noqa: E402
    OutputPolicyContext,
    PolicyContext,
    PolicyRule,
    evaluate_output_policies,
    evaluate_policies,
)

CORPORA = ROOT / "conformance"

OFF_ENV = {
    "EGISAI_POLICY_SNAPSHOT": "0",
    "EGISAI_INCREMENTAL_PHASE1": "0",
    "EGISAI_INCREMENTAL_SCAN": "0",
    "EGISAI_SINGLEFLIGHT": "0",
}


def _reset() -> None:
    _snapshot.reset_for_tests()
    _block_memo.reset_for_tests()
    _singleflight.reset_for_tests()


def _rules(raw: list[dict[str, Any]]) -> list[PolicyRule]:
    out: list[PolicyRule] = []
    for i, item in enumerate(raw):
        out.append(
            PolicyRule(
                id=str(item.get("id") or f"r{i}"),
                name=str(item.get("name") or f"r{i}"),
                type=str(item.get("type") or ""),
                tenant=None,
                config=dict(item.get("config") or {}),
                phase=str(item.get("phase") or "both"),
                applies_to=tuple(item.get("applies_to") or ()),
            )
        )
    return out


def _decision_fingerprint(decision: Any) -> dict[str, Any]:
    return {
        "verdict": decision.verdict,
        "reason_code": decision.reason_code,
        "matched_policy": decision.matched_policy,
        "sanitize_types": list(decision.sanitize_types),
        "sanitize_mask_char": decision.sanitize_mask_char,
        "matched_policies": [
            {
                "name": r.name,
                "type": r.type,
                "verdict": r.verdict,
                "reason_code": r.reason_code,
                "message": r.message,
                "sanitize_types": list(r.sanitize_types),
            }
            for r in decision.matched_policies
        ],
    }


class FakeJudge:
    """Deterministic judge for the corpora.

    Two modes, driven by the case's ``semantic_blocker`` field:

    * ``"always"`` — every question matches (the corpus uses this to prove
      precedence, e.g. "a judge block overrides a phase-one sanitize").
    * ``"keyword"`` (default) — matches when an intent word appears in the
      text, so the semantic cases still exercise a real predicate.

    Deterministic either way, which is what a parity run needs.
    """

    def __init__(self, mode: str = "keyword") -> None:
        self.mode = mode

    def check(self, prompt_text: str, config: dict[str, Any]) -> Any:
        from egisai.policy.semantic import SemanticMatch

        intents = [str(i) for i in (config.get("intents") or [])]
        if self.mode == "always":
            intent = intents[0] if intents else "dangerous"
            return SemanticMatch(intent=intent, similarity=0.99)
        lowered = prompt_text.lower()
        for intent in intents:
            for word in intent.lower().split():
                if len(word) > 4 and word in lowered:
                    return SemanticMatch(intent=intent, similarity=0.95)
        return None


def _run_policy_corpora() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name in ("kinds.json", "injection.json", "ordering.json", "scoping.json"):
        path = CORPORA / "policy-corpus" / name
        if not path.exists():
            continue
        doc = json.loads(path.read_text())
        for case in doc.get("cases", []):
            rules = _rules(case.get("rules") or [])
            ctx_raw = case.get("context") or {}
            side = case.get("side") or "input"
            text = str(ctx_raw.get("prompt_text") or ctx_raw.get("text") or "")
            judge = FakeJudge(str(case.get("semantic_blocker") or "keyword"))
            if str(case.get("semantic_blocker") or "") == "always":
                judge.mode = "always"
            _reset()
            if side == "input":
                ctx = PolicyContext(
                    tenant="corpus",
                    model=str(ctx_raw.get("model") or ""),
                    prompt_text=text,
                    prompt_chars=len(text),
                    stream=bool(ctx_raw.get("stream")),
                )
                decision = evaluate_policies(
                    rules,
                    ctx,
                    semantic_blocker=judge,
                    surfaces=tuple(case.get("surfaces") or ("model",)),
                )
            else:
                ctx = OutputPolicyContext(
                    tenant="corpus",
                    model=str(ctx_raw.get("model") or ""),
                    text=text,
                    tool_names=list(ctx_raw.get("tool_names") or []),
                    tool_calls=list(ctx_raw.get("tool_calls") or []),
                    mcp_targets=list(ctx_raw.get("mcp_targets") or []),
                    stream=bool(ctx_raw.get("stream")),
                    allow_sanitize=bool(ctx_raw.get("allow_sanitize")),
                    user_role=str(ctx_raw.get("user_role") or ""),
                    end_user_id=str(ctx_raw.get("end_user_id") or ""),
                    user_id=str(ctx_raw.get("user_id") or ""),
                )
                decision = evaluate_output_policies(
                    rules, ctx, semantic_blocker=judge
                )
            results.append(
                {
                    "corpus": f"policy/{name}",
                    "case": case.get("id") or "",
                    "got": _decision_fingerprint(decision),
                    "expect": case.get("expect"),
                }
            )
    return results


def _run_pii_corpus() -> list[dict[str, Any]]:
    path = CORPORA / "pii-corpus" / "deterministic.json"
    if not path.exists():
        return []
    doc = json.loads(path.read_text())
    results: list[dict[str, Any]] = []
    for case in doc.get("cases", []):
        text = str(case.get("text") or "")
        types = case.get("types") or case.get("sanitize_types")
        mask_char = str(case.get("mask_char") or "#")
        _reset()
        sanitized, _ = pii_scanner.sanitize(
            text, types=types, mask_char=mask_char
        )
        labelled = pii_scanner.label_redact(text, types=types)
        results.append(
            {
                "corpus": "pii/deterministic",
                "case": case.get("id") or "",
                "got": {
                    "sanitized": sanitized,
                    "labelled": labelled,
                },
                "expect": {
                    "sanitized": case.get("sanitized"),
                    "labelled": case.get("label_redacted"),
                },
            }
        )
    return results


def run_all() -> list[dict[str, Any]]:
    return _run_policy_corpora() + _run_pii_corpus()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument(
        "--capture",
        type=str,
        default="",
        help="Write the current results to this JSON file as a baseline.",
    )
    ap.add_argument(
        "--compare",
        type=str,
        default="",
        help="Compare current results against a baseline JSON file.",
    )
    args = ap.parse_args()

    # ── Baseline capture: run however the env is configured ─────────
    if args.capture:
        _reset()
        captured = run_all()
        Path(args.capture).write_text(
            json.dumps(captured, indent=2, sort_keys=True)
        )
        print(f"captured {len(captured)} cases -> {args.capture}")
        return 0

    # ── Baseline compare: prove today's results match a stored run ──
    if args.compare:
        _reset()
        rows = run_all()
        baseline = json.loads(Path(args.compare).read_text())
        if len(rows) != len(baseline):
            print(
                f"case-count mismatch: {len(rows)} vs {len(baseline)}",
                file=sys.stderr,
            )
            return 1
        diffs = [
            (a, b)
            for a, b in zip(rows, baseline, strict=True)
            if a["got"] != b["got"]
        ]
        print(f"cases compared against baseline: {len(rows)}")
        print(f"differences: {len(diffs)}")
        for a, b in diffs[:20]:
            print(f"\nDIFF {a['corpus']} :: {a['case']}")
            print(f"  now     : {json.dumps(a['got'], sort_keys=True)[:400]}")
            print(f"  baseline: {json.dumps(b['got'], sort_keys=True)[:400]}")
        ok = not diffs
        print("\nRESULT:", "BASELINE MATCH" if ok else "BASELINE MISMATCH")
        return 0 if ok else 1

    # ── Pass 1: optimisations ON ────────────────────────────────────
    for key in OFF_ENV:
        os.environ.pop(key, None)
    _reset()
    on = run_all()

    # ── Pass 2: every optimisation OFF ──────────────────────────────
    saved = {k: os.environ.get(k) for k in OFF_ENV}
    os.environ.update(OFF_ENV)
    _reset()
    off = run_all()
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    _reset()

    assert len(on) == len(off), "corpora produced different case counts"

    diffs: list[tuple[dict, dict]] = []
    expect_fail: list[dict] = []
    for a, b in zip(on, off, strict=True):
        if a["got"] != b["got"]:
            diffs.append((a, b))
        exp = a.get("expect")
        if isinstance(exp, dict):
            got = a["got"]
            for key, want in exp.items():
                if key in got and want is not None and got[key] != want:
                    expect_fail.append(
                        {"case": a["case"], "field": key, "want": want, "got": got[key]}
                    )

    print(f"cases compared: {len(on)}")
    print(f"opt-on vs opt-off differences: {len(diffs)}")
    if diffs:
        for a, b in diffs[:20]:
            print(f"\nDIFF {a['corpus']} :: {a['case']}")
            print(f"  on : {json.dumps(a['got'], sort_keys=True)[:400]}")
            print(f"  off: {json.dumps(b['got'], sort_keys=True)[:400]}")

    print(f"corpus expectation mismatches: {len(expect_fail)}")
    if expect_fail:
        for item in expect_fail[:10]:
            print(f"  {item['case']} [{item['field']}] want={item['want']!r} got={item['got']!r}")

    if args.verbose:
        for row in on:
            print(f"{row['corpus']:26} {row['case'][:60]:60} {row['got'].get('verdict','-')}")

    ok = not diffs
    print("\nRESULT:", "PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
