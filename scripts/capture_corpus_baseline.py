"""Capture the conformance-corpus verdicts from ANY checkout of this repo.

``parity_optimisations.py`` lives on the branch under test and imports
branch-only modules, so it cannot run against ``main``. This script is
deliberately dependency-free — it only uses ``egisai.policy.engine``, which
exists on every revision — so the same file can be run from a ``main``
worktree to produce the baseline the kill switch is measured against.

Usage::

    # from a main worktree:
    python /path/to/capture_corpus_baseline.py --out /tmp/baseline_main.json

    # from the branch, with the switch off:
    EGISAI_POLICY_SNAPSHOT=0 python parity_optimisations.py \
        --compare /tmp/baseline_main.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from egisai.policy.engine import (  # noqa: E402
    OutputPolicyContext,
    PolicyContext,
    PolicyRule,
    evaluate_output_policies,
    evaluate_policies,
)

CORPORA = ROOT / "conformance"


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


def _fingerprint(decision: Any) -> dict[str, Any]:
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


def run_policy_corpora() -> list[dict[str, Any]]:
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
                    "got": _fingerprint(decision),
                }
            )
    return results


def run_pii_corpus() -> list[dict[str, Any]]:
    from egisai.policy import pii as pii_scanner

    path = CORPORA / "pii-corpus" / "deterministic.json"
    if not path.exists():
        return []
    doc = json.loads(path.read_text())
    results: list[dict[str, Any]] = []
    for case in doc.get("cases", []):
        text = str(case.get("text") or "")
        types = case.get("types") or case.get("sanitize_types")
        mask_char = str(case.get("mask_char") or "#")
        sanitized, _ = pii_scanner.sanitize(
            text, types=types, mask_char=mask_char
        )
        labelled = pii_scanner.label_redact(text, types=types)
        results.append(
            {
                "corpus": "pii/deterministic",
                "case": case.get("id") or "",
                "got": {"sanitized": sanitized, "labelled": labelled},
            }
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = run_policy_corpora() + run_pii_corpus()
    Path(args.out).write_text(json.dumps(rows, indent=2, sort_keys=True))
    print(f"captured {len(rows)} cases -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
