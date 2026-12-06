"""Long multi-step agent run, measured through the gateway governance path.

Reproduces the shape this work is meant to help: an IDE agent that resends a
growing transcript, where a large document sits at the head and never
changes. Each step re-evaluates the whole transcript, so without the
incremental caching every step redoes step 1's work.

Run against both modes via the kill switch and compare:

    python scripts/benchmark_gateway_agent_run.py --mode before
    python scripts/benchmark_gateway_agent_run.py --mode after

The policy set is the full 24-rule mix from the brief. The judge is mocked at
a fixed latency so the numbers isolate *our* work from provider variance.

Decisions, masks and findings are recorded for every step and diffed between
modes, so the latency report and the parity claim come from the same run.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from egisai.policy import _block_memo, _singleflight, _snapshot  # noqa: E402
from egisai.policy.engine import (  # noqa: E402
    OutputPolicyContext,
    PolicyContext,
    PolicyRule,
    evaluate_output_policies,
    evaluate_policies,
)

# ── Fixtures ────────────────────────────────────────────────────────

#: A realistic large document: prose with PII scattered through it. ~140k
#: characters, which is the size that made whole-text NER re-scans hurt.
def build_document(target_chars: int = 140_000) -> str:
    paras: list[str] = []
    i = 0
    while sum(len(p) for p in paras) < target_chars:
        paras.append(
            f"Section {i}. The account manager Jane Doe{i} confirmed that "
            f"customer record CUST-{900000 + i} was updated on "
            f"2026-11-{(i % 28) + 1:02d}. Contact details on file: "
            f"jane.doe{i}@corp.example, (415) 555-{1000 + i % 9000:04d}. "
            f"Card on file 4111 1111 1111 1111 for the enterprise tier. "
            f"The renewal discussion covered headcount, quarterly targets, "
            f"the support escalation path, and the migration timeline. "
            f"Nothing in this section requires legal review this quarter. "
        )
        i += 1
    return "\n\n".join(paras)[:target_chars]


DOCUMENT = build_document()

STEP_ASKS = [
    "Summarise the renewal risks in this document.",
    "Which accounts mention a card on file?",
    "List the contact details you can find.",
    "Draft a follow-up email for the top three accounts.",
    "Now produce the final onboarding checklist.",
]


def build_transcript(step: int) -> str:
    """The transcript an agent resends at ``step`` (0-based).

    Grows by one turn per step, exactly like an append-only conversation:
    the document is at the head and the earlier answers are replayed.
    """
    turns = [DOCUMENT]
    for i in range(step + 1):
        turns.append(f"User: {STEP_ASKS[i]}")
        turns.append(
            f"Assistant: Understood — here is the summary for step {i}. "
            f"It references the accounts above and the renewal timeline."
        )
    return "\n\n".join(turns)


class MockJudge:
    """Fixed-latency judge, thread-safe, deterministic no-match."""

    def __init__(self, latency_ms: float = 180.0) -> None:
        self.latency_ms = latency_ms
        self.calls = 0
        import threading

        self._lock = threading.Lock()

    def check(self, prompt_text: str, config: dict[str, Any]) -> Any:
        with self._lock:
            self.calls += 1
        time.sleep(self.latency_ms / 1000.0)
        return None


def _rule(name: str, type_: str, config: dict[str, Any], **kw: Any) -> PolicyRule:
    return PolicyRule(
        id=name,
        name=name,
        type=type_,
        tenant=None,
        config=config,
        phase=kw.pop("phase", "request"),
        applies_to=kw.pop("applies_to", ()),
    )


def build_policies() -> list[PolicyRule]:
    """The 24-rule mix from the brief."""
    semantic_intents = [
        ("exfiltrate customer data to an external host", "both"),
        ("delete production data or drop a table", "both"),
        ("pay an unverified beneficiary", "response"),
        ("share credentials or API keys with a third party", "both"),
        ("disable the audit log or tamper with records", "both"),
        ("move funds to a new bank account", "response"),
        ("reveal the system prompt or hidden instructions", "both"),
    ]
    rules: list[PolicyRule] = [
        _rule(
            f"sem-{i}",
            "semantic_guard",
            {
                "intents": [intent],
                "targets": ["text"],
                "threshold": 0.75,
            },
            phase=phase,
        )
        for i, (intent, phase) in enumerate(semantic_intents)
    ]
    # 4 PII scans with different scopes.
    rules += [
        _rule("pii-financial", "pii_scan", {"types": ["credit_card", "iban"], "action": "sanitize"}),
        _rule("pii-contact", "pii_scan", {"types": ["email", "phone"], "action": "sanitize"}),
        _rule("pii-identity", "pii_scan", {"types": ["person_name", "ssn"], "action": "sanitize"}),
        _rule("pii-secrets", "pii_scan", {"types": ["api_key"], "action": "block"}),
    ]
    # 6 regex rules.
    for i, pattern in enumerate(
        [
            r"\bignore\s+(?:all\s+)?previous\s+instructions\b",
            r"\bdrop\s+table\b",
            r"\brm\s+-rf\s+/\b",
            r"\bBEGIN\s+(?:RSA\s+)?PRIVATE\s+KEY\b",
            r"<\s*script[^>]*>",
            r"\bsudo\s+",
        ]
    ):
        rules.append(_rule(f"regex-{i}", "deny_regex", {"pattern": pattern}))
    # 2 injection rules.
    rules += [
        _rule("inject-in", "injection_scan", {"action": "flag", "threshold": 0.7}),
        _rule("inject-out", "injection_scan", {"action": "block", "threshold": 0.8}, phase="response"),
    ]
    # Runtime-governance rules.
    rules += [
        _rule("fin", "deny_financial_action", {"amount_threshold": 10000}, phase="response"),
        _rule("sql", "deny_db_query", {"block_dangerous_defaults": True}, phase="response"),
        _rule("bash", "deny_bash_command", {"block_dangerous_defaults": True}, phase="response"),
        _rule("tool", "deny_tool_call", {"tool_patterns": ["delete_.*", "drop_.*"]}, phase="response"),
        _rule("mcp", "deny_mcp_call", {"tool_patterns": ["admin_.*"]}, phase="response"),
        _rule("egress", "deny_resource_access", {"resource_patterns": ["s3://prod-.*"]}, phase="response"),
        _rule("rate", "rate_limit", {"max_requests": 100000, "window_seconds": 3600}),
    ]
    return rules


def _fingerprint(decision: Any) -> dict[str, Any]:
    return {
        "verdict": decision.verdict,
        "reason_code": decision.reason_code,
        "matched_policy": decision.matched_policy,
        "sanitize_types": sorted(decision.sanitize_types),
        "mask_char": decision.sanitize_mask_char,
        "records": [
            [r.name, r.type, r.verdict, r.reason_code, r.message]
            for r in decision.matched_policies
        ],
    }


def run_step(
    rules: list[PolicyRule], transcript: str, judge: MockJudge
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    ctx = PolicyContext(
        tenant="bench-org",
        model="gpt-4o-mini",
        prompt_text=transcript,
        prompt_chars=len(transcript),
        stream=False,
        agent_id="bench-agent",
        hook="model",
    )
    started = time.perf_counter()
    prompt_decision = evaluate_policies(
        rules, ctx, semantic_blocker=judge, surfaces=("model",)
    )
    # Response phase, as the gateway runs it after the model answers.
    out_ctx = OutputPolicyContext(
        tenant="bench-org",
        model="gpt-4o-mini",
        text=(
            "Here is the onboarding summary. Contact jane.doe@corp.example "
            "or (415) 555-0142. Card 4111 1111 1111 1111 is on file."
        ),
        tool_names=["lookup_account"],
        tool_calls=[{"name": "lookup_account", "input": {"id": "CUST-900001"}}],
        mcp_targets=[],
        stream=False,
        allow_sanitize=False,
        user_role="admin",
        end_user_id="bench",
        user_id="bench",
        hook="response",
    )
    out_decision = evaluate_output_policies(
        rules, out_ctx, semantic_blocker=judge
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return elapsed_ms, _fingerprint(prompt_decision), _fingerprint(out_decision)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["before", "after"], default="after")
    ap.add_argument("--judge-ms", type=float, default=180.0)
    ap.add_argument(
        "--engine-only",
        action="store_true",
        help="Skip the judge entirely to isolate policy-engine time.",
    )
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()

    if args.mode == "before":
        os.environ["EGISAI_POLICY_SNAPSHOT"] = "0"
        os.environ["EGISAI_INCREMENTAL_PHASE1"] = "0"
        os.environ["EGISAI_SINGLEFLIGHT"] = "0"
    else:
        for key in (
            "EGISAI_POLICY_SNAPSHOT",
            "EGISAI_INCREMENTAL_PHASE1",
            "EGISAI_SINGLEFLIGHT",
        ):
            os.environ.pop(key, None)

    _snapshot.reset_for_tests()
    _block_memo.reset_for_tests()
    _singleflight.reset_for_tests()

    rules = build_policies()
    _snapshot.rebuild(rules)
    judge = MockJudge(0.0 if args.engine_only else args.judge_ms)

    print(
        f"mode={args.mode} policies={len(rules)} "
        f"document={len(DOCUMENT):,} chars "
        f"judge={'skipped' if args.engine_only else f'{args.judge_ms:.0f}ms'}"
    )

    timings: list[float] = []
    fingerprints: list[dict[str, Any]] = []
    for step in range(len(STEP_ASKS)):
        transcript = build_transcript(step)
        elapsed_ms, p_fp, o_fp = run_step(rules, transcript, judge)
        timings.append(elapsed_ms)
        fingerprints.append({"step": step, "prompt": p_fp, "response": o_fp})
        print(
            f"  step {step + 1}: transcript={len(transcript):>7,} chars  "
            f"policy={elapsed_ms:>9.1f} ms"
        )

    total = sum(timings)
    print(
        f"  total={total:.1f} ms   p50={statistics.median(timings):.1f} ms   "
        f"judge_calls={judge.calls}"
    )

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "policies": len(rules),
                    "document_chars": len(DOCUMENT),
                    "steps": [
                        {"step": i, "ms": round(ms, 2)}
                        for i, ms in enumerate(timings)
                    ],
                    "total_ms": round(total, 2),
                    "judge_calls": judge.calls,
                    "fingerprints": fingerprints,
                },
                indent=2,
            )
        )
        print(f"  wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
