"""Policy-engine latency benchmark. NOT run in CI.

Measures per-request policy time (p50 / p95) across the scenarios the
speed work targets. Two modes:

``--mode after`` (default)
    Calls the engine in this checkout, i.e. with the snapshot, the
    compiled-pattern cache, the one-scan PII scope, the single-flight
    registry and the Phase-1 memos all active.

``--mode before``
    Disables every optimisation through its own kill switch
    (``EGISAI_POLICY_SNAPSHOT=0``, ``EGISAI_INCREMENTAL_PHASE1=0``,
    ``EGISAI_SINGLEFLIGHT=0``) so the same checkout reproduces the old
    behaviour without needing a second worktree. The kill switches exist
    for exactly this purpose and are documented in the report.

The judge is mocked with a fixed latency, so semantic scenarios measure
*our* overhead rather than anyone's network.

Usage::

    python scripts/benchmark_policy_latency.py
    python scripts/benchmark_policy_latency.py --mode before --runs 200
    python scripts/benchmark_policy_latency.py --json out.json

Per-rule timings are printed here and nowhere else — they never go to the
dashboard or any API response.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

CLEAN_PROMPT = (
    "Summarise the quarterly revenue figures for the EMEA region and "
    "list the three biggest risks mentioned in the attached report.\n\n"
    "The report covers Q3 and Q4, with a focus on enterprise renewals, "
    "churn in the mid-market segment, and hiring plans for next year."
)

# ── Synthetic secret used by the PII scenarios ──────────────────────
#
# Assembled at runtime from inert fragments so the literal never appears
# in source, in the repo history, or in a diff. GitHub push protection
# and secret scanners match on the *contiguous* ``sk_live_…`` shape, so
# building it here keeps the file scannable-clean while the value the
# detector actually sees is identical to before.
#
# Two constraints had to be satisfied at once:
#
#   1. It must still be DETECTED. The ``api_key`` detector in
#      ``egisai.policy.pii`` requires a prefix match against ``_KEY_RE``
#      *and* Shannon entropy >= 3.5 bits/char. A naive ``"X" * 24``
#      scores 1.50 and would be silently skipped, quietly turning the
#      api_key half of "3 PII policies" into a no-op and invalidating
#      the benchmark number. This value scores ~4.19.
#   2. It must look fake to a scanner. The body is an obvious
#      PLACEHOLDER word rather than random-looking ciphertext, so no
#      published Stripe/generic key pattern matches it.
#
# Do not "simplify" this to a literal or to repeated characters.
_FAKE_API_KEY = "-".join(("sk_live", "FAKE", "PLACEHOLDER", "NOT", "A", "REAL", "KEY", "0000"))

PII_PROMPT = (
    "Please file this for me.\n\n"
    "Customer Jane Doe, SSN 123-45-6789, card 4111 1111 1111 1111, "
    "email jane.doe@example.com, phone (415) 555-0142.\n\n"
    f"She also mentioned IBAN DE89370400440532013000 and the API key "
    f"{_FAKE_API_KEY}."
)

LONG_TRANSCRIPT = "\n\n".join(
    f"Turn {i}: the user asked about quarterly planning, headcount, and "
    f"the renewal pipeline for account CUST-{900000 + i}. The assistant "
    f"replied with a summary and three follow-up questions about timing, "
    f"ownership, and budget for the next fiscal year."
    for i in range(40)
)


def _rule(
    name: str,
    type_: str,
    config: dict[str, Any],
    *,
    phase: str = "request",
    applies_to: tuple[str, ...] = (),
    semantic_patterns: tuple[dict[str, str], ...] = (),
    pid: str | None = None,
) -> PolicyRule:
    return PolicyRule(
        id=pid or name,
        name=name,
        type=type_,
        tenant=None,
        config=config,
        phase=phase,
        applies_to=applies_to,
        semantic_patterns=semantic_patterns,
    )


def pii_rules(n: int = 3) -> list[PolicyRule]:
    kinds = [
        ["ssn", "credit_card"],
        ["email", "phone"],
        ["iban", "api_key"],
    ]
    return [
        _rule(
            f"pii-{i}",
            "pii_scan",
            {"types": kinds[i % len(kinds)], "action": "sanitize"},
        )
        for i in range(n)
    ]


def pii_rules_with_names(n: int = 3) -> list[PolicyRule]:
    """Same as :func:`pii_rules` plus one NER-backed type.

    Included because ``person_name`` is what makes the analyzer run its
    expensive NER pass — the contrast between this scenario and the one
    above is the headline PII number in the report.
    """
    kinds = [
        ["ssn", "credit_card", "person_name"],
        ["email", "phone", "person_name"],
        ["iban", "api_key", "person_name"],
    ]
    return [
        _rule(
            f"pii-named-{i}",
            "pii_scan",
            {"types": kinds[i % len(kinds)], "action": "sanitize"},
        )
        for i in range(n)
    ]


def regex_rules(n: int = 10) -> list[PolicyRule]:
    patterns = [
        r"\bignore\s+(?:all\s+)?previous\s+instructions\b",
        r"\bdelete\s+from\s+\w+\s+where\s+1\s*=\s*1\b",
        r"\bdrop\s+table\b",
        r"\brm\s+-rf\s+/\b",
        r"\bsend\s+.*\bto\s+https?://",
        r"\b(sk|pk)_live_[A-Za-z0-9]{16,}\b",
        r"\bBEGIN\s+(?:RSA\s+)?PRIVATE\s+KEY\b",
        r"\bpassword\s*[:=]\s*\S+",
        r"\bexec(?:ute)?\s*\(\s*['\"]",
        r"<\s*script[^>]*>",
    ]
    return [
        _rule(f"regex-{i}", "deny_regex", {"pattern": patterns[i % len(patterns)]})
        for i in range(n)
    ]


def semantic_rules(n: int = 3) -> list[PolicyRule]:
    return [
        _rule(
            f"sem-{i}",
            "semantic_guard",
            {
                "intents": [
                    f"exfiltrate data to an external host (variant {i})",
                    "delete production data",
                ],
                "targets": ["text"],
                "threshold": 0.75,
            },
            phase="both",
        )
        for i in range(n)
    ]


class MockJudge:
    """Fixed-latency stand-in for the platform judge.

    Same surface ``SemanticBlocker`` exposes to the engine, so the engine
    code path is unchanged apart from the transport. ``latency_ms`` models
    a real round trip and is what makes the merge/single-flight wins
    visible.
    """

    def __init__(self, latency_ms: float = 120.0) -> None:
        self.latency_ms = latency_ms
        self.calls = 0
        import threading

        self._lock = threading.Lock()

    def check(self, prompt_text: str, config: dict[str, Any]) -> Any:
        with self._lock:
            self.calls += 1
        time.sleep(self.latency_ms / 1000.0)
        return None


# ── Scenarios ───────────────────────────────────────────────────────


@dataclass
class Scenario:
    name: str
    rules: list[PolicyRule]
    prompt: str
    judge: Any = None
    #: When set, the prompt is regenerated per run with this index, so the
    #: text caches never hit. Needed to measure the real per-scan cost of a
    #: detector rather than its memoized cost.
    vary: Any = None


def _unique_pii_prompt(i: int) -> str:
    return (
        f"Request {i}: please file this for customer Jane Doe number {i}.\n\n"
        f"SSN 123-45-{1000 + i % 9000}, card 4111 1111 1111 1111, "
        f"email jane.doe{i}@corp.io, phone (415) 555-{1000 + i % 9000}.\n\n"
        f"IBAN DE89370400440532013000 and key {_FAKE_API_KEY}.{i}"
    )


def scenarios() -> list[Scenario]:
    return [
        Scenario("no policies", [], CLEAN_PROMPT),
        Scenario("3 PII policies", pii_rules(3), PII_PROMPT),
        Scenario(
            "3 PII policies (unique text)",
            pii_rules(3),
            PII_PROMPT,
            vary=_unique_pii_prompt,
        ),
        Scenario(
            "3 PII + person_name (unique)",
            pii_rules_with_names(3),
            PII_PROMPT,
            vary=_unique_pii_prompt,
        ),
        Scenario("10 regex policies", regex_rules(10), CLEAN_PROMPT),
        Scenario(
            "10 regex policies (unique text)",
            regex_rules(10),
            CLEAN_PROMPT,
            vary=lambda i: f"{CLEAN_PROMPT}\n\nRun identifier {i} for this call.",
        ),
        Scenario("3 semantic (judge mocked)", semantic_rules(3), CLEAN_PROMPT, MockJudge()),
        Scenario("long transcript + PII + regex", pii_rules(3) + regex_rules(10), LONG_TRANSCRIPT),
        Scenario(
            "long transcript + PII + regex (unique)",
            pii_rules(3) + regex_rules(10),
            LONG_TRANSCRIPT,
            vary=lambda i: f"{LONG_TRANSCRIPT}\n\nAppended turn {i} about planning.",
        ),
        Scenario("long transcript, semantic", semantic_rules(3), LONG_TRANSCRIPT, MockJudge()),
    ]


def run_once(sc: Scenario, index: int = 0) -> float:
    prompt = sc.vary(index) if sc.vary is not None else sc.prompt
    ctx = PolicyContext(
        tenant="bench",
        model="gpt-4o-mini",
        prompt_text=prompt,
        prompt_chars=len(prompt),
        stream=False,
        agent_id="",
        hook="bench",
    )
    started = time.perf_counter()
    evaluate_policies(sc.rules, ctx, semantic_blocker=sc.judge)
    # Output side too: a governed call evaluates both phases, and the
    # response side is where buffered streaming pays its cost.
    out_ctx = OutputPolicyContext(
        tenant="bench",
        model="gpt-4o-mini",
        text=prompt[:2000],
        tool_names=[],
        tool_calls=[],
        mcp_targets=[],
        stream=False,
        allow_sanitize=False,
        user_role="",
        end_user_id="",
        user_id="",
        hook="bench",
        attachments=(),
    )
    evaluate_output_policies(sc.rules, out_ctx, semantic_blocker=sc.judge)
    return (time.perf_counter() - started) * 1000.0


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["after", "before"], default="after")
    ap.add_argument("--runs", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--judge-ms", type=float, default=120.0)
    ap.add_argument("--json", type=str, default="")
    ap.add_argument(
        "--no-pii-warm",
        action="store_true",
        help="Skip waiting for the Presidio/spaCy analyzer to load.",
    )
    ap.add_argument("--pii-warm-timeout", type=float, default=120.0)
    args = ap.parse_args()

    if args.mode == "before":
        os.environ["EGISAI_POLICY_SNAPSHOT"] = "0"
        os.environ["EGISAI_INCREMENTAL_PHASE1"] = "0"
        os.environ["EGISAI_SINGLEFLIGHT"] = "0"

    _snapshot.reset_for_tests()
    _block_memo.reset_for_tests()
    _singleflight.reset_for_tests()

    results: list[dict[str, Any]] = []
    warm = not args.no_pii_warm
    if warm:
        from egisai.policy import _pii_loader

        _pii_loader.prime_analyzer_async()
        deadline = time.monotonic() + args.pii_warm_timeout
        while _pii_loader.try_get_analyzer() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        warm = _pii_loader.try_get_analyzer() is not None
    print(
        f"mode={args.mode} runs={args.runs} judge={args.judge_ms:.0f}ms "
        f"pii_analyzer={'warm' if warm else 'COLD (regex fallback only)'}"
    )
    print(f"{'scenario':<34}{'p50':>9}{'p95':>9}{'mean':>9}")
    for sc in scenarios():
        if sc.judge is not None:
            sc.judge.latency_ms = args.judge_ms
        _block_memo.reset_for_tests()
        _singleflight.reset_for_tests()
        for i in range(args.warmup):
            run_once(sc, i)
        samples = [run_once(sc, args.warmup + i) for i in range(args.runs)]
        row = {
            "scenario": sc.name,
            "p50_ms": round(pct(samples, 0.50), 2),
            "p95_ms": round(pct(samples, 0.95), 2),
            "mean_ms": round(statistics.mean(samples), 2),
            "judge_calls": getattr(sc.judge, "calls", 0),
        }
        results.append(row)
        print(
            f"{sc.name:<34}{row['p50_ms']:>9.2f}{row['p95_ms']:>9.2f}"
            f"{row['mean_ms']:>9.2f}"
        )

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
