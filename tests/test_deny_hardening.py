"""Cross-cutting deny-evaluator hardening: C1 (fail-closed patterns) and
C2 (Unicode canonicalization).

C1 — every operator-supplied *deny* pattern (tool name, arguments, MCP
target, DB query, financial destination, resource id) routes through
``safe_search_or_raise`` so a pattern the ReDoS guard rejects fails
CLOSED (the evaluator's timed wrapper turns it into a block) instead of
silently returning "no match" and letting the forbidden call through
with a green dashboard.

C2 — the same patterns match against NFKC-folded, zero-width-stripped
text so a forbidden term can't slip past with fullwidth letters
(``ｓｅｃｒｅｔ``) or an invisible joiner wedged mid-word (``sec\u200Bret``).
Ordinary accented text (``café``) must NOT over-match.

Both properties are pinned with a false-negative case (the obfuscation
must be caught / the unevaluable pattern must block) and a
false-positive case (benign input must still pass).
"""

from __future__ import annotations

from egisai.policy import engine
from egisai.policy.engine import (
    OutputPolicyContext,
    PolicyContext,
    PolicyRule,
    evaluate_output_policies,
    evaluate_policies,
)

# A pattern the ReDoS guard rejects — reused across the C1 cases.
UNSAFE = r"(a+)+$"


def _out_ctx(**kw: object) -> OutputPolicyContext:
    base: dict[str, object] = {
        "tenant": "t",
        "model": "m",
        "text": "",
        "tool_names": [],
        "tool_calls": [],
        "mcp_targets": [],
        "stream": False,
    }
    base.update(kw)
    return OutputPolicyContext(**base)  # type: ignore[arg-type]


def _rule(type_: str, config: dict[str, object], phase: str = "response") -> PolicyRule:
    return PolicyRule(
        id=None,
        name=f"{type_}-rule",
        type=type_,
        tenant=None,
        config=config,
        phase=phase,
    )


# ── C2: canonicalizer unit behaviour ────────────────────────────────


class TestCanonicalizer:
    def test_fullwidth_folds_to_ascii(self) -> None:
        # Fullwidth "secret" → ascii "secret".
        assert engine._canonicalize_for_match("\uff53\uff45\uff43\uff52\uff45\uff54") == "secret"

    def test_zero_width_space_is_stripped(self) -> None:
        assert engine._canonicalize_for_match("sec\u200bret") == "secret"

    def test_soft_hyphen_and_joiners_stripped(self) -> None:
        assert engine._canonicalize_for_match("a\u00adb\u200dc\u2060d\ufeffe") == "abcde"

    def test_plain_ascii_is_untouched(self) -> None:
        assert engine._canonicalize_for_match("DELETE FROM users") == "DELETE FROM users"

    def test_accented_text_is_not_mangled(self) -> None:
        # NFKC keeps accented letters as themselves — no over-folding.
        assert engine._canonicalize_for_match("café résumé") == "café résumé"

    def test_empty_is_safe(self) -> None:
        assert engine._canonicalize_for_match("") == ""


# ── C2: deny_regex catches obfuscation, not benign text ─────────────


class TestDenyRegexCanonicalization:
    def _decide(self, text: str):  # type: ignore[no-untyped-def]
        rule = _rule("deny_regex", {"pattern": r"secret"}, phase="request")
        ctx = PolicyContext(
            tenant="t", model="m", prompt_text=text, prompt_chars=len(text), stream=False
        )
        return evaluate_policies([rule], ctx, None, surfaces=("model",))

    def test_fullwidth_obfuscation_is_blocked(self) -> None:
        assert self._decide("the \uff53\uff45\uff43\uff52\uff45\uff54 is x").verdict == "block"

    def test_zero_width_obfuscation_is_blocked(self) -> None:
        assert self._decide("the sec\u200bret is x").verdict == "block"

    def test_plain_match_still_blocks(self) -> None:
        assert self._decide("the secret is x").verdict == "block"

    def test_benign_text_still_allows(self) -> None:
        assert self._decide("nothing sensitive here").verdict == "allow"

    def test_accented_benign_text_allows(self) -> None:
        # Must not over-match just because canonicalization ran.
        assert self._decide("un café et un résumé").verdict == "allow"


# ── C1: operator deny patterns fail closed on an unsafe regex ───────


class TestDenyPatternsFailClosed:
    def test_tool_call_argument_pattern_fails_closed(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_tool_call", {"argument_patterns": [UNSAFE]})],
            _out_ctx(tool_calls=[{"name": "http_get", "arguments": '{"url":"x"}'}]),
            None,
        )
        assert d.verdict == "block"
        assert d.reason_code == "response_policy_unevaluable"

    def test_tool_call_name_pattern_fails_closed(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_tool_call", {"patterns": [UNSAFE]})],
            _out_ctx(tool_names=["anything"]),
            None,
        )
        assert d.verdict == "block"

    def test_bash_command_pattern_fails_closed(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_bash_command", {"command_patterns": [UNSAFE]})],
            _out_ctx(tool_names=["bash"], tool_calls=[{"name": "bash", "arguments": '{"command":"ls"}'}]),
            None,
        )
        assert d.verdict == "block"

    def test_mcp_deny_pattern_fails_closed(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_mcp_call", {"patterns": [UNSAFE]})],
            _out_ctx(mcp_targets=["server/resource"]),
            None,
        )
        assert d.verdict == "block"

    def test_db_query_pattern_fails_closed(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_db_query", {"query_patterns": [UNSAFE], "block_unfiltered_mutations": False, "dangerous_operations": []})],
            _out_ctx(tool_calls=[{"name": "db", "arguments": '{"sql":"SELECT 1"}'}]),
            None,
        )
        assert d.verdict == "block"

    def test_financial_destination_pattern_fails_closed(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_financial_action", {"action_patterns": ["transfer"], "denied_destinations": [UNSAFE]})],
            _out_ctx(tool_calls=[{"name": "transfer", "arguments": '{"to":"x"}'}]),
            None,
        )
        assert d.verdict == "block"

    def test_resource_pattern_fails_closed(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_resource_access", {"resource_patterns": [UNSAFE], "deny_roles": ["intern"]})],
            _out_ctx(tool_calls=[{"name": "read_file", "arguments": '{"id":"f-1"}'}]),
            None,
        )
        assert d.verdict == "block"


# ── C1/C2: a valid deny pattern still works; benign input passes ────


class TestDenyPatternsStillWork:
    def test_tool_arg_obfuscation_is_caught(self) -> None:
        # Fullwidth "password" inside arguments must still match.
        obf = "\uff50\uff41\uff53\uff53\uff57\uff4f\uff52\uff44"
        d = evaluate_output_policies(
            [_rule("deny_tool_call", {"argument_patterns": ["password"]})],
            _out_ctx(tool_calls=[{"name": "http_post", "arguments": f'{{"k":"{obf}"}}'}]),
            None,
        )
        assert d.verdict == "block"

    def test_benign_tool_call_allows(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_tool_call", {"argument_patterns": ["password"]})],
            _out_ctx(tool_calls=[{"name": "http_post", "arguments": '{"k":"hello"}'}]),
            None,
        )
        assert d.verdict == "allow"

    def test_mcp_zero_width_target_is_caught(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_mcp_call", {"patterns": ["prod-db"]})],
            _out_ctx(mcp_targets=["prod\u200b-db/query"]),
            None,
        )
        assert d.verdict == "block"

    def test_mcp_benign_target_allows(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_mcp_call", {"patterns": ["prod-db"]})],
            _out_ctx(mcp_targets=["staging-db/query"]),
            None,
        )
        assert d.verdict == "allow"
