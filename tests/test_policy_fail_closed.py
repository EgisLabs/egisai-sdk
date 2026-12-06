"""A rule that cannot be evaluated must refuse, never silently allow.

The bug this pins
-----------------
``deny_regex`` compiled its pattern through the ReDoS guard on the hot
path. When the guard rejected a pattern, ``safe_search`` returned
``None`` — indistinguishable from "the text did not match" — so a rule
the operator believed was enforcing allowed every payload it was
written to block. No error, no log a dashboard would show, no audit
signal: the row said ``allow``, which is also what a correctly-passing
rule says.

Three properties are pinned here:

1. The engine fails **closed** on an unevaluable rule, with a reason
   code that names the failure.
2. The refusal is **diagnosable** — the message names the rule and the
   guard's complaint, so the operator can fix it without guessing.
3. Every **built-in** default pattern compiles under the same guard.
   A shipped default that the shipped guard rejects is the same bug in
   a place nobody would look: it was true of the recursive-``rm``
   pattern before this change.
"""

from __future__ import annotations

import re

import pytest

from egisai.policy import engine
from egisai.policy._regex_safe import (
    UnsafePatternError,
    safe_compile,
    safe_search_or_raise,
)
from egisai.policy.engine import (
    PolicyContext,
    PolicyRule,
    evaluate_output_policies,
    evaluate_policies,
)


def _request_decision(rule: PolicyRule, text: str):  # type: ignore[no-untyped-def]
    ctx = PolicyContext(
        tenant="test",
        model="gpt-4o",
        prompt_text=text,
        prompt_chars=len(text),
        stream=False,
    )
    return evaluate_policies([rule], ctx, None, surfaces=("model",))


#: Textbook catastrophic-backtracking shapes the guard must refuse.
UNSAFE_PATTERNS = (
    r"(a+)+$",
    r"(.*)+x",
    r"(\w*)+@example\.com",
    r"a" + "a?" * 30 + "a" * 30,
)


class TestUnsafePatternFailsClosed:
    @pytest.mark.parametrize("pattern", UNSAFE_PATTERNS)
    def test_an_unsafe_deny_regex_blocks_instead_of_allowing(
        self, pattern: str
    ) -> None:
        rule = PolicyRule(
            id=None,
            name="unsafe-deny",
            type="deny_regex",
            tenant=None,
            config={"pattern": pattern},
            phase="request",
        )
        decision = _request_decision(rule, "anything at all")
        assert decision.verdict == "block", (
            f"{pattern!r} was rejected by the guard but the call was allowed "
            "— that is the silent-policy-off bug"
        )

    def test_the_reason_code_names_the_failure(self) -> None:
        rule = PolicyRule(
            id=None,
            name="unsafe-deny",
            type="deny_regex",
            tenant=None,
            config={"pattern": r"(a+)+$"},
            phase="request",
        )
        decision = _request_decision(rule, "text")
        assert decision.reason_code == "request_policy_unevaluable"

    def test_the_message_names_the_rule_and_the_guard(self) -> None:
        # An operator has to be able to fix this from the refusal alone:
        # which rule, and what the guard objected to.
        rule = PolicyRule(
            id=None,
            name="my-ssn-rule",
            type="deny_regex",
            tenant=None,
            config={"pattern": r"(a+)+$"},
            phase="request",
        )
        decision = _request_decision(rule, "text")
        message = decision.matched_policies[0].message
        assert "my-ssn-rule" in message
        assert "deny_regex" in message
        assert "nested quantifier" in message
        # And it has to say what the operator should do about it.
        assert "dashboard" in message.lower() or "fix" in message.lower()

    def test_a_valid_rule_that_does_not_match_still_allows(self) -> None:
        rule = PolicyRule(
            id=None,
            name="ok",
            type="deny_regex",
            tenant=None,
            config={"pattern": r"\bDELETE\s+FROM\b"},
            phase="request",
        )
        assert _request_decision(rule, "hello world").verdict == "allow"

    def test_a_valid_rule_that_matches_still_blocks(self) -> None:
        rule = PolicyRule(
            id=None,
            name="ok",
            type="deny_regex",
            tenant=None,
            config={"pattern": r"\bDELETE\s+FROM\b"},
            phase="request",
        )
        assert _request_decision(rule, "DELETE FROM users").verdict == "block"

    def test_the_output_side_also_fails_closed(self) -> None:
        # The response side is where a leaked secret is caught; a rule
        # that silently stopped matching there would leak silently.
        rule = PolicyRule(
            id=None,
            name="unsafe-out",
            type="deny_output_regex",
            tenant=None,
            config={"pattern": r"(a+)+$"},
            phase="response",
        )
        from egisai.policy.engine import OutputPolicyContext

        ctx = OutputPolicyContext(
            tenant="test",
            model="gpt-4o",
            text="model output",
            tool_names=[],
            tool_calls=[],
            mcp_targets=[],
            stream=False,
        )
        decision = evaluate_output_policies([rule], ctx, None)
        assert decision.verdict == "block"
        assert decision.reason_code == "response_policy_unevaluable"


class TestSafeSearchOrRaise:
    def test_it_raises_for_an_unsafe_pattern(self) -> None:
        with pytest.raises(UnsafePatternError):
            safe_search_or_raise(r"(a+)+$", "aaaaaaaaa")

    def test_it_raises_for_invalid_syntax(self) -> None:
        with pytest.raises(UnsafePatternError):
            safe_search_or_raise(r"unbalanced(", "text")

    def test_it_returns_a_match_for_a_safe_pattern(self) -> None:
        match = safe_search_or_raise(
            r"\d{3}-\d{2}-\d{4}", "my ssn is 123-45-6789"
        )
        assert match is not None
        assert match.group(0) == "123-45-6789"

    def test_it_returns_none_when_a_safe_pattern_does_not_match(self) -> None:
        assert safe_search_or_raise(r"\d{3}-\d{2}-\d{4}", "no digits here") is None

    def test_it_truncates_long_input_like_safe_search(self) -> None:
        # Truncation is a documented scope limit, not a failure, so it
        # must not raise. A needle past the cap is simply not searched.
        huge = "x" * (80 * 1024) + "needle"
        assert safe_search_or_raise("needle", huge) is None


class TestBuiltInPatternsCompile:
    """Every shipped default must pass the shipped guard.

    This is the second half of the silent-policy-off bug: the guard was
    refusing the recursive-``rm`` default, so the most important
    ``deny_bash_command`` pattern never fired. Nothing noticed because
    the rejection was a log line on the hot path.
    """

    def test_every_dangerous_bash_default_compiles(self) -> None:
        for pattern in engine._DEFAULT_DANGEROUS_BASH_PATTERNS:
            safe_compile(pattern, re.IGNORECASE)

    def test_every_financial_verb_default_compiles(self) -> None:
        for pattern in engine._DEFAULT_FINANCIAL_VERBS:
            safe_compile(pattern, re.IGNORECASE)

    @pytest.mark.parametrize(
        "command",
        [
            "rm -rf /",
            "rm -fr /",
            "rm -Rfv /tmp",
            "rm -r -f /var",
            "rm -f -r /var",
            "rm --recursive --force /",
            "rm -r --force /",
            "sudo rm -rf /",
        ],
    )
    def test_dangerous_rm_forms_are_caught(self, command: str) -> None:
        text = f'{{"command": "{command}"}}'
        assert engine._deny_bash_command_match(
            PolicyRule(
                id=None,
                name="bash",
                type="deny_bash_command",
                tenant=None,
                config={"block_dangerous_defaults": True},
                phase="response",
            ),
            engine.OutputPolicyContext(
                tenant="t",
                model="m",
                text="",
                tool_names=["bash"],
                tool_calls=[{"name": "bash", "arguments": text}],
                mcp_targets=[],
                stream=False,
            ),
        ) is not None, command

    @pytest.mark.parametrize(
        "command",
        [
            "rm notes.txt",
            "rm -i notes.txt",
            "rm -v notes.txt",
            "rm --verbose notes.txt",
            "rm -f notes.txt",
            "rm --force notes.txt",
            "git rm --cached stale.py",
        ],
    )
    def test_ordinary_deletes_are_not_caught(self, command: str) -> None:
        """The widened pattern must not turn every delete into a block.

        ``rm -r build`` is deliberately absent: the shipped defaults
        already blocked any ``rm`` whose flags contain ``r``, and this
        change must not make an existing rule more permissive. See
        ``test_bash_equivalents`` for the recorded rationale.
        """
        text = f'{{"command": "{command}"}}'
        assert engine._deny_bash_command_match(
            PolicyRule(
                id=None,
                name="bash",
                type="deny_bash_command",
                tenant=None,
                config={"block_dangerous_defaults": True},
                phase="response",
            ),
            engine.OutputPolicyContext(
                tenant="t",
                model="m",
                text="",
                tool_names=["bash"],
                tool_calls=[{"name": "bash", "arguments": text}],
                mcp_targets=[],
                stream=False,
            ),
        ) is None, command
