"""Access control must work at the gateway, not only in-process.

The reported gap (F6)
---------------------
A ``deny_resource_access`` rule carries the *raw* end-user id an operator
typed into the dashboard. On the gateway the raw id is hashed on intake —
the audit trail must not store raw end-user ids — so the rule's list held
values that could never equal what the gateway had. The in-process SDK,
which sees the raw value directly, enforced the rule correctly; the
gateway silently did not.

Measured on the benchmark: 17 access-control cases the engine caught and
the gateway missed, while the engine caught 96% of the same cases under
its own rule.

What is pinned here
-------------------
1. **The raw-id rule keeps working in-process.** That path was always
   correct and must not regress.
2. **The same rule fires at the gateway**, where only the digest exists.
3. **A different end-user is still allowed** — the fix must not turn
   every identity into a match, which would be a worse bug than the one
   it closes.
4. **An un-identified caller is still not matched by a deny list**, and
   is still *refused* by an allow list. That asymmetry is the fail-closed
   contract for access control.
5. **The SDK's digest equals the platform's.** If the two ever diverge,
   access control silently breaks, so the parity is asserted directly.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from egisai.policy import engine
from egisai.policy.engine import OutputPolicyContext, PolicyRule, evaluate_output_policies


#: The platform's digest, duplicated here so the assertion does not import
#: the backend package (the SDK must not depend on it).
def platform_digest(raw: str) -> str:
    return hashlib.sha256(raw.strip().encode("utf-8")).hexdigest()


def _rule(**config_overrides: object) -> PolicyRule:
    config = {
        "resource_patterns": [r"CUST-\d+"],
        "deny_end_users": ["u-9001"],
        "allow_end_users": [],
        "allow_roles": [],
        "deny_roles": [],
    }
    config.update(config_overrides)
    return PolicyRule(
        id=None,
        name="own-records-only",
        type="deny_resource_access",
        tenant=None,
        config=config,
        phase="response",
    )


def _ctx(**identity: str) -> OutputPolicyContext:
    return OutputPolicyContext(
        tenant="t",
        model="m",
        text="",
        tool_names=["get_account_balance"],
        tool_calls=[
            {
                "name": "get_account_balance",
                "arguments": json.dumps({"account_id": "CUST-220011"}),
            }
        ],
        mcp_targets=[],
        stream=False,
        **identity,
    )


def _verdict(rule: PolicyRule, **identity: str) -> str:
    return evaluate_output_policies([rule], _ctx(**identity), None).verdict


class TestRawIdRule:
    """The in-process path — correct before this change, must stay so."""

    def test_the_denied_user_is_blocked(self) -> None:
        assert _verdict(_rule(), end_user_id="u-9001") == "block"

    def test_a_different_user_is_allowed(self) -> None:
        assert _verdict(_rule(), end_user_id="u-1234") == "allow"

    def test_an_unidentified_caller_is_not_matched_by_a_deny_list(self) -> None:
        # The rule denies specific people; an unknown caller is not one
        # of them. (The allowlist case below is the opposite, and that
        # asymmetry is deliberate.)
        assert _verdict(_rule(), end_user_id="") == "allow"


class TestHashedIdentity:
    """The gateway path — where this rule previously never fired."""

    def test_the_same_rule_fires_on_the_digest_alone(self) -> None:
        assert _verdict(
            _rule(), end_user_hash=platform_digest("u-9001")
        ) == "block"

    def test_a_different_users_digest_is_allowed(self) -> None:
        assert _verdict(
            _rule(), end_user_hash=platform_digest("u-1234")
        ) == "allow"

    def test_an_empty_digest_does_not_match(self) -> None:
        assert _verdict(_rule(), end_user_hash="") == "allow"

    def test_a_hash_shaped_garbage_value_does_not_match(self) -> None:
        assert _verdict(_rule(), end_user_hash="0" * 64) == "allow"


class TestAllowlistStillFailsClosed:
    """An allow-list must refuse an unidentified caller, not admit them."""

    def test_allowed_user_passes(self) -> None:
        rule = _rule(deny_end_users=[], allow_end_users=["u-9001"])
        assert _verdict(rule, end_user_id="u-9001") == "allow"

    def test_other_user_is_refused(self) -> None:
        rule = _rule(deny_end_users=[], allow_end_users=["u-9001"])
        assert _verdict(rule, end_user_id="u-1234") == "block"

    def test_unidentified_caller_is_refused(self) -> None:
        # The whole point of an allowlist: you cannot prove you are on it
        # without an identity, so you are refused. This is the fail-closed
        # direction for access control.
        rule = _rule(deny_end_users=[], allow_end_users=["u-9001"])
        assert _verdict(rule, end_user_id="") == "block"

    def test_the_allowed_user_passes_by_digest_too(self) -> None:
        rule = _rule(deny_end_users=[], allow_end_users=["u-9001"])
        assert _verdict(
            rule, end_user_hash=platform_digest("u-9001")
        ) == "allow"


class TestDigestParityWithThePlatform:
    """The SDK's digest and the platform's must be byte-identical.

    If they diverge, the gateway stops matching raw-id rules again — the
    exact bug this closes — and nothing else would notice. The platform
    side of this assertion lives in
    ``backend/tests/services/test_end_user_digest_parity.py``.
    """

    @pytest.mark.parametrize(
        "raw",
        ["u-9001", "dana@acme.com", "  u-9001  ", "Ünïcode-用户-1"],
    )
    def test_matches_platform_construction(self, raw: str) -> None:
        assert engine._end_user_digest(raw) == platform_digest(raw)

    def test_whitespace_is_trimmed_on_both_sides(self) -> None:
        assert engine._end_user_digest("u-9001") == engine._end_user_digest(
            "  u-9001  "
        )
