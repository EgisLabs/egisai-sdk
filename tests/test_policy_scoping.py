"""SDK-side scope filtering: rules with non-empty ``agent_ids`` only
fire for the active agent.

Every test patches the cache directly (no backend) and inspects the
filtered list the evaluator computes via ``_scope_filter``.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator

import pytest

from egisai import _config, _context, _evaluator, _policy_cache
from egisai.policy import PolicyRule


@pytest.fixture(autouse=True)
def _clean_cache() -> Iterator[None]:
    _policy_cache.clear()
    yield
    _policy_cache.clear()


@pytest.fixture
def reset_ctx() -> Iterator[None]:
    """Each test gets a fresh contextvar copy so ``set_context`` calls
    don't leak across tests (frozen ContextVars persist process-wide
    otherwise)."""
    ctx = contextvars.copy_context()

    def _run(test):
        ctx.run(test)

    saved_ctx = _context._ctx.get()
    try:
        yield
    finally:
        _context._ctx.set(saved_ctx)


def _seed_rules(*rules: PolicyRule) -> None:
    """Helper: load arbitrary ``PolicyRule`` objects into the cache."""
    _policy_cache._lock.acquire()
    try:
        _policy_cache._etag = "test"
        _policy_cache._rules = list(rules)
    finally:
        _policy_cache._lock.release()


def test_to_rule_parses_agent_ids_and_normalises_case() -> None:
    rule = _policy_cache._to_rule(
        {
            "id": 1,
            "name": "scoped",
            "type": "deny_regex",
            "tenant": None,
            "config": {},
            "agent_ids": [
                "AABBCC11-1111-2222-3333-444455556666",
                "ZZZZ",  # bogus but normalised — never matched
            ],
        }
    )
    assert rule.agent_ids == (
        "aabbcc11-1111-2222-3333-444455556666",
        "zzzz",
    )


def test_to_rule_default_agent_ids_is_empty_tuple() -> None:
    rule = _policy_cache._to_rule(
        {
            "id": 1,
            "name": "unscoped",
            "type": "deny_regex",
            "tenant": None,
            "config": {},
        }
    )
    assert rule.agent_ids == ()


def test_to_rule_id_accepts_uuid_string_and_legacy_int() -> None:
    """The platform may ship ``policies.id`` either as a small
    integer (legacy wire shape) or as a UUID string. The SDK
    parser normalises both wire shapes to ``str`` so the SDK
    works against either flavour of platform without code edits."""

    new_shape = _policy_cache._to_rule(
        {
            "id": "5eeeadd5-1735-4b86-9234-3d2590923314",
            "name": "uuid-policy",
            "type": "deny_regex",
            "tenant": None,
            "config": {},
        }
    )
    assert new_shape.id == "5eeeadd5-1735-4b86-9234-3d2590923314"

    legacy = _policy_cache._to_rule(
        {
            "id": 12,
            "name": "int-policy",
            "type": "deny_regex",
            "tenant": None,
            "config": {},
        }
    )
    assert legacy.id == "12"

    missing = _policy_cache._to_rule(
        {
            "name": "no-id-policy",
            "type": "deny_regex",
            "tenant": None,
            "config": {},
        }
    )
    assert missing.id is None


def test_scope_filter_keeps_unscoped_rules_for_any_agent() -> None:
    rule = PolicyRule(
        id=1, name="open", type="deny_regex", tenant=None, config={}
    )
    assert _evaluator._scope_filter([rule], agent_id="anything") == [rule]
    assert _evaluator._scope_filter([rule], agent_id="") == [rule]


def test_scope_filter_drops_targeted_rule_for_other_agent() -> None:
    rule = PolicyRule(
        id=1,
        name="scoped",
        type="deny_regex",
        tenant=None,
        config={},
        agent_ids=("11111111-1111-1111-1111-111111111111",),
    )
    assert (
        _evaluator._scope_filter(
            [rule], agent_id="22222222-2222-2222-2222-222222222222"
        )
        == []
    )


def test_scope_filter_keeps_targeted_rule_for_listed_agent() -> None:
    rule = PolicyRule(
        id=1,
        name="scoped",
        type="deny_regex",
        tenant=None,
        config={},
        agent_ids=(
            "11111111-1111-1111-1111-111111111111",
            "22222222-2222-2222-2222-222222222222",
        ),
    )
    assert _evaluator._scope_filter(
        [rule], agent_id="22222222-2222-2222-2222-222222222222"
    ) == [rule]


def test_scope_filter_with_no_active_agent_drops_targeted() -> None:
    """When ``set_context`` hasn't fired and the API key isn't bound
    to an agent, the safer default for an explicitly-scoped rule is
    NOT to enforce — operators choose targeting deliberately."""
    rule = PolicyRule(
        id=1,
        name="scoped",
        type="deny_regex",
        tenant=None,
        config={},
        agent_ids=("11111111-1111-1111-1111-111111111111",),
    )
    assert _evaluator._scope_filter([rule], agent_id="") == []


def test_active_agent_id_prefers_context_over_config() -> None:
    cfg = _config.EgisaiConfig(
        api_key="x",
        app="test",
        env="dev",
        agent_id="cfg-agent-id",
    )
    _config.set_config(cfg)
    try:
        _context.set_context(agent_id="ctx-agent-id")
        assert _evaluator._active_agent_id() == "ctx-agent-id"
    finally:
        _config._CONFIG = None
        # Reset the contextvar so we don't leak into other tests.
        _context._ctx.set(_context.EgisaiContext())


def test_active_agent_id_falls_back_to_config() -> None:
    cfg = _config.EgisaiConfig(
        api_key="x",
        app="test",
        env="dev",
        agent_id="config-agent-id",
    )
    _config.set_config(cfg)
    try:
        # Make sure no context is set first.
        _context._ctx.set(_context.EgisaiContext())
        assert _evaluator._active_agent_id() == "config-agent-id"
    finally:
        _config._CONFIG = None


# ── Human targeting never runs locally ──────────────────────────────
#
# The platform serves person-scoped rules server-side only. These pin the
# SDK's half of that contract: if one ever arrives anyway (an older
# platform, a hand-rolled payload), the local evaluator refuses it rather
# than applying one person's rule to every caller in the process.


def _rule(**over) -> PolicyRule:
    base = dict(
        id="r1",
        name="rule",
        type="pii_scan",
        tenant=None,
        config={"types": ["ssn"]},
        agent_ids=(),
        phase="request",
    )
    base.update(over)
    return PolicyRule(**base)


def test_scope_filter_drops_a_person_targeted_rule() -> None:
    rule = _rule(person_emails=("dana@acme.test",))
    assert _evaluator._scope_filter([rule], agent_id="any") == []
    assert _evaluator._scope_filter([rule], agent_id="") == []


def test_scope_filter_drops_a_group_targeted_rule() -> None:
    rule = _rule(people_group_ids=("8e0c…",))
    assert _evaluator._scope_filter([rule], agent_id="any") == []


def test_scope_filter_drops_an_emptied_narrowed_rule() -> None:
    """A rule that lost every target matches nobody — it must not fall
    through to 'no agent_ids ⇒ applies to all'."""
    rule = _rule(target_scoped=True)
    assert _evaluator._scope_filter([rule], agent_id="any") == []


def test_scope_filter_keeps_an_untargeted_rule() -> None:
    """Unchanged behaviour: every pre-0195 rule still applies."""
    rule = _rule()
    assert _evaluator._scope_filter([rule], agent_id="any") == [rule]


def test_scope_filter_keeps_an_agent_targeted_rule_for_its_agent() -> None:
    rule = _rule(agent_ids=("agent-1",), target_scoped=True)
    assert _evaluator._scope_filter([rule], agent_id="agent-1") == [rule]
    assert _evaluator._scope_filter([rule], agent_id="agent-2") == []


def test_wire_parse_reads_person_fields_and_target_scoped() -> None:
    rule = _policy_cache._to_rule(
        {
            "id": "r1",
            "name": "n",
            "type": "pii_scan",
            "config": {},
            "person_emails": ["Dana@Acme.test"],
            "people_group_ids": ["G1"],
            "target_scoped": True,
        }
    )
    assert rule.person_emails == ("dana@acme.test",)
    assert rule.people_group_ids == ("g1",)
    assert rule.target_scoped is True


def test_wire_parse_defaults_are_empty_and_unscoped() -> None:
    rule = _policy_cache._to_rule(
        {"id": "r1", "name": "n", "type": "pii_scan", "config": {}}
    )
    assert rule.person_emails == ()
    assert rule.people_group_ids == ()
    assert rule.target_scoped is False


# ── The MCP gate, server-parity ─────────────────────────────────────
#
# The server-side MCP proxy now applies the MCP-server axis. These pin
# the SDK's half of that contract, including the one case where the two
# could disagree and silently widen a rule: a rule narrowed, then emptied.


def _mcp_rule(**over) -> PolicyRule:
    base = dict(
        id="r1",
        name="rule",
        type="deny_mcp_call",
        tenant=None,
        config={"denied_resources": ["secrets"]},
    )
    base.update(over)
    return PolicyRule(**base)


def _mcp_keeps(rule: PolicyRule, server_id: str | None) -> bool:
    from egisai._patches import mcp_server

    return bool(mcp_server._scope_rules([rule], server_id))


def test_mcp_rule_applies_to_its_server_only() -> None:
    rule = _mcp_rule(mcp_server_ids=("s1",), target_scoped=True)
    assert _mcp_keeps(rule, "s1")
    assert not _mcp_keeps(rule, "s2")


def test_mcp_rule_is_skipped_when_the_server_is_unknown() -> None:
    rule = _mcp_rule(mcp_server_ids=("s1",), target_scoped=True)
    assert not _mcp_keeps(rule, None)
    assert not _mcp_keeps(rule, "")


def test_an_agent_only_rule_does_not_fire_on_the_mcp_side() -> None:
    rule = _mcp_rule(agent_ids=("a1",), target_scoped=True)
    assert not _mcp_keeps(rule, "s1")


def test_an_org_wide_rule_fires_on_every_server() -> None:
    rule = _mcp_rule()
    assert _mcp_keeps(rule, "s1")
    assert _mcp_keeps(rule, None)


def test_an_emptied_narrowed_rule_matches_no_server() -> None:
    """The widening guard, MCP edition: narrowed then emptied ⇒ nobody."""
    rule = _mcp_rule(target_scoped=True)
    assert not _mcp_keeps(rule, "s1")
    assert not _mcp_keeps(rule, None)
