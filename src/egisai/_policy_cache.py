"""Thread-safe in-process cache of policy rules + per-agent state sets.

Every governed call reads from this cache. The refresher worker
updates it when the platform signals a change.

The cache holds three pieces of state in lockstep:

* ``_rules``                 — the org's active policy rules.
* ``_paused_agent_ids``     — UUIDs (lower-case) of agents an
                                operator has flipped into the
                                paused state from the dashboard.
* ``_ungoverned_agent_ids`` — UUIDs (lower-case) of agents whose
                                policy enforcement an operator
                                turned off (monitor-only mode):
                                their calls skip every policy
                                phase but keep being logged.

All are ETag-versioned by the same backend response so a single
``replace_*`` write is atomic from the gate's point of view: a
newly-paused (or newly-ungoverned) agent never lands
inconsistently against an out-of-date rule list, and vice versa.
"""

from __future__ import annotations

import threading

from egisai._backend import fetch_policies
from egisai.policy import PolicyRule

_lock = threading.RLock()
_etag: str | None = None
_rules: list[PolicyRule] = []
# Lower-case canonical UUID strings of paused agents. Stored as a
# frozenset so the gate's hot-path containment check is O(1) and
# the read snapshot is safely shareable across threads without
# defensive copying.
_paused_agent_ids: frozenset[str] = frozenset()
# Lower-case canonical UUID strings of ungoverned agents (operator
# turned policy enforcement off; monitoring stays on). Same
# frozenset rationale as the paused set.
_ungoverned_agent_ids: frozenset[str] = frozenset()
# ── MCP Servers add-on enforcement directives ────────────────────────
# Lower-case canonical UUID strings of MCP servers an operator has
# *stopped* from the dashboard. The MCP gate refuses every inbound
# ``tools/call`` against one of these before the tool runs — the
# inbound twin of ``_paused_agent_ids``.
_paused_mcp_server_ids: frozenset[str] = frozenset()
# Lower-case canonical UUID strings of MCP servers an operator opted
# out of governance ("Stop governing"). The MCP gate lets their inbound
# ``tools/call`` flow untouched — no policy phase, no sanitization —
# while still emitting the audit event. The inbound twin of
# ``_ungoverned_agent_ids``.
_ungoverned_mcp_server_ids: frozenset[str] = frozenset()
# ``"<mcp_server_id>:<tool_name>"`` keys (server id lower-case) of tools
# an operator *disapproved*. The MCP gate refuses an inbound call to any
# listed tool. Scoped per server so the same tool name on two servers is
# governed independently.
_blocked_mcp_tools: frozenset[str] = frozenset()
# True once this process has completed *any* successful policy sync
# from the control plane — including one that returned zero rules
# (a healthy org with no policies) and a 304 (nothing changed since a
# prior successful load). It NEVER flips back to False on a later
# failed refresh: a transient outage after a good load leaves the
# last-known-good rules in place, so we are still "known-good". Used
# by ``_evaluator`` to tell "healthy org, zero policies" (allow) apart
# from "never reached Egis" (which the ``on_outage="block"`` posture
# refuses). Only ``clear()`` resets it.
_synced_ok: bool = False


# Canonical phase vocabulary (0.32.0): call-relative names that
# read correctly for every governed surface — model calls, tool
# calls, MCP calls, gateway traffic.
_VALID_PHASES = ("request", "response", "both")

# Wire compat: backends older than the vocabulary rename still ship
# the model-centric spellings. Normalize on parse so the engine only
# ever sees the canonical names.
_PHASE_ALIASES = {
    "pre_model": "request",
    "post_model": "response",
}

# Surfaces a rule can be scoped to via ``applies_to``. Unknown
# entries are dropped on parse (a future backend may ship surfaces
# this SDK version doesn't know; ignoring them means the rule stays
# active on the surfaces we DO understand — over-application, the
# safe direction).
_VALID_SURFACES = ("model", "tool", "mcp")


def _parse_semantic_patterns(raw: object) -> tuple[dict[str, str], ...]:
    if not isinstance(raw, list):
        return ()
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        text = str(item.get("text") or "").strip()
        if kind in ("detect", "exclude") and text:
            out.append({"kind": kind, "text": text})
    return tuple(out)


def _parse_rule_version(raw: object) -> int | None:
    """Positive int from the wire; anything else → None (flag off)."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int) and raw >= 1:
        return raw
    if isinstance(raw, str) and raw.isdigit():
        n = int(raw)
        return n if n >= 1 else None
    return None


def _to_rule(d: dict) -> PolicyRule:
    """Wire-shape → ``PolicyRule`` dataclass.

    ``agent_ids`` defaults to an empty tuple ("applies to all").
    ``phase`` defaults to ``"both"`` so older platform responses
    (which don't carry the field) keep their previous Behavior:
    each rule fires on whichever side its type supports. Legacy
    phase spellings (``pre_model`` / ``post_model``) are accepted
    and normalized to the call-relative vocabulary.
    Both ``"type"`` and the legacy ``"kind"`` field are accepted.
    """
    raw_ids = d.get("agent_ids")
    if raw_ids is None:
        agent_ids: tuple[str, ...] = ()
    else:
        agent_ids = tuple(
            str(x).strip().lower() for x in raw_ids if x
        )
    # MCP Servers add-on scope. ``None`` / missing ⇒ empty tuple
    # ("not targeted at a specific MCP server"). Older backends that
    # don't ship the field leave this empty, which is the safe
    # default for every existing org.
    raw_mcp_ids = d.get("mcp_server_ids")
    if raw_mcp_ids is None:
        mcp_server_ids: tuple[str, ...] = ()
    else:
        mcp_server_ids = tuple(
            str(x).strip().lower() for x in raw_mcp_ids if x
        )
    # Human targeting (platform 0195). Parsed so a rule carrying it is
    # *recognisable*, not enforceable — see ``_scope_filter`` in
    # ``_evaluator``, which drops such a rule before evaluation.
    raw_person_emails = d.get("person_emails")
    person_emails: tuple[str, ...] = ()
    if raw_person_emails is not None:
        person_emails = tuple(
            str(x).strip().lower() for x in raw_person_emails if x
        )
    raw_people_group_ids = d.get("people_group_ids")
    people_group_ids: tuple[str, ...] = ()
    if raw_people_group_ids is not None:
        people_group_ids = tuple(
            str(x).strip().lower() for x in raw_people_group_ids if x
        )
    raw_id = d.get("id")
    rule_id: str | None = (
        None if raw_id is None or raw_id == "" else str(raw_id)
    )
    raw_phase = str(d.get("phase") or "")
    raw_phase = _PHASE_ALIASES.get(raw_phase, raw_phase)
    phase = raw_phase if raw_phase in _VALID_PHASES else "both"
    # Surface scoping. Missing / empty ⇒ empty tuple ("all
    # surfaces") — the legacy behavior for every rule that predates
    # ``applies_to``.
    raw_surfaces = d.get("applies_to")
    if raw_surfaces is None:
        applies_to: tuple[str, ...] = ()
    else:
        applies_to = tuple(
            s for s in (str(x).strip() for x in raw_surfaces)
            if s in _VALID_SURFACES
        )
    return PolicyRule(
        id=rule_id,
        name=d.get("name", ""),
        type=d.get("type") or d.get("kind") or "",
        tenant=d.get("tenant"),
        config=dict(d.get("config") or {}),
        agent_ids=agent_ids,
        phase=phase,
        applies_to=applies_to,
        mcp_server_ids=mcp_server_ids,
        person_emails=person_emails,
        people_group_ids=people_group_ids,
        target_scoped=bool(d.get("target_scoped", False)),
        semantic_patterns=_parse_semantic_patterns(d.get("semantic_patterns")),
        version=_parse_rule_version(d.get("version")),
    )


def get_rules() -> list[PolicyRule]:
    """Read-only snapshot — returns a copy of the cached list."""
    with _lock:
        return list(_rules)


def get_etag() -> str | None:
    with _lock:
        return _etag


def has_synced() -> bool:
    """True once any policy sync from the control plane has succeeded.

    See ``_synced_ok``. Read by ``_evaluator`` to decide whether an
    empty rule set means "healthy org with no policies" (allow) or
    "never reached Egis" (honour ``on_outage``).
    """
    with _lock:
        return _synced_ok


def mark_synced() -> None:
    """Record that a control-plane policy sync has succeeded."""
    global _synced_ok
    with _lock:
        _synced_ok = True


def get_paused_agent_ids() -> frozenset[str]:
    """Snapshot of the operator-paused agent ID set.

    Returns a ``frozenset`` so the gate (``_evaluator``) can
    perform O(1) containment without copying. The cache stores
    the same frozenset under the lock; readers see whatever was
    most recently published by ``replace_*``. No defensive copy
    is needed because frozensets are immutable.
    """
    with _lock:
        return _paused_agent_ids


def get_ungoverned_agent_ids() -> frozenset[str]:
    """Snapshot of the operator-ungoverned agent ID set.

    Agents in this set have policy enforcement turned off from
    the dashboard: the gate skips every policy phase for their
    calls (traffic flows to the model untouched) while event
    logging stays on. Same frozenset contract as
    :func:`get_paused_agent_ids`.
    """
    with _lock:
        return _ungoverned_agent_ids


def get_paused_mcp_server_ids() -> frozenset[str]:
    """Snapshot of the operator-stopped MCP-server ID set.

    The MCP server gate refuses every inbound ``tools/call`` against a
    server in this set. Same frozenset/O(1)-containment contract as
    :func:`get_paused_agent_ids`.
    """
    with _lock:
        return _paused_mcp_server_ids


def get_ungoverned_mcp_server_ids() -> frozenset[str]:
    """Snapshot of the operator-ungoverned MCP-server ID set.

    Servers in this set have policy enforcement turned off from the
    dashboard: the MCP gate skips every policy phase for their inbound
    tool calls (traffic flows to the tool untouched) while event
    logging stays on. The inbound twin of
    :func:`get_ungoverned_agent_ids`.
    """
    with _lock:
        return _ungoverned_mcp_server_ids


def get_blocked_mcp_tools() -> frozenset[str]:
    """Snapshot of disapproved ``"<server_id>:<tool_name>"`` keys.

    The MCP gate refuses an inbound call to any listed tool. Same
    frozenset contract as the other state snapshots.
    """
    with _lock:
        return _blocked_mcp_tools


def replace_rules(
    new_etag: str | None,
    raw_rules: list[dict],
    paused_agent_ids: list[str] | None = None,
    ungoverned_agent_ids: list[str] | None = None,
    paused_mcp_server_ids: list[str] | None = None,
    ungoverned_mcp_server_ids: list[str] | None = None,
    blocked_mcp_tools: list[str] | None = None,
) -> int:
    """Replace the cache atomically. Returns the new rule count.

    ``paused_agent_ids`` / ``ungoverned_agent_ids`` land in
    lockstep with the new rule list. ``None`` (the default)
    preserves the existing set — the wire-side contract is "if
    the backend didn't ship the field, leave the cache alone" so
    older backends that pre-date each rollout never accidentally
    clear an active pause (or re-govern an opted-out agent
    mid-session in a surprising way).

    An empty list explicitly clears the corresponding set (the
    backend said "no agents are in this state" — believe it).
    """
    with _lock:
        global _etag, _rules, _paused_agent_ids, _ungoverned_agent_ids
        global _paused_mcp_server_ids, _ungoverned_mcp_server_ids
        global _blocked_mcp_tools
        _etag = new_etag
        _rules = [_to_rule(r) for r in raw_rules]
        if paused_agent_ids is not None:
            _paused_agent_ids = frozenset(
                str(a).strip().lower() for a in paused_agent_ids if a
            )
        if ungoverned_agent_ids is not None:
            _ungoverned_agent_ids = frozenset(
                str(a).strip().lower() for a in ungoverned_agent_ids if a
            )
        if paused_mcp_server_ids is not None:
            _paused_mcp_server_ids = frozenset(
                str(a).strip().lower() for a in paused_mcp_server_ids if a
            )
        if ungoverned_mcp_server_ids is not None:
            _ungoverned_mcp_server_ids = frozenset(
                str(a).strip().lower() for a in ungoverned_mcp_server_ids if a
            )
        if blocked_mcp_tools is not None:
            # Server id is lower-cased; the tool-name half is left as-is
            # (tool names are case-sensitive on the wire).
            _blocked_mcp_tools = frozenset(
                str(a).strip() for a in blocked_mcp_tools if a
            )
        count = len(_rules)
        rules_snapshot = list(_rules)
    # Outside the lock: let the limits module start/stop its usage-
    # sync worker based on whether any ``rate_limit`` / ``budget_limit``
    # rule is now active. Best-effort — a failure here must never
    # poison the cache write.
    try:
        from egisai.policy import limits

        limits.notify_rules(rules_snapshot)
    except Exception:  # noqa: BLE001
        pass
    # Same contract for operator-defined PII patterns: compile them
    # once per policy change so they are already in place when a
    # decision asks for them by id. See ``_pii_custom.notify_rules``.
    try:
        from egisai.policy import _pii_custom

        _pii_custom.notify_rules(rules_snapshot)
    except Exception:  # noqa: BLE001
        pass
    # And the same contract for everything else the gate used to rebuild
    # per call: compiled operator regexes, PII entity sets, the judge
    # question plan, and the env-derived knobs. Pure precomputation — a
    # failure here leaves the per-call path in place.
    try:
        from egisai.policy import _snapshot

        _snapshot.notify_rules(rules_snapshot)
    except Exception:  # noqa: BLE001
        pass
    return count


def refresh_now() -> bool:
    """Hit the platform once. Returns ``True`` iff the cache was updated."""
    current_etag = get_etag()
    (
        new_etag,
        rules,
        paused,
        ungoverned,
        paused_mcp,
        ungoverned_mcp,
        blocked_tools,
        custom_hosts,
    ) = fetch_policies(etag=current_etag)
    # The HTTP call returned without raising — whether it shipped a new
    # rule list, zero rules, or a 304. Either way we have now heard from
    # the control plane, so mark the process as synced (fail-closed
    # posture stops firing from here on).
    mark_synced()
    if rules is None:
        # 304 — nothing changed since ``current_etag``. The rule
        # list AND both agent-state sets stay as-is, in lockstep
        # with the same ETag. The audited custom-host set is part of
        # that unchanged snapshot too, so leave it alone.
        return False
    replace_rules(
        new_etag,
        rules,
        paused_agent_ids=paused,
        ungoverned_agent_ids=ungoverned,
        paused_mcp_server_ids=paused_mcp,
        ungoverned_mcp_server_ids=ungoverned_mcp,
        blocked_mcp_tools=blocked_tools,
    )
    # Push the org's custom (self-hosted) model hosts to the HTTP
    # fallback patch so a raw call to a private model host is audited.
    # Audit-only and not part of the gate's lockstep state, so it lives
    # outside ``replace_rules`` (which many tests drive directly).
    # Best-effort — a failure here must never poison the cache write.
    try:
        from egisai._patches.http import set_custom_model_hosts

        set_custom_model_hosts(custom_hosts)
    except Exception:  # noqa: BLE001
        pass
    return True


def clear() -> None:
    with _lock:
        global _etag, _rules, _paused_agent_ids, _ungoverned_agent_ids
        global _paused_mcp_server_ids, _ungoverned_mcp_server_ids
        global _blocked_mcp_tools, _synced_ok
        _etag = None
        _rules = []
        _paused_agent_ids = frozenset()
        _ungoverned_agent_ids = frozenset()
        _paused_mcp_server_ids = frozenset()
        _ungoverned_mcp_server_ids = frozenset()
        _blocked_mcp_tools = frozenset()
        _synced_ok = False
    # No rules ⇒ no limit rules ⇒ the usage-sync worker can stop.
    try:
        from egisai.policy import limits

        limits.notify_rules([])
    except Exception:  # noqa: BLE001
        pass
    # Drop the precomputed snapshot too: a cleared cache must not leave
    # compiled patterns or a judge plan for rules the gate no longer has.
    try:
        from egisai.policy import _snapshot

        _snapshot.clear()
    except Exception:  # noqa: BLE001
        pass
