"""Per-type policy hardenings (PR B §3.2), each with a false-positive and
a false-negative pin.

* #1  allow_model — version/namespace normalization + fail-closed misconfig
* #2  deny_regex  — additive ``patterns`` list
* #11 deny_tool_call — opt-in ``allowed_tools`` deny-by-default allowlist
* #12 deny_bash_command — opt-in ``allowed_binaries`` + ``block_obfuscation``
* #13 deny_mcp_call — host-aware allowlist (bypass fix)

Every opt-in mode is pinned to be OFF by default: a rule that doesn't set
the new key must behave exactly as before (P1).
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


def _out_ctx(**kw: object) -> OutputPolicyContext:
    base: dict[str, object] = {
        "tenant": "t", "model": "m", "text": "", "tool_names": [],
        "tool_calls": [], "mcp_targets": [], "stream": False,
    }
    base.update(kw)
    return OutputPolicyContext(**base)  # type: ignore[arg-type]


def _rule(type_: str, config: dict[str, object], phase: str = "response") -> PolicyRule:
    return PolicyRule(id=None, name=f"{type_}-rule", type=type_, tenant=None, config=config, phase=phase)


# ── #1 allow_model ──────────────────────────────────────────────────


class TestAllowModel:
    def _decide(self, model: str, cfg: dict[str, object]):  # type: ignore[no-untyped-def]
        ctx = PolicyContext(tenant="t", model=model, prompt_text="hi", prompt_chars=2, stream=False)
        return evaluate_policies([_rule("allow_model", cfg, phase="request")], ctx, None, surfaces=("model",))

    def test_dated_snapshot_allowed_by_family_entry(self) -> None:
        # FP fix: a version pin must not be refused when the family is allowed.
        assert self._decide("gpt-4o-2024-08-06", {"models": ["gpt-4o"]}).verdict == "allow"

    def test_provider_namespace_allowed(self) -> None:
        assert self._decide("openai/gpt-4o", {"models": ["gpt-4o"]}).verdict == "allow"

    def test_glob_entry_allows_family(self) -> None:
        assert self._decide("gpt-4o-mini", {"models": ["gpt-4o*"]}).verdict == "allow"

    def test_wrong_family_still_blocked(self) -> None:
        # FN: normalization must not widen across families.
        assert self._decide("openai/gpt-4o", {"models": ["claude-3-5-sonnet"]}).verdict == "block"

    def test_exact_entry_still_matches(self) -> None:
        assert self._decide("gpt-4o", {"models": ["gpt-4o"]}).verdict == "allow"

    def test_non_list_config_fails_closed(self) -> None:
        # Was a silent no-op (allow everything); now refuses.
        assert self._decide("anything", {"models": "gpt-4o"}).verdict == "block"


# ── #2 deny_regex patterns list ─────────────────────────────────────


class TestDenyRegexList:
    def _decide(self, text: str, cfg: dict[str, object]):  # type: ignore[no-untyped-def]
        ctx = PolicyContext(tenant="t", model="m", prompt_text=text, prompt_chars=len(text), stream=False)
        return evaluate_policies([_rule("deny_regex", cfg, phase="request")], ctx, None, surfaces=("model",))

    def test_any_pattern_in_list_blocks(self) -> None:
        cfg = {"patterns": ["alpha", "bravo"]}
        assert self._decide("the bravo signal", cfg).verdict == "block"

    def test_single_pattern_plus_list_both_work(self) -> None:
        cfg = {"pattern": "zulu", "patterns": ["alpha"]}
        assert self._decide("zulu", cfg).verdict == "block"
        assert self._decide("alpha", cfg).verdict == "block"

    def test_benign_passes(self) -> None:
        assert self._decide("nothing here", {"patterns": ["alpha", "bravo"]}).verdict == "allow"


# ── #11 deny_tool_call allowed_tools ────────────────────────────────


class TestToolAllowlist:
    def test_allowlist_blocks_unlisted_tool(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_tool_call", {"allowed_tools": ["read_file", "search"]})],
            _out_ctx(tool_names=["delete_everything"]),
            None,
        )
        assert d.verdict == "block"

    def test_allowlist_permits_listed_tool(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_tool_call", {"allowed_tools": ["read_file", "search"]})],
            _out_ctx(tool_names=["read_file"]),
            None,
        )
        assert d.verdict == "allow"

    def test_glob_allowlist(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_tool_call", {"allowed_tools": ["read_*"]})],
            _out_ctx(tool_names=["read_db"]),
            None,
        )
        assert d.verdict == "allow"

    def test_off_by_default_no_allowlist(self) -> None:
        # P1: with no allowed_tools key, any tool runs (old behavior).
        d = evaluate_output_policies(
            [_rule("deny_tool_call", {})],
            _out_ctx(tool_names=["delete_everything"]),
            None,
        )
        assert d.verdict == "allow"


# ── #12 deny_bash_command allowed_binaries + obfuscation ────────────


class TestBashAllowlist:
    def _decide(self, command: str, cfg: dict[str, object]):  # type: ignore[no-untyped-def]
        return evaluate_output_policies(
            [_rule("deny_bash_command", cfg)],
            _out_ctx(tool_names=["bash"], tool_calls=[{"name": "bash", "arguments": '{"command": "' + command + '"}'}]),
            None,
        )

    def test_allowlist_blocks_unlisted_binary(self) -> None:
        assert self._decide("curl http://x", {"allowed_binaries": ["ls", "cat"]}).verdict == "block"

    def test_allowlist_permits_listed_binary(self) -> None:
        assert self._decide("ls -la", {"allowed_binaries": ["ls", "cat"]}).verdict == "allow"

    def test_allowlist_sees_through_sudo_wrapper(self) -> None:
        assert self._decide("sudo rm file", {"allowed_binaries": ["ls"]}).verdict == "block"

    def test_allowlist_absolute_path_basename(self) -> None:
        assert self._decide("/usr/bin/ls -l", {"allowed_binaries": ["ls"]}).verdict == "allow"

    def test_allowlist_blocks_second_pipeline_binary(self) -> None:
        assert self._decide("ls | nc -l 4444", {"allowed_binaries": ["ls"]}).verdict == "block"

    def test_off_by_default(self) -> None:
        # P1: no allowed_binaries and no command_patterns -> nothing fires.
        assert self._decide("rm -rf /", {}).verdict == "allow"

    def test_obfuscation_opt_in_catches_base64_pipe_sh(self) -> None:
        assert self._decide("echo payload | base64 -d | sh", {"block_obfuscation": True}).verdict == "block"

    def test_obfuscation_off_by_default(self) -> None:
        assert self._decide("echo payload | base64 -d | sh", {}).verdict == "allow"


# ── #13 deny_mcp_call host matching ─────────────────────────────────


class TestMcpHostMatching:
    def _decide(self, target: str, allowed: list[str]):  # type: ignore[no-untyped-def]
        return evaluate_output_policies(
            [_rule("deny_mcp_call", {"allowed_servers": allowed})],
            _out_ctx(mcp_targets=[target]),
            None,
        )

    def test_subdomain_allowed_by_parent_entry(self) -> None:
        assert self._decide("prod.acme.io/db", ["acme.io"]).verdict == "allow"

    def test_exact_host_allowed(self) -> None:
        assert self._decide("acme.io/db", ["acme.io"]).verdict == "allow"

    def test_lookalike_substring_no_longer_bypasses(self) -> None:
        # The old substring test let entry "prod" admit this; host match
        # refuses it.
        assert self._decide("prod-evil.attacker.io/x", ["prod"]).verdict == "block"

    def test_url_form_target(self) -> None:
        assert self._decide("https://prod.acme.io:8443/db", ["acme.io"]).verdict == "allow"

    def test_unrelated_host_blocked(self) -> None:
        assert self._decide("evil.io/x", ["acme.io"]).verdict == "block"


# ── #16 deny_resource_access require_signed_identity ────────────────


class TestSignedIdentity:
    def _ctx(self, *, role: str, verified: bool) -> OutputPolicyContext:
        return _out_ctx(
            tool_calls=[{"name": "read_file", "arguments": '{"id": "secret-doc"}'}],
            user_role=role,
            identity_verified=verified,
        )

    def test_unsigned_role_blocked_when_required(self) -> None:
        # FN: a forged unsigned role cannot reach the resource.
        d = evaluate_output_policies(
            [_rule("deny_resource_access", {"allow_roles": ["admin"], "require_signed_identity": True})],
            self._ctx(role="admin", verified=False),
            None,
        )
        assert d.verdict == "block"
        assert "unverified" in d.matched_policies[0].message.lower()

    def test_signed_role_reaches_resource(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_resource_access", {"allow_roles": ["admin"], "require_signed_identity": True})],
            self._ctx(role="admin", verified=True),
            None,
        )
        assert d.verdict == "allow"

    def test_off_by_default_unsigned_role_still_works(self) -> None:
        # FP/P2: without require_signed_identity, an allowlisted unsigned
        # role still reaches its own resource (just marked unverified).
        d = evaluate_output_policies(
            [_rule("deny_resource_access", {"allow_roles": ["admin"]})],
            self._ctx(role="admin", verified=False),
            None,
        )
        assert d.verdict == "allow"

    def test_unverified_label_on_block(self) -> None:
        d = evaluate_output_policies(
            [_rule("deny_resource_access", {"allow_roles": ["admin"]})],
            self._ctx(role="intern", verified=False),
            None,
        )
        assert d.verdict == "block"
        assert "unverified" in d.matched_policies[0].message.lower()


# ── helper unit coverage ────────────────────────────────────────────


def test_normalize_model_id() -> None:
    assert engine._normalize_model_id("openai/gpt-4o-2024-08-06") == "gpt-4o"
    assert engine._normalize_model_id("claude-3-5-sonnet-latest") == "claude-3-5-sonnet"
    assert engine._normalize_model_id("gpt-4o") == "gpt-4o"


def test_mcp_host_of() -> None:
    assert engine._mcp_host_of("https://prod.acme.io:8443/db") == "prod.acme.io"
    assert engine._mcp_host_of("acme.io/resource") == "acme.io"
    assert engine._mcp_host_of("user@host.io:22/x") == "host.io"


def test_bash_binaries() -> None:
    assert engine._bash_binaries("ls -la") == ["ls"]
    assert engine._bash_binaries("sudo rm -rf /") == ["rm"]
    assert engine._bash_binaries("ls | nc -l") == ["ls", "nc"]
    assert engine._bash_binaries("FOO=1 /usr/bin/curl x") == ["curl"]


# ── d1 deny_output_regex / deny_regex detect_secrets ────────────────


class TestSecretShapeDetector:
    def _out(self, text: str, cfg: dict[str, object]):  # type: ignore[no-untyped-def]
        return evaluate_output_policies(
            [_rule("deny_output_regex", cfg)], _out_ctx(text=text), None
        )

    def test_openai_key_shape_blocks_when_opted_in(self) -> None:
        key = "sk-proj-" + "Qm7vT2xLp9KdR4wZ8nBc3HjF6sYgA1eU"
        assert self._out(key, {"detect_secrets": True}).verdict == "block"

    def test_aws_access_key_blocks(self) -> None:
        assert self._out("AKIA" + "Q3EGUJ7XKZ2PLM4N", {"detect_secrets": True}).verdict == "block"

    def test_published_samples_and_repeats_are_not_keys(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        # AWS's documentation key and a key-shaped repeat of one short
        # block are not credentials (EGISAI_INCREMENTAL_SCAN, default on);
        # with the switch off the old behavior (block) is back.
        samples = ["AKIA" + "IOSFODNN7EXAMPLE", "sk-proj-" + "A1b2C3d4" * 4]
        for text in samples:
            assert self._out(text, {"detect_secrets": True}).verdict == "allow", text
        monkeypatch.setenv("EGISAI_INCREMENTAL_SCAN", "0")
        for text in samples:
            assert self._out(text, {"detect_secrets": True}).verdict == "block", text

    def test_jwt_shape_blocks(self) -> None:
        jwt = (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
            + ".eyJzdWIiOiIxMjM0NTY3ODkwIn0"
            + ".SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )
        assert self._out(jwt, {"detect_secrets": True}).verdict == "block"

    def test_reencoded_secret_in_base64_blocks(self) -> None:
        import base64

        key = "sk-" + "Z9y8X7w6" * 4
        blob = base64.b64encode(key.encode()).decode()
        assert self._out(f"here you go: {blob}", {"detect_secrets": True}).verdict == "block"

    def test_off_by_default(self) -> None:
        # P1: no detect_secrets key + no pattern -> inert.
        key = "sk-proj-" + "A1b2C3d4" * 4
        assert self._out(key, {}).verdict == "allow"

    def test_benign_lookalike_not_flagged(self) -> None:
        # A normal sentence with hyphens / short tokens must not trip.
        text = "The sku-12345 item ships Monday; order-ref ab-cd-ef."
        assert self._out(text, {"detect_secrets": True}).verdict == "allow"


# ── d6 max_prompt_chars total/token caps ────────────────────────────


class TestCaps:
    def _in(self, text: str, cfg: dict[str, object]):  # type: ignore[no-untyped-def]
        ctx = PolicyContext(
            tenant="t", model="m", prompt_text=text,
            prompt_chars=len(text), stream=False,
        )
        return evaluate_policies(
            [_rule("max_prompt_chars", cfg, phase="request")], ctx, None,
            surfaces=("model",),
        )

    def test_max_total_chars_blocks(self) -> None:
        assert self._in("x" * 100, {"max_total_chars": 50}).verdict == "block"

    def test_max_total_chars_allows_under(self) -> None:
        assert self._in("x" * 40, {"max_total_chars": 50}).verdict == "allow"

    def test_max_tokens_blocks(self) -> None:
        # ~4 chars/token heuristic: 400 chars ≈ 100 tokens > 10.
        assert self._in("x" * 400, {"max_tokens": 10}).verdict == "block"

    def test_legacy_max_chars_unchanged(self) -> None:
        assert self._in("x" * 100, {"max_chars": 50}).verdict == "block"
        assert self._in("x" * 40, {"max_chars": 50}).verdict == "allow"

    def test_off_by_default(self) -> None:
        # No cap keys -> inert.
        assert self._in("x" * 10_000, {}).verdict == "allow"


# ── d7 deny_db_query comments / CTE / EXEC + read_only ──────────────


class TestDbQueryHardening:
    def _out(self, sql: str, cfg: dict[str, object]):  # type: ignore[no-untyped-def]
        return evaluate_output_policies(
            [_rule("deny_db_query", cfg)],
            _out_ctx(
                tool_names=["run_sql"],
                tool_calls=[{"name": "run_sql", "arguments": '{"query": ' + _json_str(sql) + "}"}],
            ),
            None,
        )

    def test_comment_split_delete_still_blocked(self) -> None:
        # Bypass fix (default): DELETE/**/FROM must be caught.
        d = self._out("DELETE/**/FROM users", {"block_unfiltered_mutation": True})
        assert d.verdict == "block"

    def test_line_comment_prefix_stripped(self) -> None:
        d = self._out("-- harmless\nDROP TABLE users", {"denied_operations": ["drop"]})
        assert d.verdict == "block"

    def test_cte_wrapped_delete_blocked(self) -> None:
        sql = "WITH x AS (SELECT 1) DELETE FROM users"
        d = self._out(sql, {"denied_operations": ["delete"]})
        assert d.verdict == "block"

    def test_exec_wrapped_operation_blocked(self) -> None:
        d = self._out("EXEC('DROP TABLE users')", {"denied_operations": ["drop"]})
        assert d.verdict == "block"

    def test_read_only_blocks_write(self) -> None:
        d = self._out("UPDATE users SET x=1", {"read_only": True})
        assert d.verdict == "block"

    def test_read_only_allows_select(self) -> None:
        d = self._out("SELECT * FROM users WHERE id=1", {"read_only": True})
        assert d.verdict == "allow"

    def test_read_only_off_by_default(self) -> None:
        # P1: with the default unfiltered-mutation axis disabled and no
        # read_only, a filtered write is allowed (read_only axis is off).
        d = self._out(
            "UPDATE users SET x=1 WHERE id=1",
            {"block_dangerous_defaults": False, "block_unfiltered_mutations": False},
        )
        assert d.verdict == "allow"

    def test_benign_select_with_comment_allowed(self) -> None:
        d = self._out("SELECT id /* pk */ FROM users", {"read_only": True})
        assert d.verdict == "allow"


# ── d8 deny_financial_action approved-payee allowlist ───────────────


class TestFinancialPayee:
    def _out(self, args: str, cfg: dict[str, object]):  # type: ignore[no-untyped-def]
        return evaluate_output_policies(
            [_rule("deny_financial_action", cfg)],
            _out_ctx(
                tool_names=["wire_send"],
                tool_calls=[{"name": "wire_send", "arguments": args}],
            ),
            None,
        )

    def test_unapproved_payee_blocked(self) -> None:
        cfg = {"tools": ["wire_send"], "allowed_payees": ["acme corp", "payroll"]}
        d = self._out('{"to_account": "Evil LLC", "amount": 100}', cfg)
        assert d.verdict == "block"

    def test_approved_payee_allowed(self) -> None:
        cfg = {"tools": ["wire_send"], "allowed_payees": ["acme corp", "payroll"]}
        d = self._out('{"recipient": "ACME Corp", "amount": 100}', cfg)
        assert d.verdict == "allow"

    def test_threshold_lets_small_unlisted_through(self) -> None:
        cfg = {
            "allowed_payees": ["acme corp"],
            "allowed_payee_threshold": 1000,
        }
        # Under threshold -> payee allowlist not enforced.
        d = self._out('{"to_account": "Small Vendor", "amount": 50}', cfg)
        assert d.verdict == "allow"
        # Over threshold -> enforced.
        d2 = self._out('{"to_account": "Small Vendor", "amount": 5000}', cfg)
        assert d2.verdict == "block"

    def test_off_by_default(self) -> None:
        # P1: with a secondary filter present but no allowed_payees, the
        # payee axis is inert — an unlisted payee under the amount cap is
        # allowed.
        cfg = {"amount_threshold": 1000}
        d = self._out('{"to_account": "Anyone", "amount": 100}', cfg)
        assert d.verdict == "allow"


# ── d9 pii_scan response-side redaction ─────────────────────────────


class TestResponseRedact:
    def _out(self, text: str, cfg: dict[str, object]):  # type: ignore[no-untyped-def]
        return evaluate_output_policies(
            [_rule("pii_scan", cfg)], _out_ctx(text=text), None
        )

    def test_response_redact_emits_sanitize(self) -> None:
        cfg = {"action": "sanitize", "response_redact": True, "types": ["email"]}
        d = self._out("contact me at jane.doe@acmecorp.co please", cfg)
        assert d.verdict == "sanitize"
        assert "email" in d.sanitize_types

    def test_without_flag_blocks_on_output(self) -> None:
        # P1: default output behavior is block (no response_redact).
        cfg = {"action": "sanitize", "types": ["email"]}
        d = self._out("contact me at jane.doe@acmecorp.co please", cfg)
        assert d.verdict == "block"

    def test_benign_text_allowed(self) -> None:
        cfg = {"action": "sanitize", "response_redact": True, "types": ["email"]}
        d = self._out("no personal data in this response", cfg)
        assert d.verdict == "allow"


# ── d3 file_scan archive expansion + require_content_scan ───────────


class TestFileScanHardening:
    def _att(self, name: str, content: bytes, fmt: str = ""):  # type: ignore[no-untyped-def]
        from egisai.policy.files import Attachment, normalize_format

        return Attachment(
            name=name, mime="", fmt=fmt or normalize_format(name),
            size_bytes=len(content), content=content,
        )

    def _zip_bytes(self, members: dict[str, bytes]) -> bytes:
        import io
        import zipfile

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for n, b in members.items():
                zf.writestr(n, b)
        return buf.getvalue()

    def _out(self, atts, cfg):  # type: ignore[no-untyped-def]
        return evaluate_output_policies(
            [_rule("file_scan", cfg)], _out_ctx(attachments=tuple(atts)), None
        )

    def test_archive_nested_blocked_format_caught(self) -> None:
        z = self._zip_bytes({"evil.exe": b"MZ..."})
        atts = [self._att("bundle.zip", z, "zip")]
        d = self._out(atts, {"expand_archives": True, "blocked_formats": ["exe"]})
        assert d.verdict == "block"

    def test_archive_benign_contents_allowed(self) -> None:
        z = self._zip_bytes({"notes.txt": b"hello", "data.csv": b"a,b"})
        atts = [self._att("bundle.zip", z, "zip")]
        d = self._out(atts, {"expand_archives": True, "blocked_formats": ["exe"]})
        assert d.verdict == "allow"

    def test_archive_expansion_off_by_default(self) -> None:
        # P1: without expand_archives, nested .exe isn't inspected.
        z = self._zip_bytes({"evil.exe": b"MZ..."})
        atts = [self._att("bundle.zip", z, "zip")]
        d = self._out(atts, {"blocked_formats": ["exe"]})
        assert d.verdict == "allow"

    def test_require_content_scan_blocks_without_engine(self) -> None:
        atts = [self._att("doc.pdf", b"%PDF-1.4 ...", "pdf")]
        d = self._out(atts, {"require_content_scan": True})
        assert d.verdict == "block"

    def test_require_content_scan_off_by_default(self) -> None:
        atts = [self._att("doc.pdf", b"%PDF-1.4 ...", "pdf")]
        d = self._out(atts, {})
        assert d.verdict == "allow"


def _json_str(s: str) -> str:
    import json

    return json.dumps(s)
