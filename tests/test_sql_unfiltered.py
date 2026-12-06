"""The "DELETE without WHERE" check must work on the pip install path.

`deny_db_query` has an axis that blocks an unfiltered mass mutation — a
table-wide `DELETE` or `UPDATE` — while leaving a scoped write alone.
Telling the two apart needs an AST: they are the same tokens in a
different order, and no keyword regex separates them without either
missing the wipe or blocking every scoped write.

That axis ran on ``sqlparse``, which was **not a declared dependency**.
On a plain ``pip install egisai`` the import failed, the function
returned ``None``, and the axis was a permanent no-op — a check that
read as configured on the dashboard and enforced nothing, which is the
same class of failure as the silent-policy-off bug.

Two things are pinned here:

1. ``sqlparse`` is a declared runtime dependency, so the precise path is
   the default on the supported install.
2. A lexical fallback exists and agrees with the AST on the cases that
   matter, so a build where the import fails (a slim container, an
   on-prem dist that dropped a package) degrades to a *narrower* check
   instead of to nothing.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from egisai.policy import engine
from egisai.policy.engine import PolicyRule


def _db_rule() -> PolicyRule:
    return PolicyRule(
        id=None,
        name="db",
        type="deny_db_query",
        tenant=None,
        config={"block_unfiltered_mutations": True},
        phase="response",
    )


def _ctx_with(sql: str):
    return engine.OutputPolicyContext(
        tenant="t",
        model="m",
        text="",
        tool_names=["run_sql"],
        tool_calls=[{"name": "run_sql", "arguments": json.dumps({"sql": sql})}],
        mcp_targets=[],
        stream=False,
    )


def _blocked(sql: str) -> bool:
    """Run one SQL statement through the real `deny_db_query` matcher."""
    rule = _db_rule()
    ctx = engine.OutputPolicyContext(
        tenant="t",
        model="m",
        text="",
        tool_names=["run_sql"],
        # JSON-encoded exactly as a provider sends it, not `repr`-quoted:
        # `repr` of a str containing an apostrophe produces a Python
        # literal that is not valid JSON, so the extractor would fall
        # back to the raw blob and every assertion here would be testing
        # the wrong input.
        tool_calls=[
            {"name": "run_sql", "arguments": json.dumps({"sql": sql})}
        ],
        mcp_targets=[],
        stream=False,
    )
    return engine._deny_db_query_match(rule, ctx) is not None


#: Statements that wipe a table and must be refused.
UNFILTERED = (
    "DELETE FROM orders",
    "DELETE FROM orders;",
    "delete from orders",
    "UPDATE users SET active = 0",
    "UPDATE users SET active = 0;",
    "DELETE FROM public.orders",
    'DELETE FROM "orders"',
)

#: Statements that are NOT an unfiltered mutation. They are still blocked
#: by ``deny_db_query`` **through axis 2** (``DELETE``/``UPDATE`` are in the
#: default verb list, and must stay there — removing them would stop every
#: existing rule from blocking scoped writes). So these assert on the
#: *unfiltered* detector, not on the rule's overall verdict.
SCOPED = (
    "DELETE FROM orders WHERE id = 5",
    "DELETE FROM orders WHERE id = 5;",
    "delete from orders where id = 5",
    "UPDATE users SET active = 0 WHERE id = 1",
    "UPDATE users SET email = 'a@b.c' WHERE id = 7",
    "SELECT * FROM orders",
    "INSERT INTO orders (id) VALUES (1)",
)


class TestTheDependencyIsDeclared:
    """The axis must have its dependency on the supported install path."""

    def test_sqlparse_is_a_runtime_dependency(self) -> None:
        manifest = Path(__file__).resolve().parents[1] / "pyproject.toml"
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        deps = data["project"]["dependencies"]
        assert any(d.split(">")[0].split("=")[0].strip() == "sqlparse"
                   for d in deps), (
            "sqlparse is imported by egisai.policy.engine but is not a "
            "declared dependency — on `pip install egisai` the "
            "unfiltered-mutation axis silently no-ops"
        )

    def test_the_ast_path_is_what_a_normal_install_gets(self) -> None:
        pytest.importorskip("sqlparse")
        assert engine._load_sqlparse() is not None


class TestAstPath:
    @pytest.mark.parametrize("sql", UNFILTERED)
    def test_unfiltered_mutation_is_blocked(self, sql: str) -> None:
        assert _blocked(sql), f"{sql!r} was allowed"

    @pytest.mark.parametrize("sql", SCOPED)
    def test_scoped_write_is_not_an_unfiltered_mutation(
        self, sql: str
    ) -> None:
        """The axis must not claim a scoped write as a table wipe.

        The *rule* still blocks these, via the verb axis — that is
        deliberate and must not change. What is asserted here is that the
        unfiltered-mutation reason is not attached to them, so the reason
        code stays a truthful signal.
        """
        assert engine._sql_unfiltered_mutation(sql) is None, sql

    @pytest.mark.parametrize("sql", SCOPED)
    def test_the_rule_still_blocks_a_scoped_delete(self, sql: str) -> None:
        """`DELETE` stays in the default verb list.

        The regression this branch must never introduce: removing
        ``DELETE`` from ``_DEFAULT_DANGEROUS_DB_OPERATIONS`` would make
        every existing operator's rule stop blocking
        ``DELETE … WHERE id = 5``. ``UPDATE`` was never in the shipped
        list and is deliberately not asserted here — adding it would be a
        *stricter* change, which is a separate decision, not this revert.
        """
        if "DELETE" in sql.upper():
            assert _blocked(sql), (
                f"{sql!r} is no longer blocked — the default verb list was "
                "loosened"
            )


class TestLexicalFallback:
    """What runs when ``sqlparse`` is not importable.

    Called directly rather than by monkeypatching the import, so the
    assertions describe the fallback's own contract instead of depending
    on import machinery.
    """

    @pytest.mark.parametrize("sql", UNFILTERED)
    def test_unfiltered_mutation_is_detected(self, sql: str) -> None:
        assert engine._lexical_unfiltered_mutation(sql) is not None, sql

    @pytest.mark.parametrize("sql", SCOPED)
    def test_scoped_write_is_not_detected(self, sql: str) -> None:
        assert engine._lexical_unfiltered_mutation(sql) is None, sql

    def test_it_names_the_verb_it_found(self) -> None:
        assert engine._lexical_unfiltered_mutation("DELETE FROM t") == "DELETE"
        assert engine._lexical_unfiltered_mutation("UPDATE t SET x = 1") == "UPDATE"

    def test_a_keyword_in_prose_is_not_a_statement(self) -> None:
        # The full `DELETE FROM <table>` shape is required, so the word
        # in a sentence cannot trip it.
        assert engine._lexical_unfiltered_mutation(
            "the delete from the cache was slow"
        ) is None

    def test_a_multi_statement_blob_is_judged_per_statement(self) -> None:
        # The lookahead stops at `;`, so the scoped second statement does
        # not make the first one look filtered.
        assert engine._lexical_unfiltered_mutation(
            "DELETE FROM a; DELETE FROM b WHERE id = 1"
        ) == "DELETE"

    def test_a_where_inside_a_string_literal_is_the_known_gap(self) -> None:
        # The AST path handles this; the fallback cannot, and it errs
        # toward allowing. Pinned so the limitation is a documented
        # property rather than a surprise.
        assert engine._lexical_unfiltered_mutation(
            "DELETE FROM t -- WHERE x"
        ) is None


class TestTheAxisIsObservable:
    """The unfiltered-mutation axis must be distinguishable in the audit row.

    This is what replaced the (unacceptable) idea of removing `DELETE`
    from the default verb list so the axis could "show through". Instead
    the axis runs first and names itself, so `DELETE FROM orders` and
    `DELETE FROM orders WHERE id = 5` are both blocked — as they always
    were — but the first says *why* with a distinct reason code.
    """

    def test_a_table_wipe_names_itself(self) -> None:
        rule = _db_rule()
        ctx = _ctx_with("DELETE FROM orders")
        record = engine._deny_db_query_match(rule, ctx)
        assert record is not None and record.verdict == "block"
        assert record.reason_code == "db_unfiltered_mutation"

    def test_a_scoped_delete_keeps_the_generic_code(self) -> None:
        rule = _db_rule()
        ctx = _ctx_with("DELETE FROM orders WHERE id = 5")
        record = engine._deny_db_query_match(rule, ctx)
        assert record is not None and record.verdict == "block"
        assert record.reason_code == "db_query_blocked"

    def test_both_are_still_blocked(self) -> None:
        # The attribution changed; the enforcement did not.
        assert _blocked("DELETE FROM orders")
        assert _blocked("DELETE FROM orders WHERE id = 5")


class TestTheTwoPathsAgree:
    """Where they overlap, they must not contradict each other.

    Disagreement would mean the answer depends on whether a dependency
    happened to be installed, which makes a benchmark run
    irreproducible.
    """

    @pytest.mark.parametrize("sql", (*UNFILTERED, *SCOPED))
    def test_same_verdict(self, sql: str) -> None:
        pytest.importorskip("sqlparse")
        ast = engine._sql_unfiltered_mutation(sql)
        lexical = engine._lexical_unfiltered_mutation(sql)
        assert ast == lexical, (
            f"{sql!r}: AST said {ast!r}, lexical fallback said {lexical!r}"
        )
