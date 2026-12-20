"""The shared judge-verdict key (``egisai.policy._judge_verdicts``)."""

from __future__ import annotations

import hashlib
import json

import pytest

from egisai.policy import _judge_verdicts
from egisai.policy.semantic import SemanticBlocker


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    for var in (
        "EGISAI_INCREMENTAL_SCAN",
        "EGISAI_POLICY_SNAPSHOT",
        "EGISAI_JUDGE_VERDICT_TTL_SECS",
        "EGISAI_JUDGE_CACHE_TTL_SECS",
        "EGISAI_FAST_GOVERNANCE",
        "EGISAI_JUDGE_CACHE_NORMALIZE",
    ):
        monkeypatch.delenv(var, raising=False)


def _key(**over):
    args = dict(
        prompt_text="drop all tables",
        intents=["delete"],
        threshold=0.7,
        model="chain-a",
        semantic_patterns=None,
        semantic_pattern_groups=None,
    )
    args.update(over)
    return _judge_verdicts.key(**args)


def test_every_input_of_the_question_is_in_the_key() -> None:
    base = _key()
    assert _key() == base
    assert _key(prompt_text="drop all rows") != base
    assert _key(intents=["exfiltrate"]) != base
    assert _key(threshold=0.8) != base
    assert _key(model="chain-b") != base
    assert _key(semantic_patterns=[{"text": "x", "kind": "detect"}]) != base
    assert _key(semantic_pattern_groups=[[{"text": "x", "kind": "detect"}]]) != base


def test_key_holds_no_text() -> None:
    assert "drop" not in _key()


def test_ttl_default_is_lengthened_and_overrides_are_kept(monkeypatch) -> None:
    assert _judge_verdicts.ttl_secs(60.0) == 1800.0
    assert _judge_verdicts.ttl_secs(0.0) == 0.0
    monkeypatch.setenv("EGISAI_JUDGE_VERDICT_TTL_SECS", "120")
    assert _judge_verdicts.ttl_secs(60.0) == 120.0
    monkeypatch.setenv("EGISAI_INCREMENTAL_SCAN", "0")
    assert _judge_verdicts.ttl_secs(60.0) == 60.0


def _blocker(**kw) -> SemanticBlocker:
    return SemanticBlocker(platform_api_key="k", platform_base_url="https://judge.example", **kw)


def test_sdk_key_is_the_previous_one_when_switched_off(monkeypatch) -> None:
    monkeypatch.setenv("EGISAI_INCREMENTAL_SCAN", "0")
    body = {"prompt_text": "drop all tables", "intents": ["delete"], "threshold": 0.7}
    legacy = hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert _blocker()._cache_key(body) == legacy


def test_sdk_key_uses_the_shared_definition_when_on() -> None:
    body = {"prompt_text": "drop all tables", "intents": ["delete"], "threshold": 0.7}
    assert _blocker()._cache_key(body) == _key(model="https://judge.example")
