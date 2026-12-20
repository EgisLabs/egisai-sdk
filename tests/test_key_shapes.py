"""API-key false positives in coding-agent content (``_key_shapes``)."""

from __future__ import annotations

import pytest

from egisai.policy import _key_shapes, engine, pii


def _k(*parts: str) -> str:
    return "".join(parts)


BENIGN = [
    _k("sk-", "your-api-key-", "here-replace-me"),
    _k("sk_live_", "x" * 24),
    _k("AKIAIOSFODNN7", "EXAMPLE"),
    _k("wJalrXUtnFEMI/K7MDENG/", "bPxRfiCY", "EXAMPLEKEY"),
    _k("sk_test_", "4eC39HqLyjWDarjtT1zdp7dc"),
    _k("ghp_", "FAKE" * 9),
    _k("sk-test-key-", "0" * 30),
    "token_refresh_handler_for_session_manager",
    "api_client_factory_builder_registry",
    "pk_user_id_foreign_key_constraint_name_v2",
    "apiClientFactoryBuilderRegistry",
]

LEAKS = [
    _k("sk-proj-", "Hq7Zt2Lx9Vb4Nc8M", "w3Kd6Rf1Gy5Js0Pa"),
    _k("ghp_", "wWPw5k4aXcaT4fNP0Uc", "nZwJUVFk6LO0pINUx"),
    _k("AKIA", "QYLPMN5HHHFPZAM2"),
    _k("xoxb-", "2958123671-4482910283746-", "Q8sK2mVn7Lp4Rt9Xw3Zc6Bj1"),
    _k("sk_live_", "51H8xQ2Lk9Vb4Nc8Mw3Kd6", "Rf1Gy5Js0PaZt7Hq2Xc"),
    _k("glpat-", "9Fk2Lq7Xz3", "Vb8Nm4Wc6R"),
    _k("hf_", "JkQwErTyUiOpAsDfGh", "JkLzXcVbNmQwErTy"),
    # Corpus stand-ins for real secrets stay positives on purpose.
    "-".join(("sk_live", "FAKE", "PLACEHOLDER", "NOT", "A", "REAL", "KEY", "0000")),
]


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EGISAI_INCREMENTAL_SCAN", raising=False)
    monkeypatch.delenv("EGISAI_POLICY_SNAPSHOT", raising=False)


@pytest.mark.parametrize("token", BENIGN)
def test_benign_shapes(token: str) -> None:
    assert _key_shapes.is_benign(token)


@pytest.mark.parametrize("token", LEAKS)
def test_real_shapes_are_kept(token: str) -> None:
    assert not _key_shapes.is_benign(token)


def test_inline_files_and_integrity_hashes() -> None:
    blob = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    text = f'<img src="data:image/png;base64,{blob}">'
    assert _key_shapes.is_benign(blob, text, text.index(blob))
    body = "Xq3nF0Yy3dVf9WcZ7aJk2bQm8rT4uP6sL1hG5eN0oI9vK3cX7z"
    text = f'"integrity": "sha512-{body}"'
    assert _key_shapes.is_benign(body, text, text.index(body))


def test_switch_off_restores_previous_detection(monkeypatch) -> None:
    monkeypatch.setenv("EGISAI_INCREMENTAL_SCAN", "0")
    assert not any(_key_shapes.is_benign(t) for t in BENIGN)


@pytest.mark.parametrize("token", LEAKS[:5])
def test_detect_secrets_still_catches_leaks(token: str) -> None:
    assert engine._secret_shape_hit(f"export KEY={token}") is not None


def test_detect_secrets_skips_placeholder_and_finds_leak_after_it() -> None:
    text = "export A=" + _k("sk-", "your-api-key-", "here-replace-me") + "\nexport B=" + LEAKS[0]
    assert engine._secret_shape_hit(text) == "openai_key"
    assert engine._secret_shape_hit(text.split("\n")[0]) is None


def test_regex_fallback_applies_the_same_filter() -> None:
    # The cold (no analyzer) path drops the same shapes and keeps leaks.
    benign = "def token_refresh_handler_for_session_manager(): pass"
    assert pii._scan_with_fallback(benign, ["api_key"]) == []
    leak = f"OPENAI_API_KEY={LEAKS[0]}"
    assert [f.type for f in pii._scan_with_fallback(leak, ["api_key"])] == ["api_key"]
