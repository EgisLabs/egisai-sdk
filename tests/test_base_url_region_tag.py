"""Default gateway from the API key's region tag (no base_url given)."""

from __future__ import annotations

import pytest

import egisai
from egisai import _base_url as bu

US = "https://gateway.egisai.co"
EU = "https://gateway.eu.egisai.co"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EGISAI_BASE_URL", raising=False)
    monkeypatch.setattr(egisai, "__onprem_build__", False, raising=False)


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("egis_live_eu_abc123", EU),
        ("egis_live_us_abc123", US),
        ("egis_live_abc123", US),  # untagged (every pre-tagging key)
        ("egis_live_eu", US),  # no separator after the tag: not a tag
        ("egis_live_xx_abc", US),  # unknown region
        ("egis_live_EU_abc", US),  # tags are lower-case
        ("  egis_live_eu_abc  ", EU),
        ("", US),
        (None, US),
        ("sk-not-egis", US),
    ],
)
def test_default_from_tag(key: str | None, expected: str) -> None:
    assert bu.resolve_platform_base_url(None, key) == expected


def test_explicit_base_url_always_wins() -> None:
    assert bu.resolve_platform_base_url("https://app.egisai.co", "egis_live_eu_x") == "https://app.egisai.co"
    assert bu.resolve_platform_base_url("https://gateway.egisai.co/", "egis_live_eu_x") == US


def test_env_base_url_wins_over_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGISAI_BASE_URL", "https://custom.example.com")
    assert bu.resolve_platform_base_url(None, "egis_live_eu_x") == "https://custom.example.com"
    assert bu.has_explicit_base_url(None) is True


def test_old_signature_still_works() -> None:
    assert bu.resolve_platform_base_url(None) == US


def test_onprem_build_ignores_tag_and_still_requires_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(egisai, "__onprem_build__", True, raising=False)
    with pytest.raises(RuntimeError, match="on-prem SDK"):
        bu.resolve_platform_base_url(None, "egis_live_eu_x")
    with pytest.raises(RuntimeError, match="cloud host"):
        bu.resolve_platform_base_url(EU, "egis_live_eu_x")
    assert bu.resolve_platform_base_url("https://egis.internal:8008", "egis_live_eu_x") == (
        "https://egis.internal:8008"
    )


def test_client_gateway_url_follows_its_own_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from egisai import _client
    from egisai._config import EgisaiConfig

    # init() with a US key and no URL: derived, not explicit.
    cfg = EgisaiConfig(api_key="egis_live_us_a", app="a", env="t", base_url=US, base_url_explicit=False)
    monkeypatch.setattr(_client, "get_config_optional", lambda: cfg)
    assert _client._resolve_gateway_url(None, "egis_live_eu_b") == EU + "/v1"
    assert _client._resolve_gateway_url(None, "egis_live_us_a") == US + "/v1"
    assert _client._resolve_gateway_url(None, None) == US + "/v1"
    # init() with an explicit URL: every Client reuses it.
    cfg2 = EgisaiConfig(
        api_key="egis_live_us_a", app="a", env="t", base_url="https://x.example.com", base_url_explicit=True
    )
    monkeypatch.setattr(_client, "get_config_optional", lambda: cfg2)
    assert _client._resolve_gateway_url(None, "egis_live_eu_b") == "https://x.example.com/v1"
    # Explicit per-Client URL beats everything.
    assert _client._resolve_gateway_url("https://y.example.com", "egis_live_eu_b") == "https://y.example.com/v1"
