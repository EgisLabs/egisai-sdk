"""Item 7 of the 2026-12 audit: the SDK's ``on_outage="allow"`` default
must only ever cover a real outage.

* a garbled / missing verdict, or a 401/403 from the control plane, is
  an outage — never an ``allow``;
* the API key is never sent over plaintext http to a public host.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

import egisai
from egisai._base_url import resolve_platform_base_url
from egisai._remote_governance import DecisionRequest, RemoteGovernor, RemoteOutage


def _governor(handler: Any) -> RemoteGovernor:
    gov = RemoteGovernor(
        platform_api_key="egis_test_key",
        platform_base_url="https://app.egisai.co",
        org_id="org-1",
    )
    gov._http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return gov


def _req() -> DecisionRequest:
    return DecisionRequest(  # type: ignore[call-arg]
        phase="input", model="gpt-4o", text="hello", surfaces=("model",), hook="model"
    )


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"verdict": None},
        {"verdict": "ALLOW!"},
        {"verdict": "yes"},
        {"verdict": 1},
        {"message": "hi"},
    ],
)
def test_missing_or_unknown_verdict_is_an_outage_not_allow(body: dict) -> None:
    gov = _governor(lambda r: httpx.Response(200, json=body))
    with pytest.raises(RemoteOutage):
        gov.decide(_req())


@pytest.mark.parametrize("payload", [b"[]", b'"allow"', b"null", b"<html>oops</html>"])
def test_non_object_body_is_an_outage(payload: bytes) -> None:
    gov = _governor(
        lambda r: httpx.Response(200, content=payload, headers={"content-type": "application/json"})
    )
    with pytest.raises(RemoteOutage):
        gov.decide(_req())


@pytest.mark.parametrize("status", [401, 403])
def test_auth_rejection_is_an_outage_and_logged(status: int, caplog) -> None:
    gov = _governor(lambda r: httpx.Response(status, json={"detail": "nope"}))
    with caplog.at_level("ERROR"), pytest.raises(RemoteOutage):
        gov.decide(_req())
    assert any(r.levelname == "ERROR" for r in caplog.records)


def test_known_verdicts_still_map() -> None:
    for verdict in ("allow", "block", "sanitize"):
        gov = _governor(lambda r, v=verdict: httpx.Response(200, json={"verdict": v}))
        assert gov.decide(_req()).verdict == verdict


# ── transport ────────────────────────────────────────────────────────


@pytest.fixture
def cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(egisai, "__onprem_build__", False)
    monkeypatch.delenv("EGISAI_BASE_URL", raising=False)
    monkeypatch.delenv("EGISAI_ALLOW_INSECURE_HTTP", raising=False)


@pytest.mark.parametrize(
    "url",
    ["http://gateway.egisai.co", "http://8.8.8.8:8000", "http://egis.example.com"],
)
def test_cloud_refuses_plaintext_to_public_hosts(cloud, url: str) -> None:
    with pytest.raises(RuntimeError, match="http"):
        resolve_platform_base_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://[::1]:8000",
        "http://10.0.0.4:8000",
        "http://192.168.1.20",
        "http://backend:8000",
        "http://fake",
        "http://egis.internal:8008",
        "http://egis.local",
        "https://gateway.egisai.co",
    ],
)
def test_cloud_allows_https_and_local_development(cloud, url: str) -> None:
    assert resolve_platform_base_url(url) == url


def test_cloud_escape_hatch(cloud, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGISAI_ALLOW_INSECURE_HTTP", "1")
    assert resolve_platform_base_url("http://egis.example.com") == "http://egis.example.com"


def test_onprem_only_warns_on_plaintext(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    monkeypatch.setattr(egisai, "__onprem_build__", True)
    monkeypatch.delenv("EGISAI_BASE_URL", raising=False)
    with caplog.at_level("WARNING"):
        assert resolve_platform_base_url("http://egis.corp.example.com") == (
            "http://egis.corp.example.com"
        )
    assert any("http" in r.getMessage() for r in caplog.records)
