"""Resolve the platform base URL — cloud default vs on-prem hard require."""

from __future__ import annotations

import os

# Cloud default is the dedicated machine hostname (0.94.2). It fronts a
# Google HTTPS load balancer straight to Cloud Run, bypassing the
# Cloudflare proxy hop on the SDK/gateway hot path. ``app.egisai.co`` keeps
# working as an explicit ``base_url`` for the PoC customer and older SDKs
# (it stays in ``_CLOUD_HOSTS`` only as an on-prem refusal, never as a
# requirement) — see docs/plans/gateway-hostname.md.
_CLOUD_DEFAULT = "https://gateway.egisai.co"
_CLOUD_HOSTS = frozenset(
    {
        # Dedicated machine hostnames (US + EU) — the advertised defaults.
        "gateway.egisai.co",
        "gateway.eu.egisai.co",
        # Dashboard / legacy hosts — still valid cloud endpoints, listed
        # here so an on-prem build refuses them too.
        "app.egisai.co",
        "www.app.egisai.co",
        # Madrid / EU deployment — a separate stack sharing this
        # codebase. Listed so an on-prem build refuses it too.
        "es.app.egisai.co",
    }
)


def is_onprem_build() -> bool:
    try:
        from egisai import __onprem_build__
    except Exception:  # noqa: BLE001
        return False
    return bool(__onprem_build__)


def resolve_platform_base_url(base_url: str | None) -> str:
    """Return the platform root URL (no ``/v1`` suffix).

    Cloud (public PyPI) builds default to ``https://gateway.egisai.co``
    — the dedicated machine hostname. ``https://app.egisai.co`` still
    works when passed explicitly (older SDKs / the PoC customer).

    On-prem builds (``egisai.__onprem_build__ is True``) **require**
    ``base_url=…`` or ``EGISAI_BASE_URL`` and refuse the cloud host so a
    dependency-confused PyPI install cannot silently talk to SaaS.
    """
    explicit = (base_url or "").strip()
    env = (os.getenv("EGISAI_BASE_URL") or "").strip()
    resolved = explicit or env

    if is_onprem_build():
        if not resolved:
            raise RuntimeError(
                "This egisai install is the on-prem SDK "
                "(egisai.__onprem_build__ is True). Pass base_url=… to "
                "egisai.init() / egisai.Client(), or set EGISAI_BASE_URL "
                "to your control plane (e.g. https://egis.internal:8008). "
                "It will not default to https://app.egisai.co. "
                "If you installed from public PyPI by mistake, uninstall "
                "and install the private on-prem wheel "
                "(see on-prem sdk-offline-install.md)."
            )
        host = _url_host(resolved)
        if host in _CLOUD_HOSTS:
            raise RuntimeError(
                "This egisai install is the on-prem SDK and must not use "
                f"the cloud host {host!r}. Set base_url / EGISAI_BASE_URL "
                "to your on-prem control plane."
            )
        _check_transport(resolved, onprem=True)
        return resolved.rstrip("/")

    final = (resolved or _CLOUD_DEFAULT).rstrip("/")
    _check_transport(final, onprem=False)
    return final


def _host_is_local(host: str) -> bool:
    """Loopback, private / link-local IPs, and internal-only names.

    Plain http to these never crosses the public internet: a local dev
    backend, a docker-compose service name (single label), or a
    ``.local`` / ``.internal`` / ``.localhost`` / ``.lan`` host.
    """
    import ipaddress

    if not host:
        return False
    if host in ("localhost",):
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return "." not in host or host.endswith(
            (".local", ".internal", ".localhost", ".lan", ".home.arpa")
        )
    return ip.is_loopback or ip.is_private or ip.is_link_local


def _check_transport(url: str, *, onprem: bool) -> None:
    """Refuse plaintext http to a public host.

    The API key (``Authorization: Bearer egis_…``), prompts and policy
    decisions all travel to this URL, so plaintext to anything that can
    be reached across the internet hands them to every hop on the path.
    Local / internal targets stay allowed. ``EGISAI_ALLOW_INSECURE_HTTP=1``
    is the explicit escape hatch. On-prem builds only warn: a private
    control plane on an internal http hostname is a deployment choice.
    """
    scheme = url.split("://", 1)[0].lower() if "://" in url else ""
    if scheme != "http":
        return
    host = _url_host(url)
    if _host_is_local(host):
        return
    if (os.getenv("EGISAI_ALLOW_INSECURE_HTTP") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return
    message = (
        f"egisai base_url {url!r} uses plaintext http to {host!r}. Your API "
        "key and prompts would travel unencrypted. Use https, or set "
        "EGISAI_ALLOW_INSECURE_HTTP=1 if this is deliberate."
    )
    if onprem:
        import logging

        logging.getLogger("egisai").warning("[egisai] %s", message)
        return
    raise RuntimeError(message)


def _url_host(url: str) -> str:
    # Avoid importing urllib for a tiny parse; strip scheme + path.
    rest = url.split("://", 1)[-1]
    return rest.split("/", 1)[0].split(":", 1)[0].lower()
