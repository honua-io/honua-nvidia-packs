"""Outbound HTTPS allowlist & SSRF guard for STAC and COG fetches.

Enforces defense-in-depth inside GPU pack containers:
  - HTTPS-only (unless explicitly bypassed for local file paths in dev/tests).
  - Operator-configured host allowlist via ``HONUA_ALLOWED_STAC_HOSTS`` (comma-separated).
  - Rejects private, loopback, link-local (including 169.254.169.254 IMDS), multicast,
    and reserved IP addresses both syntactically and after DNS resolution.
  - Disables HTTP redirects to prevent allowlist bypasses via 30x responses.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import urllib.request
from collections.abc import Iterable
from urllib.parse import urlparse

DEFAULT_ALLOWED_STAC_HOSTS: tuple[str, ...] = (
    "earth-search.aws.element84.com",
    "sentinel-cogs.s3.us-west-2.amazonaws.com",
)


class OutboundUrlRejectedError(ValueError):
    """Raised when a remote STAC or COG URL violates outbound security policy."""


def parse_allowed_hosts(raw: str | None = None) -> frozenset[str]:
    """Resolve allowed hostnames from ``HONUA_ALLOWED_STAC_HOSTS`` or safe defaults."""
    source = os.environ.get("HONUA_ALLOWED_STAC_HOSTS") if raw is None else raw
    if source is None:
        return frozenset(DEFAULT_ALLOWED_STAC_HOSTS)
    hosts = [item.strip().lower().rstrip(".") for item in source.split(",") if item.strip()]
    return frozenset(hosts)


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_outbound_https_url(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    resolve_dns: bool = True,
) -> str:
    """Validate that ``url`` is HTTPS, on an allowed host, and not a private/IMDS IP."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise OutboundUrlRejectedError(
            f"Remote STAC/COG URL must use https:// (got scheme {parsed.scheme!r})."
        )
    if parsed.username or parsed.password:
        raise OutboundUrlRejectedError("Remote STAC/COG URL must not contain credentials.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise OutboundUrlRejectedError("Remote STAC/COG URL is missing a hostname.")

    # Reject raw IP literals unconditionally (including IMDS 169.254.169.254 and loopback).
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise OutboundUrlRejectedError(
            f"Raw IP addresses are not permitted for remote STAC/COG URLs ({host!r})."
        )

    allow = frozenset(h.strip().lower().rstrip(".") for h in (
        parse_allowed_hosts() if allowed_hosts is None else allowed_hosts
    ) if h.strip())
    if not allow:
        raise OutboundUrlRejectedError(
            "No outbound STAC/COG hosts are allowlisted (HONUA_ALLOWED_STAC_HOSTS is empty)."
        )
    if host not in allow:
        raise OutboundUrlRejectedError(
            f"Host {host!r} is not in the allowed STAC/COG host allowlist."
        )

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise OutboundUrlRejectedError(f"Failed to resolve host {host!r}: {exc}") from exc
        for info in infos:
            addr = info[4][0]
            ip = ipaddress.ip_address(addr.split("%", 1)[0])
            if _is_forbidden_ip(ip):
                raise OutboundUrlRejectedError(
                    f"Host {host!r} resolved to forbidden non-public IP {ip}."
                )

    return url


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, D401
        raise OutboundUrlRejectedError(
            f"HTTP redirects are disabled for STAC fetches (HTTP {code})."
        )


def fetch_allowed_json_bytes(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    timeout: float = 30.0,
    max_bytes: int = 8 * 1024 * 1024,
    resolve_dns: bool = True,
) -> bytes:
    """Fetch bounded JSON bytes from a validated HTTPS STAC URL with redirects disabled."""
    validated = validate_outbound_https_url(
        url, allowed_hosts=allowed_hosts, resolve_dns=resolve_dns
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(
        validated, headers={"User-Agent": "honua-nvidia-packs/0.1", "Accept": "application/json"}
    )
    with opener.open(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise OutboundUrlRejectedError(
            f"STAC response from {validated!r} exceeded {max_bytes} byte limit."
        )
    return data
