"""Outbound HTTPS allowlist, SSRF guard, and strict local-input boundary helpers.

Enforces defense-in-depth inside GPU pack containers:
  - HTTPS-only (unless explicitly bypassed for local file paths in non-strict dev/tests).
  - Rejects GDAL ``/vsi*`` virtual filesystem prefixes before URL parsing.
  - Operator-configured host allowlist via ``HONUA_ALLOWED_STAC_HOSTS`` (comma-separated).
  - Rejects non-global, private, loopback, link-local (including 169.254.169.254 IMDS and
    RFC 6598 CGNAT 100.64.0.0/10), multicast, reserved, and IPv4-mapped/6to4/Teredo
    addresses both syntactically and after DNS resolution.
  - Disables HTTP redirects to prevent allowlist bypasses via 30x responses.
  - Enforces bounded reads on all outbound HTTP fetches and hardened GDAL ``rasterio.Env``.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_ALLOWED_STAC_HOSTS: tuple[str, ...] = (
    "earth-search.aws.element84.com",
    "sentinel-cogs.s3.us-west-2.amazonaws.com",
)

HARDENED_GDAL_ENV_OPTIONS: dict[str, str] = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.ovr",
    "GDAL_HTTP_MAX_REDIRECTS": "0",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "67108864",
    "GDAL_HTTP_USERAGENT": "honua-nvidia-packs/0.2",
}


class OutboundUrlRejectedError(ValueError):
    """Raised when a remote STAC, COG, or presigned URL violates outbound security policy."""


class LocalPathRejectedError(ValueError):
    """Raised when a local input path escapes workdir/staged inputs in strict mode."""


def parse_allowed_hosts(raw: str | None = None) -> frozenset[str]:
    """Resolve allowed hostnames from ``HONUA_ALLOWED_STAC_HOSTS`` or safe defaults."""
    source = os.environ.get("HONUA_ALLOWED_STAC_HOSTS") if raw is None else raw
    if source is None:
        return frozenset(DEFAULT_ALLOWED_STAC_HOSTS)
    hosts = [item.strip().lower().rstrip(".") for item in source.split(",") if item.strip()]
    return frozenset(hosts)


def resolve_allowed_hosts(
    default_hosts: Iterable[str] = DEFAULT_ALLOWED_STAC_HOSTS,
    *,
    allowed_hosts: Iterable[str] | None = None,
    env_vars: tuple[str, ...] = ("HONUA_ALLOWED_STAC_HOSTS",),
) -> frozenset[str]:
    """Resolve effective allowlist, honoring operator env overrides over pack defaults."""
    if allowed_hosts is not None:
        return frozenset(h.strip().lower().rstrip(".") for h in allowed_hosts if h.strip())
    for var in env_vars:
        env_val = os.environ.get(var)
        if env_val is not None:
            return parse_allowed_hosts(env_val)
    return frozenset(h.strip().lower().rstrip(".") for h in default_hosts if h.strip())


def reject_vsi_prefix(raw: str) -> None:
    """Reject GDAL ``/vsi*`` virtual filesystem paths before URL or filesystem parsing."""
    if raw.strip().lower().startswith("/vsi"):
        raise OutboundUrlRejectedError(
            f"GDAL virtual filesystem path {raw!r} is not permitted directly; pass an https:// URL."
        )


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if ``ip`` is non-global, private, CGNAT, IMDS, loopback, or wrapped private."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and _is_forbidden_ip(ip.ipv4_mapped):
            return True
        if ip.sixtofour is not None and _is_forbidden_ip(ip.sixtofour):
            return True
        if ip.teredo is not None:
            server, client = ip.teredo
            if _is_forbidden_ip(server) or _is_forbidden_ip(client):
                return True
    return bool(
        (not ip.is_global)
        or ip.is_private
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
    allowed_host_suffixes: Iterable[str] | None = None,
    resolve_dns: bool = True,
) -> str:
    """Validate that ``url`` is HTTPS, on an allowed host, and resolves only to global IPs."""
    raw = str(url).strip()
    reject_vsi_prefix(raw)

    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise OutboundUrlRejectedError(
            f"Remote STAC/COG URL must use https:// (got scheme {parsed.scheme!r})."
        )
    if parsed.username or parsed.password:
        raise OutboundUrlRejectedError("Remote STAC/COG URL must not contain credentials.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise OutboundUrlRejectedError("Remote STAC/COG URL is missing a hostname.")

    # Reject raw IP literals unconditionally (including IMDS 169.254.169.254, CGNAT, and loopback).
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise OutboundUrlRejectedError(
            f"Raw IP addresses are not permitted for remote STAC/COG URLs ({host!r})."
        )

    suffixes = tuple(
        s.strip().lower().rstrip(".")
        for s in (allowed_host_suffixes or ())
        if s and s.strip()
    )

    if allowed_hosts is not None or not suffixes:
        allow = frozenset(
            h.strip().lower().rstrip(".")
            for h in (parse_allowed_hosts() if allowed_hosts is None else allowed_hosts)
            if h.strip()
        )
        if not allow and not suffixes:
            raise OutboundUrlRejectedError(
                "No outbound STAC/COG hosts are allowlisted (HONUA_ALLOWED_STAC_HOSTS is empty)."
            )
        host_allowed = host in allow or any(
            host == s.lstrip(".") or host.endswith(s if s.startswith(".") else f".{s}")
            for s in suffixes
        )
        if not host_allowed:
            raise OutboundUrlRejectedError(
                f"Host {host!r} is not in the allowed STAC/COG host allowlist."
            )
    else:
        if not any(
            host == s.lstrip(".") or host.endswith(s if s.startswith(".") else f".{s}")
            for s in suffixes
        ):
            raise OutboundUrlRejectedError(
                f"Host {host!r} is not in the allowed host suffix policy."
            )

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise OutboundUrlRejectedError(f"Failed to resolve host {host!r}: {exc}") from exc
        if not infos:
            raise OutboundUrlRejectedError(f"DNS lookup for host {host!r} returned no addresses.")
        for info in infos:
            addr = info[4][0]
            ip = ipaddress.ip_address(addr.split("%", 1)[0])
            if _is_forbidden_ip(ip):
                raise OutboundUrlRejectedError(
                    f"Host {host!r} resolved to forbidden non-public IP {ip}."
                )

    return raw


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, D401
        raise OutboundUrlRejectedError(
            f"HTTP redirects are disabled for outbound HTTPS fetches (HTTP {code})."
        )


def https_fetch_bytes(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    allowed_host_suffixes: Iterable[str] | None = None,
    timeout: float = 30.0,
    max_bytes: int = 8 * 1024 * 1024,
    resolve_dns: bool = True,
    data: bytes | None = None,
    method: str | None = None,
    headers: Mapping[str, str] | None = None,
    accept: str = "*/*",
) -> bytes:
    """Fetch bounded bytes from a validated HTTPS URL with HTTP redirects disabled."""
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive; got {max_bytes}.")
    validated = validate_outbound_https_url(
        url,
        allowed_hosts=allowed_hosts,
        allowed_host_suffixes=allowed_host_suffixes,
        resolve_dns=resolve_dns,
    )
    req_headers: dict[str, str] = {
        "User-Agent": "honua-nvidia-packs/0.2",
        "Accept": accept,
    }
    if headers:
        req_headers.update(headers)
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(validated, data=data, headers=req_headers, method=method)
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise OutboundUrlRejectedError(
            f"Response from {validated!r} exceeded {max_bytes} byte limit."
        )
    return raw


def https_put_bytes(
    url: str,
    data: bytes,
    *,
    allowed_hosts: Iterable[str] | None = None,
    allowed_host_suffixes: Iterable[str] | None = None,
    timeout: float = 120.0,
    max_bytes: int | None = None,
    resolve_dns: bool = True,
    headers: Mapping[str, str] | None = None,
) -> int:
    """Upload bounded bytes via HTTPS PUT to a validated URL with redirects disabled."""
    if max_bytes is not None and len(data) > max_bytes:
        raise OutboundUrlRejectedError(
            f"Upload payload ({len(data)} bytes) exceeds maximum allowed {max_bytes} bytes."
        )
    validated = validate_outbound_https_url(
        url,
        allowed_hosts=allowed_hosts,
        allowed_host_suffixes=allowed_host_suffixes,
        resolve_dns=resolve_dns,
    )
    req_headers: dict[str, str] = {
        "User-Agent": "honua-nvidia-packs/0.2",
        "Content-Type": "application/octet-stream",
    }
    if headers:
        req_headers.update(headers)
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(validated, data=data, method="PUT", headers=req_headers)
    with opener.open(req, timeout=timeout) as resp:
        return int(getattr(resp, "status", 200))


def fetch_allowed_json_bytes(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    timeout: float = 30.0,
    max_bytes: int = 8 * 1024 * 1024,
    resolve_dns: bool = True,
) -> bytes:
    """Fetch bounded JSON bytes from a validated HTTPS STAC URL with redirects disabled."""
    return https_fetch_bytes(
        url,
        allowed_hosts=allowed_hosts,
        timeout=timeout,
        max_bytes=max_bytes,
        resolve_dns=resolve_dns,
        accept="application/json",
    )


def hardened_gdal_env(**extra: Any) -> Any:
    """Return a hardened ``rasterio.Env`` disabling redirects and ``.vrt`` remote reads."""
    import rasterio

    opts: dict[str, Any] = dict(HARDENED_GDAL_ENV_OPTIONS)
    opts.update(extra)
    # Never allow .vrt in CPL_VSIL_CURL_ALLOWED_EXTENSIONS even if caller overrides
    exts = str(opts.get("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ""))
    filtered_exts = ",".join(
        ext.strip()
        for ext in exts.split(",")
        if ext.strip() and ext.strip().lower() != ".vrt"
    )
    opts["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = filtered_exts or ".tif,.tiff,.ovr"
    opts["GDAL_HTTP_MAX_REDIRECTS"] = "0"
    return rasterio.Env(**opts)


def is_strict_input_mode() -> bool:
    """Return True when running in strict/brokered mode where local paths must stay confined."""
    strict_env = os.environ.get("HONUA_PACK_STRICT_INPUTS", "").strip().lower()
    if strict_env in {"1", "true", "yes", "on"}:
        return True
    if strict_env in {"0", "false", "no", "off"}:
        return False
    return bool(os.environ.get("HONUA_BASE_URL", "").strip())


def validate_local_input_path(
    path: str | Path,
    *,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict: bool | None = None,
) -> Path:
    """Confine local file paths to ``workdir`` or staged ``context.inputs`` in strict mode."""
    p = Path(path)
    enforce = is_strict_input_mode() if strict is None else bool(strict)
    if not enforce:
        return p

    resolved = p.resolve(strict=False)
    allowed_files: set[Path] = set()
    if inputs:
        for val in inputs.values():
            allowed_files.add(Path(val).resolve(strict=False))

    if resolved in allowed_files:
        return p
    if workdir is not None:
        wd_resolved = Path(workdir).resolve(strict=False)
        if resolved.is_relative_to(wd_resolved):
            return p

    raise LocalPathRejectedError(
        f"Local input path {str(path)!r} is rejected in strict/brokered mode "
        "(must reside inside workdir or staged context.inputs)."
    )
