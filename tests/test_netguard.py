"""Security tests for outbound STAC/COG host allowlist, SSRF protection, contract I/O, and weights SHA-256."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import socket
from pathlib import Path

import pytest

from packs.common.contract import OutputSink, _stage_presigned_inputs, _upload_presigned_outputs
from packs.common.netguard import (
    HARDENED_GDAL_ENV_OPTIONS,
    LocalPathRejectedError,
    OutboundUrlRejectedError,
    _is_forbidden_ip,
    _NoRedirectHandler,
    https_fetch_bytes,
    parse_allowed_hosts,
    reject_vsi_prefix,
    resolve_allowed_hosts,
    validate_local_input_path,
    validate_outbound_https_url,
)
from packs.common.weights import (
    WeightsVerificationError,
    resolve_model_weights,
    verify_checkpoint_sha256,
)
from packs.hookipa_wave_twin.earth2_wind import (
    _resolve_verified_earth2_package_dir,
    fetch_earth2_wind_outlook,
)
from packs.maui_psps_risk.fire_weather import fetch_earth2_fire_weather_outlook


def test_accepts_allowlisted_https_host() -> None:
    url = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/test"
    assert (
        validate_outbound_https_url(
            url,
            allowed_hosts=["earth-search.aws.element84.com"],
            resolve_dns=False,
        )
        == url
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://earth-search.aws.element84.com/v1/items/1",
        "file:///etc/passwd",
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/admin",
        "https://10.0.0.5/internal",
        "https://100.64.0.1/cgnat",
        "https://evil.example.com/stac/item.json",
        "https://user:pass@earth-search.aws.element84.com/v1/items/1",
        "/vsicurl/https://earth-search.aws.element84.com/v1/items/1",
        "/vsis3/private-bucket/secret.tif",
        "/vsizip//etc/passwd",
    ],
)
def test_rejects_disallowed_or_ssrf_urls(bad_url: str) -> None:
    with pytest.raises(OutboundUrlRejectedError):
        validate_outbound_https_url(
            bad_url,
            allowed_hosts=["earth-search.aws.element84.com"],
            resolve_dns=False,
        )


@pytest.mark.parametrize(
    "ip_str",
    [
        "100.64.0.1",          # RFC 6598 CGNAT (AWS EKS / Tailscale / VPC)
        "100.127.255.254",     # RFC 6598 CGNAT upper bound
        "169.254.169.254",     # EC2 IMDS
        "169.254.170.2",       # ECS task metadata
        "127.0.0.1",           # Loopback
        "10.0.0.1",            # RFC 1918
        "172.16.0.1",          # RFC 1918
        "192.168.1.1",         # RFC 1918
        "fd00:ec2::254",       # IPv6 IMDS
        "::ffff:100.64.0.1",   # IPv4-mapped IPv6 CGNAT
        "::ffff:169.254.169.254",  # IPv4-mapped IPv6 IMDS
        "2002:a9fe:a9fe::1",   # 6to4 wrapping 169.254.169.254
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",  # Teredo
    ],
)
def test_is_forbidden_ip_blocks_cgnat_imds_and_wrapped_ipv6(ip_str: str) -> None:
    assert _is_forbidden_ip(ipaddress.ip_address(ip_str)) is True


def test_is_forbidden_ip_allows_global_public_ip() -> None:
    assert _is_forbidden_ip(ipaddress.ip_address("8.8.8.8")) is False
    assert _is_forbidden_ip(ipaddress.ip_address("2606:4700:4700::1111")) is False


def test_dns_resolution_rejects_cgnat_and_mapped_ipv6(monkeypatch: pytest.MonkeyPatch) -> None:
    for fake_ip in ("100.64.0.10", "::ffff:100.64.0.10", "fd00:ec2::254"):
        def _fake_getaddrinfo(host, port, type=0):  # noqa: ANN001, A002
            family = socket.AF_INET6 if ":" in fake_ip else socket.AF_INET
            return [(family, socket.SOCK_STREAM, 6, "", (fake_ip, 443))]

        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
        with pytest.raises(OutboundUrlRejectedError, match="non-public IP"):
            validate_outbound_https_url(
                "https://earth-search.aws.element84.com/v1/items/1",
                allowed_hosts=["earth-search.aws.element84.com"],
                resolve_dns=True,
            )


def test_empty_allowlist_fails_closed() -> None:
    with pytest.raises(OutboundUrlRejectedError):
        validate_outbound_https_url(
            "https://earth-search.aws.element84.com/v1/items/1",
            allowed_hosts=[],
            resolve_dns=False,
        )


def test_parse_allowed_hosts_from_csv() -> None:
    parsed = parse_allowed_hosts(" Earth-Search.aws.element84.com., sentinel-cogs.s3.us-west-2.amazonaws.com ")
    assert parsed == frozenset(
        {"earth-search.aws.element84.com", "sentinel-cogs.s3.us-west-2.amazonaws.com"}
    )


def test_resolve_allowed_hosts_respects_operator_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HONUA_ALLOWED_STAC_HOSTS", "custom-stac.internal.example")
    resolved = resolve_allowed_hosts(("default.example.com",))
    assert resolved == frozenset({"custom-stac.internal.example"})

    monkeypatch.setenv("HONUA_ALLOWED_STAC_HOSTS", "")
    assert resolve_allowed_hosts(("default.example.com",)) == frozenset()


def test_hardened_gdal_env_disables_vrt_and_redirects() -> None:
    assert ".vrt" not in HARDENED_GDAL_ENV_OPTIONS["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"].lower()
    assert HARDENED_GDAL_ENV_OPTIONS["GDAL_HTTP_MAX_REDIRECTS"] == "0"


def test_reject_vsi_prefix() -> None:
    for p in ("/vsicurl/https://example.com/a.tif", "/vsis3/b/k.tif", "/VSIMEM/x"):
        with pytest.raises(OutboundUrlRejectedError):
            reject_vsi_prefix(p)


def test_no_redirect_handler_and_https_fetch_byte_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    handler = _NoRedirectHandler()
    with pytest.raises(OutboundUrlRejectedError, match="redirects are disabled"):
        handler.redirect_request(None, None, 302, "Found", {}, "https://169.254.169.254/")

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self, n: int = -1) -> bytes:
            return b"x" * n

    class _FakeOpener:
        def open(self, req, timeout=30.0):  # noqa: ANN001
            return _FakeResp()

    import urllib.request

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **kw: _FakeOpener())
    with pytest.raises(OutboundUrlRejectedError, match="byte limit"):
        https_fetch_bytes(
            "https://earth-search.aws.element84.com/v1/items/big",
            allowed_hosts=["earth-search.aws.element84.com"],
            max_bytes=16,
            resolve_dns=False,
        )


def test_contract_presigned_helpers_block_ssrf(tmp_path: Path) -> None:
    with pytest.raises(OutboundUrlRejectedError):
        _stage_presigned_inputs(
            json.dumps({"a.tif": "http://169.254.169.254/latest/meta-data/"}),
            tmp_path / "src",
            resolve_dns=False,
        )
    with pytest.raises(OutboundUrlRejectedError):
        _stage_presigned_inputs(
            json.dumps({"a.tif": "https://evil.example.com/payload.tif"}),
            tmp_path / "src",
            resolve_dns=False,
        )

    art_file = tmp_path / "out.json"
    art_file.write_text("{}", encoding="utf-8")
    sink = OutputSink()
    sink.add_artifact("out.json", art_file)
    with pytest.raises(OutboundUrlRejectedError):
        _upload_presigned_outputs(
            json.dumps({"out.json": "https://127.0.0.1/upload"}),
            sink,
            resolve_dns=False,
        )


def test_strict_local_input_path_confinement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    inside = workdir / "ok.tif"
    inside.write_bytes(b"ok")
    staged = tmp_path / "staged.tif"
    staged.write_bytes(b"staged")
    outside = tmp_path / "secret.tif"
    outside.write_bytes(b"secret")

    monkeypatch.setenv("HONUA_PACK_STRICT_INPUTS", "1")
    assert validate_local_input_path(inside, workdir=workdir) == inside
    assert validate_local_input_path(staged, workdir=workdir, inputs={"source.tif": staged}) == staged
    with pytest.raises(LocalPathRejectedError):
        validate_local_input_path(outside, workdir=workdir, inputs={"source.tif": staged})

    # HONUA_BASE_URL also activates strict mode automatically
    monkeypatch.delenv("HONUA_PACK_STRICT_INPUTS")
    monkeypatch.setenv("HONUA_BASE_URL", "https://api.honua.internal")
    with pytest.raises(LocalPathRejectedError):
        validate_local_input_path(outside, workdir=workdir)


def test_weights_sha256_fail_closed_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "clay-v1.5.ckpt"
    ckpt.write_bytes(b"fake-checkpoint-payload")
    good_digest = hashlib.sha256(b"fake-checkpoint-payload").hexdigest()
    bad_digest = "0" * 64

    monkeypatch.delenv("HONUA_MODEL_WEIGHTS_SHA256", raising=False)

    # Missing expected digest -> fail closed
    with pytest.raises(WeightsVerificationError, match="missing"):
        resolve_model_weights(models_dir=tmp_path)

    # Mismatched expected digest -> fail closed
    with pytest.raises(WeightsVerificationError, match="mismatch"):
        verify_checkpoint_sha256(ckpt, bad_digest)

    # Matching expected digest (with or without sha256: prefix) -> succeeds
    resolved_path, digest = resolve_model_weights(
        models_dir=tmp_path,
        expected_sha256=f"sha256:{good_digest}",
    )
    assert resolved_path == ckpt
    assert digest == good_digest


def test_earth2_license_distinction_and_verified_weights_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outlook_hk = fetch_earth2_wind_outlook(prefer_earth2studio=False)
    assert "Apache-2.0" in outlook_hk["codeLicense"]
    assert "Apache-2.0" not in outlook_hk["modelLicense"]
    assert "NGC" in outlook_hk["modelLicense"]

    outlook_psps = fetch_earth2_fire_weather_outlook(prefer_earth2studio=False)
    assert "Apache-2.0" in outlook_psps["codeLicense"]
    assert "Apache-2.0" not in outlook_psps["modelLicense"]
    assert "NGC" in outlook_psps["modelLicense"]

    monkeypatch.delenv("HONUA_EARTH2_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("HONUA_EARTH2_WEIGHTS_SHA256", raising=False)
    with pytest.raises(RuntimeError, match="HONUA_EARTH2_WEIGHTS_DIR"):
        _resolve_verified_earth2_package_dir()

    ckpt = tmp_path / "fcnv2.pt"
    ckpt.write_bytes(b"earth2-weights")
    with pytest.raises(WeightsVerificationError):
        _resolve_verified_earth2_package_dir(weights_dir=tmp_path, expected_sha256="f" * 64)
