"""Security tests for outbound STAC/COG host allowlist and SSRF protection."""

from __future__ import annotations

import pytest

from packs.common.netguard import (
    OutboundUrlRejectedError,
    parse_allowed_hosts,
    validate_outbound_https_url,
)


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
        "https://evil.example.com/stac/item.json",
        "https://user:pass@earth-search.aws.element84.com/v1/items/1",
    ],
)
def test_rejects_disallowed_or_ssrf_urls(bad_url: str) -> None:
    with pytest.raises(OutboundUrlRejectedError):
        validate_outbound_https_url(
            bad_url,
            allowed_hosts=["earth-search.aws.element84.com"],
            resolve_dns=False,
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
