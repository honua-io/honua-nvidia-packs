"""Unit tests for `packs.common.geo_ingest` (RS-12 resilient ingest, dedup, bias audit)."""

from __future__ import annotations

import io
import urllib.error
from typing import Any

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box

from packs.common.geo_ingest import (
    AllEndpointsFailedError,
    audit_polygon_match_bias,
    audit_spatial_join_match_bias,
    deduplicate_corridor_lines,
    deduplicate_line_geometries,
    extract_route_number,
    fetch_with_fallback,
)
from packs.common.netguard import OutboundUrlRejectedError


# ---------------------------------------------------------------------------
# 1. Corridor line & route-alias deduplication
# ---------------------------------------------------------------------------


def test_extract_route_number_variants() -> None:
    assert extract_route_number("Highway 236") == "236"
    assert extract_route_number("State Rte 9") == "9"
    assert extract_route_number("CA-1") == "1"
    assert extract_route_number("SR 17A") == "17a"
    assert extract_route_number("Big Basin Way") is None
    assert extract_route_number("") is None


def test_deduplicate_corridor_lines_collinear_near_parallel_and_cross_corridor() -> None:
    # Construct metric EPSG:32610 road segments modeling CZU TIGERweb route aliases:
    # - Highway 236: 10 km primary ("State Rte 236"), exact 10 km duplicate ("Big Basin Hwy"),
    #   near-parallel 1.2 m offset duplicate (10 km), genuine 2 km perpendicular spur,
    #   AND a 5 km mis-attributed "Big Basin Way" segment 100% collinear with Highway 9!
    # - Highway 9: 12 km primary ("State Rte 9") + exact 12 km duplicate ("Hwy 9")
    hwy236_main = LineString([(570000.0, 4110000.0), (580000.0, 4110000.0)])  # 10 km
    hwy236_alias_exact = LineString([(570000.0, 4110000.0), (580000.0, 4110000.0)])  # 10 km
    hwy236_alias_parallel = LineString([(570000.0, 4110001.2), (580000.0, 4110001.2)])  # 10 km (1.2 m offset)
    hwy236_spur = LineString([(575000.0, 4110000.0), (575000.0, 4112000.0)])  # 2 km genuine spur
    hwy9_main = LineString([(580000.0, 4110000.0), (580000.0, 4122000.0)])  # 12 km
    hwy9_alias = LineString([(580000.0, 4110000.0), (580000.0, 4122000.0)])  # 12 km
    cross_corridor_alias = LineString([(580000.0, 4112000.0), (580000.0, 4117000.0)])  # 5 km on Hwy 9

    gdf = gpd.GeoDataFrame(
        {
            "corridor_name": [
                "Highway 236",
                "Highway 236",
                "Highway 236",
                "Highway 236",
                "Highway 236",
                "Highway 9",
                "Highway 9",
            ],
            "name": [
                "State Rte 236",
                "Big Basin Hwy",
                "Big Basin Way",
                "Park Spur Rd",
                "Big Basin Way",
                "State Rte 9",
                "Hwy 9",
            ],
        },
        geometry=[
            hwy236_main,
            hwy236_alias_exact,
            hwy236_alias_parallel,
            hwy236_spur,
            cross_corridor_alias,
            hwy9_main,
            hwy9_alias,
        ],
        crs="EPSG:32610",
    )

    res = deduplicate_corridor_lines(gdf, parallel_tol_m=2.0)
    # Raw sum = 10 + 10 + 10 + 2 + 5 + 12 + 12 = 61 km
    assert res.raw_total_km == pytest.approx(61.0, abs=1e-3)
    # Deduplicated: Hwy 236 = 10 + 2 = 12 km; Hwy 9 = 12 km; total = 24 km
    assert res.cross_corridor_aliases_removed == 1
    assert res.corridor_totals_km["Highway 236"] == pytest.approx(12.0, abs=0.05)
    assert res.corridor_totals_km["Highway 9"] == pytest.approx(12.0, abs=0.05)
    assert res.deduplicated_total_km == pytest.approx(24.0, abs=0.05)
    assert res.inflation_factor == pytest.approx(61.0 / 24.0, abs=0.02)
    assert res.metric_crs == "EPSG:32610"


def test_deduplicate_corridor_lines_geographic_auto_utm_and_empty() -> None:
    # Empty & None handled cleanly
    empty_res = deduplicate_corridor_lines(None)
    assert empty_res.deduplicated_total_km == 0.0
    assert empty_res.all_lines_union is None

    # Geographic EPSG:4326 duplicate corridor auto-reprojects to metric UTM
    line = LineString([(-122.22, 37.17), (-122.12, 37.17)])
    gdf_wgs84 = gpd.GeoDataFrame(
        {"corridor_name": ["Empire Grade", "Empire Grade"]},
        geometry=[line, line],
        crs="EPSG:4326",
    )
    res = deduplicate_corridor_lines(gdf_wgs84)
    assert res.metric_crs != "EPSG:4326"
    assert res.inflation_factor == pytest.approx(2.0, abs=1e-3)
    assert 8.0 < res.deduplicated_total_km < 10.0

    # Parallel line further than tolerance is kept as distinct road
    g1 = LineString([(0.0, 0.0), (1000.0, 0.0)])
    g2 = LineString([(0.0, 25.0), (1000.0, 25.0)])
    merged = deduplicate_line_geometries([g1, g2], parallel_tol_m=2.0)
    assert merged is not None
    assert merged.length == pytest.approx(2000.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 2. Resilient multi-endpoint HTTPS fetch strictly via netguard
# ---------------------------------------------------------------------------


def test_fetch_with_fallback_retry_and_endpoint_failover() -> None:
    allowed = ("primary.example.org", "backup.example.org")
    sleeps: list[float] = []
    calls: list[str] = []

    # Case A: transient 503 on primary -> retries with backoff -> succeeds on primary
    state_a = {"n": 0}

    def _fetch_transient(url: str, **kwargs: Any) -> bytes:
        calls.append(url)
        state_a["n"] += 1
        if state_a["n"] == 1:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", hdrs=None, fp=io.BytesIO(b""))  # type: ignore[arg-type]
        return b'{"status":"ok"}'

    res_a = fetch_with_fallback(
        ["https://primary.example.org/data.json", "https://backup.example.org/data.json"],
        allowed_hosts=allowed,
        resolve_dns=False,
        max_retries_per_endpoint=2,
        backoff_seconds=0.25,
        sleep_fn=sleeps.append,
        fetch_fn=_fetch_transient,
    )
    assert res_a.payload == b'{"status":"ok"}'
    assert res_a.used_fallback is False
    assert res_a.endpoint_index == 0
    assert len(res_a.attempts) == 2
    assert sleeps == [0.25]

    # Case B: HTTP 403/404 on primary -> advances immediately to fallback WITHOUT retrying
    sleeps_b: list[float] = []
    calls_b: list[str] = []

    def _fetch_403_then_ok(url: str, **kwargs: Any) -> bytes:
        calls_b.append(url)
        if "primary.example.org" in url:
            raise urllib.error.HTTPError(url, 403, "Forbidden", hdrs=None, fp=io.BytesIO(b""))  # type: ignore[arg-type]
        return b"fallback-payload"

    res_b = fetch_with_fallback(
        ["https://primary.example.org/raws.csv", "https://backup.example.org/hads.csv"],
        allowed_hosts=allowed,
        resolve_dns=False,
        max_retries_per_endpoint=3,
        backoff_seconds=1.0,
        sleep_fn=sleeps_b.append,
        fetch_fn=_fetch_403_then_ok,
    )
    assert res_b.used_fallback is True
    assert res_b.endpoint_index == 1
    assert res_b.payload == b"fallback-payload"
    assert len(calls_b) == 2  # No wasted retries on 403
    assert sleeps_b == []

    # Case C: All endpoints time out -> AllEndpointsFailedError with full attempt history
    sleeps_c: list[float] = []

    def _fetch_timeout(url: str, **kwargs: Any) -> bytes:
        raise TimeoutError(f"timed out fetching {url}")

    with pytest.raises(AllEndpointsFailedError) as exc_info:
        fetch_with_fallback(
            ["https://primary.example.org/overpass", "https://backup.example.org/tigerweb"],
            allowed_hosts=allowed,
            resolve_dns=False,
            max_retries_per_endpoint=1,
            backoff_seconds=0.1,
            sleep_fn=sleeps_c.append,
            fetch_fn=_fetch_timeout,
        )
    assert len(exc_info.value.attempts) == 4  # 2 endpoints x 2 attempts each
    assert sleeps_c == [0.1, 0.1]


def test_fetch_with_fallback_fails_closed_on_netguard_violations() -> None:
    called = {"count": 0}

    def _should_not_run(url: str, **kwargs: Any) -> bytes:
        called["count"] += 1
        return b"never"

    allowed = ("good.example.org",)
    for bad_urls in (
        ["http://good.example.org/insecure"],
        ["https://169.254.169.254/latest/meta-data/"],
        ["https://good.example.org/ok", "https://evil.example.net/ssrf"],
        ["/vsicurl/https://good.example.org/tile.tif"],
    ):
        with pytest.raises(OutboundUrlRejectedError):
            fetch_with_fallback(
                bad_urls,
                allowed_hosts=allowed,
                resolve_dns=False,
                fetch_fn=_should_not_run,
            )
    assert called["count"] == 0


# ---------------------------------------------------------------------------
# 3. Polygon vintage / class selection bias auditor
# ---------------------------------------------------------------------------


def test_audit_polygon_match_bias_detects_czu_ms_buildings_bias() -> None:
    # Reproduce CZU empirical MS Buildings match rates (#215):
    # Destroyed: 42.3% matched (n=1000) vs No Damage: 64.9% matched (n=1000)
    labels = ["Destroyed"] * 1000 + ["No Damage"] * 1000
    matched = ([True] * 423 + [False] * 577) + ([True] * 649 + [False] * 351)

    audit = audit_polygon_match_bias(labels, matched)
    assert audit.total_records == 2000
    assert audit.bias_detected is True
    assert audit.severity == "high"
    assert audit.max_rate_gap == pytest.approx(0.226, abs=1e-4)
    assert audit.min_to_max_ratio == pytest.approx(423.0 / 649.0, abs=1e-4)
    assert audit.p_value < 1e-6
    assert "DO NOT use polygon match presence" in audit.recommendation


def test_audit_polygon_match_bias_unbiased_moderate_and_spatial_join() -> None:
    # Unbiased balanced classes (~60% vs ~61%)
    labels_ok = ["Destroyed"] * 500 + ["No Damage"] * 500
    matched_ok = ([True] * 300 + [False] * 200) + ([True] * 305 + [False] * 195)
    audit_ok = audit_polygon_match_bias(labels_ok, matched_ok)
    assert audit_ok.bias_detected is False
    assert audit_ok.severity == "none"
    assert audit_ok.max_rate_gap == pytest.approx(0.01, abs=1e-4)
    assert audit_ok.p_value > 0.5

    # Moderate bias (gap = 0.10, statistically significant)
    labels_mod = ["Destroyed"] * 500 + ["No Damage"] * 500
    matched_mod = ([True] * 250 + [False] * 250) + ([True] * 300 + [False] * 200)
    audit_mod = audit_polygon_match_bias(labels_mod, matched_mod)
    assert audit_mod.bias_detected is True
    assert audit_mod.severity == "moderate"

    # End-to-end spatial join bias audit
    pts = []
    pt_labels = []
    polys = []
    # 40 Destroyed points (only 16 have footprints -> 40%)
    for i in range(40):
        x = float(i * 20)
        pts.append(Point(x, 0.0))
        pt_labels.append("Destroyed")
        if i < 16:
            polys.append(box(x - 5.0, -5.0, x + 5.0, 5.0))
    # 40 No Damage points (34 have footprints -> 85%)
    for i in range(40):
        x = float(i * 20)
        pts.append(Point(x, 100.0))
        pt_labels.append("No Damage")
        if i < 34:
            polys.append(box(x - 5.0, 95.0, x + 5.0, 105.0))

    pts_gdf = gpd.GeoDataFrame({"damage": pt_labels}, geometry=pts, crs="EPSG:32610")
    polys_gdf = gpd.GeoDataFrame({"fp_id": list(range(len(polys)))}, geometry=polys, crs="EPSG:32610")
    spatial_audit = audit_spatial_join_match_bias(pts_gdf, polys_gdf, "damage")
    assert spatial_audit.bias_detected is True
    assert spatial_audit.severity == "high"
    assert spatial_audit.max_rate_gap == pytest.approx(0.45, abs=1e-4)
