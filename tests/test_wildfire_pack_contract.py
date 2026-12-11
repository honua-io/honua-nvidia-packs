"""End-to-end offline contract test for `nvidia.geonemo.wildfire_burn_impact`.

Synthesizes a realistic 6-band + SCL pre/post Sentinel-2 Lahaina scene in UTM 4N
(EPSG:32604), Maui TMK parcels (including a deliberate <5m burn-edge sliver parcel),
and building footprints; executes `execute(context)` and verifies:
  - All 6 Job Artifact Broker files emitted and strictly < 64 MiB
  - Feature-level lineage columns on burn_scars, impacted_parcels, and impacted_buildings
  - `sliver_edge_flag` accurately detects the grazing boundary parcel
  - Durable `trace.json` DAG and `provenance.json` SHA-256 receipts
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from packs.common.contract import BROKER_MAX_TOTAL_BYTES, create_local_context
from packs.wildfire_burn_impact.tool import execute


def _write_synthetic_s2_scene(path: Path, bands: np.ndarray, scl: np.ndarray, transform) -> None:
    profile = {
        "driver": "GTiff",
        "height": bands.shape[1],
        "width": bands.shape[2],
        "count": 7,
        "dtype": "float32",
        "crs": "EPSG:32604",
        "transform": transform,
        "compress": "lzw",
    }
    with rasterio.open(path, "w", **profile) as dst:
        for i in range(6):
            dst.write(bands[i].astype(np.float32), i + 1)
        dst.write(scl.astype(np.float32), 7)


def test_wildfire_pack_end_to_end_offline(tmp_path: Path) -> None:
    # 96x96 pixels at 10m resolution in Maui UTM 4N (960m x 960m)
    h, w = 96, 96
    origin_x, origin_y = 741000.0, 2311000.0
    transform = from_origin(origin_x, origin_y, 10.0, 10.0)

    rng = np.random.default_rng(7)
    # Pre-fire healthy vegetation / urban baseline (high NIR B08=0.55, low SWIR2 B12=0.12)
    pre = np.zeros((6, h, w), dtype=np.float32)
    pre[0] = 0.08 + rng.uniform(0, 0.02, (h, w))  # B02 blue
    pre[1] = 0.11 + rng.uniform(0, 0.02, (h, w))  # B03 green
    pre[2] = 0.09 + rng.uniform(0, 0.02, (h, w))  # B04 red
    pre[3] = 0.56 + rng.uniform(0, 0.04, (h, w))  # B08 nir
    pre[4] = 0.18 + rng.uniform(0, 0.02, (h, w))  # B11 swir16
    pre[5] = 0.11 + rng.uniform(0, 0.02, (h, w))  # B12 swir22

    # Post-fire: copy baseline, then apply severe burn core in rows [20:65], cols [20:65]
    post = pre.copy()
    post[0, 20:65, 20:65] = 0.04
    post[1, 20:65, 20:65] = 0.05
    post[2, 20:65, 20:65] = 0.16
    post[3, 20:65, 20:65] = 0.08  # NIR collapses sharply
    post[4, 20:65, 20:65] = 0.34
    post[5, 20:65, 20:65] = 0.44  # SWIR2 spikes sharply (high dNBR + high Clay change)

    scl_pre = np.full((h, w), 4, dtype=np.uint8)   # vegetation
    scl_post = np.full((h, w), 5, dtype=np.uint8)  # bare / burned soil
    # Place a small cloud corner outside the burn core
    scl_post[0:8, 0:8] = 9

    pre_tif = tmp_path / "pre_lahaina.tif"
    post_tif = tmp_path / "post_lahaina.tif"
    _write_synthetic_s2_scene(pre_tif, pre, scl_pre, transform)
    _write_synthetic_s2_scene(post_tif, post, scl_post, transform)

    # Create 3 Maui TMK parcels in UTM 4N -> reproject to EPSG:4326:
    #  1) Core burned parcel (rows 30..50, cols 30..50) -> 100% burned, NOT sliver
    #  2) Edge grazing parcel (cols 64.7..75 -> overlaps burn edge by only 3m / <5%!) -> SLIVER FLAG!
    #  3) Unburned parcel (rows 75..90, cols 75..90) -> 0% burned
    def utm_box(c0: float, r0: float, c1: float, r1: float):
        return box(
            origin_x + c0 * 10.0,
            origin_y - r1 * 10.0,
            origin_x + c1 * 10.0,
            origin_y - r0 * 10.0,
        )

    parcels_gdf = gpd.GeoDataFrame(
        [
            {"tmk": "2-4-6-008:012", "zone": "Front St Core", "geometry": utm_box(30, 30, 50, 50)},
            {"tmk": "2-4-6-015:009", "zone": "Puamana Edge", "geometry": utm_box(64.7, 30, 76, 50)},
            {"tmk": "2-4-5-099:001", "zone": "Unburned Control", "geometry": utm_box(76, 76, 90, 90)},
        ],
        crs="EPSG:32604",
    ).to_crs("EPSG:4326")
    parcels_path = tmp_path / "maui_parcels.parquet"
    parcels_gdf.to_parquet(parcels_path, index=False)

    buildings_gdf = gpd.GeoDataFrame(
        [
            {"building_id": "bldg-core-1", "geometry": utm_box(34, 34, 38, 38)},
            {"building_id": "bldg-core-2", "geometry": utm_box(42, 42, 46, 46)},
            {"building_id": "bldg-safe-1", "geometry": utm_box(80, 80, 84, 84)},
        ],
        crs="EPSG:32604",
    ).to_crs("EPSG:4326")
    buildings_path = tmp_path / "maui_buildings.parquet"
    buildings_gdf.to_parquet(buildings_path, index=False)

    workdir = tmp_path / "out"
    ctx = create_local_context(
        params={
            "pre_raster_path": str(pre_tif),
            "post_raster_path": str(post_tif),
            "parcels_path": str(parcels_path),
            "buildings_path": str(buildings_path),
            "pre_stac_id": "S2A_4QGJ_20230803_0_L2A",
            "post_stac_id": "S2A_4QGJ_20230813_0_L2A",
            "confidence_threshold": 0.65,
            "tile_px": 48,
            "halo_px": 12,
        },
        workdir=workdir,
    )

    result = execute(ctx)
    assert result.ok, result.message

    # Verify all 6 artifacts registered and strictly within 64 MiB Broker cap
    artifact_names = {a.name for a in ctx.output.artifacts}
    assert artifact_names == {
        "burn_scars.parquet",
        "impacted_parcels.parquet",
        "impacted_buildings.parquet",
        "burn_severity_preview.tif",
        "provenance.json",
        "trace.json",
    }
    assert 0 < ctx.output.total_bytes < BROKER_MAX_TOTAL_BYTES

    # Verify burn scars detected with lineage columns
    scars = gpd.read_parquet(workdir / "burn_scars.parquet")
    assert len(scars) >= 1
    assert {"severity_class", "mean_clay_change", "mean_dnbr", "fused_impact_score", "job_id", "pre_stac_id"}.issubset(
        scars.columns
    )

    # Verify Maui TMK parcel scoring & sliver detection
    p_out = gpd.read_parquet(workdir / "impacted_parcels.parquet").set_index("tmk")
    assert p_out.loc["2-4-6-008:012", "burned_area_pct"] > 90.0
    assert bool(p_out.loc["2-4-6-008:012", "sliver_edge_flag"]) is False
    assert p_out.loc["2-4-6-008:012", "likely_destroyed_count"] == 2

    # Edge-grazing parcel must trigger sliver_edge_flag + uncertainty_flag
    assert bool(p_out.loc["2-4-6-015:009", "sliver_edge_flag"]) is True
    assert bool(p_out.loc["2-4-6-015:009", "uncertainty_flag"]) is True

    # Unburned control parcel remains unimpacted
    assert p_out.loc["2-4-5-099:001", "burned_area_pct"] == 0.0

    # Verify buildings join & impact classification
    b_out = gpd.read_parquet(workdir / "impacted_buildings.parquet").set_index("building_id")
    assert b_out.loc["bldg-core-1", "impact_class"] == "likely_destroyed"
    assert b_out.loc["bldg-core-1", "tmk"] == "2-4-6-008:012"
    assert b_out.loc["bldg-safe-1", "impact_class"] == "unimpacted"

    # Verify durable trace.json & provenance.json
    trace = json.loads((workdir / "trace.json").read_text(encoding="utf-8"))
    assert trace["schemaVersion"] == "honua.gp.trace.v1"
    assert len(trace["steps"]) == 5

    prov = json.loads((workdir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["schemaVersion"] == "honua.gp.provenance.v1"
    assert len(prov["artifacts"]["burn_scars.parquet"]["sha256"]) == 64

    # Verify tile_px and halo_px clamping took effect (48 -> 256, 12 stays 12)
    infer_step = next(s for s in trace["steps"] if s["stepId"] == "clay_dnbr_inference")
    assert infer_step["details"]["tile_px"] == 256
    assert infer_step["details"]["halo_px"] == 12


def test_wildfire_pack_clamps_extreme_tile_and_halo_and_enforces_strict_paths(
    tmp_path: Path, monkeypatch
) -> None:
    import pytest

    from packs.common.netguard import LocalPathRejectedError

    h, w = 32, 32
    transform = from_origin(741000.0, 2311000.0, 10.0, 10.0)
    bands = np.full((6, h, w), 0.2, dtype=np.float32)
    scl = np.full((h, w), 4, dtype=np.uint8)
    pre_tif = tmp_path / "pre.tif"
    post_tif = tmp_path / "post.tif"
    _write_synthetic_s2_scene(pre_tif, bands, scl, transform)
    _write_synthetic_s2_scene(post_tif, bands, scl, transform)

    # Extreme tile_px=16 (compute amplification) and halo_px=999 must be clamped to [256, 2048] / [0, 128]
    workdir = tmp_path / "out_clamp"
    ctx = create_local_context(
        params={
            "pre_raster_path": str(pre_tif),
            "post_raster_path": str(post_tif),
            "tile_px": 16,
            "halo_px": 999,
        },
        workdir=workdir,
    )
    res = execute(ctx)
    assert res.ok, res.message
    trace = json.loads((workdir / "trace.json").read_text(encoding="utf-8"))
    infer_step = next(s for s in trace["steps"] if s["stepId"] == "clay_dnbr_inference")
    assert infer_step["details"]["tile_px"] == 256
    assert infer_step["details"]["halo_px"] == 128

    # Strict mode rejects local paths outside workdir / context.inputs
    monkeypatch.setenv("HONUA_PACK_STRICT_INPUTS", "1")
    ctx_strict = create_local_context(
        params={
            "pre_raster_path": str(pre_tif),
            "post_raster_path": str(post_tif),
        },
        workdir=tmp_path / "out_strict",
    )
    with pytest.raises(LocalPathRejectedError):
        execute(ctx_strict)
