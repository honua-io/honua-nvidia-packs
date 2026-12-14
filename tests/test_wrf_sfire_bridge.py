"""Offline unit tests for ``packs.wrf_sfire_bridge`` (H4 — OpenWFM WRF-SFIRE -> GIS Exposure)."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import LineString, Point

from packs.common.contract import create_local_context
from packs.wrf_sfire_bridge.netcdf_io import write_netcdf3
from packs.wrf_sfire_bridge.tool import PROCESS_ID, execute
from packs.wrf_sfire_bridge.wrfout_parser import (
    SYNTHETIC_BENCHMARK_TITLE,
    build_czu_wrfout_benchmark,
    compute_subgrid_trim,
    parse_wrfout_netcdf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_wrf_sfire_pack_manifest_cpu() -> None:
    manifest = json.loads((REPO_ROOT / "packs" / "wrf_sfire_bridge" / "pack.json").read_text(encoding="utf-8"))
    assert manifest["processId"] == PROCESS_ID
    assert manifest["runtimeProfile"] == "cpu"
    assert manifest["resources"]["gpuCount"] == 0
    assert manifest["admissionLimits"]["fixedGpuCount"] == 0


@pytest.mark.parametrize(
    ("atm_shape", "raw_subgrid", "expected"),
    [
        # Standard OpenWFM WRF-SFIRE stagger padding: (m+1)*sr_y x (n+1)*sr_x
        ((24, 22), (250, 230), (10, 10, 240, 220)),
        # Non-square subgrid refinement ratio (sr_y=8, sr_x=5)
        ((10, 12), (88, 65), (8, 5, 80, 60)),
        # Already-trimmed subgrid: m*sr_y x n*sr_x (no extra padding rows/cols)
        ((10, 12), (40, 48), (4, 4, 40, 48)),
    ],
)
def test_subgrid_sr_x_sr_y_trimming(
    atm_shape: tuple[int, int],
    raw_subgrid: tuple[int, int],
    expected: tuple[int, int, int, int],
) -> None:
    assert compute_subgrid_trim(atm_shape, raw_subgrid) == expected


def test_parse_openwfm_wrfout_schema_and_gdal_compat(tmp_path: Path) -> None:
    nc_path = build_czu_wrfout_benchmark(
        tmp_path / "czu_bench.nc",
        ny_atm=10,
        nx_atm=10,
        sr_y=5,
        sr_x=6,
        seed=42,
    )
    ds = parse_wrfout_netcdf(nc_path)

    assert ds.atm_shape == (10, 10)
    assert ds.raw_subgrid_shape == (55, 66)  # (10+1)*5 x (10+1)*6
    assert ds.trimmed_subgrid_shape == (50, 60)
    assert ds.sr_y == 5
    assert ds.sr_x == 6
    assert ds.trimmed_rows == 5
    assert ds.trimmed_cols == 6
    assert ds.is_synthetic_benchmark is True
    assert ds.title == SYNTHETIC_BENCHMARK_TITLE
    assert ds.smoke_surface is not None
    assert ds.fmc_g_pct is not None
    assert float(np.nanmean(ds.fmc_g_pct)) > 2.0  # Converted from fraction (g/g) to %
    assert int(np.sum(ds.burned_mask)) > 50
    assert ds.max_arrival_hours > 0.0

    # Confirm GDAL/rasterio recognizes our generated NetCDF-3 file cleanly
    with rasterio.open(str(nc_path)) as src:
        assert src.driver == "netCDF"
        assert len(src.subdatasets) >= 10


def test_parse_live_style_wrfout_without_fire_area_or_synthetic_tag(tmp_path: Path) -> None:
    """Verify parser handles live OpenWFM wrfout where unburned TIGN_G == t_end and FIRE_AREA is absent."""
    ny_a, nx_a = 6, 6
    sr_y, sr_x = 4, 4
    ny_s, nx_s = (ny_a + 1) * sr_y, (nx_a + 1) * sr_x
    t_end = 7200.0

    xlat = np.broadcast_to(np.linspace(37.05, 37.25, ny_a, dtype=np.float32)[:, None], (1, ny_a, nx_a)).copy()
    xlong = np.broadcast_to(np.linspace(-122.30, -122.10, nx_a, dtype=np.float32)[None, :], (1, ny_a, nx_a)).copy()
    fxlat = np.broadcast_to(np.linspace(37.05, 37.27, ny_s, dtype=np.float32)[:, None], (1, ny_s, nx_s)).copy()
    fxlong = np.broadcast_to(np.linspace(-122.30, -122.08, nx_s, dtype=np.float32)[None, :], (1, ny_s, nx_s)).copy()

    # Standard WRF-SFIRE convention: unburned cells sit at t_end (7200 s), center burned from 0..5400 s
    tign = np.full((1, ny_s, nx_s), t_end, dtype=np.float32)
    hfx = np.zeros((1, ny_s, nx_s), dtype=np.float32)
    for r in range(8, 16):
        for c in range(8, 16):
            dist = abs(r - 12) + abs(c - 12)
            tign[0, r, c] = float(dist * 600.0)
            hfx[0, r, c] = 45_000.0

    nc_path = write_netcdf3(
        tmp_path / "wrfout_d01_live_fixture.nc",
        dimensions={
            "Time": 1,
            "south_north": ny_a,
            "west_east": nx_a,
            "south_north_subgrid": ny_s,
            "west_east_subgrid": nx_s,
        },
        variables={
            "XLAT": (("Time", "south_north", "west_east"), xlat, {}),
            "XLONG": (("Time", "south_north", "west_east"), xlong, {}),
            "FXLAT": (("Time", "south_north_subgrid", "west_east_subgrid"), fxlat, {}),
            "FXLONG": (("Time", "south_north_subgrid", "west_east_subgrid"), fxlong, {}),
            "TIGN_G": (("Time", "south_north_subgrid", "west_east_subgrid"), tign, {"units": "s"}),
            "FGRNHFX": (("Time", "south_north_subgrid", "west_east_subgrid"), hfx, {"units": "W/m^2"}),
        },
        global_attributes={"TITLE": "OUTPUT FROM WRF V4.5 MODEL", "START_DATE": "2020-08-18_00:00:00"},
        unlimited_dim="Time",
    )

    ds = parse_wrfout_netcdf(nc_path)
    assert ds.is_synthetic_benchmark is False
    assert ds.trimmed_subgrid_shape == (24, 24)
    assert int(np.sum(ds.burned_mask)) == 64
    assert ds.max_arrival_hours == pytest.approx(8 * 600.0 / 3600.0, rel=1e-3)


def test_wrf_sfire_bridge_execute_offline_with_structures_and_corridors(tmp_path: Path) -> None:
    # Create synthetic CAL FIRE DINS-like structures across the CZU domain
    rng = np.random.default_rng(42)
    n_structs = 80
    lons = rng.uniform(-122.28, -122.12, size=n_structs)
    lats = rng.uniform(37.10, 37.24, size=n_structs)
    damages = ["Destroyed (>50%)" if i % 3 == 0 else "No Damage" for i in range(n_structs)]
    structs_gdf = gpd.GeoDataFrame(
        {"DAMAGE": damages, "geometry": [Point(x, y) for x, y in zip(lons, lats)]},
        crs="EPSG:4326",
    )
    structs_path = tmp_path / "structures.parquet"
    structs_gdf.to_parquet(structs_path, index=False)

    # Create synthetic evacuation corridors (Hwy 9, Hwy 236, Empire Grade)
    roads_gdf = gpd.GeoDataFrame(
        {
            "corridor": ["Highway 9", "Highway 236", "Empire Grade"],
            "geometry": [
                LineString([(-122.14, 37.06), (-122.14, 37.24)]),
                LineString([(-122.25, 37.18), (-122.14, 37.16)]),
                LineString([(-122.20, 37.06), (-122.18, 37.22)]),
            ],
        },
        crs="EPSG:4326",
    )
    roads_path = tmp_path / "evac_roads.parquet"
    roads_gdf.to_parquet(roads_path, index=False)

    workdir = tmp_path / "out"
    ctx = create_local_context(
        params={
            "structures_path": str(structs_path),
            "evac_roads_path": str(roads_path),
            "isochrone_hours": [1, 3, 6, 12, 24],
            "grid_resolution_m": 100.0,
            "allow_synthetic_benchmark": True,
            "seed": 42,
        },
        workdir=workdir,
    )
    result = execute(ctx)
    assert result.ok, result.message

    staged = {a.name for a in ctx.output.artifacts}
    assert staged == {
        "wrf_sfire_isochrones.parquet",
        "wrf_sfire_heat_flux.tif",
        "wrf_sfire_exposure_summary.json",
        "provenance.json",
        "trace.json",
    }

    # Verify valid WGS84 GeoParquet isochrones and monotonic exposure growth across windows
    iso = gpd.read_parquet(workdir / "wrf_sfire_isochrones.parquet")
    assert iso.crs is not None and iso.crs.to_epsg() == 4326
    assert len(iso) == 5
    assert iso.geometry.is_valid.all()
    assert (~iso.geometry.is_empty).all()
    assert list(iso["window_hours"]) == [1.0, 3.0, 6.0, 12.0, 24.0]
    assert np.all(np.diff(iso["cumulative_area_km2"].to_numpy()) >= -1e-6)
    assert np.all(np.diff(iso["structures_reached"].to_numpy()) >= 0)
    assert np.all(np.diff(iso["evac_road_km_reached"].to_numpy()) >= -1e-6)
    assert int(iso["structures_reached"].iloc[-1]) > 0
    assert float(iso["evac_road_km_reached"].iloc[-1]) > 0.0

    # Verify heat-flux COG has 3 named bands and valid WGS84 CRS
    with rasterio.open(workdir / "wrf_sfire_heat_flux.tif") as src:
        assert src.count == 3
        assert src.crs.to_epsg() == 4326
        assert src.descriptions == (
            "peak_heat_flux_w_m2",
            "arrival_time_hours",
            "ground_fuel_moisture_pct",
        )

    summary = json.loads((workdir / "wrf_sfire_exposure_summary.json").read_text(encoding="utf-8"))
    assert summary["wrfout"]["isSyntheticBenchmark"] is True
    assert summary["wrfout"]["dropInCompatibleWithLiveWircWrfout"] is True
    assert summary["exposureInputs"]["totalStructuresEvaluated"] == n_structs


def test_viirs_feds_observed_progression_encoding_and_bridge(tmp_path: Path) -> None:
    """Verify real-schema FEDS 12-hr VIIRS perimeters encode into TIGN_G without toy spread."""
    from shapely.geometry import box

    feds = gpd.GeoDataFrame(
        {
            "t": [
                "2020-08-18T00:00:00Z",
                "2020-08-18T12:00:00Z",
                "2020-08-19T00:00:00Z",
                "2020-08-20T00:00:00Z",
            ],
            "geometry": [
                box(-122.25, 37.16, -122.21, 37.20),
                box(-122.26, 37.14, -122.18, 37.21),
                box(-122.28, 37.11, -122.15, 37.23),
                box(-122.30, 37.08, -122.12, 37.25),
            ],
        },
        crs="EPSG:4326",
    )
    feds_path = tmp_path / "feds_perim.parquet"
    feds.to_parquet(feds_path, index=False)

    structs = gpd.GeoDataFrame(
        {
            "DAMAGE": ["Destroyed (>50%)", "No Damage", "Destroyed (>50%)"],
            "geometry": [Point(-122.23, 37.18), Point(-122.19, 37.15), Point(-122.14, 37.10)],
        },
        crs="EPSG:4326",
    )
    structs_path = tmp_path / "structs.parquet"
    structs.to_parquet(structs_path, index=False)

    workdir = tmp_path / "out_feds"
    ctx = create_local_context(
        params={
            "feds_perimeters_path": str(feds_path),
            "structures_path": str(structs_path),
            "grid_resolution_m": 150.0,
        },
        workdir=workdir,
    )
    res = execute(ctx)
    assert res.ok, res.message
    iso = gpd.read_parquet(workdir / "wrf_sfire_isochrones.parquet")
    assert iso.crs is not None and iso.crs.to_epsg() == 4326
    assert len(iso) >= 3
    assert int(iso["structures_reached"].iloc[-1]) == 3
    summary = json.loads((workdir / "wrf_sfire_exposure_summary.json").read_text(encoding="utf-8"))
    assert "VIIRS-FEDS" in summary["wrfout"]["title"]
    assert summary["wrfout"]["isSyntheticBenchmark"] is True


def test_overlapping_duplicate_road_aliases_never_inflate_exposure_length(tmp_path: Path) -> None:
    """Regression test for H4 TIGERweb route-alias double-counting bug.

    Overlapping route aliases sharing the same centerline (e.g. ``State Rte 236`` + ``Big Basin Hwy``,
    ``Empire Grade`` + ``Empire Grade Rd``, and a cross-corridor alias collinear with ``State Rte 9``)
    must yield identical total and burned road lengths to the single-copy deduplicated network.
    """
    from shapely.geometry import box

    feds = gpd.GeoDataFrame(
        {
            "t": ["2020-08-18T00:00:00Z", "2020-08-19T00:00:00Z"],
            "geometry": [
                box(-122.25, 37.14, -122.15, 37.20),
                box(-122.28, 37.10, -122.12, 37.24),
            ],
        },
        crs="EPSG:4326",
    )
    feds_path = tmp_path / "feds_perim.parquet"
    feds.to_parquet(feds_path, index=False)

    hwy236_line = LineString([(-122.24, 37.17), (-122.14, 37.17)])
    hwy236_sub = LineString([(-122.22, 37.17), (-122.14, 37.17)])
    empire_line = LineString([(-122.20, 37.11), (-122.20, 37.22)])
    hwy9_line = LineString([(-122.13, 37.11), (-122.13, 37.23)])

    # Clean single-copy road network
    clean_roads = gpd.GeoDataFrame(
        {
            "corridor_name": ["Highway 236", "Empire Grade", "Highway 9"],
            "name": ["State Rte 236", "Empire Grade", "State Rte 9"],
            "geometry": [hwy236_line, empire_line, hwy9_line],
        },
        crs="EPSG:4326",
    )
    clean_path = tmp_path / "roads_clean.parquet"
    clean_roads.to_parquet(clean_path, index=False)

    # Duplicate-alias TIGERweb-style road network (exact collinear aliases + cross-corridor alias)
    dup_roads = gpd.GeoDataFrame(
        {
            "corridor_name": [
                "Highway 236",
                "Highway 236",
                "Highway 236",  # cross-corridor alias collinear with State Rte 9!
                "Empire Grade",
                "Empire Grade",
                "Highway 9",
                "Highway 9",
            ],
            "name": [
                "State Rte 236",
                "Big Basin Hwy",
                "Big Basin Way",
                "Empire Grade",
                "Empire Grade Rd",
                "State Rte 9",
                "Hwy 9",
            ],
            "geometry": [
                hwy236_line,
                hwy236_sub,
                hwy9_line,
                empire_line,
                empire_line,
                hwy9_line,
                hwy9_line,
            ],
        },
        crs="EPSG:4326",
    )
    dup_path = tmp_path / "roads_dup.parquet"
    dup_roads.to_parquet(dup_path, index=False)

    out_clean = tmp_path / "out_clean"
    out_dup = tmp_path / "out_dup"
    res_clean = execute(
        create_local_context(
            params={"feds_perimeters_path": str(feds_path), "evac_roads_path": str(clean_path), "grid_resolution_m": 150.0},
            workdir=out_clean,
        )
    )
    res_dup = execute(
        create_local_context(
            params={"feds_perimeters_path": str(feds_path), "evac_roads_path": str(dup_path), "grid_resolution_m": 150.0},
            workdir=out_dup,
        )
    )
    assert res_clean.ok and res_dup.ok

    s_clean = json.loads((out_clean / "wrf_sfire_exposure_summary.json").read_text(encoding="utf-8"))
    s_dup = json.loads((out_dup / "wrf_sfire_exposure_summary.json").read_text(encoding="utf-8"))

    # Raw input length in dup is >2x clean, yet deduplicated total & burned lengths match identically!
    assert s_dup["exposureInputs"]["rawEvacRoadKmBeforeUnion"] > 2.0 * s_clean["exposureInputs"]["totalEvacRoadKmEvaluated"]
    assert s_dup["exposureInputs"]["totalEvacRoadKmEvaluated"] == pytest.approx(
        s_clean["exposureInputs"]["totalEvacRoadKmEvaluated"], abs=1e-3
    )
    assert s_dup["exposureInputs"]["corridorTotalKmEvaluated"] == s_clean["exposureInputs"]["corridorTotalKmEvaluated"]

    for w_clean, w_dup in zip(s_clean["arrivalWindows"], s_dup["arrivalWindows"]):
        assert w_dup["evacRoadKmReached"] == pytest.approx(w_clean["evacRoadKmReached"], abs=1e-3)
        assert w_dup["corridorBreakdownKm"] == w_clean["corridorBreakdownKm"]


