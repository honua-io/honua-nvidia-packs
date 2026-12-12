"""Honua GP Pack entrypoint (`honua.geoai.earth2_fire_weather`).

Executes or replays the two-stage NVIDIA Earth-2 Fire-Weather Cascade
(`nvidia/fourcastnet3` Apache-2.0 -> `nvidia/corrdiff-era5-hrrr` OpenMDW-1.1),
verifies quantitatively against NOAA HRRR 3 km analysis, Santa Cruz surface stations,
and SJSU WIRC `fmrp_2020_08.nc` 10-hr DFMC, and emits governed GeoTIFF COGs,
GeoParquet wind vectors, JSON scorecard, and 3-layer provenance (`provenance.json`, `trace.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from numpy.typing import NDArray
from shapely.geometry import Point

from packs.common.contract import GpContextProtocol, GpResult
from packs.common.provenance import ProvenanceBuilder
from packs.common.terrain_wind_mos import (
    RAWS_ANEMOMETER_HEIGHT_M,
    apply_loglaw_wind_correction,
    canopy_roughness_and_loglaw_factor,
)

from .cascade_runner import (
    DEFAULT_BBOX,
    DEFAULT_INIT_TIME_UTC,
    DEFAULT_VERIFY_TIMESTAMPS,
    CascadeResult,
    load_cascade_npz,
    run_live_earth2_cascade,
    save_cascade_npz,
    summarize_peak_fire_weather,
)
from .verify_hrrr_raws import (
    load_hrrr_verification_nc,
    load_station_observations_parquet,
    load_wirc_dfmc_nc,
    regrid_nearest_2d,
    verify_ensemble_against_hrrr,
    verify_ensemble_against_stations,
    verify_fuel_drying_against_wirc,
)

PROCESS_ID = "honua.geoai.earth2_fire_weather"
NODATA_VAL = -9999.0


def _write_regular_wgs84_cog(
    path: Path,
    bands: list[tuple[str, NDArray[np.float64]]],
    lat_2d: NDArray[np.float64],
    lon_2d: NDArray[np.float64],
    bbox: tuple[float, float, float, float],
    *,
    pixel_deg: float = 0.03,
) -> dict[str, Any]:
    """Regrid curvilinear 3 km fields onto a clean EPSG:4326 Cloud-Optimized GeoTIFF."""
    west, south, east, north = bbox
    width = max(4, int(round((east - west) / pixel_deg)))
    height = max(4, int(round((north - south) / pixel_deg)))
    dx = (east - west) / width
    dy = (north - south) / height

    # Cell centers north-to-south (standard GeoTIFF row order)
    xs = west + (np.arange(width, dtype=np.float64) + 0.5) * dx
    ys = north - (np.arange(height, dtype=np.float64) + 0.5) * dy
    dst_lon, dst_lat = np.meshgrid(xs, ys)
    transform = Affine(dx, 0.0, west, 0.0, -dy, north)

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(bands),
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": transform,
        "nodata": NODATA_VAL,
        "tiled": True,
        "blockxsize": min(256, max(16, (width // 16) * 16)),
        "blockysize": min(256, max(16, (height // 16) * 16)),
        "compress": "DEFLATE",
        "predictor": 3,
    }
    # Ensure block sizes are multiples of 16
    profile["blockxsize"] = max(16, (profile["blockxsize"] // 16) * 16)
    profile["blockysize"] = max(16, (profile["blockysize"] // 16) * 16)

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        for b_idx, (band_name, arr) in enumerate(bands, start=1):
            regridded = regrid_nearest_2d(lat_2d, lon_2d, arr, dst_lat, dst_lon, max_dist_km=8.0)
            out = np.where(np.isfinite(regridded), regridded, NODATA_VAL).astype(np.float32)
            dst.write(out, b_idx)
            dst.set_band_description(b_idx, band_name)

    return {
        "path": str(path),
        "width": width,
        "height": height,
        "bands": [name for name, _ in bands],
        "crs": "EPSG:4326",
    }


def _write_ensemble_vectors_parquet(
    path: Path,
    result: CascadeResult,
    *,
    stride: int = 2,
) -> int:
    """Export 3 km Earth-2 ensemble wind/FWI/DFMC point vectors as WGS84 GeoParquet."""
    rows: list[dict[str, Any]] = []
    geoms: list[Point] = []
    h, w = result.lat_2d.shape
    step = max(1, int(stride))

    buckets = [
        ("era5_corrdiff", result.era5_corrdiff, result.dfmc_10h_era5_corrdiff),
        ("fcn3_corrdiff", result.fcn3_corrdiff, result.dfmc_10h_fcn3_corrdiff),
        ("stormcast_conus", result.stormcast_conus, result.dfmc_10h_stormcast_conus),
    ]
    for mode, ens_bucket, dfmc_bucket in buckets:
        # For hourly StormCast, export every 6th hour + peak timestamps to stay compact (<64 MiB Broker cap)
        ts_list = sorted(ens_bucket.keys())
        if mode == "stormcast_conus" and len(ts_list) > 12:
            ts_list = [t for t in ts_list if t.endswith(("T00:00:00Z", "T06:00:00Z", "T12:00:00Z", "T18:00:00Z"))]
        for ts_iso in ts_list:
            summ = summarize_peak_fire_weather(ens_bucket[ts_iso])
            dfmc_2d = dfmc_bucket.get(ts_iso)
            inv_2d = summ.get("marine_layer_inversion_c")
            llj_2d = summ.get("llj_wind_shear_ms")
            for r in range(0, h, step):
                for c in range(0, w, step):
                    lat_v = float(result.lat_2d[r, c])
                    lon_v = float(result.lon_2d[r, c])
                    if not (np.isfinite(lat_v) and np.isfinite(lon_v)):
                        continue
                    rows.append(
                        {
                            "cascade_mode": mode,
                            "time_utc": ts_iso,
                            "lat": round(lat_v, 5),
                            "lon": round(lon_v, 5),
                            "u10_mean_ms": round(float(summ["u10_mean_ms"][r, c]), 3),
                            "v10_mean_ms": round(float(summ["v10_mean_ms"][r, c]), 3),
                            "wind_mean_ms": round(float(summ["wind_mean_ms"][r, c]), 3),
                            "wind_std_ms": round(float(summ["wind_std_ms"][r, c]), 3),
                            "wind_p90_ms": round(float(summ["wind_p90_ms"][r, c]), 3),
                            "wind_dir_deg": round(float(summ["wind_dir_deg"][r, c]), 1),
                            "t2m_mean_c": round(float(summ["t2m_mean_c"][r, c]), 2),
                            "rh_mean_pct": round(float(summ["rh_mean_pct"][r, c]), 2),
                            "vpd_mean_kpa": round(float(summ["vpd_mean_kpa"][r, c]), 3),
                            "ffwi_mean": round(float(summ["ffwi_mean"][r, c]), 2),
                            "ffwi_p90": round(float(summ["ffwi_p90"][r, c]), 2),
                            "dfmc_10h_pct": round(float(dfmc_2d[r, c]), 2)
                            if dfmc_2d is not None and np.isfinite(dfmc_2d[r, c])
                            else np.nan,
                            "marine_layer_inversion_c": round(float(inv_2d[r, c]), 2)
                            if inv_2d is not None and np.isfinite(inv_2d[r, c])
                            else np.nan,
                            "llj_wind_shear_ms": round(float(llj_2d[r, c]), 2)
                            if llj_2d is not None and np.isfinite(llj_2d[r, c])
                            else np.nan,
                        }
                    )
                    geoms.append(Point(lon_v, lat_v))

    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(path, index=False)
    return int(len(gdf))


def execute(context: GpContextProtocol) -> GpResult:
    """Honua GP Pack `execute(context) -> GpResult` entrypoint."""
    params = dict(context.params)
    workdir = Path(context.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    init_time_utc = str(params.get("init_time_utc", DEFAULT_INIT_TIME_UTC))
    lead_hours = int(params.get("lead_hours", 72))
    raw_bbox = params.get("bbox", list(DEFAULT_BBOX))
    bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
    ensemble_members = int(params.get("ensemble_members", 10))
    use_distilled = bool(params.get("use_distilled_corrdiff", True))
    run_fcn3 = bool(params.get("run_fcn3_stage", True))
    run_era5 = bool(params.get("run_era5_downscale", True))
    run_stormcast = bool(params.get("run_stormcast_stage", True))
    stormcast_init_utc = str(params.get("stormcast_init_utc", "2020-08-18T00:00:00Z"))
    stormcast_lead_hours = int(params.get("stormcast_lead_hours", 48))
    stormcast_members = int(params.get("stormcast_members", 4))
    verify_timestamps = list(params.get("verify_timestamps_utc", DEFAULT_VERIFY_TIMESTAMPS))
    seed = int(params.get("seed", 42))
    vector_stride = int(params.get("vector_stride", 2))
    terrain_roughness_correction = bool(params.get("terrain_roughness_correction", False))
    canopy_height_m = float(params.get("canopy_height_m", 2.0))

    # Optional precomputed archive or local verification inputs (supports param paths or staged filenames)
    precomputed_npz = (
        params.get("precomputed_ensemble_npz")
        or context.inputs.get("precomputed_ensemble_npz")
        or context.inputs.get("earth2_cascade_archive.npz")
    )
    hrrr_path = (
        params.get("hrrr_verification_path")
        or context.inputs.get("hrrr_verification_path")
        or context.inputs.get("czu_hrrr_norcal_202008.nc")
    )
    stations_path = (
        params.get("stations_parquet_path")
        or context.inputs.get("stations_parquet_path")
        or context.inputs.get("czu_station_obs_202008.parquet")
    )
    wirc_path = (
        params.get("wirc_dfmc_path")
        or context.inputs.get("wirc_dfmc_path")
        or context.inputs.get("czu_wirc_dfmc_2020_08.nc")
    )
    wirc_coords_path = (
        params.get("wirc_coords_path")
        or context.inputs.get("wirc_coords_path")
        or context.inputs.get("fmrp_coordinates.nc")
    )

    prov = ProvenanceBuilder(
        process_id=PROCESS_ID,
        model_id="nvidia/fourcastnet3 + nvidia/corrdiff-era5-hrrr + nvidia/stormcast-conus",
        model_weights_sha256="hf:fourcastnet3@76ef0c60 + hf:corrdiff-era5-hrrr@4534aa2d + hf:stormcast-conus@bc8dd783",
        compute_device="gpu-nvidia" if not precomputed_npz else "cpu-replay",
    )

    try:
        context.cancellation.raise_if_cancelled()
        context.progress.report(5.0, "Preparing NVIDIA Earth-2 fire-weather cascade")

        # Step 1: Run live GPU cascade or load precomputed GPU archive
        t0 = prov.start_timer()
        if precomputed_npz is not None:
            npz_path = Path(precomputed_npz)
            if not npz_path.is_file():
                return GpResult.failed(f"Precomputed archive not found: {npz_path}")
            result = load_cascade_npz(npz_path)
            prov.record_step(
                step_id="load_precomputed_cascade",
                name="Load precomputed Earth-2 cascade archive",
                duration_ms=prov.elapsed_ms(t0),
                details={"path": str(npz_path), "grid_shape": list(result.lat_2d.shape)},
            )
        else:
            result = run_live_earth2_cascade(
                init_time_utc=init_time_utc,
                lead_hours=lead_hours,
                verify_timestamps_utc=verify_timestamps,
                bbox=bbox,
                ensemble_members=ensemble_members,
                use_distilled_corrdiff=use_distilled,
                run_fcn3_stage=run_fcn3,
                run_era5_downscale=run_era5,
                run_stormcast_stage=run_stormcast,
                stormcast_init_utc=stormcast_init_utc,
                stormcast_lead_hours=stormcast_lead_hours,
                stormcast_members=stormcast_members,
                seed=seed,
                logger=context.log,
            )
            prov.compute_device = str(result.runtime_meta.get("gpu_name", "cuda"))
            prov.record_step(
                step_id="earth2_gpu_cascade",
                name="Run FourCastNet 3 + CorrDiff CONUS 3 km GPU cascade",
                duration_ms=prov.elapsed_ms(t0),
                details=result.runtime_meta,
            )
            if params.get("save_archive_npz", False):
                save_cascade_npz(result, workdir / "earth2_cascade_archive.npz")

        context.cancellation.raise_if_cancelled()
        context.progress.report(55.0, "Verifying against NOAA HRRR 3 km, surface stations, and SJSU WIRC DFMC")

        # Step 2: Quantitative Verification
        t1 = prov.start_timer()
        scorecard: dict[str, Any] = {
            "schemaVersion": "honua.earth2.verification.v1",
            "processId": PROCESS_ID,
            "init_time_utc": result.init_time_utc,
            "bbox": list(result.bbox),
            "grid_shape": list(result.lat_2d.shape),
            "seed": seed,
            "runtime": result.runtime_meta,
            "fcn3_synoptic_santa_cruz": result.fcn3_synoptic_summary,
            "hrrr_3km_verification": {},
            "station_verification": {},
            "wirc_dfmc_10h_verification": {},
        }

        if hrrr_path and Path(hrrr_path).is_file():
            hrrr_by_time, hrrr_lat, hrrr_lon = load_hrrr_verification_nc(Path(hrrr_path))
            for mode_key, bucket in (
                ("era5_bilinear_baseline", result.era5_bilinear_baseline),
                ("era5_corrdiff", result.era5_corrdiff),
                ("fcn3_corrdiff", result.fcn3_corrdiff),
                ("stormcast_conus", result.stormcast_conus),
            ):
                if bucket:
                    ver = verify_ensemble_against_hrrr(
                        bucket,
                        hrrr_by_time,
                        result.lat_2d,
                        result.lon_2d,
                        hrrr_lat_2d=hrrr_lat,
                        hrrr_lon_2d=hrrr_lon,
                        land_mask_2d=result.land_mask_2d,
                    )
                    if mode_key == "stormcast_conus":
                        ver["boundary_condition_regime"] = (
                            "ERA5-reanalysis-conditioned 3 km hindcast (perfect large-scale forcing; "
                            "not an operational forecast without future boundary conditions)"
                        )
                    scorecard["hrrr_3km_verification"][mode_key] = ver
        else:
            scorecard["hrrr_3km_verification"]["status"] = "skipped_no_hrrr_input"

        if stations_path and Path(stations_path).is_file():
            st_df = load_station_observations_parquet(Path(stations_path))
            for mode_key, bucket, dfmc_b in (
                ("era5_bilinear_baseline", result.era5_bilinear_baseline, result.dfmc_10h_era5_bilinear),
                ("era5_corrdiff", result.era5_corrdiff, result.dfmc_10h_era5_corrdiff),
                ("fcn3_corrdiff", result.fcn3_corrdiff, result.dfmc_10h_fcn3_corrdiff),
                ("stormcast_conus", result.stormcast_conus, result.dfmc_10h_stormcast_conus),
            ):
                if bucket:
                    ver_st = verify_ensemble_against_stations(
                        bucket, result.lat_2d, result.lon_2d, st_df, dfmc_by_time=dfmc_b
                    )
                    if mode_key == "stormcast_conus":
                        ver_st["boundary_condition_regime"] = (
                            "ERA5-reanalysis-conditioned 3 km hindcast"
                        )
                    scorecard["station_verification"][mode_key] = ver_st
        else:
            scorecard["station_verification"]["status"] = "skipped_no_station_input"

        if wirc_path and Path(wirc_path).is_file():
            all_ts = sorted(
                set(result.dfmc_10h_era5_bilinear.keys())
                | set(result.dfmc_10h_era5_corrdiff.keys())
                | set(result.dfmc_10h_fcn3_corrdiff.keys())
                | set(result.dfmc_10h_stormcast_conus.keys())
            )
            wirc_by_time, wirc_lat, wirc_lon = load_wirc_dfmc_nc(
                Path(wirc_path),
                coords_path=Path(wirc_coords_path) if wirc_coords_path else None,
                target_timestamps=all_ts,
            )
            for mode_key, dfmc_b in (
                ("era5_bilinear_baseline", result.dfmc_10h_era5_bilinear),
                ("era5_corrdiff", result.dfmc_10h_era5_corrdiff),
                ("fcn3_corrdiff", result.dfmc_10h_fcn3_corrdiff),
                ("stormcast_conus", result.dfmc_10h_stormcast_conus),
            ):
                if dfmc_b:
                    scorecard["wirc_dfmc_10h_verification"][mode_key] = verify_fuel_drying_against_wirc(
                        dfmc_b,
                        result.lat_2d,
                        result.lon_2d,
                        wirc_by_time,
                        wirc_lat,
                        wirc_lon,
                    )
        else:
            scorecard["wirc_dfmc_10h_verification"]["status"] = "skipped_no_wirc_input"

        prov.record_step(
            step_id="verify_hrrr_stations_wirc",
            name="Verify Earth-2 cascade vs. NOAA HRRR, surface stations, and WIRC DFMC",
            duration_ms=prov.elapsed_ms(t1),
            details={
                "has_hrrr": bool(hrrr_path and Path(hrrr_path).is_file()),
                "has_stations": bool(stations_path and Path(stations_path).is_file()),
                "has_wirc": bool(wirc_path and Path(wirc_path).is_file()),
            },
        )

        # Step 3: Export governed GeoTIFF COGs, GeoParquet vectors, and scorecard
        context.progress.report(80.0, "Exporting 3 km GeoTIFF COGs, GeoParquet vectors, and provenance")
        t2 = prov.start_timer()

        # Pick peak fire-weather timestamp (prefer 2020-08-19T00Z or max mean FFWI timestamp)
        primary_bucket = result.era5_corrdiff or result.fcn3_corrdiff
        if not primary_bucket:
            return GpResult.failed("Cascade produced neither ERA5->CorrDiff nor FCN3->CorrDiff outputs.")

        peak_ts = max(
            sorted(primary_bucket.keys()),
            key=lambda ts: float(np.nanmean(primary_bucket[ts]["ffwi"])),
        )
        peak_summary = summarize_peak_fire_weather(primary_bucket[peak_ts])
        scorecard["peak_fire_weather_timestamp_utc"] = peak_ts

        wind_fwi_bands = [
            ("wind_mean_ms", peak_summary["wind_mean_ms"]),
            ("wind_std_ms", peak_summary["wind_std_ms"]),
            ("wind_p90_ms", peak_summary["wind_p90_ms"]),
            ("t2m_mean_c", peak_summary["t2m_mean_c"]),
            ("rh_mean_pct", peak_summary["rh_mean_pct"]),
            ("vpd_mean_kpa", peak_summary["vpd_mean_kpa"]),
            ("ffwi_mean", peak_summary["ffwi_mean"]),
            ("ffwi_p90", peak_summary["ffwi_p90"]),
        ]
        if "marine_layer_inversion_c" in peak_summary:
            wind_fwi_bands.append(("marine_layer_inversion_c", peak_summary["marine_layer_inversion_c"]))
        if "llj_wind_shear_ms" in peak_summary:
            wind_fwi_bands.append(("llj_wind_shear_ms", peak_summary["llj_wind_shear_ms"]))

        if terrain_roughness_correction:
            z0_m, loglaw_factor = canopy_roughness_and_loglaw_factor(canopy_height_m)
            wind_mean_6m, _, _ = apply_loglaw_wind_correction(peak_summary["wind_mean_ms"], canopy_height_m)
            wind_p90_6m, _, _ = apply_loglaw_wind_correction(peak_summary["wind_p90_ms"], canopy_height_m)
            wind_fwi_bands.append(("wind_mean_6m_ms", wind_mean_6m))
            wind_fwi_bands.append(("wind_p90_6m_ms", wind_p90_6m))
            scorecard["terrain_roughness_correction"] = {
                "enabled": True,
                "target_height_m": RAWS_ANEMOMETER_HEIGHT_M,
                "canopy_height_m": round(canopy_height_m, 3),
                "z0_m": round(z0_m, 4),
                "loglaw_factor": round(loglaw_factor, 4),
                "peak_wind_mean_10m_ms": round(float(np.nanmean(peak_summary["wind_mean_ms"])), 4),
                "peak_wind_mean_6m_ms": round(float(np.nanmean(wind_mean_6m)), 4),
            }
        else:
            scorecard["terrain_roughness_correction"] = {"enabled": False}

        wind_fwi_path = workdir / "earth2_corrdiff_wind_fwi_3km.tif"
        wind_cog_meta = _write_regular_wgs84_cog(
            wind_fwi_path,
            wind_fwi_bands,
            result.lat_2d,
            result.lon_2d,
            result.bbox,
        )

        # Record 3-D boundary-layer summary in scorecard if present
        if "marine_layer_inversion_c" in peak_summary:
            inv_arr = peak_summary["marine_layer_inversion_c"]
            llj_arr = peak_summary["llj_wind_shear_ms"]
            scorecard["boundary_layer_3d_summary"] = {
                "timestamp_utc": peak_ts,
                "marine_layer_inversion_c_mean": round(float(np.nanmean(inv_arr)), 3),
                "marine_layer_inversion_c_p90": round(float(np.nanpercentile(inv_arr, 90.0)), 3),
                "marine_layer_inversion_c_p10": round(float(np.nanpercentile(inv_arr, 10.0)), 3),
                "llj_wind_shear_ms_mean": round(float(np.nanmean(llj_arr)), 3),
                "llj_wind_shear_ms_p90": round(float(np.nanpercentile(llj_arr, 90.0)), 3),
            }

        # Fuel drying 3 km COG: stack initial, mid, and final 10-hr DFMC + net drying delta
        dfmc_bucket = (
            result.dfmc_10h_stormcast_conus
            or result.dfmc_10h_fcn3_corrdiff
            or result.dfmc_10h_era5_corrdiff
        )
        dfmc_times = sorted(dfmc_bucket.keys())
        dfmc_start = dfmc_bucket[dfmc_times[0]]
        dfmc_end = dfmc_bucket[dfmc_times[-1]]
        dfmc_min = np.nanmin(np.stack([dfmc_bucket[t] for t in dfmc_times], axis=0), axis=0)
        dfmc_delta = dfmc_end - dfmc_start

        fuel_cog_path = workdir / "earth2_fuel_drying_3km.tif"
        fuel_cog_meta = _write_regular_wgs84_cog(
            fuel_cog_path,
            [
                ("dfmc_10h_start_pct", dfmc_start),
                ("dfmc_10h_end_pct", dfmc_end),
                ("dfmc_10h_min_pct", dfmc_min),
                ("dfmc_10h_delta_pct", dfmc_delta),
            ],
            result.lat_2d,
            result.lon_2d,
            result.bbox,
        )

        vectors_path = workdir / "earth2_ensemble_vectors.parquet"
        n_vectors = _write_ensemble_vectors_parquet(vectors_path, result, stride=vector_stride)

        scorecard_path = workdir / "earth2_verification_scorecard.json"
        scorecard_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

        prov.record_step(
            step_id="export_artifacts",
            name="Write 3 km COGs, GeoParquet vectors, and verification scorecard",
            duration_ms=prov.elapsed_ms(t2),
            details={
                "peak_timestamp_utc": peak_ts,
                "wind_cog": wind_cog_meta,
                "fuel_cog": fuel_cog_meta,
                "n_ensemble_vectors": n_vectors,
            },
        )

        trace_path = workdir / "trace.json"
        prov.write_trace(trace_path)

        prov_path = workdir / "provenance.json"
        artifact_map = {
            "earth2_corrdiff_wind_fwi_3km.tif": wind_fwi_path,
            "earth2_fuel_drying_3km.tif": fuel_cog_path,
            "earth2_ensemble_vectors.parquet": vectors_path,
            "earth2_verification_scorecard.json": scorecard_path,
            "trace.json": trace_path,
        }
        prov.write_provenance(
            prov_path,
            inputs={
                "init_time_utc": init_time_utc,
                "lead_hours": lead_hours,
                "bbox": list(bbox),
                "ensemble_members": ensemble_members,
                "use_distilled_corrdiff": use_distilled,
                "seed": seed,
            },
            summary={
                "peak_fire_weather_timestamp_utc": peak_ts,
                "n_ensemble_vectors": n_vectors,
                "hrrr_verified": "era5_corrdiff" in scorecard["hrrr_3km_verification"]
                or "fcn3_corrdiff" in scorecard["hrrr_3km_verification"],
                "stations_verified": "era5_corrdiff" in scorecard["station_verification"]
                or "fcn3_corrdiff" in scorecard["station_verification"],
                "wirc_dfmc_verified": "era5_corrdiff" in scorecard["wirc_dfmc_10h_verification"]
                or "fcn3_corrdiff" in scorecard["wirc_dfmc_10h_verification"],
            },
            artifact_paths=artifact_map,
        )

        for name, p in {**artifact_map, "provenance.json": prov_path}.items():
            context.output.add_artifact(name, p)

        context.progress.report(100.0, "Earth-2 fire-weather cascade complete")
        return GpResult.succeeded(
            f"Earth-2 fire-weather cascade finished ({n_vectors} ensemble vectors, peak={peak_ts})."
        )
    except Exception as exc:
        context.log.warn(f"Earth-2 pack failed: {exc}")
        return GpResult.failed(f"Earth-2 fire-weather pack error: {exc}")
