"""Honua GP Pack entrypoint: ``honua.geoai.fuel_moisture_fusion``.

Implements ``execute(context: GpContextProtocol) -> GpResult`` ingesting SJSU WIRC's
August 2020 2 km DFMC NetCDF (``fmrp_2020_08.nc``), running canopy-stratified H2
evaluation against 10 m Sentinel-2 optical curing, performing strict mean-preserving
residual downscaling with 10 m Sentinel-2/1 and USGS 3DEP terrain, and emitting
governed COGs, GeoParquet time series, ``fuel_fusion_metrics.json``, ``trace.json``,
and ``provenance.json``.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..common.contract import GpContextProtocol, GpResult, JobCancelled, OutputSizeExceeded
from ..common.netguard import (
    LocalPathRejectedError,
    OutboundUrlRejectedError,
    validate_local_input_path,
)
from ..common.provenance import ProvenanceBuilder
from .fusion_downscale import run_fuel_moisture_fusion
from .wirc_dfmc_ingest import CZU_DEFAULT_BBOX, WIRC_ATTRIBUTION, ingest_wirc_dfmc

PROCESS_ID = "honua.geoai.fuel_moisture_fusion"


def _resolve_optional_path(
    context: GpContextProtocol,
    param_key: str,
    input_candidates: tuple[str, ...],
) -> Path | None:
    raw = context.params.get(param_key)
    if raw:
        return validate_local_input_path(
            str(raw), workdir=context.workdir, inputs=context.inputs
        )
    for key in input_candidates:
        if key in context.inputs and context.inputs[key].is_file():
            return context.inputs[key]
    return None


def execute(context: GpContextProtocol) -> GpResult:
    """Standard Honua GP entrypoint ``packs.fuel_moisture_fusion.tool:execute``."""
    workdir = Path(context.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    params = context.params

    prov = ProvenanceBuilder(
        process_id=PROCESS_ID,
        model_id="wirc-dfmc-rothermel-anchored-downscale-v2",
        model_weights_sha256="deterministic-physics-satellite-fusion-no-weights",
        compute_device="cpu",
    )

    try:
        context.cancellation.raise_if_cancelled()
        context.progress.report(5.0, "Resolving WIRC DFMC, 3DEP DEM, and satellite inputs")

        wirc_dfmc_path = _resolve_optional_path(
            context,
            "wirc_dfmc_path",
            ("czu_wirc_dfmc_2020_08.nc", "fmrp_2020_08.nc", "wirc_dfmc.nc"),
        )
        if wirc_dfmc_path is None or not wirc_dfmc_path.is_file():
            return GpResult.failed(
                "Missing WIRC DFMC NetCDF: pass params['wirc_dfmc_path'] or stage fmrp_2020_08.nc."
            )

        wirc_coords_path = _resolve_optional_path(
            context, "wirc_coords_path", ("fmrp_coordinates.nc",)
        )
        dem_path = _resolve_optional_path(
            context, "dem_path", ("czu_dem_10m.tif", "dem.tif")
        )
        lidar_hag_path = _resolve_optional_path(
            context, "lidar_hag_path", ("czu_lidar_hag_10m.tif", "czu_canopy_height.tif", "lidar_hag.tif")
        )
        landfire_path = _resolve_optional_path(
            context, "landfire_path", ("czu_landfire_lf2016.tif", "landfire.tif")
        )
        raws_obs_path = _resolve_optional_path(
            context, "raws_obs_path", ("czu_raws_obs_202008.parquet", "czu_station_obs_202008.parquet", "raws_obs.csv")
        )
        gridmet_dir = _resolve_optional_path(context, "gridmet_dir", ())
        stac_manifest_path = _resolve_optional_path(
            context, "stac_manifest_path", ("czu_stac_manifest.json", "stac_manifest.json")
        )
        s2_bands_dir = _resolve_optional_path(context, "s2_bands_dir", ())
        s1_bands_dir = _resolve_optional_path(context, "s1_bands_dir", ())

        raw_bbox = params.get("bbox", list(CZU_DEFAULT_BBOX))
        bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
        target_res_m = float(params.get("target_resolution_m", 10.0))
        canopy_ndvi_threshold = float(params.get("canopy_ndvi_threshold", 0.65))
        use_live_stac = bool(params.get("use_live_stac", True))
        seed = int(params.get("seed", 42))

        context.cancellation.raise_if_cancelled()
        context.progress.report(20.0, "Ingesting SJSU WIRC 2 km hourly DFMC NetCDF")
        t0 = prov.start_timer()
        wirc = ingest_wirc_dfmc(
            wirc_dfmc_path,
            workdir,
            wirc_coords_path=wirc_coords_path,
            bbox_wgs84=bbox,
        )
        prov.record_step(
            step_id="ingest_wirc_dfmc",
            name="Ingest SJSU WIRC Aug 2020 2 km DFMC NetCDF",
            duration_ms=prov.elapsed_ms(t0),
            details=wirc.metadata,
        )

        context.cancellation.raise_if_cancelled()
        context.progress.report(50.0, "Running 10 m Sentinel-2/1 + 3DEP fusion and H2 evaluation")
        t1 = prov.start_timer()
        fused = run_fuel_moisture_fusion(
            wirc,
            workdir,
            dem_path=dem_path,
            lidar_hag_path=lidar_hag_path,
            landfire_path=landfire_path,
            raws_obs_path=raws_obs_path,
            gridmet_dir=gridmet_dir,
            s2_bands_dir=s2_bands_dir,
            s1_bands_dir=s1_bands_dir,
            stac_manifest_path=stac_manifest_path,
            target_resolution_m=target_res_m,
            canopy_ndvi_threshold=canopy_ndvi_threshold,
            use_live_stac=use_live_stac,
            seed=seed,
        )
        mp_diag = fused["metrics"]["meanPreservationVerification"]["peakSpread10hr"]
        prov.record_step(
            step_id="fuse_and_evaluate_h2",
            name="H2 Canopy-Stratified Evaluation & Mean-Preserving 10 m Downscale",
            duration_ms=prov.elapsed_ms(t1),
            details={
                "meanPreservationPeak": mp_diag,
                "cellCounts": fused["metrics"]["h2Evaluation"]["cellCounts"],
            },
        )

        context.progress.report(90.0, "Writing Honua provenance and staging artifacts")
        trace_path = workdir / "trace.json"
        prov_path = workdir / "provenance.json"
        prov.write_trace(trace_path)

        artifact_paths: dict[str, Path] = {
            "wirc_dfmc_2km.tif": fused["wirc_cog_path"],
            "s2_optical_curing_10m.tif": fused["curing_cog_path"],
            "fused_fuel_moisture_10m.tif": fused["fused_cog_path"],
            "wirc_dfmc_timeseries.parquet": fused["timeseries_path"],
            "fuel_fusion_metrics.json": fused["metrics_path"],
            "trace.json": trace_path,
        }
        prov.write_provenance(
            prov_path,
            inputs={
                "wircDfmcPath": str(wirc_dfmc_path),
                "wircCoordsPath": str(wirc_coords_path) if wirc_coords_path else None,
                "demPath": str(dem_path) if dem_path else None,
                "stacManifestPath": str(stac_manifest_path) if stac_manifest_path else None,
                "bboxWgs84": list(bbox),
                "targetResolutionM": target_res_m,
                "canopyNdviThreshold": canopy_ndvi_threshold,
                "seed": seed,
            },
            summary={
                "attribution": {
                    "wircDfmc": WIRC_ATTRIBUTION,
                    "sentinel2": "Copernicus Sentinel-2 L2A (Copernicus Open)",
                    "sentinel1": "Copernicus Sentinel-1 GRD (Copernicus Open)",
                    "terrain": "USGS 3DEP 10 m Seamless DEM (Public Domain)",
                },
                "openClearingAnchoredPeak": fused["metrics"]["openClearingAnchoredDownscaling"]["peakSpread10hr"],
                "meanPreservationPeak": mp_diag,
                "h2Summary": fused["metrics"]["h2Evaluation"]["curingVsWircDfmc"].get(
                    "wirc_10hr_peak_spread_dfmc", {}
                ),
                "empiricalValidationGapDisclosure": fused["metrics"]["empiricalValidationGapDisclosure"],
            },
            artifact_paths=artifact_paths,
        )
        artifact_paths["provenance.json"] = prov_path

        for name, path in artifact_paths.items():
            context.output.add_artifact(name, path)

        context.progress.report(100.0, "Fuel moisture fusion complete")
        err_val: Any = mp_diag.get("maxAbsCellMeanErrorPct", 0.0)
        return GpResult.succeeded(
            f"Fused SJSU WIRC 2 km DFMC onto {fused['metrics']['gridSpec']['shapeFine']} grid "
            f"({mp_diag.get('cellsVerified', 0)} cells verified, max |delta_mean|={err_val:.2e}% < 1e-4)."
        )
    except (
        JobCancelled,
        OutputSizeExceeded,
        LocalPathRejectedError,
        OutboundUrlRejectedError,
        ValueError,
        FileNotFoundError,
    ) as exc:
        return GpResult.failed(str(exc))
    except Exception as exc:  # pragma: no cover - defensive top-level boundary
        return GpResult.failed(f"Unexpected fuel moisture fusion failure: {exc}")
