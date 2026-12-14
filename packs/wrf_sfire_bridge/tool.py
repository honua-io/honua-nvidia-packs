"""Honua GP Pack entrypoint: ``honua.geoai.wrf_sfire_bridge``.

Implements ``execute(context: GpContextProtocol) -> GpResult`` converting OpenWFM
WRF-SFIRE ``wrfout`` NetCDF files into governed arrival-time isochrones GeoParquet,
heat-flux COGs, automated structure & evacuation-corridor exposure summaries, and
3-layer Honua provenance (``trace.json`` + ``provenance.json``).

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..common.contract import GpContextProtocol, GpResult, JobCancelled, OutputSizeExceeded
from ..common.netguard import LocalPathRejectedError, validate_local_input_path
from ..common.provenance import ProvenanceBuilder
from .exposure_join import DEFAULT_ISOCHRONE_HOURS, build_exposure_products
from .wrfout_parser import (
    build_czu_viirs_anchored_wrfout,
    build_czu_wrfout_benchmark,
    parse_wrfout_netcdf,
)

PROCESS_ID = "honua.geoai.wrf_sfire_bridge"


def _resolve_optional_path(
    context: GpContextProtocol,
    param_key: str,
    input_candidates: tuple[str, ...],
) -> Path | None:
    raw = context.params.get(param_key)
    if raw:
        validated = validate_local_input_path(
            str(raw), workdir=context.workdir, inputs=context.inputs
        )
        return validated
    for key in input_candidates:
        if key in context.inputs and context.inputs[key].is_file():
            return context.inputs[key]
    return None


def execute(context: GpContextProtocol) -> GpResult:
    """Standard Honua GP entrypoint ``packs.wrf_sfire_bridge.tool:execute``."""
    workdir = Path(context.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    params = context.params

    prov = ProvenanceBuilder(
        process_id=PROCESS_ID,
        model_id="openwfm-wrf-sfire-bridge-v1",
        model_weights_sha256="deterministic-physics-bridge-no-weights",
        compute_device="cpu",
    )

    try:
        context.cancellation.raise_if_cancelled()
        context.progress.report(5.0, "Resolving WRF-SFIRE wrfout and exposure inputs")

        wrfout_path = _resolve_optional_path(
            context, "wrfout_path", ("wrfout.nc", "wrfout_d01.nc")
        )
        feds_perimeters_path = _resolve_optional_path(
            context,
            "feds_perimeters_path",
            ("czu_feds_viirs_perimeters.parquet", "feds_perimeters.parquet", "feds_perimeters.fgb"),
        )
        structures_path = _resolve_optional_path(
            context, "structures_path", ("structures.parquet", "czu_dins_structures.parquet")
        )
        evac_roads_path = _resolve_optional_path(
            context, "evac_roads_path", ("evac_roads.parquet", "czu_evac_roads.parquet")
        )
        perimeter_path = _resolve_optional_path(
            context, "perimeter_path", ("perimeter.parquet", "czu_mtbs_perimeter.parquet")
        )
        dem_path = _resolve_optional_path(
            context, "dem_path", ("dem.tif", "czu_dem_10m.tif")
        )
        wirc_dfmc_path = _resolve_optional_path(
            context, "wirc_dfmc_2km_path", ("wirc_dfmc_2km.tif",)
        )

        custom_iso = params.get("isochrone_hours")
        isochrone_hours = tuple(
            float(h) for h in (custom_iso if custom_iso is not None else DEFAULT_ISOCHRONE_HOURS)
        )
        grid_resolution_m = float(params.get("grid_resolution_m", 50.0))
        allow_synthetic = bool(params.get("allow_synthetic_benchmark", True))
        seed = int(params.get("seed", 42))

        generated_benchmark = False
        if wrfout_path is None or not wrfout_path.is_file():
            if feds_perimeters_path is not None and feds_perimeters_path.is_file():
                t0 = prov.start_timer()
                context.progress.report(
                    18.0, "Encoding observed FEDS 12-hr VIIRS progression into OpenWFM wrfout schema"
                )
                wrfout_path = workdir / "czu_viirs_feds_wrfout_schema.nc"
                wrfout_path, rec_hours = build_czu_viirs_anchored_wrfout(
                    wrfout_path,
                    feds_perimeters_path,
                    wirc_dfmc_2km_path=wirc_dfmc_path,
                )
                if custom_iso is None and rec_hours:
                    isochrone_hours = tuple(rec_hours)
                generated_benchmark = True
                prov.record_step(
                    step_id="encode_viirs_feds_wrfout",
                    name="Encode Observed FEDS 12-hr VIIRS Progression into OpenWFM wrfout Schema",
                    duration_ms=prov.elapsed_ms(t0),
                    details={
                        "wrfoutPath": str(wrfout_path),
                        "fedsPerimetersPath": str(feds_perimeters_path),
                        "anchoredToWircDfmc": bool(wirc_dfmc_path and wirc_dfmc_path.is_file()),
                        "isochroneHours": list(isochrone_hours),
                    },
                )
            else:
                if not allow_synthetic:
                    return GpResult.failed(
                        "Missing wrfout_path (and feds_perimeters_path) with allow_synthetic_benchmark=False."
                    )
                t0 = prov.start_timer()
                context.progress.report(18.0, "Building deterministic CZU WRF-SFIRE schema benchmark")
                wrfout_path = workdir / "czu_wrfout_d01_2020-08-18_benchmark.nc"
                build_czu_wrfout_benchmark(
                    wrfout_path,
                    perimeter_path=perimeter_path,
                    dem_path=dem_path,
                    wirc_dfmc_2km_path=wirc_dfmc_path,
                    seed=seed,
                )
                generated_benchmark = True
                prov.record_step(
                    step_id="build_wrfout_benchmark",
                    name="Build CZU WRF-SFIRE Schema Benchmark NetCDF",
                    duration_ms=prov.elapsed_ms(t0),
                    details={
                        "wrfoutPath": str(wrfout_path),
                        "anchoredToPerimeter": bool(perimeter_path and perimeter_path.is_file()),
                        "anchoredToDem": bool(dem_path and dem_path.is_file()),
                        "anchoredToWircDfmc": bool(wirc_dfmc_path and wirc_dfmc_path.is_file()),
                        "seed": seed,
                    },
                )

        context.cancellation.raise_if_cancelled()
        context.progress.report(35.0, "Parsing OpenWFM WRF-SFIRE NetCDF variables and trimming subgrid")
        t1 = prov.start_timer()
        ds = parse_wrfout_netcdf(wrfout_path)
        prov.record_step(
            step_id="parse_wrfout",
            name="Parse OpenWFM WRF-SFIRE wrfout NetCDF",
            duration_ms=prov.elapsed_ms(t1),
            details=ds.summary_dict(),
        )

        context.cancellation.raise_if_cancelled()
        context.progress.report(65.0, "Polygonizing TIGN_G isochrones and joining structures & corridors")
        t2 = prov.start_timer()
        products = build_exposure_products(
            ds,
            workdir,
            structures_path=structures_path,
            evac_roads_path=evac_roads_path,
            isochrone_hours=isochrone_hours,
            grid_resolution_m=grid_resolution_m,
        )
        prov.record_step(
            step_id="exposure_join",
            name="Polygonize Arrival Isochrones & Compute Operational Exposure",
            duration_ms=prov.elapsed_ms(t2),
            details={
                "isochroneWindows": len(products["summary"]["arrivalWindows"]),
                "totalStructuresEvaluated": products["summary"]["exposureInputs"]["totalStructuresEvaluated"],
                "totalEvacRoadKmEvaluated": products["summary"]["exposureInputs"]["totalEvacRoadKmEvaluated"],
            },
        )

        context.progress.report(90.0, "Writing Honua provenance and staging artifacts")
        trace_path = workdir / "trace.json"
        prov_path = workdir / "provenance.json"
        prov.write_trace(trace_path)

        artifact_paths: dict[str, Path] = {
            "wrf_sfire_isochrones.parquet": products["isochrones_path"],
            "wrf_sfire_heat_flux.tif": products["heat_flux_cog_path"],
            "wrf_sfire_exposure_summary.json": products["summary_path"],
            "trace.json": trace_path,
        }
        prov.write_provenance(
            prov_path,
            inputs={
                "wrfoutPath": str(wrfout_path),
                "generatedSyntheticBenchmark": generated_benchmark,
                "isSyntheticBenchmark": ds.is_synthetic_benchmark,
                "structuresPath": str(structures_path) if structures_path else None,
                "evacRoadsPath": str(evac_roads_path) if evac_roads_path else None,
                "isochroneHours": list(isochrone_hours),
                "gridResolutionM": grid_resolution_m,
            },
            summary={
                "wrfout": ds.summary_dict(),
                "arrivalWindows": products["summary"]["arrivalWindows"],
                "attribution": {
                    "openwfmSchema": "OpenWFM WRF-SFIRE Registry/registry.fire (BSD / Public Domain)",
                    "structures": "CAL FIRE DINS Post-Fire Damage Inspection (CC BY 4.0)",
                    "evacuationCorridors": "OpenStreetMap contributors (ODbL)",
                },
            },
            artifact_paths=artifact_paths,
        )
        artifact_paths["provenance.json"] = prov_path

        for name, path in artifact_paths.items():
            context.output.add_artifact(name, path)

        context.progress.report(100.0, "WRF-SFIRE operational GIS exposure bridge complete")
        last_win: dict[str, Any] = (
            products["summary"]["arrivalWindows"][-1]
            if products["summary"]["arrivalWindows"]
            else {}
        )
        return GpResult.succeeded(
            f"Parsed WRF-SFIRE subgrid ({ds.trimmed_subgrid_shape[0]}x{ds.trimmed_subgrid_shape[1]}, "
            f"sr={ds.sr_x}x{ds.sr_y}, trimmed {ds.trimmed_rows}x{ds.trimmed_cols}); "
            f"final window reached {last_win.get('structuresReached', 0)} structures and "
            f"{last_win.get('evacRoadKmReached', 0.0)} km of evacuation roads."
        )
    except (JobCancelled, OutputSizeExceeded, LocalPathRejectedError, ValueError, FileNotFoundError) as exc:
        return GpResult.failed(str(exc))
    except Exception as exc:  # pragma: no cover - defensive top-level boundary
        return GpResult.failed(f"Unexpected WRF-SFIRE bridge failure: {exc}")
