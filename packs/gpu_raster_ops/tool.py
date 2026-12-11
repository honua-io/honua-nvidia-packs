"""Unified Honua GPU Raster & Surface Geoprocessing pack entrypoint.

Implements Honua's pure Apache-2.0 ``execute(context: GpContextProtocol) -> GpResult``
dispatcher for three pilot GPU-accelerated raster operations:
  - ``surface.hillshade`` -> ``hillshade.tif`` (tiled LZW/DEFLATE COG)
  - ``surface.viewshed`` -> ``viewshed.tif`` (tiled binary 0/255 visibility COG, NoData preserved)
  - ``raster.zonal-statistics`` -> ``zonal_stats.parquet`` + ``zonal_stats.json``

Every run emits 3-layer drill-down provenance (``trace.json`` + ``provenance.json``
+ GPU telemetry + output SHA-256 digests) strictly within Honua's 64 MiB Job
Artifact Broker cap.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from ..common.contract import (
    BROKER_MAX_TOTAL_BYTES,
    GpContextProtocol,
    GpResult,
    JobCancelled,
    OutputSizeExceeded,
)
from ..common.netguard import LocalPathRejectedError, OutboundUrlRejectedError
from ..common.provenance import ProvenanceBuilder
from .io_tiling import (
    DEFAULT_HILLSHADE_HALO_PX,
    DEFAULT_TILE_PX,
    resolve_torch_device,
    validate_raster_source,
)
from .kernels_terrain import run_hillshade_tiled
from .kernels_viewshed import DEFAULT_REFRACTION_COEFF, run_viewshed_tiled
from .kernels_zonal import run_zonal_statistics_tiled

PROCESS_ID = "honua.gpu.raster_ops"
SUPPORTED_OPERATIONS: frozenset[str] = frozenset(
    {
        "surface.hillshade",
        "surface.viewshed",
        "raster.zonal-statistics",
    }
)


def _param_first(params: Any, *keys: str, default: Any = None) -> Any:
    """Read the first present non-None parameter from a list of canonical/alias keys."""
    for key in keys:
        if key in params and params[key] is not None:
            return params[key]
    return default


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _resolve_raster_input(context: GpContextProtocol) -> str:
    """Resolve input raster from params (`source` / aliases / base64) or staged inputs."""
    params = context.params
    raw_source = _param_first(params, "source", "source_path", "dem_path", "raster_url")
    if raw_source is not None:
        raw_str = str(raw_source).strip()
        if raw_str.startswith("data:image/tiff;base64,"):
            payload = raw_str.split(",", 1)[1]
            staged = context.workdir / "_staged_source.tif"
            staged.write_bytes(base64.b64decode(payload))
            return str(staged)
        return raw_str

    source_b64 = _param_first(params, "source_base64", "sourceBase64")
    if source_b64:
        staged = context.workdir / "_staged_source.tif"
        staged.write_bytes(base64.b64decode(str(source_b64)))
        return str(staged)

    for candidate in ("source.tif", "dem.tif", "input.tif", "raster.tif"):
        if candidate in context.inputs and context.inputs[candidate].is_file():
            return str(context.inputs[candidate])

    for name, path in context.inputs.items():
        if name.lower().endswith((".tif", ".tiff")) and path.is_file():
            return str(path)

    raise ValueError(
        "Missing input raster: provide params['source'] (local file or allowlisted HTTPS COG URL) "
        "or stage a GeoTIFF in context.inputs."
    )


def _resolve_zones_input(context: GpContextProtocol) -> Any:
    """Resolve zone polygons from params (`zones` / aliases) or staged inputs."""
    params = context.params
    zones = _param_first(params, "zones", "zones_path", "zones_geojson", "zonesGeoJson")
    if zones is not None:
        return zones

    for candidate in ("zones.parquet", "zones.geoparquet", "zones.geojson", "zones.json"):
        if candidate in context.inputs and context.inputs[candidate].is_file():
            return context.inputs[candidate]

    for name, path in context.inputs.items():
        if name.lower().endswith((".parquet", ".geoparquet", ".geojson")) and path.is_file():
            return path

    raise ValueError(
        "Missing zone polygons for raster.zonal-statistics: provide params['zones'] "
        "(GeoJSON/GeoParquet path or inline/base64 GeoJSON) or stage zones in context.inputs."
    )


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True if ``exc`` is a PyTorch CUDA out-of-memory error."""
    try:
        import torch

        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:
        pass
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _release_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def execute(context: GpContextProtocol) -> GpResult:
    """Unified dispatcher entrypoint ``packs.gpu_raster_ops.tool:execute``."""
    params = context.params
    workdir = Path(context.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    operation = str(_param_first(params, "operation", "process_id", "processId", default="")).strip()
    if operation not in SUPPORTED_OPERATIONS:
        return GpResult.failed(
            f"Unsupported operation {operation!r}. Must be one of: {sorted(SUPPORTED_OPERATIONS)}."
        )

    device_pref = str(_param_first(params, "device", "computeDevice", default="auto"))
    tile_px = int(_param_first(params, "tile_px", "tilePx", default=DEFAULT_TILE_PX))
    band = int(_param_first(params, "band", default=1))
    compression = str(_param_first(params, "compression", default="DEFLATE")).upper()
    as_cog = _as_bool(_param_first(params, "as_cog", "asCog", default=True), default=True)
    # Security: NEVER read allowed_hosts/allowedHosts from untrusted context.params;
    # outbound host allowlists come strictly from operator environment variables
    # (HONUA_ALLOWED_RASTER_HOSTS / HONUA_ALLOWED_STAC_HOSTS) or curated defaults.

    try:
        context.cancellation.raise_if_cancelled()
        _, dev_tel = resolve_torch_device(device_pref)

        prov = ProvenanceBuilder(
            process_id=operation,
            model_id=f"{PROCESS_ID}/{operation}",
            model_weights_sha256="deterministic-analytical-kernel",
            compute_device=dev_tel.device_str,
        )

        context.progress.report(5.0, f"Validating inputs for {operation}")
        t0 = prov.start_timer()
        raw_source = _resolve_raster_input(context)
        validated_source = validate_raster_source(
            raw_source,
            workdir=workdir,
            inputs=context.inputs,
        )
        prov.record_step(
            step_id="resolve_inputs",
            name="Validate Raster Source & Resolve PyTorch Device",
            duration_ms=prov.elapsed_ms(t0),
            details={
                "operation": operation,
                "packId": PROCESS_ID,
                "source": validated_source,
                "band": band,
                "tilePx": tile_px,
                "device": dev_tel.device_str,
                "deviceName": dev_tel.device_name,
                "torchVersion": dev_tel.torch_version,
                "cudaAvailable": dev_tel.cuda_available,
                "cudaVersion": dev_tel.cuda_version,
                "fallbackReason": dev_tel.fallback_reason,
            },
        )

        artifact_map: dict[str, Path] = {}
        inputs_meta: dict[str, Any] = {
            "packId": PROCESS_ID,
            "operation": operation,
            "source": validated_source,
            "band": band,
            "tilePx": tile_px,
            "compression": compression,
        }
        summary: dict[str, Any] = {}
        gpu_telemetry: dict[str, Any] = {
            "device": dev_tel.device_str,
            "deviceName": dev_tel.device_name,
            "torchVersion": dev_tel.torch_version,
            "cudaAvailable": dev_tel.cuda_available,
            "cudaVersion": dev_tel.cuda_version,
            "fallbackReason": dev_tel.fallback_reason,
        }

        t_exec = prov.start_timer()
        if operation == "surface.hillshade":
            azimuth = float(_param_first(params, "azimuth", default=315.0))
            altitude = float(_param_first(params, "altitude", default=45.0))
            z_factor = float(_param_first(params, "z_factor", "zFactor", default=1.0))
            scale_raw = _param_first(params, "scale", default=None)
            scale = float(scale_raw) if scale_raw is not None else None
            output_dtype = str(_param_first(params, "output_dtype", "outputDtype", default="uint8")).lower()
            compute_edges = _as_bool(
                _param_first(params, "compute_edges", "computeEdges", default=False), default=False
            )
            halo_px = int(_param_first(params, "halo_px", "haloPx", default=DEFAULT_HILLSHADE_HALO_PX))

            out_tif = workdir / "hillshade.tif"
            stats = run_hillshade_tiled(
                raw_source,
                out_tif,
                band=band,
                azimuth=azimuth,
                altitude=altitude,
                z_factor=z_factor,
                scale=scale,
                output_dtype=output_dtype,
                compute_edges=compute_edges,
                tile_px=tile_px,
                halo_px=halo_px,
                device=device_pref,
                compression=compression,
                as_cog=as_cog,
                workdir=workdir,
                inputs=context.inputs,
                progress_cb=context.progress.report,
                cancellation=context.cancellation,
            )
            artifact_map["hillshade.tif"] = out_tif
            inputs_meta.update(
                {
                    "azimuth": azimuth,
                    "altitude": altitude,
                    "zFactor": z_factor,
                    "scale": stats.scale_used,
                    "outputDtype": output_dtype,
                    "computeEdges": compute_edges,
                    "haloPx": halo_px,
                }
            )
            gpu_telemetry.update(
                {
                    "peakVramMb": stats.peak_vram_mb,
                    "computeMs": stats.compute_ms,
                    "ioMs": stats.io_ms,
                    "totalMs": stats.total_ms,
                    "throughputMpixPerS": stats.throughput_mpix_per_s,
                }
            )
            summary = {
                "operation": operation,
                "width": stats.width,
                "height": stats.height,
                "tilesProcessed": stats.tiles_processed,
                "pixelsTotal": stats.pixels_total,
                "validPixels": stats.valid_pixels,
                "nodataPixels": stats.nodata_pixels,
                "outputDtype": stats.output_dtype,
                "gpuTelemetry": gpu_telemetry,
            }
            step_name = "Horn 3x3 GPU Hillshade (PyTorch conv2d)"
            result_msg = (
                f"surface.hillshade completed ({stats.width}x{stats.height}, {stats.tiles_processed} tiles, "
                f"{stats.compute_ms:.1f} ms compute, {stats.throughput_mpix_per_s:.2f} MP/s on {stats.device})"
            )

        elif operation == "surface.viewshed":
            obs_x = _param_first(params, "obs_x", "observerX", "observer_x")
            obs_y = _param_first(params, "obs_y", "observerY", "observer_y")
            if obs_x is None or obs_y is None:
                return GpResult.failed(
                    "surface.viewshed requires observer coordinates (`obs_x`/`observerX` and `obs_y`/`observerY`)."
                )
            obs_height_m = float(
                _param_first(params, "obs_height_m", "observerHeight", "observer_height_m", default=2.0)
            )
            target_height_m = float(
                _param_first(params, "target_height_m", "targetHeight", "target_height", default=0.0)
            )
            max_dist_raw = _param_first(params, "max_distance_m", "maxDistance", "max_distance", default=None)
            max_distance_m = float(max_dist_raw) if max_dist_raw is not None else None
            refraction_coeff = float(
                _param_first(params, "refraction_coeff", "refractionCoeff", default=DEFAULT_REFRACTION_COEFF)
            )

            out_tif = workdir / "viewshed.tif"
            stats = run_viewshed_tiled(
                raw_source,
                out_tif,
                obs_x=float(obs_x),
                obs_y=float(obs_y),
                obs_height_m=obs_height_m,
                target_height_m=target_height_m,
                max_distance_m=max_distance_m,
                refraction_coeff=refraction_coeff,
                band=band,
                tile_px=tile_px,
                device=device_pref,
                compression=compression,
                as_cog=as_cog,
                workdir=workdir,
                inputs=context.inputs,
                progress_cb=context.progress.report,
                cancellation=context.cancellation,
            )
            artifact_map["viewshed.tif"] = out_tif
            inputs_meta.update(
                {
                    "obsX": float(obs_x),
                    "obsY": float(obs_y),
                    "obsHeightM": obs_height_m,
                    "targetHeightM": target_height_m,
                    "maxDistanceM": stats.max_distance_m,
                    "refractionCoeff": refraction_coeff,
                }
            )
            gpu_telemetry.update(
                {
                    "peakVramMb": stats.peak_vram_mb,
                    "computeMs": stats.compute_ms,
                    "ioMs": stats.io_ms,
                    "totalMs": stats.total_ms,
                    "throughputMpixPerS": stats.throughput_mpix_per_s,
                    "numRays": stats.num_rays,
                    "numRadialSteps": stats.num_radial_steps,
                }
            )
            summary = {
                "operation": operation,
                "width": stats.width,
                "height": stats.height,
                "roiWidth": stats.roi_width,
                "roiHeight": stats.roi_height,
                "observerPixel": [stats.observer_row, stats.observer_col],
                "observerElevationM": stats.observer_elevation_m,
                "visiblePixels": stats.visible_pixels,
                "invisiblePixels": stats.invisible_pixels,
                "nodataPixels": stats.nodata_pixels,
                "visibleFractionOfValid": stats.visible_fraction_of_valid,
                "gpuTelemetry": gpu_telemetry,
            }
            step_name = "Radial Line-of-Sight GPU Viewshed (PyTorch grid_sample + cummax)"
            result_msg = (
                f"surface.viewshed completed ({stats.roi_width}x{stats.roi_height} ROI, "
                f"{stats.visible_fraction_of_valid * 100.0:.1f}% visible, {stats.compute_ms:.1f} ms compute, "
                f"{stats.throughput_mpix_per_s:.2f} MP/s on {stats.device})"
            )

        else:  # raster.zonal-statistics
            zones_input = _resolve_zones_input(context)
            zone_id_field = _param_first(params, "zone_id_field", "zoneIdField", default=None)
            all_touched = _as_bool(_param_first(params, "all_touched", "allTouched", default=False), default=False)

            zstats = run_zonal_statistics_tiled(
                raw_source,
                zones_input,
                workdir,
                band=band,
                zone_id_field=str(zone_id_field) if zone_id_field else None,
                all_touched=all_touched,
                tile_px=tile_px,
                device=device_pref,
                job_id=prov.job_id,
                workdir=workdir,
                inputs=context.inputs,
                progress_cb=context.progress.report,
                cancellation=context.cancellation,
            )
            artifact_map["zonal_stats.parquet"] = zstats.parquet_path
            artifact_map["zonal_stats.json"] = zstats.json_path
            inputs_meta.update(
                {
                    "zoneIdField": zone_id_field,
                    "allTouched": all_touched,
                    "zoneCount": zstats.zone_count,
                }
            )
            gpu_telemetry.update(
                {
                    "peakVramMb": zstats.peak_vram_mb,
                    "computeMs": zstats.compute_ms,
                    "rasterizeMs": zstats.rasterize_ms,
                    "ioMs": zstats.io_ms,
                    "totalMs": zstats.total_ms,
                    "throughputMpixPerS": zstats.throughput_mpix_per_s,
                }
            )
            summary = {
                "operation": operation,
                "width": zstats.width,
                "height": zstats.height,
                "zoneCount": zstats.zone_count,
                "populatedZoneCount": zstats.populated_zone_count,
                "tilesTotal": zstats.tiles_total,
                "tilesWithZones": zstats.tiles_with_zones,
                "validZonePixels": zstats.valid_zone_pixels,
                "overlappingZonesDetected": zstats.overlapping_zones_detected,
                "overlapLayersMax": zstats.overlap_layers_max,
                "gpuTelemetry": gpu_telemetry,
            }
            step_name = "Tiled GPU Zonal Statistics (PyTorch bincount + scatter_reduce_)"
            result_msg = (
                f"raster.zonal-statistics completed ({zstats.zone_count} zones, "
                f"{zstats.valid_zone_pixels} pixels, {zstats.compute_ms:.1f} ms compute, "
                f"{zstats.throughput_mpix_per_s:.2f} MP/s on {zstats.device})"
            )

        prov.record_step(
            step_id="execute_kernel",
            name=step_name,
            duration_ms=prov.elapsed_ms(t_exec),
            details=summary,
        )

        # Write 3-layer drill-down provenance (trace.json + provenance.json)
        t_prov = prov.start_timer()
        trace_path = workdir / "trace.json"
        prov.write_trace(trace_path)
        artifact_map["trace.json"] = trace_path

        provenance_path = workdir / "provenance.json"
        prov.write_provenance(
            provenance_path,
            inputs=inputs_meta,
            summary=summary,
            artifact_paths=artifact_map,
        )
        prov.record_step(
            step_id="write_provenance",
            name="Emit 3-Layer Provenance & Stage Broker Artifacts",
            duration_ms=prov.elapsed_ms(t_prov),
            details={"artifactCount": len(artifact_map) + 1},
        )
        # Re-emit trace with final provenance step included, then refresh provenance digest
        prov.write_trace(trace_path)
        prov.write_provenance(
            provenance_path,
            inputs=inputs_meta,
            summary=summary,
            artifact_paths=artifact_map,
        )

        # Stage all artifacts strictly within Honua's 64 MiB Broker cap
        for name, fpath in {**artifact_map, "provenance.json": provenance_path}.items():
            context.output.add_artifact(name, fpath)

        total_bytes = getattr(context.output, "total_bytes", 0)
        if total_bytes > BROKER_MAX_TOTAL_BYTES:
            return GpResult.failed(
                f"Staged output size ({total_bytes} bytes) exceeded 64 MiB Broker cap."
            )

        context.progress.report(100.0, "Completed")
        context.log.info(f"{result_msg} ({total_bytes / (1024 * 1024):.2f} MiB staged)")
        return GpResult.succeeded(
            f"{result_msg} ({total_bytes / (1024 * 1024):.2f} MiB staged)."
        )

    except (
        ValueError,
        FileNotFoundError,
        OutboundUrlRejectedError,
        LocalPathRejectedError,
        OutputSizeExceeded,
        JobCancelled,
    ) as exc:
        context.log.warn(f"{operation} failed: {exc}")
        return GpResult.failed(f"{operation} failed: {exc}")
    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            _release_cuda_cache()
            context.log.warn(f"{operation} ran out of GPU VRAM (CUDA cache cleared): {exc}")
            return GpResult.failed(f"{operation} failed: GPU out of memory ({exc})")
        context.log.warn(f"{operation} runtime error: {exc}")
        return GpResult.failed(f"{operation} failed: {exc}")


__all__ = [
    "PROCESS_ID",
    "SUPPORTED_OPERATIONS",
    "execute",
]
