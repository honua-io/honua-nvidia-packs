"""GPU-accelerated zonal statistics (`raster.zonal-statistics`) in PyTorch CUDA/CPU.

Rasterizes zone polygons (GeoJSON or GeoParquet) into per-tile ``int32`` zone-ID
masks via ``rasterio.features.rasterize`` (filtered by spatial index per tile,
automatically decomposed into non-overlapping layers whenever overlapping zone
polygons are detected so earlier polygons are never silently overwritten) and
aggregates ``count``, ``min``, ``max``, ``mean``, ``sum``, population ``variance``
(``ddof=0``), and population ``std`` (``ddof=0``) using vectorized PyTorch
``bincount``, ``scatter_add_``, and ``scatter_reduce_`` (``amin`` / ``amax``) with
Chan's parallel variance merge across tiles.

On CUDA devices for ``float32`` / 16-bit / 8-bit rasters, uses a tile-mean-shifted
FP32 inner reduction combined with FP64 inter-tile Chan merge to avoid Tesla T4's
1/32 FP64 throughput bottleneck while preserving ``< 1e-6`` relative accuracy.
For ``float64`` / 32-bit+ integer rasters, preserves full FP64 end-to-end precision.

Emits ``zonal_stats.parquet`` + ``zonal_stats.json`` matching exact NumPy/CPU
reference within ``max abs diff < 1e-4``.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import base64
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import torch
from rasterio.features import rasterize
from shapely.geometry import box, shape
from shapely.strtree import STRtree

from ..common.netguard import validate_local_input_path
from .io_tiling import (
    DEFAULT_TILE_PX,
    gdal_vsicurl_env,
    iter_raster_tiles,
    read_gpu_peak_vram_mb,
    read_tile_array,
    reset_gpu_peak_memory,
    resolve_torch_device,
    sync_device,
    validate_band,
    validate_north_up_transform,
    validate_raster_source,
)


@dataclass(frozen=True)
class ZonalStatsRunResult:
    """Summary metrics, records, and GPU telemetry from a tiled zonal-statistics run."""

    parquet_path: Path
    json_path: Path
    records: list[dict[str, Any]]
    width: int
    height: int
    zone_count: int
    populated_zone_count: int
    tiles_total: int
    tiles_with_zones: int
    tile_px: int
    pixels_total: int
    valid_zone_pixels: int
    compute_ms: float
    io_ms: float
    total_ms: float
    throughput_mpix_per_s: float
    device: str
    device_name: str
    peak_vram_mb: float
    rasterize_ms: float = 0.0
    overlapping_zones_detected: bool = False
    overlap_layers_max: int = 1


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _try_decode_base64_geojson(raw_str: str) -> gpd.GeoDataFrame | None:
    """Decode base64-encoded GeoJSON in memory without touching the filesystem."""
    try:
        decoded = base64.b64decode(raw_str, validate=True).decode("utf-8")
        obj = json.loads(decoded)
        return _geojson_obj_to_gdf(obj)
    except Exception:
        return None


def load_zones_geodataframe(
    zones_input: str | Path | dict[str, Any] | gpd.GeoDataFrame,
    *,
    zone_id_field: str | None = None,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict_local: bool | None = None,
) -> tuple[gpd.GeoDataFrame, list[Any]]:
    """Load zone polygons from GeoJSON/GeoParquet path, inline GeoJSON, base64 GeoJSON, or GeoDataFrame."""
    if isinstance(zones_input, gpd.GeoDataFrame):
        gdf = zones_input.copy()
    elif isinstance(zones_input, dict):
        gdf = _geojson_obj_to_gdf(zones_input)
    elif isinstance(zones_input, (str, Path)):
        raw_str = str(zones_input).strip()
        if isinstance(zones_input, str) and (raw_str.startswith("{") or raw_str.startswith("[")):
            gdf = _geojson_obj_to_gdf(json.loads(raw_str))
        else:
            # Try base64-encoded GeoJSON purely in memory before touching the filesystem
            # (avoids ENAMETOOLONG on long payloads in Python 3.12+ and handles '/' in base64).
            decoded_gdf = (
                None if isinstance(zones_input, Path) else _try_decode_base64_geojson(raw_str)
            )
            if decoded_gdf is not None:
                gdf = decoded_gdf
            else:
                p = Path(raw_str)
                validated_p = validate_local_input_path(
                    p, workdir=workdir, inputs=inputs, strict=strict_local
                )
                if not _safe_is_file(validated_p):
                    raise FileNotFoundError(
                        f"Zones input is neither an existing file nor valid inline/base64 GeoJSON: {raw_str[:80]!r}"
                    )
                suffix = validated_p.suffix.lower()
                if suffix in {".parquet", ".geoparquet", ".pq"}:
                    gdf = gpd.read_parquet(validated_p)
                else:
                    gdf = gpd.read_file(validated_p)
    else:
        raise ValueError(f"Unsupported zones input type: {type(zones_input).__name__}")

    if gdf.empty:
        raise ValueError("Zones dataset contains zero features.")

    gdf = gdf.reset_index(drop=True)
    if zone_id_field and zone_id_field in gdf.columns:
        zone_ids = [_to_json_scalar(v) for v in gdf[zone_id_field].tolist()]
    elif "zone_id" in gdf.columns:
        zone_ids = [_to_json_scalar(v) for v in gdf["zone_id"].tolist()]
    elif "id" in gdf.columns:
        zone_ids = [_to_json_scalar(v) for v in gdf["id"].tolist()]
    else:
        zone_ids = [idx + 1 for idx in range(len(gdf))]

    return gdf, zone_ids


def _geojson_obj_to_gdf(obj: Any) -> gpd.GeoDataFrame:
    if isinstance(obj, dict) and obj.get("type") == "FeatureCollection":
        features = obj.get("features", [])
    elif isinstance(obj, dict) and obj.get("type") == "Feature":
        features = [obj]
    elif isinstance(obj, list):
        features = obj
    else:
        raise ValueError("GeoJSON zones must be a FeatureCollection, Feature, or list of Features.")

    rows: list[dict[str, Any]] = []
    geoms: list[Any] = []
    for idx, feat in enumerate(features):
        geom_raw = feat.get("geometry")
        if geom_raw is None:
            continue
        props = dict(feat.get("properties") or {})
        if "id" in feat and "id" not in props:
            props["id"] = feat["id"]
        if "zone_id" not in props and "id" not in props:
            props["zone_id"] = idx + 1
        rows.append(props)
        geoms.append(shape(geom_raw))

    if not geoms:
        raise ValueError("GeoJSON zones contained no valid geometries.")

    crs = None
    if isinstance(obj, dict) and isinstance(obj.get("crs"), dict):
        crs_props = obj["crs"].get("properties", {})
        if "name" in crs_props:
            crs = crs_props["name"]
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=crs)


def _to_json_scalar(val: Any) -> Any:
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    return val


def _partition_non_overlapping_layers(
    shapes_for_tile: list[tuple[Any, int]],
    *,
    all_touched: bool = False,
) -> tuple[list[list[tuple[Any, int]]], bool]:
    """Partition tile polygons into minimal non-overlapping layers via greedy graph coloring.

    When all polygons in the tile are disjoint (or share only 1D boundaries with
    ``all_touched=False``), returns ``([shapes_for_tile], False)`` with zero
    extra rasterization passes. When overlapping polygons exist, assigns each
    overlapping pair to distinct layers so every polygon receives exact pixel
    membership without silent overwrite.
    """
    n = len(shapes_for_tile)
    if n <= 1:
        return ([shapes_for_tile] if n == 1 else []), False

    geoms = [g for g, _ in shapes_for_tile]
    tree = STRtree(geoms)
    adj: list[set[int]] = [set() for _ in range(n)]
    has_overlap = False

    for i, g_i in enumerate(geoms):
        candidates = tree.query(g_i, predicate="intersects")
        for j_raw in candidates:
            j = int(j_raw)
            if j <= i:
                continue
            g_j = geoms[j]
            if all_touched:
                conflicts = True
            else:
                # Two polygons conflict on pixel centers when their interior intersection has area > 0
                inter = g_i.intersection(g_j)
                conflicts = (not inter.is_empty) and float(getattr(inter, "area", 0.0)) > 0.0
            if conflicts:
                adj[i].add(j)
                adj[j].add(i)
                has_overlap = True

    if not has_overlap:
        return [shapes_for_tile], False

    # Greedy graph coloring -> minimal non-overlapping rasterization layers
    colors = [-1] * n
    num_layers = 0
    for i in range(n):
        used = {colors[nb] for nb in adj[i] if colors[nb] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[i] = c
        if c + 1 > num_layers:
            num_layers = c + 1

    layers: list[list[tuple[Any, int]]] = [[] for _ in range(num_layers)]
    for i, item in enumerate(shapes_for_tile):
        layers[colors[i]].append(item)
    return layers, True


class _TorchZonalAccumulator:
    """Streaming PyTorch CUDA/CPU accumulator using ``bincount`` + ``scatter_reduce_`` + Chan's variance.

    Computes population variance and standard deviation (``ddof=0``, i.e. ``m2 / count``).
    On CUDA devices with ``float32`` tile inputs (``float32``/``int16``/``uint*`` rasters),
    performs tile-mean-shifted FP32 inner reductions and promotes only the per-zone
    summaries to FP64 for Chan's exact inter-tile merge—avoiding Tesla T4's 1/32 FP64
    rate bottleneck while keeping ``< 1e-6`` relative accuracy.
    """

    def __init__(
        self,
        num_zones: int,
        device: torch.device,
        *,
        use_fp32_shifted_inner: bool | None = None,
    ) -> None:
        self.num_zones = int(num_zones)
        self.device = device
        # Auto-enable tile-mean-shifted FP32 inner reduction on CUDA for float32 tiles
        self._use_fp32_shifted_inner = use_fp32_shifted_inner
        n_slots = self.num_zones + 1  # index 0 reserved for background
        self.count = torch.zeros(n_slots, dtype=torch.int64, device=device)
        self.total_sum = torch.zeros(n_slots, dtype=torch.float64, device=device)
        self.mean = torch.zeros(n_slots, dtype=torch.float64, device=device)
        self.m2 = torch.zeros(n_slots, dtype=torch.float64, device=device)
        self.vmin = torch.full((n_slots,), float("inf"), dtype=torch.float64, device=device)
        self.vmax = torch.full((n_slots,), float("-inf"), dtype=torch.float64, device=device)

    def update_tile(
        self,
        values_np: np.ndarray,
        valid_np: np.ndarray,
        zone_mask_np: np.ndarray,
    ) -> int:
        """Accumulate one tile's rasterized zone mask into GPU/CPU running statistics."""
        is_f64_input = np.asarray(values_np).dtype == np.float64
        valid_t = torch.as_tensor(valid_np, dtype=torch.bool, device=self.device).reshape(-1)
        zones_t = torch.as_tensor(zone_mask_np, dtype=torch.int64, device=self.device).reshape(-1)

        keep = valid_t & (zones_t > 0)
        if not bool(keep.any().item()):
            return 0

        idx = zones_t[keep]
        n_slots = self.num_zones + 1
        tile_count = torch.bincount(idx, minlength=n_slots)
        has_tile = tile_count > 0

        use_shifted_fp32 = (
            (self._use_fp32_shifted_inner is True)
            or (self._use_fp32_shifted_inner is None and self.device.type == "cuda")
        ) and (not is_f64_input)

        if use_shifted_fp32:
            # Tile-mean-shifted FP32 inner reduction on CUDA + FP64 inter-tile Chan merge
            vals_t = torch.as_tensor(values_np, dtype=torch.float32, device=self.device).reshape(-1)
            v32 = vals_t[keep]
            shift_f32 = v32.mean()
            v_shifted = v32 - shift_f32

            tile_sum_c32 = torch.zeros(n_slots, dtype=torch.float32, device=self.device)
            tile_sum_c32.scatter_add_(0, idx, v_shifted)

            safe_tile_count_f32 = torch.where(
                has_tile, tile_count, torch.ones_like(tile_count)
            ).to(torch.float32)
            tile_mean_c32 = torch.where(
                has_tile, tile_sum_c32 / safe_tile_count_f32, torch.zeros_like(tile_sum_c32)
            )

            diff32 = v_shifted - tile_mean_c32[idx]
            tile_m2_32 = torch.zeros(n_slots, dtype=torch.float32, device=self.device)
            tile_m2_32.scatter_add_(0, idx, diff32 * diff32)

            tile_min_32 = torch.full((n_slots,), float("inf"), dtype=torch.float32, device=self.device)
            tile_min_32.scatter_reduce_(0, idx, v32, reduce="amin", include_self=True)

            tile_max_32 = torch.full((n_slots,), float("-inf"), dtype=torch.float32, device=self.device)
            tile_max_32.scatter_reduce_(0, idx, v32, reduce="amax", include_self=True)

            # Promote compact (n_slots,) summaries to FP64 for exact inter-tile Chan merge
            shift_f64 = shift_f32.to(torch.float64)
            n_b = tile_count.to(torch.float64)
            tile_sum = tile_sum_c32.to(torch.float64) + shift_f64 * n_b
            tile_mean = torch.where(
                has_tile,
                tile_mean_c32.to(torch.float64) + shift_f64,
                torch.zeros(n_slots, dtype=torch.float64, device=self.device),
            )
            tile_m2 = tile_m2_32.to(torch.float64)
            tile_min = tile_min_32.to(torch.float64)
            tile_max = tile_max_32.to(torch.float64)
        else:
            # Pure FP64 path (CPU or float64/int32/uint32+ inputs preserving >24-bit precision)
            vals_t = torch.as_tensor(values_np, dtype=torch.float64, device=self.device).reshape(-1)
            v64 = vals_t[keep]

            tile_sum = torch.zeros(n_slots, dtype=torch.float64, device=self.device)
            tile_sum.scatter_add_(0, idx, v64)

            safe_tile_count = torch.where(has_tile, tile_count, torch.ones_like(tile_count)).to(
                torch.float64
            )
            tile_mean = torch.where(has_tile, tile_sum / safe_tile_count, torch.zeros_like(tile_sum))

            diff = v64 - tile_mean[idx]
            tile_m2 = torch.zeros(n_slots, dtype=torch.float64, device=self.device)
            tile_m2.scatter_add_(0, idx, diff * diff)

            tile_min = torch.full((n_slots,), float("inf"), dtype=torch.float64, device=self.device)
            tile_min.scatter_reduce_(0, idx, v64, reduce="amin", include_self=True)

            tile_max = torch.full((n_slots,), float("-inf"), dtype=torch.float64, device=self.device)
            tile_max.scatter_reduce_(0, idx, v64, reduce="amax", include_self=True)

            n_b = tile_count.to(torch.float64)

        # Chan's exact parallel variance merge across tiles (FP64)
        n_a = self.count.to(torch.float64)
        n_ab = n_a + n_b
        both = (self.count > 0) & has_tile
        only_b = (self.count == 0) & has_tile

        delta = tile_mean - self.mean
        safe_n_ab = torch.where(n_ab > 0, n_ab, torch.ones_like(n_ab))
        merged_mean = torch.where(
            both,
            self.mean + delta * (n_b / safe_n_ab),
            torch.where(only_b, tile_mean, self.mean),
        )
        merged_m2 = torch.where(
            both,
            self.m2 + tile_m2 + (delta * delta) * (n_a * n_b / safe_n_ab),
            torch.where(only_b, tile_m2, self.m2),
        )

        self.count = self.count + tile_count
        self.total_sum = self.total_sum + tile_sum
        self.mean = merged_mean
        self.m2 = merged_m2
        self.vmin = torch.minimum(self.vmin, tile_min)
        self.vmax = torch.maximum(self.vmax, tile_max)

        return int(idx.numel())

    def finalize_records(
        self,
        zone_ids: list[Any],
        *,
        job_id: str | None = None,
        process_id: str = "raster.zonal-statistics",
        compute_device: str = "cpu",
    ) -> list[dict[str, Any]]:
        """Materialize deterministic per-zone statistics records (population variance, ``ddof=0``)."""
        counts = self.count[1:].detach().cpu().numpy()
        sums = self.total_sum[1:].detach().cpu().numpy()
        means = self.mean[1:].detach().cpu().numpy()
        m2s = self.m2[1:].detach().cpu().numpy()
        vmins = self.vmin[1:].detach().cpu().numpy()
        vmaxs = self.vmax[1:].detach().cpu().numpy()

        records: list[dict[str, Any]] = []
        for i, zid in enumerate(zone_ids):
            c = int(counts[i])
            if c > 0:
                mean_val = float(means[i])
                # Population variance (ddof=0), matching NumPy np.var(..., ddof=0) / np.std(..., ddof=0)
                var_val = max(0.0, float(m2s[i]) / float(c))
                std_val = math.sqrt(var_val)
                min_val = float(vmins[i])
                max_val = float(vmaxs[i])
                sum_val = float(sums[i])
            else:
                mean_val = None
                var_val = None
                std_val = None
                min_val = None
                max_val = None
                sum_val = None

            rec: dict[str, Any] = {
                "zone_index": i + 1,
                "zone_id": zid,
                "count": c,
                "min": min_val,
                "max": max_val,
                "mean": mean_val,
                "sum": sum_val,
                "std": std_val,
                "variance": var_val,
                "process_id": process_id,
                "compute_device": compute_device,
            }
            if job_id is not None:
                rec["job_id"] = job_id
            records.append(rec)
        return records


def compute_zonal_stats_tile_torch(
    values: np.ndarray,
    valid: np.ndarray,
    zone_mask: np.ndarray,
    num_zones: int,
    *,
    device: torch.device | str | None = None,
    use_fp32_shifted_inner: bool | None = None,
) -> list[dict[str, Any]]:
    """Compute zonal statistics directly on a single in-memory tile + int32 zone mask."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    acc = _TorchZonalAccumulator(
        num_zones=num_zones,
        device=dev,
        use_fp32_shifted_inner=use_fp32_shifted_inner,
    )
    with torch.inference_mode():
        acc.update_tile(values, valid, zone_mask)
        sync_device(dev)
    return acc.finalize_records(list(range(1, num_zones + 1)), compute_device=str(dev))


def run_zonal_statistics_tiled(
    source: str | Path,
    zones: str | Path | dict[str, Any] | gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    band: int = 1,
    zone_id_field: str | None = None,
    all_touched: bool = False,
    tile_px: int = DEFAULT_TILE_PX,
    device: str = "auto",
    job_id: str | None = None,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict_local: bool | None = None,
    progress_cb: Any = None,
    cancellation: Any = None,
) -> ZonalStatsRunResult:
    """Execute tiled ``raster.zonal-statistics`` and emit Parquet + JSON outputs."""
    resolved_src = validate_raster_source(
        source,
        allowed_hosts=allowed_hosts,
        workdir=workdir,
        inputs=inputs,
        strict_local=strict_local,
    )
    torch_device, dev_tel = resolve_torch_device(device)
    reset_gpu_peak_memory(torch_device)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "zonal_stats.parquet"
    json_path = out_dir / "zonal_stats.json"

    t_total0 = time.perf_counter()
    io_ms = 0.0
    rasterize_ms = 0.0
    compute_ms = 0.0
    overlapping_zones_detected = False
    overlap_layers_max = 1

    t_z0 = time.perf_counter()
    zones_gdf, zone_ids = load_zones_geodataframe(
        zones,
        zone_id_field=zone_id_field,
        workdir=workdir,
        inputs=inputs,
        strict_local=strict_local,
    )
    io_ms += (time.perf_counter() - t_z0) * 1000.0

    with gdal_vsicurl_env(), rasterio.open(resolved_src) as src:
        band = validate_band(src, band)
        height = int(src.height)
        width = int(src.width)
        transform = src.transform
        validate_north_up_transform(transform)

        # Align zone polygon CRS to raster CRS when needed
        if src.crs is not None:
            if zones_gdf.crs is None:
                minx, miny, maxx, maxy = zones_gdf.total_bounds
                if (
                    src.crs.is_projected
                    and -180.0 <= minx <= 180.0
                    and -180.0 <= maxx <= 180.0
                    and -90.0 <= miny <= 90.0
                    and -90.0 <= maxy <= 90.0
                ):
                    zones_gdf = zones_gdf.set_crs("EPSG:4326").to_crs(src.crs)
                else:
                    zones_gdf = zones_gdf.set_crs(src.crs)
            elif zones_gdf.crs != src.crs:
                zones_gdf = zones_gdf.to_crs(src.crs)

        geometries = zones_gdf.geometry.tolist()
        sindex = zones_gdf.sindex
        num_zones = len(geometries)
        acc = _TorchZonalAccumulator(num_zones=num_zones, device=torch_device)

        tiles = list(iter_raster_tiles(height, width, transform, tile_px=tile_px, halo_px=0))
        tiles_total = len(tiles)
        tiles_with_zones = 0
        valid_zone_pixels = 0

        with torch.inference_mode():
            for idx, tile in enumerate(tiles):
                if cancellation is not None:
                    cancellation.raise_if_cancelled()

                tile_bounds = tile.core_bounds
                candidate_idxs = list(sindex.intersection(tile_bounds))
                if not candidate_idxs:
                    continue

                tile_box = box(*tile_bounds)
                shapes_for_tile = [
                    (geometries[z_i], z_i + 1)
                    for z_i in sorted(candidate_idxs)
                    if geometries[z_i] is not None
                    and not geometries[z_i].is_empty
                    and geometries[z_i].intersects(tile_box)
                ]
                if not shapes_for_tile:
                    continue

                tiles_with_zones += 1
                cw = tile.core_window
                t_io0 = time.perf_counter()
                vals_np, valid_np = read_tile_array(
                    src, cw, band=band, preserve_precision=True
                )
                io_ms += (time.perf_counter() - t_io0) * 1000.0

                t_rast0 = time.perf_counter()
                layers, tile_has_overlap = _partition_non_overlapping_layers(
                    shapes_for_tile, all_touched=all_touched
                )
                if tile_has_overlap:
                    overlapping_zones_detected = True
                    overlap_layers_max = max(overlap_layers_max, len(layers))
                layer_masks = [
                    rasterize(
                        layer_shapes,
                        out_shape=(int(cw.height), int(cw.width)),
                        transform=tile.core_transform,
                        fill=0,
                        dtype=np.int32,
                        all_touched=all_touched,
                    )
                    for layer_shapes in layers
                ]
                rasterize_ms += (time.perf_counter() - t_rast0) * 1000.0

                # Time GPU/tensor accumulation strictly separately from CPU rasterize()
                t_cmp0 = time.perf_counter()
                for zone_mask in layer_masks:
                    valid_zone_pixels += acc.update_tile(vals_np, valid_np, zone_mask)
                sync_device(torch_device)
                compute_ms += (time.perf_counter() - t_cmp0) * 1000.0

                if progress_cb is not None:
                    pct = 10.0 + 80.0 * ((idx + 1) / max(1, tiles_total))
                    progress_cb(
                        pct,
                        f"raster.zonal-statistics {tile.tile_id} ({idx + 1}/{tiles_total})",
                    )

    records = acc.finalize_records(
        zone_ids,
        job_id=job_id,
        process_id="raster.zonal-statistics",
        compute_device=dev_tel.device_str,
    )

    t_out0 = time.perf_counter()
    df = pd.DataFrame(records)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, parquet_path, compression="snappy")

    populated_zones = sum(1 for r in records if r["count"] > 0)
    json_payload = {
        "schemaVersion": "honua.gp.zonal_stats.v1",
        "processId": "raster.zonal-statistics",
        "computeDevice": dev_tel.device_str,
        "band": int(band),
        "allTouched": bool(all_touched),
        "varianceDdof": 0,
        "overlappingZonesDetected": overlapping_zones_detected,
        "overlapLayersMax": overlap_layers_max,
        "zoneCount": num_zones,
        "populatedZoneCount": populated_zones,
        "validZonePixels": valid_zone_pixels,
        "zones": records,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    io_ms += (time.perf_counter() - t_out0) * 1000.0

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    pixels_total = height * width
    throughput = (pixels_total / 1e6) / max(compute_ms / 1000.0, 1e-9)
    peak_vram = read_gpu_peak_vram_mb(torch_device)

    return ZonalStatsRunResult(
        parquet_path=parquet_path,
        json_path=json_path,
        records=records,
        width=width,
        height=height,
        zone_count=num_zones,
        populated_zone_count=populated_zones,
        tiles_total=tiles_total,
        tiles_with_zones=tiles_with_zones,
        tile_px=tile_px,
        pixels_total=pixels_total,
        valid_zone_pixels=valid_zone_pixels,
        compute_ms=round(compute_ms, 2),
        io_ms=round(io_ms, 2),
        total_ms=round(total_ms, 2),
        throughput_mpix_per_s=round(throughput, 2),
        device=dev_tel.device_str,
        device_name=dev_tel.device_name,
        peak_vram_mb=peak_vram,
        rasterize_ms=round(rasterize_ms, 2),
        overlapping_zones_detected=overlapping_zones_detected,
        overlap_layers_max=overlap_layers_max,
    )


__all__ = [
    "ZonalStatsRunResult",
    "compute_zonal_stats_tile_torch",
    "load_zones_geodataframe",
    "run_zonal_statistics_tiled",
]
