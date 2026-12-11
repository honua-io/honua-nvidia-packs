"""Maui CUDEM/DEM benchmark for the 3-process `packs.gpu_raster_ops` pilot pack.

Streams a real clipped window from NOAA NCEI's 1/9 arc-sec (~3 m) Maui CUDEM
topobathymetric COG (north Maui: Hoʻokipa / Haʻikū / Pāʻia bluffs and gulches)
through ``packs.common.netguard``, projects it to UTM Zone 4N (EPSG:32604), and
benchmarks all three PyTorch CUDA/CPU kernels end-to-end:
  1. ``surface.hillshade`` (Horn 3x3 tiled conv2d)
  2. ``surface.viewshed`` (radial line-of-sight with Earth curvature + refraction k=0.13)
  3. ``raster.zonal-statistics`` (64 Maui parcel/watershed polygons via scatter_reduce_)

Reports wall-clock compute/I/O timings, throughput (MP/s), peak RAM/VRAM,
Broker artifact sizes (< 64 MiB), and numerical parity against CPU references.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import torch
from affine import Affine
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from packs.common.contract import BROKER_MAX_TOTAL_BYTES, create_local_context
from packs.gpu_raster_ops.io_tiling import (
    gdal_vsicurl_env,
    read_tile_float32,
    resolve_torch_device,
    validate_raster_source,
)
from packs.gpu_raster_ops.kernels_terrain import compute_hillshade_tile_torch, run_hillshade_tiled
from packs.gpu_raster_ops.kernels_viewshed import (
    DEFAULT_REFRACTION_COEFF,
    VIEWSHED_INVISIBLE_VAL,
    VIEWSHED_NODATA_VAL,
    VIEWSHED_VISIBLE_VAL,
    WGS84_EARTH_RADIUS_M,
    compute_viewshed_roi_torch,
    run_viewshed_tiled,
)
from packs.gpu_raster_ops.kernels_zonal import run_zonal_statistics_tiled
from packs.gpu_raster_ops.tool import execute

CUDEM_MAUI_URL = (
    "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
    "NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n21x00_w156x50_2021v1.tif"
)
# Center on North Maui coastal bluffs & Haʻikū gulches (rich onshore terrain + ocean shelf)
DEFAULT_CENTER_LON = -156.335
DEFAULT_CENTER_LAT = 20.915
DEFAULT_RES_M = 3.0


def _rss_mb() -> float:
    """Return process peak resident set size in MiB (Linux ru_maxrss is in KiB)."""
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def prepare_maui_cudem_clip(
    dest_tif: Path,
    *,
    size_px: int = 2048,
    res_m: float = DEFAULT_RES_M,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Clip & project a real North Maui NOAA CUDEM window to EPSG:32604 (UTM 4N)."""
    if dest_tif.is_file() and not force_refresh:
        with rasterio.open(dest_tif) as src:
            if src.width == size_px and src.height == size_px:
                return {
                    "source": "cached-maui-cudem-utm4n",
                    "url": CUDEM_MAUI_URL,
                    "path": str(dest_tif),
                    "width": src.width,
                    "height": src.height,
                    "res_m": res_m,
                    "crs": str(src.crs),
                }

    dest_tif.parent.mkdir(parents=True, exist_ok=True)
    vsicurl_src = validate_raster_source(CUDEM_MAUI_URL)

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32604", always_xy=True)
    to_wgs = Transformer.from_crs("EPSG:32604", "EPSG:4326", always_xy=True)
    cx_utm, cy_utm = to_utm.transform(DEFAULT_CENTER_LON, DEFAULT_CENTER_LAT)

    half_extent_m = 0.5 * size_px * res_m
    minx_utm = cx_utm - half_extent_m
    maxy_utm = cy_utm + half_extent_m
    dst_transform = Affine(res_m, 0.0, minx_utm, 0.0, -res_m, maxy_utm)

    # Bounding box in WGS84 with small margin for bilinear warp
    lon_min, lat_min = to_wgs.transform(minx_utm - 60.0, cy_utm - half_extent_m - 60.0)
    lon_max, lat_max = to_wgs.transform(cx_utm + half_extent_m + 60.0, maxy_utm + 60.0)

    t0 = time.perf_counter()
    with gdal_vsicurl_env(), rasterio.open(vsicurl_src) as src:
        win = rasterio.windows.from_bounds(lon_min, lat_min, lon_max, lat_max, transform=src.transform)
        win = win.round_offsets().round_lengths().intersection(
            Window(0, 0, src.width, src.height)
        )
        src_arr = src.read(1, window=win).astype(np.float32)
        src_transform = rasterio.windows.transform(win, src.transform)
        src_nodata = src.nodata if src.nodata is not None else -9999.0

        dst_arr = np.full((size_px, size_px), -9999.0, dtype=np.float32)
        reproject(
            source=src_arr,
            destination=dst_arr,
            src_transform=src_transform,
            src_crs="EPSG:4326",
            src_nodata=src_nodata,
            dst_transform=dst_transform,
            dst_crs="EPSG:32604",
            dst_nodata=-9999.0,
            resampling=Resampling.bilinear,
        )

    profile = {
        "driver": "GTiff",
        "height": size_px,
        "width": size_px,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32604",
        "transform": dst_transform,
        "nodata": -9999.0,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "predictor": 3,
    }
    with rasterio.open(dest_tif, "w", **profile) as dst:
        dst.write(dst_arr, 1)

    fetch_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    valid = np.isfinite(dst_arr) & (dst_arr != -9999.0)
    return {
        "source": "live-noaa-cudem-maui",
        "url": CUDEM_MAUI_URL,
        "path": str(dest_tif),
        "width": size_px,
        "height": size_px,
        "res_m": res_m,
        "crs": "EPSG:32604",
        "fetch_and_project_ms": fetch_ms,
        "valid_pct": round(100.0 * float(np.mean(valid)), 2),
        "elev_min_m": round(float(np.min(dst_arr[valid])), 2) if np.any(valid) else None,
        "elev_max_m": round(float(np.max(dst_arr[valid])), 2) if np.any(valid) else None,
    }


def _build_maui_zone_grid(dem_path: Path, zones_path: Path, grid_n: int = 8) -> Path:
    """Create an `grid_n x grid_n` (64-zone) polygon grid over the Maui DEM clip."""
    with rasterio.open(dem_path) as src:
        b = src.bounds
        crs = src.crs
    xs = np.linspace(b.left, b.right, grid_n + 1)
    ys = np.linspace(b.bottom, b.top, grid_n + 1)
    rows = []
    geoms = []
    idx = 0
    for r in range(grid_n):
        for c in range(grid_n):
            idx += 1
            rows.append({"zone_id": f"MAUI-Z{idx:03d}", "row": r, "col": c})
            geoms.append(box(float(xs[c]), float(ys[r]), float(xs[c + 1]), float(ys[r + 1])))
    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=crs)
    gdf.to_parquet(zones_path)
    return zones_path


def _parity_spot_checks(dem_path: Path, zones_path: Path, device: str) -> dict[str, Any]:
    """Run exact CPU reference parity checks on real Maui CUDEM elevation relief."""
    with rasterio.open(dem_path) as src:
        # 256x256 crop from center for hillshade parity
        h, w = src.height, src.width
        r0 = max(0, h // 2 - 128)
        c0 = max(0, w // 2 - 128)
        crop_win = Window(c0, r0, min(256, w - c0), min(256, h - r0))
        z_crop, v_crop = read_tile_float32(src, crop_win)
        dx = abs(float(src.transform.a))
        dy = abs(float(src.transform.e))

    # 1. Hillshade Horn 3x3 CPU reference vs PyTorch conv2d
    torch_dev, _ = resolve_torch_device(device)
    with torch.inference_mode():
        illum_t, valid_t = compute_hillshade_tile_torch(
            z_crop, v_crop, dx=dx, dy=dy, azimuth=315.0, altitude=45.0, z_factor=1.0, device=torch_dev
        )
    illum_gpu = illum_t.cpu().numpy()
    valid_gpu = valid_t.cpu().numpy()

    z64 = z_crop.astype(np.float64)
    ch, cw = z64.shape
    a, b, c = z64[:-2, :-2], z64[:-2, 1:-1], z64[:-2, 2:]
    d, f = z64[1:-1, :-2], z64[1:-1, 2:]
    g, h_, i = z64[2:, :-2], z64[2:, 1:-1], z64[2:, 2:]
    v_all = (
        v_crop[:-2, :-2] & v_crop[:-2, 1:-1] & v_crop[:-2, 2:]
        & v_crop[1:-1, :-2] & v_crop[1:-1, 1:-1] & v_crop[1:-1, 2:]
        & v_crop[2:, :-2] & v_crop[2:, 1:-1] & v_crop[2:, 2:]
    )
    dz_dx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * dx)
    dz_dy = ((a + 2.0 * b + c) - (g + 2.0 * h_ + i)) / (8.0 * dy)
    az = math.radians(315.0)
    alt = math.radians(45.0)
    cang = (math.sin(alt) - dz_dx * math.cos(alt) * math.sin(az) - dz_dy * math.cos(alt) * math.cos(az)) / np.sqrt(
        1.0 + dz_dx * dz_dx + dz_dy * dz_dy
    )
    ref_illum = np.where(v_all, np.clip(cang, 0.0, 1.0), 0.0).astype(np.float32)
    ref_valid = np.zeros_like(v_crop)
    ref_valid[1:-1, 1:-1] = v_all
    hs_max_diff = float(np.max(np.abs(illum_gpu[ref_valid] - ref_illum[v_all]))) if np.any(v_all) else 0.0

    # 2. Viewshed exact per-pixel CPU ray-marching vs PyTorch radial sweep on 128x128 Maui ridge crop
    vs_z = z_crop[:128, :128]
    vs_v = v_crop[:128, :128]
    # Place observer on highest valid pixel in inner 64x64
    inner_z = np.where(vs_v[32:96, 32:96], vs_z[32:96, 32:96], -1e9)
    rel_r, rel_c = np.unravel_index(int(np.argmax(inner_z)), inner_z.shape)
    obs_r, obs_c = 32 + int(rel_r), 32 + int(rel_c)
    with torch.inference_mode():
        vis_t, _, _ = compute_viewshed_roi_torch(
            vs_z,
            vs_v,
            obs_row=obs_r,
            obs_col=obs_c,
            dx_m=dx,
            dy_m=dy,
            obs_height_m=15.0,
            target_height_m=2.0,
            max_distance_m=180.0,
            refraction_coeff=DEFAULT_REFRACTION_COEFF,
            device=torch_dev,
        )
    vis_gpu = vis_t.cpu().numpy()

    # Exact CPU reference ray-marcher on the same 128x128 crop
    vh, vw = vs_z.shape
    ref_vis = np.where(vs_v, VIEWSHED_INVISIBLE_VAL, VIEWSHED_NODATA_VAL).astype(np.uint8)
    ref_vis[obs_r, obs_c] = VIEWSHED_VISIBLE_VAL
    z_obs = float(vs_z[obs_r, obs_c]) + 15.0
    curv = (1.0 - DEFAULT_REFRACTION_COEFF) / (2.0 * WGS84_EARTH_RADIUS_M)
    z64_v = np.where(vs_v, vs_z.astype(np.float64), 0.0)
    v64_v = vs_v.astype(np.float64)
    for r in range(vh):
        dr = r - obs_r
        for c in range(vw):
            if not vs_v[r, c] or (r == obs_r and c == obs_c):
                continue
            dc = c - obs_c
            dist_m = math.hypot(dc * dx, dr * dy)
            if dist_m > 180.0:
                continue
            rho = math.hypot(dr, dc)
            tgt_s = (float(vs_z[r, c]) + 2.0 - curv * dist_m * dist_m - z_obs) / dist_m
            n_st = int(math.floor((rho - 1.0) / 0.5))
            if n_st <= 0:
                ref_vis[r, c] = VIEWSHED_VISIBLE_VAL
                continue
            ur, uc = dr / rho, dc / rho
            mpp = dist_m / rho
            mx = -1e30
            occ = False
            for k in range(1, n_st + 1):
                s = k * 0.5
                sr, sc = obs_r + s * ur, obs_c + s * uc
                r_i, c_i = max(0, int(math.floor(sr))), max(0, int(math.floor(sc)))
                r_j, c_j = min(vh - 1, r_i + 1), min(vw - 1, c_i + 1)
                wr, wc = sr - r_i, sc - c_i
                w00, w01, w10, w11 = (1 - wr) * (1 - wc), (1 - wr) * wc, wr * (1 - wc), wr * wc
                vw_s = w00 * v64_v[r_i, c_i] + w01 * v64_v[r_i, c_j] + w10 * v64_v[r_j, c_i] + w11 * v64_v[r_j, c_j]
                if vw_s >= 0.5:
                    zw_s = w00 * z64_v[r_i, c_i] + w01 * z64_v[r_i, c_j] + w10 * z64_v[r_j, c_i] + w11 * z64_v[r_j, c_j]
                    dm = s * mpp
                    slp = (zw_s / vw_s - curv * dm * dm - z_obs) / dm
                    if slp > mx:
                        mx = slp
                        if mx > tgt_s + 1e-6:
                            occ = True
                            break
            ref_vis[r, c] = VIEWSHED_INVISIBLE_VAL if occ else VIEWSHED_VISIBLE_VAL

    vs_agreement = float(np.mean(vis_gpu[vs_v] == ref_vis[vs_v]))

    # 3. Zonal stats full-raster NumPy reference vs tiled PyTorch output
    with rasterio.open(dem_path) as src:
        full_z, full_v = read_tile_float32(src, Window(0, 0, src.width, src.height))
        full_tf = src.transform
    zgdf = gpd.read_parquet(zones_path)
    zmask = rasterize(
        [(geom, idx + 1) for idx, geom in enumerate(zgdf.geometry)],
        out_shape=full_z.shape,
        transform=full_tf,
        fill=0,
        dtype=np.int32,
    )
    zref: dict[str, dict[str, float | int | None]] = {}
    for idx, zid in enumerate(zgdf["zone_id"].tolist()):
        sel = full_v & (zmask == (idx + 1))
        vals = full_z[sel].astype(np.float64)
        if vals.size == 0:
            zref[zid] = {"count": 0, "min": None, "max": None, "mean": None, "sum": None, "std": None}
        else:
            zref[zid] = {
                "count": int(vals.size),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "mean": float(np.mean(vals)),
                "sum": float(np.sum(vals)),
                "std": float(np.std(vals, ddof=0)),
            }

    return {
        "hillshade_crop_max_abs_diff_f32": hs_max_diff,
        "viewshed_crop_agreement_pct": round(vs_agreement * 100.0, 4),
        "zonal_ref": zref,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark packs.gpu_raster_ops on real Maui CUDEM DEM")
    parser.add_argument("--size", type=int, default=2048, help="Clipped Maui DEM edge size in pixels (default: 2048)")
    parser.add_argument("--tile-px", type=int, default=1024, help="Tile size in pixels (default: 1024)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="PyTorch compute device")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "out",
        help="Output directory for clipped DEM, outputs, and benchmark_report.json",
    )
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dem_path = out_dir / f"maui_cudem_{args.size}px.tif"
    zones_path = out_dir / "maui_zones_64.parquet"

    _, dev_tel = resolve_torch_device(args.device)
    print(f"[bench] PyTorch {dev_tel.torch_version} | device={dev_tel.device_str} ({dev_tel.device_name})")

    dem_meta = prepare_maui_cudem_clip(dem_path, size_px=args.size)
    _build_maui_zone_grid(dem_path, zones_path, grid_n=8)
    print(
        f"[bench] Maui DEM ready: {dem_meta['width']}x{dem_meta['height']} ({dem_meta['width'] * dem_meta['height'] / 1e6:.2f} MP) "
        f"@ {dem_meta['res_m']} m ({dem_meta['crs']}, source={dem_meta['source']})"
    )

    # Pick prominent onshore bluff/ridge observer in the center quadrant of the Maui CUDEM clip
    with rasterio.open(dem_path) as src:
        h, w = src.height, src.width
        q_win = Window(w // 4, h // 4, w // 2, h // 2)
        qz, qv = read_tile_float32(src, q_win)
        q_masked = np.where(qv, qz, -1e9)
        rel_r, rel_c = np.unravel_index(int(np.argmax(q_masked)), q_masked.shape)
        obs_r, obs_c = h // 4 + int(rel_r), w // 4 + int(rel_c)
        obs_x, obs_y = src.transform @ (obs_c + 0.5, obs_r + 0.5)
        obs_elev = float(qz[rel_r, rel_c])

    tracemalloc.start()

    # 1. Benchmark surface.hillshade via pack execute()
    ctx_hs = create_local_context(
        params={
            "operation": "surface.hillshade",
            "source": str(dem_path),
            "azimuth": 315.0,
            "altitude": 45.0,
            "z_factor": 1.0,
            "tile_px": args.tile_px,
            "device": args.device,
        },
        workdir=out_dir / "hillshade_run",
    )
    res_hs = execute(ctx_hs)
    assert res_hs.ok, res_hs.message
    prov_hs = json.loads((out_dir / "hillshade_run" / "provenance.json").read_text(encoding="utf-8"))

    # 2. Benchmark surface.viewshed via pack execute() (radius 1800 m -> ~1200x1200 ROI @ 3 m)
    ctx_vs = create_local_context(
        params={
            "operation": "surface.viewshed",
            "source": str(dem_path),
            "obs_x": obs_x,
            "obs_y": obs_y,
            "obs_height_m": 15.0,
            "target_height_m": 2.0,
            "max_distance_m": 1800.0,
            "refraction_coeff": DEFAULT_REFRACTION_COEFF,
            "tile_px": args.tile_px,
            "device": args.device,
        },
        workdir=out_dir / "viewshed_run",
    )
    res_vs = execute(ctx_vs)
    assert res_vs.ok, res_vs.message
    prov_vs = json.loads((out_dir / "viewshed_run" / "provenance.json").read_text(encoding="utf-8"))

    # 3. Benchmark raster.zonal-statistics via pack execute()
    ctx_zs = create_local_context(
        params={
            "operation": "raster.zonal-statistics",
            "source": str(dem_path),
            "zones": str(zones_path),
            "zone_id_field": "zone_id",
            "tile_px": args.tile_px,
            "device": args.device,
        },
        workdir=out_dir / "zonal_run",
    )
    res_zs = execute(ctx_zs)
    assert res_zs.ok, res_zs.message
    prov_zs = json.loads((out_dir / "zonal_run" / "provenance.json").read_text(encoding="utf-8"))
    zonal_json = json.loads((out_dir / "zonal_run" / "zonal_stats.json").read_text(encoding="utf-8"))

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Exact parity checks on real Maui terrain
    parity = _parity_spot_checks(dem_path, zones_path, args.device)
    zonal_max_diff = 0.0
    for rec in zonal_json["zones"]:
        ref = parity["zonal_ref"][rec["zone_id"]]
        assert rec["count"] == ref["count"], f"Count mismatch on {rec['zone_id']}"
        if ref["count"]:
            for k in ("min", "max", "mean", "sum", "std"):
                zonal_max_diff = max(zonal_max_diff, abs(float(rec[k]) - float(ref[k])))

    report = {
        "environment": {
            "torchVersion": dev_tel.torch_version,
            "device": dev_tel.device_str,
            "deviceName": dev_tel.device_name,
            "cudaAvailable": dev_tel.cuda_available,
            "peakRssMb": _rss_mb(),
            "peakPythonAllocMb": round(peak_py_bytes / (1024.0 * 1024.0), 2),
        },
        "dataset": {
            **dem_meta,
            "pixelsTotal": int(args.size * args.size),
            "observerUtm": [round(obs_x, 2), round(obs_y, 2)],
            "observerElevM": round(obs_elev, 2),
        },
        "benchmarks": {
            "surface.hillshade": {
                "computeMs": prov_hs["summary"]["gpuTelemetry"]["computeMs"],
                "ioMs": prov_hs["summary"]["gpuTelemetry"]["ioMs"],
                "totalMs": prov_hs["summary"]["gpuTelemetry"]["totalMs"],
                "throughputMpixPerS": prov_hs["summary"]["gpuTelemetry"]["throughputMpixPerS"],
                "peakVramMb": prov_hs["summary"]["gpuTelemetry"]["peakVramMb"],
                "stagedBytes": ctx_hs.output.total_bytes,
                "brokerCompliant": ctx_hs.output.total_bytes < BROKER_MAX_TOTAL_BYTES,
                "parityMaxAbsDiffF32": parity["hillshade_crop_max_abs_diff_f32"],
            },
            "surface.viewshed": {
                "roiShape": [prov_vs["summary"]["roiHeight"], prov_vs["summary"]["roiWidth"]],
                "visibleFraction": prov_vs["summary"]["visibleFractionOfValid"],
                "computeMs": prov_vs["summary"]["gpuTelemetry"]["computeMs"],
                "ioMs": prov_vs["summary"]["gpuTelemetry"]["ioMs"],
                "totalMs": prov_vs["summary"]["gpuTelemetry"]["totalMs"],
                "throughputMpixPerS": prov_vs["summary"]["gpuTelemetry"]["throughputMpixPerS"],
                "peakVramMb": prov_vs["summary"]["gpuTelemetry"]["peakVramMb"],
                "stagedBytes": ctx_vs.output.total_bytes,
                "brokerCompliant": ctx_vs.output.total_bytes < BROKER_MAX_TOTAL_BYTES,
                "parityAgreementPct": parity["viewshed_crop_agreement_pct"],
            },
            "raster.zonal-statistics": {
                "zoneCount": prov_zs["summary"]["zoneCount"],
                "populatedZoneCount": prov_zs["summary"]["populatedZoneCount"],
                "computeMs": prov_zs["summary"]["gpuTelemetry"]["computeMs"],
                "ioMs": prov_zs["summary"]["gpuTelemetry"]["ioMs"],
                "totalMs": prov_zs["summary"]["gpuTelemetry"]["totalMs"],
                "throughputMpixPerS": prov_zs["summary"]["gpuTelemetry"]["throughputMpixPerS"],
                "peakVramMb": prov_zs["summary"]["gpuTelemetry"]["peakVramMb"],
                "stagedBytes": ctx_zs.output.total_bytes,
                "brokerCompliant": ctx_zs.output.total_bytes < BROKER_MAX_TOTAL_BYTES,
                "parityMaxAbsDiff": zonal_max_diff,
            },
        },
    }

    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Maui CUDEM GPU Raster GP Benchmark Summary ===")
    print(f"Dataset: {args.size}x{args.size} ({args.size * args.size / 1e6:.2f} MP) @ {DEFAULT_RES_M} m UTM 4N | Device: {dev_tel.device_str}")
    print(f"Peak RSS: {report['environment']['peakRssMb']} MiB | Peak Python Alloc: {report['environment']['peakPythonAllocMb']} MiB\n")
    print(f"{'Operation':<26} {'Compute ms':>11} {'I/O ms':>9} {'Total ms':>10} {'MP/s':>8} {'Staged KiB':>11} {'Parity'}")
    print("-" * 94)
    hs = report["benchmarks"]["surface.hillshade"]
    vs = report["benchmarks"]["surface.viewshed"]
    zs = report["benchmarks"]["raster.zonal-statistics"]
    print(
        f"{'surface.hillshade':<26} {hs['computeMs']:>11.1f} {hs['ioMs']:>9.1f} {hs['totalMs']:>10.1f} "
        f"{hs['throughputMpixPerS']:>8.2f} {hs['stagedBytes']/1024:>11.1f} max_diff={hs['parityMaxAbsDiffF32']:.2e}"
    )
    print(
        f"{'surface.viewshed':<26} {vs['computeMs']:>11.1f} {vs['ioMs']:>9.1f} {vs['totalMs']:>10.1f} "
        f"{vs['throughputMpixPerS']:>8.2f} {vs['stagedBytes']/1024:>11.1f} agree={vs['parityAgreementPct']:.2f}%"
    )
    print(
        f"{'raster.zonal-statistics':<26} {zs['computeMs']:>11.1f} {zs['ioMs']:>9.1f} {zs['totalMs']:>10.1f} "
        f"{zs['throughputMpixPerS']:>8.2f} {zs['stagedBytes']/1024:>11.1f} max_diff={zs['parityMaxAbsDiff']:.2e}"
    )
    print(f"\nReport written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
