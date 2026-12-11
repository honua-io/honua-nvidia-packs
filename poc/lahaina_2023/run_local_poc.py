#!/usr/bin/env python3
"""Run `nvidia.geonemo.wildfire_burn_impact` locally and export a viewer bundle.

Executes against either:
  - Live seeded Lahaina Earth Search Sentinel-2 COGs + Maui TMK Parcels, OR
  - Cached local rasters / parcels for rapid iteration.
Exports all 6 Job Artifact Broker files plus a compact GeoJSON bundle for
`poc/viewer/public/data/lahaina_dashboard.json`.
"""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

from packs.common.contract import create_local_context
from packs.wildfire_burn_impact.tool import _fetch_stac_item_assets, execute

LAHAINA_AOI_BBOX = [-156.71, 20.83, -156.63, 20.94]


def _write_rgb_png(path: Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 array as a valid PNG using stdlib zlib (zero extra deps)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def export_sentinel2_rgb_overlay(stac_item_path: str, aoi_bbox: list[float], out_png: Path) -> list[list[float]]:
    """Export Sentinel-2 ESA True Color Image (`visual` TCI COG) as a crisp WGS84 PNG overlay."""
    item = json.loads(Path(stac_item_path).read_text(encoding="utf-8"))
    visual_href = item["assets"]["visual"]["href"]
    minx, miny, maxx, maxy = aoi_bbox
    out_w, out_h = 800, 1000
    dst_transform = rasterio.transform.from_bounds(minx, miny, maxx, maxy, out_w, out_h)
    rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    with rasterio.open(visual_href) as src:
        for ch in range(3):
            dst = np.zeros((out_h, out_w), dtype=np.uint8)
            reproject(
                source=rasterio.band(src, ch + 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs="EPSG:4326",
                resampling=Resampling.bilinear,
            )
            rgb[:, :, ch] = dst

    out_png.parent.mkdir(parents=True, exist_ok=True)
    _write_rgb_png(out_png, rgb)
    print(f"[poc] Exported true-color Sentinel-2 TCI PNG ({out_png.stat().st_size / 1024:.1f} KiB) -> {out_png}")
    return [[minx, maxy], [maxx, maxy], [maxx, miny], [minx, miny]]


def export_viewer_bundle(
    workdir: Path,
    bundle_out: Path,
    image_overlays: dict | None = None,
) -> None:
    """Convert GeoParquet + trace.json + provenance.json into a single compact dashboard JSON."""
    scars = gpd.read_parquet(workdir / "burn_scars.parquet")
    parcels = gpd.read_parquet(workdir / "impacted_parcels.parquet")
    buildings = gpd.read_parquet(workdir / "impacted_buildings.parquet")
    provenance = json.loads((workdir / "provenance.json").read_text(encoding="utf-8"))
    trace = json.loads((workdir / "trace.json").read_text(encoding="utf-8"))

    bundle = {
        "provenance": provenance,
        "trace": trace,
        "image_overlays": image_overlays or {},
        "burn_scars": json.loads(scars.to_json()),
        "impacted_parcels": json.loads(parcels.to_json()),
        "impacted_buildings": json.loads(buildings.to_json()),
    }
    bundle_out.parent.mkdir(parents=True, exist_ok=True)
    bundle_out.write_text(json.dumps(bundle), encoding="utf-8")
    print(f"[poc] Exported dashboard bundle ({bundle_out.stat().st_size / 1024:.1f} KiB) -> {bundle_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lahaina GeoNeMo wildfire POC locally")
    parser.add_argument("--seed-manifest", type=Path, default=Path(__file__).parent / "cache" / "lahaina_seed_manifest.json")
    parser.add_argument("--workdir", type=Path, default=Path(__file__).parent / "out")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument(
        "--export-viewer",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "viewer" / "public" / "data" / "lahaina_dashboard.json",
    )
    parser.add_argument("--skip-rgb", action="store_true", help="Skip exporting Sentinel-2 PNG overlays")
    args = parser.parse_args()

    if not args.seed_manifest.is_file():
        raise FileNotFoundError(
            f"Seed manifest not found at {args.seed_manifest}. Run seed_lahaina.py first."
        )

    seed = json.loads(args.seed_manifest.read_text(encoding="utf-8"))
    params = {
        "pre_stac_item_url": seed["pre_stac_item_url"],
        "post_stac_item_url": seed["post_stac_item_url"],
        "aoi_geojson": seed.get("aoi_bbox", LAHAINA_AOI_BBOX),
        "parcels_path": seed.get("parcels_path"),
        "buildings_path": seed.get("buildings_path"),
        "confidence_threshold": args.threshold,
    }

    ctx = create_local_context(params=params, workdir=args.workdir)
    result = execute(ctx)
    print(f"[poc] Result: {result.status} — {result.message}")
    if not result.ok:
        raise SystemExit(1)

    if args.export_viewer:
        aoi = seed.get("aoi_bbox", LAHAINA_AOI_BBOX)
        data_dir = args.export_viewer.parent
        overlays = {}
        if not args.skip_rgb:
            pre_coords = export_sentinel2_rgb_overlay(seed["pre_stac_item_url"], aoi, data_dir / "pre_fire_20230803.png")
            post_coords = export_sentinel2_rgb_overlay(seed["post_stac_item_url"], aoi, data_dir / "post_fire_20230813.png")
            overlays = {
                "pre_fire_rgb": {"url": "/data/pre_fire_20230803.png", "coordinates": pre_coords},
                "post_fire_rgb": {"url": "/data/post_fire_20230813.png", "coordinates": post_coords},
            }
        export_viewer_bundle(args.workdir, args.export_viewer, image_overlays=overlays)


if __name__ == "__main__":
    main()
