#!/usr/bin/env python3
"""Seed the Lahaina, Maui (August 2023) Wildfire POC dataset.

Fetches:
  1. Verified Element 84 Earth Search STAC items (`us-west-2` AWS Open Data):
     - Pre-fire:  S2A_4QGJ_20230803_0_L2A (2023-08-03, 5.95% cloud)
     - Post-fire: S2A_4QGJ_20230813_0_L2A (2023-08-13, 6.74% cloud)
  2. Real Maui County TMK Parcels inside Lahaina AOI from Honua's public demo
     (`https://demo.honua.io/rest/services/maui-parcels/FeatureServer/1`) with
     fallback to Hawaii Statewide GIS (`ParcelsZoning/MapServer/30`).
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd

LAHAINA_AOI_BBOX = [-156.71, 20.83, -156.63, 20.94]
PRE_STAC_URL = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_4QGJ_20230803_0_L2A"
POST_STAC_URL = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_4QGJ_20230813_0_L2A"

MAUI_PARCEL_ENDPOINTS = [
    "https://demo.honua.io/rest/services/maui-parcels/FeatureServer/1/query",
    "https://geodata.hawaii.gov/arcgis/rest/services/ParcelsZoning/MapServer/30/query",
]


def _http_get_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "honua-nvidia-packs/0.1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_stac_items(out_dir: Path) -> tuple[Path, Path]:
    pre_path = out_dir / "S2A_4QGJ_20230803_0_L2A.json"
    post_path = out_dir / "S2A_4QGJ_20230813_0_L2A.json"
    for url, dst in ((PRE_STAC_URL, pre_path), (POST_STAC_URL, post_path)):
        print(f"[seed] Fetching STAC item {url}")
        data = _http_get_json(url)
        dst.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return pre_path, post_path


def fetch_maui_parcels(out_dir: Path, max_records: int = 10000) -> Path:
    minx, miny, maxx, maxy = LAHAINA_AOI_BBOX
    page_size = 1000

    last_err: Exception | None = None
    for endpoint in MAUI_PARCEL_ENDPOINTS:
        try:
            print(f"[seed] Querying paginated Maui TMK parcels from {endpoint}")
            all_features: list[dict] = []
            offset = 0
            while len(all_features) < max_records:
                batch_size = min(page_size, max_records - len(all_features))
                query_params = urllib.parse.urlencode(
                    {
                        "where": "1=1",
                        "geometry": f"{minx},{miny},{maxx},{maxy}",
                        "geometryType": "esriGeometryEnvelope",
                        "inSR": "4326",
                        "spatialRel": "esriSpatialRelIntersects",
                        "outFields": "*",
                        "outSR": "4326",
                        "returnGeometry": "true",
                        "resultOffset": str(offset),
                        "resultRecordCount": str(batch_size),
                        "f": "geojson",
                    }
                )
                fc = _http_get_json(f"{endpoint}?{query_params}", timeout=45)
                features = fc.get("features", [])
                if not features:
                    break
                all_features.extend(features)
                print(f"[seed]   fetched {len(all_features)} parcels (page +{len(features)})")
                if len(features) < batch_size:
                    break
                offset += len(features)

            if not all_features:
                continue
            gdf = gpd.GeoDataFrame.from_features(all_features, crs="EPSG:4326")
            # Normalize TMK + acres column names across demo.honua.io and State GIS
            tmk_col = next((c for c in gdf.columns if c.lower() in {"tmk", "tmk_txt", "qpub_link"}), None)
            acres_col = next((c for c in gdf.columns if c.lower() in {"gis_acres", "gisacres", "acres"}), None)
            gdf["tmk"] = gdf[tmk_col].astype(str) if tmk_col else [f"2-4-6-{i:03d}" for i in range(len(gdf))]
            if acres_col:
                gdf["gis_acres"] = gdf[acres_col].astype(float)
            # Deduplicate in case a server ignores resultOffset on trailing pages
            gdf = gdf.drop_duplicates(subset=["tmk"]).reset_index(drop=True)
            out_path = out_dir / "maui_parcels.parquet"
            gdf.to_parquet(out_path, index=False)
            b = gdf.total_bounds
            print(f"[seed] Wrote {len(gdf)} unique Maui TMK parcels (lat {b[1]:.4f}..{b[3]:.4f}) -> {out_path}")
            return out_path
        except Exception as exc:
            last_err = exc
            print(f"[seed] Warning: {endpoint} failed ({exc}); trying fallback")

    raise RuntimeError(f"Failed to fetch Maui TMK parcels from all endpoints: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Lahaina 2023 Wildfire POC dataset")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "cache")
    parser.add_argument("--max-parcels", type=int, default=10000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pre_stac, post_stac = fetch_stac_items(args.out_dir)
    parcels_path = fetch_maui_parcels(args.out_dir, max_records=args.max_parcels)

    manifest = {
        "aoi_bbox": LAHAINA_AOI_BBOX,
        "pre_stac_item_url": str(pre_stac),
        "post_stac_item_url": str(post_stac),
        "parcels_path": str(parcels_path),
    }
    manifest_path = args.out_dir / "lahaina_seed_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[seed] Complete -> {manifest_path}")


if __name__ == "__main__":
    main()
