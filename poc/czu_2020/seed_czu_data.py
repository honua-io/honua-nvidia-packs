#!/usr/bin/env python3
"""Deterministic open-data seeder for the 2020 CZU Lightning Complex wildfire POC.

Acquires, validates, and caches 100% open, commercially cleared ground-truth and
multi-modal input datasets for the 2020 CZU Lightning Complex (Santa Cruz &
San Mateo Counties, California) into `poc/czu_2020/cache/`, and optionally uploads
the compact input bundle to S3 (`s3://honua-geonemo-poc-${AWS_ACCOUNT_ID}/benchmarks/czu-2020/inputs/`).

Datasets acquired (all verified open & commercially cleared):
  1. CAL FIRE DINS (`czu_dins_structures.parquet`, CC BY 4.0) with deterministic
     1 km x 1 km UTM Zone 10N (EPSG:32610) spatial blocks and 5-fold stratified
     spatial CV folds (seed=42).
  2. Official USGS MTBS + CAL FIRE FRAP CZU burn perimeter (`czu_mtbs_perimeter.parquet`)
     and official USGS MTBS 30 m thematic burn severity GeoTIFF (`czu_mtbs_severity.tif`).
  3. Pinned Planetary Computer STAC manifest (`czu_stac_manifest.json`) for:
     - 0.6 m USDA NAIP (2020-05-27 pre-fire & 2022-05-19 post-fire)
     - 10 m Copernicus Sentinel-2 L2A (pre-fire, pre-fire curing, post-fire, 2019-10 phenology baseline)
     - 10 m Copernicus Sentinel-1 GRD & RTC SAR (orbit-matched VV/VH pre/post)
     - 30 m Landsat 8 C2 L2 Thermal (`lwir11` pre, active-fire 2020-08-25, immediate post)
     - 10 m USGS 3DEP Seamless DEM (`n38w123-13`)
     - 2 m USGS 3DEP Spring-2020 Pre-Fire LiDAR HAG (`CA_SantaCruzCounty_2020`) + Meta/WRI 1 m CHM backfill
     Plus aligned 10 m EPSG:32610 GeoTIFFs: `czu_dem_10m.tif` and `czu_canopy_height_10m.tif`.
  4. SJSU WIRC August 2020 2 km DFMC NetCDFs (`fmrp_coordinates.nc` + clipped
     `czu_wirc_dfmc_2020_08.nc`, CC BY 4.0, DOI 10.31979/data.fg9p-zqbx).
  5. NOAA HRRR 3 km surface analysis (`czu_hrrr_norcal_202008.nc`, Public Domain)
     for 6 key CZU timestamps (earth-relative 10 m winds, 2 m T/Td/RH, gust, sp),
     real Santa Cruz Mountains RAWS (`czu_raws_obs_202008.parquet`: BNDC1, CTOC1, LSGC1
     with hourly 10-hr fuel-stick moisture `MMIRGZ`), and combined ASOS+RAWS surface
     observations (`czu_station_obs_202008.parquet`).
  6. Public Evacuation Corridors (`czu_evac_roads.parquet`: Hwy 9, Hwy 236, Empire Grade,
     Bear Creek Rd, Jamison Creek Rd, Alba Rd via Overpass API with US Census TIGERweb fallback).
  7. Tier 1 Frontier Wildfire Science Inputs:
     - Pre-fire roof polygons (`czu_buildings.parquet`, Planetary Computer `ms-buildings` 2022-07-06, ODbL v1.0)
     - VIIRS 375 m 12-hourly observed fire progression (`czu_viirs_feds_progression.parquet`, FEDS 2020, CC BY 4.0)
     - LANDFIRE LF2016 30 m pre-fire fuel & canopy structure (`czu_landfire_lf2016_30m.tif`, Public Domain)
     - GridMET 4 km Aug 2020 fire danger & DFMC (`czu_gridmet_202008.nc`, CC0 1.0 Public Domain)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
import geopandas as gpd
import netCDF4 as nc
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.windows import from_bounds
from shapely.geometry import LineString, box

# ---------------------------------------------------------------------------
# Spatial & temporal constants (deterministic)
# ---------------------------------------------------------------------------
CZU_BBOX = [-122.35, 37.02, -122.02, 37.30]
WUI_CORE_BBOX = [-122.25, 37.06, -122.07, 37.22]
WIRC_CLIP_BBOX = [-123.0, 36.5, -121.0, 38.0]
HRRR_NORCAL_BBOX = [-124.0, 36.0, -120.0, 39.0]

CV_SEED = 42
CV_NUM_FOLDS = 5
UTM_ZONE_10N = "EPSG:32610"
WGS84 = "EPSG:4326"

DINS_ENDPOINT = (
    "https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/"
    "POSTFIRE_MASTER_DATA_SHARE/FeatureServer/0/query"
)
MTBS_PERIM_ENDPOINT = (
    "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_MTBS_01/MapServer/75/query"
)
FRAP_PERIM_ENDPOINT = (
    "https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/"
    "California_Historic_Fire_Perimeters/FeatureServer/0/query"
)
MTBS_WCS_ENDPOINT = "https://edcintl.cr.usgs.gov/geoserver/mtbs/wcs"
MTBS_EVENT_ID = "CA3726212222320200816"

PC_STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_STAC_BASE = "https://planetarycomputer.microsoft.com/api/stac/v1"
PC_SAS_BASE = "https://planetarycomputer.microsoft.com/api/sas/v1/token"

META_CHM_BASE = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm"
CZU_QUADKEYS = ["023010221", "023010223", "023010230", "023010232"]

WIRC_BASE_URL = "http://www.met.sjsu.edu/~012762230/datasets/fmrp"
HRRR_S3_HTTPS = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
IEM_ASOS_ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_HADS_ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/hads.py"
FEDS_PERIM_FGB = "https://zenodo.org/api/records/22921773/files/feds_2020_lf_perimeter.fgb/content"
LFPS_SUBMIT_URL = "https://lfps.usgs.gov/api/job/submit"
LFPS_STATUS_URL = "https://lfps.usgs.gov/api/job/status"
GRIDMET_OPENDAP_BASE = "http://thredds.northwestknowledge.net/thredds/dodsC/MET"

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
TIGERWEB_TRANS_BASE = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Transportation/MapServer"
)

HRRR_TIMESTAMPS = [
    "2020-08-16T12:00:00Z",
    "2020-08-17T00:00:00Z",
    "2020-08-18T00:00:00Z",
    "2020-08-19T00:00:00Z",
    "2020-08-19T12:00:00Z",
    "2020-08-20T00:00:00Z",
]

ASOS_STATIONS = {
    "WVI": ("KWVI", "Watsonville Municipal Airport"),
    "SJC": ("KSJC", "Norman Y. Mineta San Jose International Airport"),
    "HAF": ("KHAF", "Half Moon Bay Airport"),
    "MRY": ("KMRY", "Monterey Regional Airport"),
    "SNS": ("KSNS", "Salinas Municipal Airport"),
}

# Verified via IEM CA_DCP GeoJSON (NOAA GOES-DCP / RAWS)
RAWS_STATIONS = {
    "BNDC1": ("Ben Lomond RAWS", -122.1727, 37.1310, 799.61),
    "CTOC1": ("Corralitos RAWS", -121.7978, 36.9908, 90.0),
    "LSGC1": ("Los Gatos RAWS", -121.9428, 37.2028, 690.0),
}

USER_AGENT = "honua-nvidia-packs-czu-seeder/0.2.0"


# ---------------------------------------------------------------------------
# HTTP & checksum helpers
# ---------------------------------------------------------------------------
def _http_request(
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 60,
    retries: int = 3,
) -> bytes:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(min(2 * attempt, 6))
    raise RuntimeError(f"HTTP request failed after {retries} attempts for {url}: {last_err}")


def _http_get_json(url: str, timeout: int = 60) -> dict[str, Any]:
    return json.loads(_http_request(url, timeout=timeout).decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: int = 60) -> dict[str, Any]:
    raw = _http_request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )
    return json.loads(raw.decode("utf-8"))


def _stream_download(url: str, dst: Path, *, timeout: int = 120) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dst)
    return dst


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. CAL FIRE DINS Structures + Deterministic 1 km UTM Spatial-Block 5-Fold CV
# ---------------------------------------------------------------------------
def _normalize_damage_labels(damage_series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    norm_class: list[str] = []
    label_destroyed: list[int] = []
    label_any: list[int] = []

    for val in damage_series:
        s = "" if pd.isna(val) else str(val).strip()
        sl = s.lower()
        if sl.startswith("destroyed"):
            norm_class.append("Destroyed")
            label_destroyed.append(1)
            label_any.append(1)
        elif sl == "no damage":
            norm_class.append("No Damage")
            label_destroyed.append(0)
            label_any.append(0)
        elif sl.startswith("major"):
            norm_class.append("Major")
            label_destroyed.append(-1)
            label_any.append(1)
        elif sl.startswith("minor"):
            norm_class.append("Minor")
            label_destroyed.append(-1)
            label_any.append(1)
        elif sl.startswith("affected"):
            norm_class.append("Affected")
            label_destroyed.append(-1)
            label_any.append(1)
        elif sl.startswith("inaccessible"):
            norm_class.append("Inaccessible")
            label_destroyed.append(-1)
            label_any.append(-1)
        else:
            norm_class.append(s if s else "Unknown")
            label_destroyed.append(-1)
            label_any.append(-1)

    return (
        pd.Series(norm_class, index=damage_series.index, dtype="object"),
        pd.Series(label_destroyed, index=damage_series.index, dtype="int8"),
        pd.Series(label_any, index=damage_series.index, dtype="int8"),
    )


def _assign_stratified_spatial_folds(
    block_ids: pd.Series,
    label_destroyed: pd.Series,
    *,
    n_folds: int = CV_NUM_FOLDS,
    seed: int = CV_SEED,
) -> pd.Series:
    """Deterministic StratifiedGroupKFold keeping every 1 km block strictly in one fold."""
    stats = (
        pd.DataFrame({"block_id": block_ids, "y": label_destroyed})
        .groupby("block_id", sort=True)
        .agg(
            n_pos=("y", lambda s: int((s == 1).sum())),
            n_neg=("y", lambda s: int((s == 0).sum())),
            n_total=("y", "size"),
        )
        .reset_index()
    )

    rng = np.random.default_rng(seed)
    stats["tie_break"] = rng.random(len(stats))
    stats = stats.sort_values(
        by=["n_pos", "n_neg", "n_total", "tie_break"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    total_pos = max(int(stats["n_pos"].sum()), 1)
    total_labeled = max(int((stats["n_pos"] + stats["n_neg"]).sum()), 1)
    target_pos_per_fold = total_pos / n_folds
    target_lbl_per_fold = total_labeled / n_folds
    target_tot_per_fold = len(block_ids) / n_folds

    fold_pos = np.zeros(n_folds, dtype=np.float64)
    fold_lbl = np.zeros(n_folds, dtype=np.float64)
    fold_tot = np.zeros(n_folds, dtype=np.float64)
    block_to_fold: dict[str, int] = {}

    for row in stats.itertuples(index=False):
        n_p = float(row.n_pos)
        n_l = float(row.n_pos + row.n_neg)
        n_t = float(row.n_total)

        best_fold = 0
        best_cost = float("inf")
        for f in range(n_folds):
            cand_pos = fold_pos.copy()
            cand_lbl = fold_lbl.copy()
            cand_tot = fold_tot.copy()
            cand_pos[f] += n_p
            cand_lbl[f] += n_l
            cand_tot[f] += n_t
            cost = (
                2.5 * float(np.sum(((cand_pos - target_pos_per_fold) / max(target_pos_per_fold, 1.0)) ** 2))
                + 1.5 * float(np.sum(((cand_lbl - target_lbl_per_fold) / max(target_lbl_per_fold, 1.0)) ** 2))
                + 0.5 * float(np.sum(((cand_tot - target_tot_per_fold) / max(target_tot_per_fold, 1.0)) ** 2))
            )
            if cost < best_cost:
                best_cost = cost
                best_fold = f

        block_to_fold[str(row.block_id)] = best_fold
        fold_pos[best_fold] += n_p
        fold_lbl[best_fold] += n_l
        fold_tot[best_fold] += n_t

    folds = block_ids.map(block_to_fold).astype("int8")
    max_folds_per_block = pd.DataFrame({"b": block_ids, "f": folds}).groupby("b")["f"].nunique().max()
    if max_folds_per_block != 1:
        raise AssertionError(f"Spatial block leakage detected: max folds/block = {max_folds_per_block}")
    return folds


def seed_dins_structures(out_dir: Path, *, force: bool = False) -> tuple[Path, dict[str, Any]]:
    out_path = out_dir / "czu_dins_structures.parquet"
    if out_path.exists() and not force:
        gdf = gpd.read_parquet(out_path)
        print(f"[1/10 DINS] Reusing cached {out_path} ({len(gdf)} rows)")
    else:
        print("[1/10 DINS] Querying CAL FIRE DINS FeatureServer (INCIDENTNAME LIKE '%CZU%')...")
        all_features: list[dict[str, Any]] = []
        offset = 0
        page_size = 1000
        while True:
            params = urllib.parse.urlencode(
                {
                    "where": "INCIDENTNAME LIKE '%CZU%'",
                    "outFields": "*",
                    "outSR": "4326",
                    "returnGeometry": "true",
                    "resultOffset": str(offset),
                    "resultRecordCount": str(page_size),
                    "f": "geojson",
                }
            )
            fc = _http_get_json(f"{DINS_ENDPOINT}?{params}", timeout=60)
            feats = fc.get("features", [])
            if not feats:
                break
            all_features.extend(feats)
            print(f"  fetched {len(all_features)} DINS records (+{len(feats)})")
            if len(feats) < page_size:
                break
            offset += len(feats)

        if len(all_features) < 4000:
            raise RuntimeError(f"Unexpectedly low CZU DINS count: {len(all_features)}")

        gdf = gpd.GeoDataFrame.from_features(all_features, crs=WGS84)
        id_col = next((c for c in ("OBJECTID", "GlobalID", "OBJECTID_1") if c in gdf.columns), None)
        if id_col is not None:
            gdf = gdf.drop_duplicates(subset=[id_col]).sort_values(id_col).reset_index(drop=True)

        gdf_utm = gdf.to_crs(UTM_ZONE_10N)
        utm_e = gdf_utm.geometry.x.to_numpy(dtype=np.float64)
        utm_n = gdf_utm.geometry.y.to_numpy(dtype=np.float64)
        block_x = np.floor(utm_e / 1000.0).astype(np.int64)
        block_y = np.floor(utm_n / 1000.0).astype(np.int64)

        gdf["lon"] = gdf.geometry.x.astype(np.float64)
        gdf["lat"] = gdf.geometry.y.astype(np.float64)
        gdf["utm_e"] = utm_e
        gdf["utm_n"] = utm_n
        gdf["block_x"] = block_x
        gdf["block_y"] = block_y
        gdf["block_id"] = [f"10N_{bx}_{by}" for bx, by in zip(block_x, block_y)]

        dmg_col = next((c for c in gdf.columns if c.upper() == "DAMAGE"), None)
        if dmg_col is None:
            raise RuntimeError(f"DAMAGE column missing from DINS response: {list(gdf.columns)}")
        damage_class, label_destroyed, label_any = _normalize_damage_labels(gdf[dmg_col])
        gdf["damage_class"] = damage_class
        gdf["label_destroyed"] = label_destroyed
        gdf["label_any_damage"] = label_any
        gdf["spatial_fold"] = _assign_stratified_spatial_folds(
            gdf["block_id"], gdf["label_destroyed"], n_folds=CV_NUM_FOLDS, seed=CV_SEED
        )

        for col in gdf.columns:
            if col == "geometry":
                continue
            if gdf[col].dtype == "object":
                non_null_types = {type(v) for v in gdf[col].dropna().tolist()}
                if len(non_null_types) > 1:
                    gdf[col] = gdf[col].astype(str)

        gdf.to_parquet(out_path, index=False)
        print(f"[1/10 DINS] Wrote {len(gdf)} structures -> {out_path}")

    assert gdf.groupby("block_id")["spatial_fold"].nunique().max() == 1
    counts = gdf["damage_class"].value_counts().to_dict()
    fold_summary = {}
    for fold_idx, grp in gdf.groupby("spatial_fold"):
        fold_summary[str(int(fold_idx))] = {
            "total": int(len(grp)),
            "blocks": int(grp["block_id"].nunique()),
            "destroyed": int((grp["label_destroyed"] == 1).sum()),
            "no_damage": int((grp["label_destroyed"] == 0).sum()),
        }
    meta = {
        "path": str(out_path),
        "sha256": _sha256_file(out_path),
        "records": int(len(gdf)),
        "unique_1km_blocks": int(gdf["block_id"].nunique()),
        "damage_class_counts": {str(k): int(v) for k, v in counts.items()},
        "label_destroyed_1": int((gdf["label_destroyed"] == 1).sum()),
        "label_destroyed_0": int((gdf["label_destroyed"] == 0).sum()),
        "label_any_damage_1": int((gdf["label_any_damage"] == 1).sum()),
        "spatial_folds": fold_summary,
        "bounds_wgs84": [round(float(x), 6) for x in gdf.total_bounds],
        "source": DINS_ENDPOINT,
        "license": "CC BY 4.0 (CNRA / CAL FIRE DINS)",
    }
    print(
        f"  DINS verified: N={meta['records']}, Destroyed={meta['label_destroyed_1']}, "
        f"No Damage={meta['label_destroyed_0']}, 1km blocks={meta['unique_1km_blocks']}"
    )
    return out_path, meta


# ---------------------------------------------------------------------------
# 2. Official CZU Burn Perimeter (USGS MTBS + CAL FIRE FRAP) & MTBS 30 m GeoTIFF
# ---------------------------------------------------------------------------
def seed_mtbs_perimeter_and_severity(out_dir: Path, *, force: bool = False) -> tuple[Path, Path, dict[str, Any]]:
    perim_path = out_dir / "czu_mtbs_perimeter.parquet"
    sev_path = out_dir / "czu_mtbs_severity.tif"

    if perim_path.exists() and not force:
        perim_gdf = gpd.read_parquet(perim_path)
        print(f"[2/10 MTBS] Reusing cached {perim_path} ({len(perim_gdf)} polygons)")
    else:
        print("[2/10 MTBS] Fetching official USGS MTBS & CAL FIRE FRAP 2020 CZU perimeters...")
        rows: list[dict[str, Any]] = []

        mtbs_params = urllib.parse.urlencode(
            {
                "where": f"FIRE_ID = '{MTBS_EVENT_ID}'",
                "outFields": "*",
                "outSR": "4326",
                "returnGeometry": "true",
                "f": "geojson",
            }
        )
        mtbs_fc = _http_get_json(f"{MTBS_PERIM_ENDPOINT}?{mtbs_params}", timeout=60)
        mtbs_gdf = gpd.GeoDataFrame.from_features(mtbs_fc.get("features", []), crs=WGS84)
        if len(mtbs_gdf) == 0:
            raise RuntimeError("USGS MTBS perimeter query returned 0 features")
        for _, r in mtbs_gdf.iterrows():
            rows.append(
                {
                    "source": "USGS_MTBS",
                    "fire_id": str(r.get("fire_id", MTBS_EVENT_ID)),
                    "fire_name": str(r.get("fire_name", "CZU AUG LIGHTNING")),
                    "year": int(r.get("year", 2020)),
                    "acres": float(r.get("acres", 0.0)),
                    "dnbr_offst": float(r["dnbr_offst"]) if pd.notna(r.get("dnbr_offst")) else np.nan,
                    "low_threshold": float(r["low_threshold"]) if pd.notna(r.get("low_threshold")) else np.nan,
                    "moderate_threshold": (
                        float(r["moderate_threshold"]) if pd.notna(r.get("moderate_threshold")) else np.nan
                    ),
                    "high_threshold": float(r["high_threshold"]) if pd.notna(r.get("high_threshold")) else np.nan,
                    "pre_id": str(r.get("pre_id", "")),
                    "post_id": str(r.get("post_id", "")),
                    "irwinid": str(r.get("irwinid", "")),
                    "geometry": r.geometry,
                }
            )

        frap_params = urllib.parse.urlencode(
            {
                "where": "FIRE_NAME LIKE '%CZU%' AND YEAR_ = 2020",
                "outFields": "*",
                "outSR": "4326",
                "returnGeometry": "true",
                "f": "geojson",
            }
        )
        frap_fc = _http_get_json(f"{FRAP_PERIM_ENDPOINT}?{frap_params}", timeout=60)
        frap_gdf = gpd.GeoDataFrame.from_features(frap_fc.get("features", []), crs=WGS84)
        for _, r in frap_gdf.iterrows():
            rows.append(
                {
                    "source": "CALFIRE_FRAP",
                    "fire_id": str(r.get("INC_NUM", "00005205")),
                    "fire_name": str(r.get("FIRE_NAME", "CZU LIGHTNING COMPLEX")),
                    "year": int(r.get("YEAR_", 2020)),
                    "acres": float(r.get("GIS_ACRES", 0.0)),
                    "dnbr_offst": np.nan,
                    "low_threshold": np.nan,
                    "moderate_threshold": np.nan,
                    "high_threshold": np.nan,
                    "pre_id": "",
                    "post_id": "",
                    "irwinid": str(r.get("IRWINID", "")),
                    "geometry": r.geometry,
                }
            )

        perim_gdf = gpd.GeoDataFrame(rows, crs=WGS84)
        perim_utm = perim_gdf.to_crs(UTM_ZONE_10N)
        perim_gdf["area_km2"] = (perim_utm.geometry.area / 1e6).round(4)
        perim_gdf.to_parquet(perim_path, index=False)
        print(f"[2/10 MTBS] Wrote {len(perim_gdf)} official perimeters -> {perim_path}")

    if sev_path.exists() and not force:
        print(f"[2/10 MTBS] Reusing cached {sev_path}")
    else:
        print("[2/10 MTBS] Downloading official 30 m USGS MTBS 2020 severity GeoTIFF via WCS...")
        tf = Transformer.from_crs(WGS84, "EPSG:3857", always_xy=True)
        x0, y0 = tf.transform(CZU_BBOX[0], CZU_BBOX[1])
        x1, y1 = tf.transform(CZU_BBOX[2], CZU_BBOX[3])
        wcs_url = (
            f"{MTBS_WCS_ENDPOINT}?service=WCS&version=2.0.1&request=GetCoverage"
            f"&coverageId=mtbs__mtbs_CONUS_2020"
            f"&subset=X({x0:.2f},{x1:.2f})&subset=Y({y0:.2f},{y1:.2f})"
            f"&format=image/tiff"
        )
        raw_tif = _http_request(wcs_url, timeout=90)
        with tempfile.NamedTemporaryFile(suffix=".tif") as tmp_f:
            tmp_f.write(raw_tif)
            tmp_f.flush()
            with rasterio.open(tmp_f.name) as src:
                dst_crs = UTM_ZONE_10N
                dst_transform, dst_width, dst_height = calculate_default_transform(
                    src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=30.0
                )
                profile = src.profile.copy()
                profile.update(
                    driver="GTiff",
                    crs=dst_crs,
                    transform=dst_transform,
                    width=dst_width,
                    height=dst_height,
                    dtype="uint8",
                    nodata=0,
                    tiled=True,
                    blockxsize=256,
                    blockysize=256,
                    compress="deflate",
                )
                dst_arr = np.zeros((dst_height, dst_width), dtype=np.uint8)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst_arr,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.nearest,
                    src_nodata=0,
                    dst_nodata=0,
                )
                with rasterio.open(sev_path, "w", **profile) as dst:
                    dst.write(dst_arr, 1)
                    dst.update_tags(
                        source="USGS EROS MTBS GeoServer WCS (mtbs__mtbs_CONUS_2020)",
                        event_id=MTBS_EVENT_ID,
                        license="Public Domain (USGS / USDA Forest Service MTBS)",
                        classes="0=Outside,1=Unburned_to_Low,2=Low,3=Moderate,4=High,5=Increased_Greenness,6=Non_Mapping",
                    )
        print(f"[2/10 MTBS] Wrote 30 m MTBS thematic severity GeoTIFF (EPSG:32610) -> {sev_path}")

    with rasterio.open(sev_path) as src:
        arr = src.read(1)
        vals, cnts = np.unique(arr, return_counts=True)
        sev_classes = {str(int(v)): int(c) for v, c in zip(vals, cnts)}
        sev_shape = [int(src.height), int(src.width)]
        sev_crs = str(src.crs)

    meta = {
        "perimeter_path": str(perim_path),
        "perimeter_sha256": _sha256_file(perim_path),
        "perimeters": [
            {
                "source": str(r["source"]),
                "fire_id": str(r["fire_id"]),
                "fire_name": str(r["fire_name"]),
                "acres": round(float(r["acres"]), 2),
                "area_km2": round(float(r["area_km2"]), 2),
            }
            for _, r in perim_gdf.iterrows()
        ],
        "severity_tif_path": str(sev_path),
        "severity_tif_sha256": _sha256_file(sev_path),
        "severity_crs": sev_crs,
        "severity_shape": sev_shape,
        "severity_class_pixel_counts": sev_classes,
    }
    print(f"  MTBS verified: {meta['perimeters']} | severity classes={sev_classes}")
    return perim_path, sev_path, meta


# ---------------------------------------------------------------------------
# 3. Pinned Planetary Computer STAC Manifest + 10 m DEM + 10 m Canopy Height
# ---------------------------------------------------------------------------
def _compact_stac_item(item: dict[str, Any], asset_keys: list[str]) -> dict[str, Any]:
    props = item.get("properties", {})
    assets_out: dict[str, dict[str, Any]] = {}
    for k in asset_keys:
        if k in item.get("assets", {}):
            a = item["assets"][k]
            assets_out[k] = {
                "href": a["href"],
                "type": a.get("type"),
            }
    keep_props = {
        k: props[k]
        for k in (
            "datetime",
            "start_datetime",
            "end_datetime",
            "eo:cloud_cover",
            "gsd",
            "proj:epsg",
            "proj:shape",
            "sat:orbit_state",
            "sat:relative_orbit",
            "sar:polarizations",
            "sar:instrument_mode",
            "s2:mgrs_tile",
            "platform",
        )
        if k in props
    }
    return {
        "id": item["id"],
        "collection": item["collection"],
        "stac_item_url": f"{PC_STAC_BASE}/collections/{item['collection']}/items/{item['id']}",
        "bbox": [round(float(x), 6) for x in item["bbox"]],
        "properties": keep_props,
        "assets": assets_out,
    }


def _pc_search(collection: str, bbox: list[float], datetime_range: str | None = None, limit: int = 100) -> list[dict]:
    payload: dict[str, Any] = {"collections": [collection], "bbox": bbox, "limit": limit}
    if datetime_range:
        payload["datetime"] = datetime_range
    res = _http_post_json(PC_STAC_SEARCH, payload, timeout=60)
    return res.get("features", [])


def _pc_item(collection: str, item_id: str) -> dict[str, Any]:
    return _http_get_json(f"{PC_STAC_BASE}/collections/{collection}/items/{item_id}", timeout=45)


def seed_stac_dem_and_canopy(
    out_dir: Path, dins_path: Path, *, force: bool = False
) -> tuple[Path, Path, Path, dict[str, Any]]:
    manifest_path = out_dir / "czu_stac_manifest.json"
    dem_path = out_dir / "czu_dem_10m.tif"
    chm_path = out_dir / "czu_canopy_height_10m.tif"

    need_manifest = force or not manifest_path.exists()
    if not need_manifest:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Upgrade manifest automatically if Tier 1 sections are missing
        if "usgs_3dep_lidar_hag_2m" not in existing or "landsat_c2_l2_thermal" not in existing:
            need_manifest = True
        else:
            manifest = existing
            print(f"[3/10 STAC] Reusing cached {manifest_path}")

    if need_manifest:
        print("[3/10 STAC] Querying Planetary Computer STAC and pinning CZU multi-sensor + Tier 1 items...")
        dins_gdf = gpd.read_parquet(dins_path)
        wui_poly = box(*WUI_CORE_BBOX)
        dins_union_box = box(*dins_gdf.total_bounds)

        # 3a. 0.6 m USDA NAIP (2020-05-27 pre-fire & 2022-05-19 post-fire)
        naip_pre_all = _pc_search("naip", CZU_BBOX, "2020-05-01/2020-06-30", limit=100)
        naip_post_all = _pc_search("naip", CZU_BBOX, "2022-05-01/2022-06-30", limit=100)

        def _tile_needed(item: dict[str, Any]) -> bool:
            tb = box(*item["bbox"])
            if tb.intersects(wui_poly):
                return True
            if tb.intersects(dins_union_box) and dins_gdf.geometry.intersects(tb).any():
                return True
            return False

        naip_pre = sorted(
            [
                _compact_stac_item(it, ["image", "rendered_preview"])
                for it in naip_pre_all
                if it["properties"].get("datetime", "").startswith("2020-05-27") and _tile_needed(it)
            ],
            key=lambda x: x["id"],
        )
        naip_post = sorted(
            [
                _compact_stac_item(it, ["image", "rendered_preview"])
                for it in naip_post_all
                if it["properties"].get("datetime", "").startswith("2022-05-19") and _tile_needed(it)
            ],
            key=lambda x: x["id"],
        )
        if not naip_pre or not naip_post:
            raise RuntimeError(f"Missing NAIP tiles: pre={len(naip_pre)}, post={len(naip_post)}")

        # 3b. 10 m Sentinel-2 L2A (pre, curing, post, + 2019-10 phenology baseline)
        s2_assets = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "SCL", "visual"]
        s2_pinned_ids = {
            "pre_fire": [
                "S2B_MSIL2A_20200618T184919_R113_T10SEG_20200823T061750",  # 2020-06-18 T10SEG (0.87% cloud)
                "S2A_MSIL2A_20200613T184921_R113_T10SEF_20200827T054522",  # 2020-06-13 T10SEF (1.24% cloud)
            ],
            "pre_fire_curing": [
                "S2B_MSIL2A_20200708T184919_R113_T10SEG_20200912T124308",  # 2020-07-08 T10SEG (17.15% cloud)
                "S2B_MSIL2A_20200807T184919_R113_T10SEG_20200815T094947",  # 2020-08-07 T10SEG (33.54% cloud)
                "S2B_MSIL2A_20200807T184919_R113_T10SEF_20200815T094944",  # 2020-08-07 T10SEF
            ],
            "post_fire": [
                "S2B_MSIL2A_20201026T185459_R113_T10SEG_20201030T223331",  # 2020-10-26 T10SEG (0.49% cloud)
                "S2B_MSIL2A_20201026T185459_R113_T10SEF_20201030T223527",  # 2020-10-26 T10SEF (0.10% cloud)
            ],
            "phenology_2019_10": [
                "S2B_MSIL2A_20191022T185429_R113_T10SEG_20201004T051307",  # 2019-10-22 T10SEG (0.30% cloud)
                "S2B_MSIL2A_20191022T185429_R113_T10SEF_20201004T051306",  # 2019-10-22 T10SEF (0.13% cloud)
            ],
        }
        s2_section = {
            grp: [_compact_stac_item(_pc_item("sentinel-2-l2a", iid), s2_assets) for iid in ids]
            for grp, ids in s2_pinned_ids.items()
        }

        # 3c. 10 m Sentinel-1 GRD & RTC SAR (exact same-sensor, same-orbit full-CZU coverage pairs)
        s1_grd_pinned = {
            "pre_fire_ascending_rel35": [
                "S1A_IW_GRDH_1SDV_20200813T020742_20200813T020807_033882_03EDF1",
                "S1B_IW_GRDH_1SDV_20200807T020657_20200807T020722_022811_02B4B2",
            ],
            "post_fire_ascending_rel35": [
                "S1A_IW_GRDH_1SDV_20200918T020744_20200918T020809_034407_040069",
                "S1B_IW_GRDH_1SDV_20200924T020700_20200924T020725_023511_02CA94",
            ],
            "pre_fire_descending_rel42": [
                "S1A_IW_GRDH_1SDV_20200813T140759_20200813T140824_033889_03EE30",
            ],
            "post_fire_descending_rel42": [
                "S1A_IW_GRDH_1SDV_20200918T140801_20200918T140826_034414_0400AF",
            ],
        }
        s1_grd_section = {
            grp: [_compact_stac_item(_pc_item("sentinel-1-grd", iid), ["vv", "vh"]) for iid in ids]
            for grp, ids in s1_grd_pinned.items()
        }
        s1_rtc_section = {
            grp: [_compact_stac_item(_pc_item("sentinel-1-rtc", f"{iid}_rtc"), ["vv", "vh"]) for iid in ids]
            for grp, ids in s1_grd_pinned.items()
        }

        # 3d. Landsat 8 C2 L2 Thermal (pre, active-fire 2020-08-25, immediate post)
        l8_ids = [
            "LC08_L2SP_044034_20200809_02_T1",
            "LC08_L2SP_044034_20200825_02_T1",
            "LC08_L2SP_044034_20200926_02_T1",
            "LC08_L2SP_044034_20201012_02_T1",
        ]
        l8_assets = ["lwir11", "nir08", "swir16", "swir22", "red", "green", "blue", "qa_pixel"]
        l8_items = [_compact_stac_item(_pc_item("landsat-c2-l2", iid), l8_assets) for iid in l8_ids]

        # 3e. 10 m USGS 3DEP Seamless DEM + 2 m Spring-2020 Pre-Fire LiDAR HAG
        dem_item = _compact_stac_item(_pc_item("3dep-seamless", "n38w123-13"), ["data"])
        hag_items = sorted(
            [_compact_stac_item(it, ["data"]) for it in _pc_search("3dep-lidar-hag", CZU_BBOX, limit=100)],
            key=lambda x: x["id"],
        )

        manifest = {
            "schema_version": "1.1",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "czu_bbox_wgs84": CZU_BBOX,
            "wui_core_bbox_wgs84": WUI_CORE_BBOX,
            "stac_api": PC_STAC_BASE,
            "sas_token_endpoint_template": f"{PC_SAS_BASE}/{{collection}}",
            "signing_note": (
                "Asset hrefs are unsigned canonical blob URLs. Sign at runtime via "
                "GET https://planetarycomputer.microsoft.com/api/sas/v1/token/<collection> "
                "and append ?<token> (or use planetary_computer.sign)."
            ),
            "post_fire_aerial_verdict": (
                "Empirically verified: zero open, commercially cleared immediate post-CZU (Sep-Oct 2020) "
                "sub-meter aerial imagery exists (no NOAA ERI 2020 CA wildfire flights, no OpenAerialMap CZU "
                "captures, Santa Cruz County 2020 orthos are Spring 2020 pre-fire). Immediate post-fire signal "
                "comes from 2020-08-25/09-26/10-12 Landsat-8 thermal, 2020-09-18 S1 SAR, and 2020-10-26 S2 L2A."
            ),
            "naip_06m": {
                "collection": "naip",
                "license": "Public Domain (USDA NAIP)",
                "gsd_m": 0.6,
                "clay_band_order": ["red", "green", "blue", "nir"],
                "clay_wavelengths_um": [0.65, 0.56, 0.48, 0.842],
                "clay_uint8_mean": [110.16, 115.41, 98.15, 139.04],
                "clay_uint8_std": [47.23, 39.82, 35.43, 49.86],
                "pre_fire_2020_05_27": naip_pre,
                "post_fire_2022_05_19": naip_post,
            },
            "sentinel_2_l2a_10m": {
                "collection": "sentinel-2-l2a",
                "license": "Copernicus Open License",
                "gsd_m": 10.0,
                **s2_section,
            },
            "sentinel_1_grd_10m": {
                "collection": "sentinel-1-grd",
                "license": "Copernicus Open License",
                "gsd_m": 10.0,
                "recommended_pair": {
                    "orbit_state": "ascending",
                    "relative_orbit": 35,
                    "pre_id": s1_grd_pinned["pre_fire_ascending_rel35"][0],
                    "post_id": s1_grd_pinned["post_fire_ascending_rel35"][0],
                },
                **s1_grd_section,
            },
            "sentinel_1_rtc_10m": {
                "collection": "sentinel-1-rtc",
                "license": "Copernicus Open License (Planetary Computer RTC)",
                "gsd_m": 10.0,
                "recommended_pair": {
                    "orbit_state": "ascending",
                    "relative_orbit": 35,
                    "pre_id": f"{s1_grd_pinned['pre_fire_ascending_rel35'][0]}_rtc",
                    "post_id": f"{s1_grd_pinned['post_fire_ascending_rel35'][0]}_rtc",
                },
                **s1_rtc_section,
            },
            "landsat_c2_l2_thermal": {
                "collection": "landsat-c2-l2",
                "license": "Public Domain (USGS/NASA Landsat Collection 2)",
                "gsd_m": 30.0,
                "items": l8_items,
            },
            "usgs_3dep_10m": {
                "collection": "3dep-seamless",
                "license": "Public Domain (USGS 3DEP)",
                "gsd_m": 10.0,
                "item": dem_item,
                "local_clipped_tif": "czu_dem_10m.tif",
            },
            "usgs_3dep_lidar_hag_2m": {
                "collection": "3dep-lidar-hag",
                "project": "CA_SantaCruzCounty_2020 (flown April 3-22, 2020 — 4 months pre-CZU)",
                "license": "Public Domain (USGS 3DEP LiDAR)",
                "gsd_m": 2.0,
                "local_mosaicked_10m_tif": "czu_canopy_height_10m.tif",
                "items": hag_items,
            },
            "meta_wri_chm_1m_backfill": {
                "license": "CC BY 4.0 (Meta / World Resources Institute Global Canopy Height v1)",
                "role": "Northern San Mateo tip backfill (lat 37.266..37.30) outside Santa Cruz LiDAR footprint",
                "tile_urls": [f"{META_CHM_BASE}/{qk}.tif" for qk in CZU_QUADKEYS],
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[3/10 STAC] Pinned {len(naip_pre)} pre + {len(naip_post)} post NAIP, "
            f"{sum(len(v) for v in s2_section.values())} S2, {len(l8_items)} L8 thermal, "
            f"{len(hag_items)} Apr-2020 LiDAR HAG tiles -> {manifest_path}"
        )

    # 3f. Download & clip 10 m 3DEP DEM over CZU bbox -> EPSG:32610 10.0 m GeoTIFF
    if dem_path.exists() and not force:
        print(f"[3/10 DEM] Reusing cached {dem_path}")
    else:
        print("[3/10 DEM] Downloading and clipping 10 m USGS 3DEP DEM (n38w123-13) to CZU bbox (EPSG:32610)...")
        sas_token = _http_get_json(f"{PC_SAS_BASE}/3dep-seamless", timeout=30)["token"]
        dem_href = manifest["usgs_3dep_10m"]["item"]["assets"]["data"]["href"]
        signed_url = f"{dem_href}?{sas_token}"

        with rasterio.open(signed_url) as src:
            pad = 0.01
            src_bounds = transform_bounds(
                WGS84,
                src.crs,
                CZU_BBOX[0] - pad,
                CZU_BBOX[1] - pad,
                CZU_BBOX[2] + pad,
                CZU_BBOX[3] + pad,
            )
            win = from_bounds(*src_bounds, src.transform).round_offsets().round_lengths()
            src_data = src.read(1, window=win)
            src_win_transform = src.window_transform(win)

            utm_minx, utm_miny, utm_maxx, utm_maxy = transform_bounds(WGS84, UTM_ZONE_10N, *CZU_BBOX)
            utm_minx = math.floor(utm_minx / 10.0) * 10.0
            utm_miny = math.floor(utm_miny / 10.0) * 10.0
            utm_maxx = math.ceil(utm_maxx / 10.0) * 10.0
            utm_maxy = math.ceil(utm_maxy / 10.0) * 10.0
            dst_width = int(round((utm_maxx - utm_minx) / 10.0))
            dst_height = int(round((utm_maxy - utm_miny) / 10.0))
            dst_transform = rasterio.transform.from_origin(utm_minx, utm_maxy, 10.0, 10.0)

            dst_arr = np.full((dst_height, dst_width), -9999.0, dtype=np.float32)
            reproject(
                source=src_data,
                destination=dst_arr,
                src_transform=src_win_transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=dst_transform,
                dst_crs=UTM_ZONE_10N,
                dst_nodata=-9999.0,
                resampling=Resampling.bilinear,
            )

            profile = {
                "driver": "GTiff",
                "height": dst_height,
                "width": dst_width,
                "count": 1,
                "dtype": "float32",
                "crs": UTM_ZONE_10N,
                "transform": dst_transform,
                "nodata": -9999.0,
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
                "compress": "deflate",
                "predictor": 3,
            }
            with rasterio.open(dem_path, "w", **profile) as dst:
                dst.write(dst_arr, 1)
                dst.update_tags(
                    source="USGS 3DEP 1/3 arc-second Seamless DEM (n38w123-13 via Planetary Computer)",
                    units="meters",
                    license="Public Domain (USGS 3DEP)",
                )
        print(f"[3/10 DEM] Wrote 10 m DEM ({dst_height}x{dst_width}, EPSG:32610) -> {dem_path}")

    # 3g. Mosaic April-2020 2 m USGS 3DEP LiDAR HAG + Meta/WRI 1 m CHM San Mateo backfill -> 10 m aligned GeoTIFF
    if chm_path.exists() and not force:
        print(f"[3/10 CHM] Reusing cached {chm_path}")
    else:
        print("[3/10 CHM] Mosaicking 26 Apr-2020 USGS 3DEP LiDAR HAG tiles + Meta/WRI 1 m CHM backfill onto 10 m DEM grid...")
        with rasterio.open(dem_path) as ref:
            dst_h, dst_w = ref.height, ref.width
            dst_transform = ref.transform
            dst_crs = ref.crs

        chm_arr = np.full((dst_h, dst_w), -9999.0, dtype=np.float32)
        src_flag = np.zeros((dst_h, dst_w), dtype=np.uint8)

        # Primary: mosaic all April-2020 USGS 3DEP 2 m LiDAR HAG tiles (1025x1025 each, fast)
        hag_tok = _http_get_json(f"{PC_SAS_BASE}/3dep-lidar-hag", timeout=30)["token"]
        hag_count = 0
        for item in manifest["usgs_3dep_lidar_hag_2m"]["items"]:
            href = item["assets"]["data"]["href"]
            with rasterio.open(f"{href}?{hag_tok}") as src:
                tmp = np.full((dst_h, dst_w), -9999.0, dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tmp,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    dst_nodata=-9999.0,
                    resampling=Resampling.average,
                )
                valid = np.isfinite(tmp) & (tmp > -10.0) & (tmp < 150.0)
                if valid.any():
                    chm_arr[valid] = np.clip(tmp[valid], 0.0, 120.0)
                    src_flag[valid] = 1
                    hag_count += 1
        print(f"  mosaicked {hag_count} USGS 3DEP Apr-2020 LiDAR HAG tiles ({(src_flag == 1).mean()*100:.1f}% coverage)")

        # Backfill missing pixels outside Santa Cruz LiDAR footprint (e.g., northern San Mateo tip)
        # using pre-fire LANDFIRE LF2016_CH (band 5, decimeters -> meters, Public Domain) when cached,
        # avoiding slow un-overviewed multi-GB reads from 65536x65536 remote CHM tiles.
        lf_path = out_dir / "czu_landfire_lf2016_30m.tif"
        if lf_path.exists() and (src_flag == 0).any():
            with rasterio.open(lf_path) as lf_src:
                lf_ch = np.full((dst_h, dst_w), -9999.0, dtype=np.float32)
                reproject(
                    source=rasterio.band(lf_src, 5),
                    destination=lf_ch,
                    src_transform=lf_src.transform,
                    src_crs=lf_src.crs,
                    src_nodata=-9999,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    dst_nodata=-9999.0,
                    resampling=Resampling.bilinear,
                )
                # LANDFIRE CH is in meters * 10 (decimeters)
                fill_mask = (src_flag == 0) & np.isfinite(lf_ch) & (lf_ch >= 0.0) & (lf_ch < 1200.0)
                chm_arr[fill_mask] = (lf_ch[fill_mask] / 10.0).astype(np.float32)
                src_flag[fill_mask] = 2

        profile = {
            "driver": "GTiff",
            "height": dst_h,
            "width": dst_w,
            "count": 2,
            "dtype": "float32",
            "crs": dst_crs,
            "transform": dst_transform,
            "nodata": -9999.0,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "compress": "deflate",
            "predictor": 3,
        }
        with rasterio.open(chm_path, "w", **profile) as dst:
            dst.write(chm_arr, 1)
            dst.write(src_flag.astype(np.float32), 2)
            dst.set_band_description(1, "canopy_height_m")
            dst.set_band_description(2, "source_flag")
            dst.update_tags(
                source="USGS 3DEP Apr-2020 LiDAR HAG (flag=1, Public Domain) + USGS LANDFIRE LF2016_CH backfill (flag=2, Public Domain)",
                units="meters",
                hag_tiles_mosaicked=str(hag_count),
            )
        print(f"[3/10 CHM] Wrote 10 m canopy height GeoTIFF ({hag_count} LiDAR HAG tiles + LF2016_CH backfill) -> {chm_path}")

    with rasterio.open(dem_path) as src:
        d = src.read(1)
        valid = d[d != src.nodata]
        dem_stats = {
            "path": str(dem_path),
            "sha256": _sha256_file(dem_path),
            "crs": str(src.crs),
            "shape": [int(src.height), int(src.width)],
            "res_m": [float(src.res[0]), float(src.res[1])],
            "min_elev_m": round(float(valid.min()), 2),
            "max_elev_m": round(float(valid.max()), 2),
            "valid_frac": round(float(valid.size / d.size), 6),
        }

    with rasterio.open(chm_path) as src:
        c = src.read(1)
        f = src.read(2)
        valid = c[c != src.nodata]
        chm_stats = {
            "path": str(chm_path),
            "sha256": _sha256_file(chm_path),
            "crs": str(src.crs),
            "shape": [int(src.height), int(src.width)],
            "mean_height_m": round(float(valid.mean()), 2),
            "p95_height_m": round(float(np.percentile(valid, 95)), 2),
            "max_height_m": round(float(valid.max()), 2),
            "lidar_hag_frac": round(float((f == 1).mean()), 4),
            "lf2016_backfill_frac": round(float((f == 2).mean()), 4),
            "valid_frac": round(float(valid.size / c.size), 6),
        }

    meta = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "naip_pre_count": len(manifest["naip_06m"]["pre_fire_2020_05_27"]),
        "naip_post_count": len(manifest["naip_06m"]["post_fire_2022_05_19"]),
        "s2_counts": {
            k: len(manifest["sentinel_2_l2a_10m"][k])
            for k in ("pre_fire", "pre_fire_curing", "post_fire", "phenology_2019_10")
        },
        "l8_thermal_count": len(manifest["landsat_c2_l2_thermal"]["items"]),
        "lidar_hag_tile_count": len(manifest["usgs_3dep_lidar_hag_2m"]["items"]),
        "s1_recommended_pair": manifest["sentinel_1_grd_10m"]["recommended_pair"],
        "dem": dem_stats,
        "canopy_height": chm_stats,
    }
    print(
        f"  CHM verified: mean={chm_stats['mean_height_m']} m, p95={chm_stats['p95_height_m']} m, "
        f"LiDAR={chm_stats['lidar_hag_frac']*100:.1f}%, LF2016 backfill={chm_stats['lf2016_backfill_frac']*100:.1f}%"
    )
    return manifest_path, dem_path, chm_path, meta


# ---------------------------------------------------------------------------
# 4. SJSU WIRC August 2020 2 km DFMC NetCDF (Download + NorCal/Santa Cruz Clip)
# ---------------------------------------------------------------------------
def seed_wirc_dfmc(out_dir: Path, *, force: bool = False) -> tuple[Path, dict[str, Any]]:
    coords_path = out_dir / "fmrp_coordinates.nc"
    raw_path = out_dir / "fmrp_2020_08.nc"
    clipped_path = out_dir / "czu_wirc_dfmc_2020_08.nc"

    if not coords_path.exists() or force:
        print("[4/10 WIRC] Downloading fmrp_coordinates.nc from SJSU WIRC...")
        _stream_download(f"{WIRC_BASE_URL}/fmrp_coordinates.nc", coords_path)
    else:
        print(f"[4/10 WIRC] Reusing cached {coords_path}")

    if not raw_path.exists() or raw_path.stat().st_size < 1_000_000_000 or force:
        print("[4/10 WIRC] Downloading fmrp_2020_08.nc (~1.1 GB) from SJSU WIRC...")
        _stream_download(f"{WIRC_BASE_URL}/fmrp_2020_08.nc", raw_path, timeout=300)
    else:
        print(f"[4/10 WIRC] Reusing cached {raw_path} ({raw_path.stat().st_size / 1e6:.1f} MB)")

    if clipped_path.exists() and not force:
        print(f"[4/10 WIRC] Reusing cached clipped NetCDF {clipped_path}")
    else:
        print(f"[4/10 WIRC] Clipping fmrp_2020_08.nc to NorCal/Santa Cruz {WIRC_CLIP_BBOX} -> {clipped_path}...")
        with nc.Dataset(coords_path, "r") as ds_c, nc.Dataset(raw_path, "r") as ds_r:
            xlat = np.asarray(ds_c.variables["XLAT"][:], dtype=np.float32)
            xlong = np.asarray(ds_c.variables["XLONG"][:], dtype=np.float32)

            lon_min, lat_min, lon_max, lat_max = WIRC_CLIP_BBOX
            mask = (xlong >= lon_min) & (xlong <= lon_max) & (xlat >= lat_min) & (xlat <= lat_max)
            ys, xs = np.where(mask)
            if ys.size == 0 or xs.size == 0:
                raise RuntimeError("No WIRC DFMC grid cells found inside clip bbox")
            y0 = max(int(ys.min()) - 1, 0)
            y1 = min(int(ys.max()) + 2, xlat.shape[0])
            x0 = max(int(xs.min()) - 1, 0)
            x1 = min(int(xs.max()) + 2, xlat.shape[1])

            ny = y1 - y0
            nx = x1 - x0
            n_time = len(ds_r.dimensions["Time"])

            with nc.Dataset(clipped_path, "w", format="NETCDF4") as dst:
                dst.title = "SJSU WIRC Fuel Moisture Reanalysis Project (FMRP) Aug 2020 — NorCal/Santa Cruz Clip"
                dst.source = f"{WIRC_BASE_URL}/fmrp_2020_08.nc + fmrp_coordinates.nc"
                dst.doi = "10.31979/data.fg9p-zqbx"
                dst.license = "CC BY 4.0 (Adam Kochanski & SJSU Wildfire Interdisciplinary Research Center)"
                dst.clip_bbox_wgs84 = json.dumps(WIRC_CLIP_BBOX)
                dst.source_slice_south_north = f"{y0}:{y1}"
                dst.source_slice_west_east = f"{x0}:{x1}"

                dst.createDimension("Time", n_time)
                dst.createDimension("south_north", ny)
                dst.createDimension("west_east", nx)

                for tname in ("RefTime", "Times"):
                    src_v = ds_r.variables[tname]
                    dst_v = dst.createVariable(tname, src_v.datatype, src_v.dimensions)
                    for attr in src_v.ncattrs():
                        dst_v.setncattr(attr, src_v.getncattr(attr))
                    dst_v[:] = src_v[:]

                v_lat = dst.createVariable("XLAT", "f4", ("south_north", "west_east"), zlib=True, complevel=4)
                v_lat.standard_name = "latitude"
                v_lat.units = "degrees_north"
                v_lat[:] = xlat[y0:y1, x0:x1]

                v_lon = dst.createVariable("XLONG", "f4", ("south_north", "west_east"), zlib=True, complevel=4)
                v_lon.standard_name = "longitude"
                v_lon.units = "degrees_east"
                v_lon[:] = xlong[y0:y1, x0:x1]

                src_crs = ds_r.variables["spatial_ref"]
                dst_crs = dst.createVariable("spatial_ref", src_crs.datatype, src_crs.dimensions)
                for attr in src_crs.ncattrs():
                    val = src_crs.getncattr(attr)
                    if attr == "GeoTransform":
                        gt = [float(g) for g in str(val).split()]
                        gt[0] = gt[0] + x0 * gt[1] + y0 * gt[2]
                        gt[3] = gt[3] + x0 * gt[4] + y0 * gt[5]
                        val = " ".join(repr(g) for g in gt)
                    dst_crs.setncattr(attr, val)

                for vname in ("1h_FM", "10h_FM", "100h_FM", "1000h_FM"):
                    src_v = ds_r.variables[vname]
                    fill = src_v.getncattr("_FillValue")
                    dst_v = dst.createVariable(
                        vname,
                        "f4",
                        ("Time", "south_north", "west_east"),
                        fill_value=fill,
                        zlib=True,
                        complevel=4,
                    )
                    for attr in src_v.ncattrs():
                        if attr != "_FillValue":
                            dst_v.setncattr(attr, src_v.getncattr(attr))
                    src_v.set_auto_mask(False)
                    dst_v[:] = src_v[:, y0:y1, x0:x1]

        print(f"[4/10 WIRC] Wrote compact clipped DFMC NetCDF ({clipped_path.stat().st_size / 1e6:.2f} MB) -> {clipped_path}")

    with nc.Dataset(clipped_path, "r") as ds:
        dims = {k: int(len(v)) for k, v in ds.dimensions.items()}
        schema = {}
        for name, var in ds.variables.items():
            schema[name] = {
                "dims": list(var.dimensions),
                "shape": [int(s) for s in var.shape],
                "dtype": str(var.dtype),
                "units": str(var.getncattr("units")) if "units" in var.ncattrs() else None,
            }
        fm10 = np.asarray(ds.variables["10h_FM"][:], dtype=np.float64)
        fill_mask = np.isfinite(fm10) & (fm10 > -9000.0) & (fm10 >= 0.0)
        times = np.asarray(ds.variables["Times"][:], dtype=np.int64)
        xlat = np.asarray(ds.variables["XLAT"][:], dtype=np.float64)
        xlong = np.asarray(ds.variables["XLONG"][:], dtype=np.float64)
        czu_mask = (
            (xlong >= CZU_BBOX[0])
            & (xlong <= CZU_BBOX[2])
            & (xlat >= CZU_BBOX[1])
            & (xlat <= CZU_BBOX[3])
        )
        aug16_10h = fm10[360, czu_mask]
        aug16_10h = aug16_10h[np.isfinite(aug16_10h) & (aug16_10h >= 0.0)]
        aug19_10h = fm10[432, czu_mask]
        aug19_10h = aug19_10h[np.isfinite(aug19_10h) & (aug19_10h >= 0.0)]

    meta = {
        "path": str(clipped_path),
        "sha256": _sha256_file(clipped_path),
        "size_mb": round(clipped_path.stat().st_size / 1e6, 2),
        "dims": dims,
        "variables": schema,
        "times_hours_since_2000": [int(times[0]), int(times[-1])],
        "lat_range": [round(float(xlat.min()), 4), round(float(xlat.max()), 4)],
        "lon_range": [round(float(xlong.min()), 4), round(float(xlong.max()), 4)],
        "czu_valid_cells": int(czu_mask.sum()),
        "czu_aug16_00z_10h_fm_mean_gg": round(float(aug16_10h.mean()), 4),
        "czu_aug19_00z_10h_fm_mean_gg": round(float(aug19_10h.mean()), 4),
        "valid_10h_frac": round(float(fill_mask.mean()), 4),
    }
    print(
        f"  WIRC verified: dims={dims}, size={meta['size_mb']} MB, "
        f"CZU 10h_FM mean Aug16={meta['czu_aug16_00z_10h_fm_mean_gg']} g/g, "
        f"Aug19={meta['czu_aug19_00z_10h_fm_mean_gg']} g/g"
    )
    return clipped_path, meta


# ---------------------------------------------------------------------------
# 5a. NOAA HRRR 3 km Surface Analysis (NorCal Clip + Earth-Relative Wind Rotation)
# ---------------------------------------------------------------------------
HRRR_VAR_PATTERNS = {
    "gust": ":GUST:surface:",
    "sp": ":PRES:surface:",
    "t2m": ":TMP:2 m above ground:",
    "d2m": ":DPT:2 m above ground:",
    "r2": ":RH:2 m above ground:",
    "u10_grid": ":UGRD:10 m above ground:",
    "v10_grid": ":VGRD:10 m above ground:",
}


def _fetch_hrrr_subset_grib(iso_ts: str) -> bytes:
    dt = datetime.strptime(iso_ts, "%Y-%m-%dT%H:%M:%SZ")
    ymd = dt.strftime("%Y%m%d")
    hh = dt.strftime("%H")
    base_url = f"{HRRR_S3_HTTPS}/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf00.grib2"
    idx_text = _http_request(f"{base_url}.idx", timeout=30).decode("utf-8")
    lines = idx_text.splitlines()

    wanted_patterns = list(HRRR_VAR_PATTERNS.values())
    buf = bytearray()
    matched = 0
    for i, line in enumerate(lines):
        if any(pat in line for pat in wanted_patterns):
            start = int(line.split(":")[1])
            end_str = str(int(lines[i + 1].split(":")[1]) - 1) if i + 1 < len(lines) else ""
            chunk = _http_request(base_url, headers={"Range": f"bytes={start}-{end_str}"}, timeout=60)
            buf.extend(chunk)
            matched += 1
    if matched < len(HRRR_VAR_PATTERNS):
        raise RuntimeError(f"HRRR {iso_ts}: only matched {matched}/{len(HRRR_VAR_PATTERNS)} variables")
    return bytes(buf)


def seed_hrrr_norcal(out_dir: Path, *, force: bool = False) -> tuple[Path, dict[str, Any]]:
    out_path = out_dir / "czu_hrrr_norcal_202008.nc"
    if out_path.exists() and not force:
        print(f"[5a/10 HRRR] Reusing cached {out_path}")
    else:
        print(f"[5a/10 HRRR] Downloading NOAA HRRR 3 km surface analyses for {len(HRRR_TIMESTAMPS)} CZU timestamps...")
        y_slice: slice | None = None
        x_slice: slice | None = None
        lat_2d: np.ndarray | None = None
        lon_2d: np.ndarray | None = None
        x_1d: np.ndarray | None = None
        y_1d: np.ndarray | None = None
        crs_wkt: str = ""
        e_hat_x: np.ndarray | None = None
        e_hat_y: np.ndarray | None = None
        n_hat_x: np.ndarray | None = None
        n_hat_y: np.ndarray | None = None

        arrays: dict[str, list[np.ndarray]] = {k: [] for k in ("u10", "v10", "t2m", "d2m", "r2", "gust", "sp")}

        for ts in HRRR_TIMESTAMPS:
            grib_bytes = _fetch_hrrr_subset_grib(ts)
            with tempfile.NamedTemporaryFile(suffix=".grib2") as f:
                f.write(grib_bytes)
                f.flush()
                with rasterio.open(f.name) as src:
                    if y_slice is None:
                        crs_wkt = src.crs.to_wkt()
                        cols = np.arange(src.width, dtype=np.float64)
                        rows = np.arange(src.height, dtype=np.float64)
                        xs_full = src.transform.c + (cols + 0.5) * src.transform.a
                        ys_full = src.transform.f + (rows + 0.5) * src.transform.e
                        xx_full, yy_full = np.meshgrid(xs_full, ys_full)
                        to_wgs = Transformer.from_crs(src.crs, WGS84, always_xy=True)
                        lon_full, lat_full = to_wgs.transform(xx_full, yy_full)

                        lon_min, lat_min, lon_max, lat_max = HRRR_NORCAL_BBOX
                        mask = (
                            (lon_full >= lon_min)
                            & (lon_full <= lon_max)
                            & (lat_full >= lat_min)
                            & (lat_full <= lat_max)
                        )
                        ry, rx = np.where(mask)
                        y0, y1 = max(int(ry.min()) - 1, 0), min(int(ry.max()) + 2, src.height)
                        x0, x1 = max(int(rx.min()) - 1, 0), min(int(rx.max()) + 2, src.width)
                        y_slice = slice(y0, y1)
                        x_slice = slice(x0, x1)
                        lat_2d = lat_full[y_slice, x_slice].astype(np.float32)
                        lon_2d = lon_full[y_slice, x_slice].astype(np.float32)
                        x_1d = xs_full[x_slice].astype(np.float64)
                        y_1d = ys_full[y_slice].astype(np.float64)

                        to_lcc = Transformer.from_crs(WGS84, src.crs, always_xy=True)
                        eps = 1e-4
                        gx0, gy0 = to_lcc.transform(lon_2d, lat_2d)
                        gx_e, gy_e = to_lcc.transform(lon_2d + eps, lat_2d)
                        gx_n, gy_n = to_lcc.transform(lon_2d, lat_2d + eps)
                        dex, dey = gx_e - gx0, gy_e - gy0
                        dnx, dny = gx_n - gx0, gy_n - gy0
                        enorm = np.hypot(dex, dey)
                        nnorm = np.hypot(dnx, dny)
                        e_hat_x, e_hat_y = (dex / enorm).astype(np.float64), (dey / enorm).astype(np.float64)
                        n_hat_x, n_hat_y = (dnx / nnorm).astype(np.float64), (dny / nnorm).astype(np.float64)

                    assert y_slice is not None and x_slice is not None
                    assert e_hat_x is not None and e_hat_y is not None
                    assert n_hat_x is not None and n_hat_y is not None

                    band_map: dict[str, np.ndarray] = {}
                    for b in range(1, src.count + 1):
                        tags = src.tags(b)
                        elem = tags.get("GRIB_ELEMENT", "")
                        short = tags.get("GRIB_SHORT_NAME", "")
                        unit = tags.get("GRIB_UNIT", "")
                        arr = src.read(b)[y_slice, x_slice].astype(np.float64)
                        if elem == "GUST" and "SFC" in short:
                            band_map["gust"] = arr
                        elif elem == "PRES" and "SFC" in short:
                            band_map["sp"] = arr
                        elif elem == "TMP" and "2-HTGL" in short:
                            band_map["t2m"] = arr + 273.15 if "[C]" in unit else arr
                        elif elem == "DPT" and "2-HTGL" in short:
                            band_map["d2m"] = arr + 273.15 if "[C]" in unit else arr
                        elif elem == "RH" and "2-HTGL" in short:
                            band_map["r2"] = arr
                        elif elem == "UGRD" and "10-HTGL" in short:
                            band_map["u10_grid"] = arr
                        elif elem == "VGRD" and "10-HTGL" in short:
                            band_map["v10_grid"] = arr

                    missing = [k for k in ("gust", "sp", "t2m", "d2m", "r2", "u10_grid", "v10_grid") if k not in band_map]
                    if missing:
                        raise RuntimeError(f"HRRR {ts}: missing parsed bands {missing}")

                    ug = band_map["u10_grid"]
                    vg = band_map["v10_grid"]
                    u_earth = ug * e_hat_x + vg * e_hat_y
                    v_earth = ug * n_hat_x + vg * n_hat_y

                    arrays["u10"].append(u_earth.astype(np.float32))
                    arrays["v10"].append(v_earth.astype(np.float32))
                    arrays["t2m"].append(band_map["t2m"].astype(np.float32))
                    arrays["d2m"].append(band_map["d2m"].astype(np.float32))
                    arrays["r2"].append(band_map["r2"].astype(np.float32))
                    arrays["gust"].append(band_map["gust"].astype(np.float32))
                    arrays["sp"].append(band_map["sp"].astype(np.float32))

        assert lat_2d is not None and lon_2d is not None and x_1d is not None and y_1d is not None
        epoch = datetime(2020, 8, 1, 0, 0, 0, tzinfo=timezone.utc)
        hours_since = [
            int(
                (datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) - epoch).total_seconds()
                // 3600
            )
            for ts in HRRR_TIMESTAMPS
        ]

        ny, nx = lat_2d.shape
        with nc.Dataset(out_path, "w", format="NETCDF4") as dst:
            dst.title = "NOAA HRRR 3 km Surface Analysis — Northern California (CZU Lightning Complex, Aug 2020)"
            dst.source = "s3://noaa-hrrr-bdp-pds (AWS Open Data, Public Domain)"
            dst.clip_bbox_wgs84 = json.dumps(HRRR_NORCAL_BBOX)
            dst.crs_wkt = crs_wkt
            dst.wind_rotation_note = "u10 and v10 rotated from HRRR LCC grid-relative to true earth-relative east/north"

            dst.createDimension("time", len(HRRR_TIMESTAMPS))
            dst.createDimension("y", ny)
            dst.createDimension("x", nx)

            v_t = dst.createVariable("time", "i4", ("time",))
            v_t.standard_name = "time"
            v_t.units = "hours since 2020-08-01 00:00:00"
            v_t.calendar = "gregorian"
            v_t[:] = hours_since

            v_tiso = dst.createVariable("time_iso", str, ("time",))
            for i, ts in enumerate(HRRR_TIMESTAMPS):
                v_tiso[i] = ts

            v_x = dst.createVariable("x", "f8", ("x",))
            v_x.standard_name = "projection_x_coordinate"
            v_x.units = "m"
            v_x[:] = x_1d

            v_y = dst.createVariable("y", "f8", ("y",))
            v_y.standard_name = "projection_y_coordinate"
            v_y.units = "m"
            v_y[:] = y_1d

            v_lat = dst.createVariable("lat", "f4", ("y", "x"), zlib=True, complevel=4)
            v_lat.standard_name = "latitude"
            v_lat.units = "degrees_north"
            v_lat[:] = lat_2d

            v_lon = dst.createVariable("lon", "f4", ("y", "x"), zlib=True, complevel=4)
            v_lon.standard_name = "longitude"
            v_lon.units = "degrees_east"
            v_lon[:] = lon_2d

            var_meta = {
                "u10": ("eastward_wind", "m s-1", "10 m earth-relative eastward wind component"),
                "v10": ("northward_wind", "m s-1", "10 m earth-relative northward wind component"),
                "t2m": ("air_temperature", "K", "2 m air temperature"),
                "d2m": ("dew_point_temperature", "K", "2 m dew point temperature"),
                "r2": ("relative_humidity", "%", "2 m relative humidity"),
                "gust": ("wind_speed_of_gust", "m s-1", "Surface wind speed gust"),
                "sp": ("surface_air_pressure", "Pa", "Surface air pressure"),
            }
            for k, (std_name, units, long_name) in var_meta.items():
                v = dst.createVariable(k, "f4", ("time", "y", "x"), zlib=True, complevel=4)
                v.standard_name = std_name
                v.units = units
                v.long_name = long_name
                v.coordinates = "lat lon"
                v[:] = np.stack(arrays[k], axis=0)

            u_stack = np.stack(arrays["u10"], axis=0)
            v_stack = np.stack(arrays["v10"], axis=0)
            v_ws = dst.createVariable("wind_speed_10m", "f4", ("time", "y", "x"), zlib=True, complevel=4)
            v_ws.standard_name = "wind_speed"
            v_ws.units = "m s-1"
            v_ws.long_name = "10 m wind speed magnitude"
            v_ws.coordinates = "lat lon"
            v_ws[:] = np.hypot(u_stack, v_stack).astype(np.float32)

        print(f"[5a/10 HRRR] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")

    with nc.Dataset(out_path, "r") as ds:
        dims = {k: int(len(v)) for k, v in ds.dimensions.items()}
        variables = {
            k: {"dims": list(v.dimensions), "shape": [int(s) for s in v.shape], "units": getattr(v, "units", None)}
            for k, v in ds.variables.items()
        }
    meta = {
        "path": str(out_path),
        "sha256": _sha256_file(out_path),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "dims": dims,
        "timestamps": HRRR_TIMESTAMPS,
        "variables": variables,
    }
    print(f"  HRRR verified: dims={dims}, size={meta['size_mb']} MB")
    return out_path, meta


# ---------------------------------------------------------------------------
# 5b. Public Hourly Surface Observations: Santa Cruz RAWS (HADS) + Bay Area ASOS
# ---------------------------------------------------------------------------
def _parse_float(val: str | None) -> float:
    if val is None:
        return float("nan")
    s = val.strip()
    if not s or s in {"M", "T", "null", "None"}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _wind_uv_from_dir(ws_ms: float, wdir_deg: float) -> tuple[float, float]:
    if math.isfinite(ws_ms) and math.isfinite(wdir_deg):
        rad = math.radians(wdir_deg)
        return (-ws_ms * math.sin(rad), -ws_ms * math.cos(rad))
    return (float("nan"), float("nan"))


def seed_station_and_raws_obs(out_dir: Path, *, force: bool = False) -> tuple[Path, Path, dict[str, Any]]:
    raws_path = out_dir / "czu_raws_obs_202008.parquet"
    combined_path = out_dir / "czu_station_obs_202008.parquet"

    # 5b-1. Real Santa Cruz Mountains RAWS via IEM HADS (single request to avoid 429)
    if raws_path.exists() and not force:
        raws_df = pd.read_parquet(raws_path)
        print(f"[5b/10 RAWS] Reusing cached {raws_path} ({len(raws_df)} rows)")
    else:
        print("[5b/10 RAWS] Fetching real Santa Cruz RAWS (BNDC1, CTOC1, LSGC1 w/ 10-hr fuel stick MMIRGZ) via IEM HADS...")
        hads_params = urllib.parse.urlencode(
            {
                "network": "CA_DCP",
                "stations": list(RAWS_STATIONS.keys()),
                "year": 2020,
                "month1": 8,
                "day1": 15,
                "month2": 8,
                "day2": 22,
                "what": "txt",
                "delim": "comma",
            },
            doseq=True,
        )
        raw_csv = _http_request(f"{IEM_HADS_ENDPOINT}?{hads_params}", timeout=60).decode("utf-8")
        reader = csv.DictReader(io.StringIO(raw_csv))
        raws_rows: list[dict[str, Any]] = []
        for row in reader:
            sid = (row.get("station") or "").strip()
            if sid not in RAWS_STATIONS:
                continue
            sname, lon, lat, elev_m = RAWS_STATIONS[sid]
            tmpf = _parse_float(row.get("TAIRGZ"))
            rh = _parse_float(row.get("XRIRGZ"))
            wdir = _parse_float(row.get("UDIRGZ"))
            ws_mph = _parse_float(row.get("USIRGZ"))
            gust_mph = _parse_float(row.get("UPHRGZ"))
            fm10_pct = _parse_float(row.get("MMIRGZ"))
            ftemp_f = _parse_float(row.get("MTIRGZ"))

            temp_c = (tmpf - 32.0) * 5.0 / 9.0 if math.isfinite(tmpf) else float("nan")
            fuel_temp_c = (ftemp_f - 32.0) * 5.0 / 9.0 if math.isfinite(ftemp_f) else float("nan")
            ws_ms = ws_mph * 0.44704 if math.isfinite(ws_mph) else float("nan")
            gust_ms = gust_mph * 0.44704 if math.isfinite(gust_mph) else float("nan")
            u10_ms, v10_ms = _wind_uv_from_dir(ws_ms, wdir)

            # Dewpoint from T (C) and RH (%) via Magnus formula when both observed
            if math.isfinite(temp_c) and math.isfinite(rh) and rh > 0.0:
                gamma = math.log(rh / 100.0) + (17.625 * temp_c) / (243.04 + temp_c)
                dewpoint_c = (243.04 * gamma) / (17.625 - gamma)
            else:
                dewpoint_c = float("nan")

            raws_rows.append(
                {
                    "station_id": sid,
                    "iem_code": sid,
                    "station_name": sname,
                    "network": "RAWS_HADS",
                    "valid_utc": (row.get("utc_valid") or "").strip(),
                    "lon": lon,
                    "lat": lat,
                    "elevation_m": elev_m,
                    "temp_c": temp_c,
                    "dewpoint_c": dewpoint_c,
                    "rh_pct": rh,
                    "wind_dir_deg": wdir,
                    "wind_speed_ms": ws_ms,
                    "wind_gust_ms": gust_ms,
                    "u10_ms": u10_ms,
                    "v10_ms": v10_ms,
                    "pressure_pa": float("nan"),
                    "fuel_moisture_10h_pct": fm10_pct,
                    "fuel_temp_c": fuel_temp_c,
                }
            )
        raws_df = pd.DataFrame(raws_rows)
        raws_df["valid_utc"] = pd.to_datetime(raws_df["valid_utc"], utc=True)
        raws_df = raws_df[
            (raws_df["valid_utc"] >= pd.Timestamp("2020-08-15T00:00:00Z"))
            & (raws_df["valid_utc"] < pd.Timestamp("2020-08-22T00:00:00Z"))
        ].sort_values(["station_id", "valid_utc"]).reset_index(drop=True)
        raws_df.to_parquet(raws_path, index=False)
        print(f"[5b/10 RAWS] Wrote {len(raws_df)} hourly Santa Cruz RAWS obs -> {raws_path}")

    # 5b-2. Combine with IEM ASOS (KWVI, KSJC, KHAF, KMRY, KSNS)
    need_combined = force or not combined_path.exists()
    if not need_combined:
        existing_obs = pd.read_parquet(combined_path)
        if "RAWS_HADS" not in set(existing_obs["network"].unique()):
            need_combined = True
        else:
            df = existing_obs
            print(f"[5b/10 OBS] Reusing cached combined ASOS+RAWS {combined_path} ({len(df)} rows)")

    if need_combined:
        print("[5b/10 OBS] Fetching real public ASOS observations (KWVI, KSJC, KHAF, KMRY, KSNS) via IEM...")
        params = urllib.parse.urlencode(
            {
                "station": list(ASOS_STATIONS.keys()),
                "data": ["tmpf", "dwpf", "relh", "drct", "sknt", "gust", "mslp", "alti"],
                "year1": 2020,
                "month1": 8,
                "day1": 15,
                "year2": 2020,
                "month2": 8,
                "day2": 22,
                "tz": "Etc/UTC",
                "format": "onlycomma",
                "latlon": "yes",
                "elev": "yes",
                "missing": "M",
                "trace": "T",
                "direct": "no",
            },
            doseq=True,
        )
        raw_csv = _http_request(f"{IEM_ASOS_ENDPOINT}?{params}", timeout=60).decode("utf-8")
        reader = csv.DictReader(io.StringIO(raw_csv))
        asos_rows: list[dict[str, Any]] = []
        for row in reader:
            code = row["station"].strip()
            if code not in ASOS_STATIONS:
                continue
            icao, stn_name = ASOS_STATIONS[code]
            tmpf = _parse_float(row["tmpf"])
            dwpf = _parse_float(row["dwpf"])
            relh = _parse_float(row["relh"])
            drct = _parse_float(row["drct"])
            sknt = _parse_float(row["sknt"])
            gust_kt = _parse_float(row["gust"])
            mslp_hpa = _parse_float(row["mslp"])
            alti_inhg = _parse_float(row["alti"])

            temp_c = (tmpf - 32.0) * 5.0 / 9.0 if math.isfinite(tmpf) else float("nan")
            dewpoint_c = (dwpf - 32.0) * 5.0 / 9.0 if math.isfinite(dwpf) else float("nan")
            ws_ms = sknt * 0.514444 if math.isfinite(sknt) else float("nan")
            gust_ms = gust_kt * 0.514444 if math.isfinite(gust_kt) else float("nan")
            u10_ms, v10_ms = _wind_uv_from_dir(ws_ms, drct)

            if math.isfinite(mslp_hpa):
                pressure_pa = mslp_hpa * 100.0
            elif math.isfinite(alti_inhg):
                pressure_pa = alti_inhg * 3386.389
            else:
                pressure_pa = float("nan")

            asos_rows.append(
                {
                    "station_id": icao,
                    "iem_code": code,
                    "station_name": stn_name,
                    "network": "ASOS_IEM",
                    "valid_utc": row["valid"].strip(),
                    "lon": _parse_float(row["lon"]),
                    "lat": _parse_float(row["lat"]),
                    "elevation_m": _parse_float(row["elevation"]),
                    "temp_c": temp_c,
                    "dewpoint_c": dewpoint_c,
                    "rh_pct": relh,
                    "wind_dir_deg": drct,
                    "wind_speed_ms": ws_ms,
                    "wind_gust_ms": gust_ms,
                    "u10_ms": u10_ms,
                    "v10_ms": v10_ms,
                    "pressure_pa": pressure_pa,
                    "fuel_moisture_10h_pct": float("nan"),
                    "fuel_temp_c": float("nan"),
                }
            )
        asos_df = pd.DataFrame(asos_rows)
        asos_df["valid_utc"] = pd.to_datetime(asos_df["valid_utc"], utc=True)
        asos_df = asos_df[
            (asos_df["valid_utc"] >= pd.Timestamp("2020-08-15T00:00:00Z"))
            & (asos_df["valid_utc"] < pd.Timestamp("2020-08-22T00:00:00Z"))
        ]
        df = pd.concat([raws_df, asos_df], ignore_index=True).sort_values(["network", "station_id", "valid_utc"]).reset_index(drop=True)
        df.to_parquet(combined_path, index=False)
        print(f"[5b/10 OBS] Wrote {len(df)} combined RAWS+ASOS observations across {df['station_id'].nunique()} stations -> {combined_path}")

    stn_counts = df["station_id"].value_counts().to_dict()
    raws_fm_stats = {}
    for sid, grp in raws_df.groupby("station_id"):
        fm = grp["fuel_moisture_10h_pct"].dropna()
        raws_fm_stats[str(sid)] = {
            "rows": int(len(grp)),
            "valid_fm10_obs": int(len(fm)),
            "fm10_min_pct": round(float(fm.min()), 2) if len(fm) else None,
            "fm10_mean_pct": round(float(fm.mean()), 2) if len(fm) else None,
            "fm10_max_pct": round(float(fm.max()), 2) if len(fm) else None,
        }
    meta = {
        "combined_path": str(combined_path),
        "combined_sha256": _sha256_file(combined_path),
        "raws_path": str(raws_path),
        "raws_sha256": _sha256_file(raws_path),
        "total_records": int(len(df)),
        "raws_records": int(len(raws_df)),
        "station_counts": {str(k): int(v) for k, v in stn_counts.items()},
        "raws_10h_fuel_stick_stats": raws_fm_stats,
        "time_range_utc": [str(df["valid_utc"].min()), str(df["valid_utc"].max())],
        "license": "Public Domain (NOAA GOES-DCP RAWS & NWS ASOS via Iowa Environmental Mesonet)",
    }
    print(f"  RAWS+ASOS verified: total={meta['total_records']}, RAWS 10-hr fuel sticks={raws_fm_stats}")
    return combined_path, raws_path, meta


# ---------------------------------------------------------------------------
# 6. Public Evacuation Corridors (OSM Overpass primary + US Census TIGERweb fallback)
# ---------------------------------------------------------------------------
def _classify_corridor(name: str, ref: str) -> str | None:
    nl = name.lower().strip()
    rl = ref.lower().strip()
    if "albar" in nl:
        return None
    if "236" in rl or "236" in nl or "big basin" in nl:
        return "Highway 236"
    if (
        "ca 9" in rl
        or rl == "9"
        or "highway 9" in nl
        or "hwy 9" in nl
        or "state route 9" in nl
        or "state rte 9" in nl
    ):
        return "Highway 9"
    if "empire grade" in nl:
        return "Empire Grade"
    if "bear creek" in nl:
        return "Bear Creek Rd"
    if "jamison creek" in nl:
        return "Jamison Creek Rd"
    if "alba" in nl:
        return "Alba Rd"
    return None


def seed_evac_roads(out_dir: Path, *, force: bool = False) -> tuple[Path, dict[str, Any]]:
    out_path = out_dir / "czu_evac_roads.parquet"
    source_used = "cached"
    if out_path.exists() and not force:
        gdf = gpd.read_parquet(out_path)
        print(f"[6/10 ROADS] Reusing cached {out_path} ({len(gdf)} road segments)")
    else:
        print("[6/10 ROADS] Fetching CZU evacuation corridors (Overpass API with US Census TIGERweb fallback)...")
        minx, miny, maxx, maxy = CZU_BBOX
        czu_poly = box(*CZU_BBOX)
        rows: list[dict[str, Any]] = []

        # Try Overpass first with a tight 15s timeout
        query = f"""[out:json][timeout:15];
(
  way["highway"]["ref"~"^(CA )?(9|236)$"]({miny},{minx},{maxy},{maxx});
  way["highway"]["name"~"Highway 9|Big Basin Way|Empire Grade|Bear Creek Road|Jamison Creek Road|Alba Road",i]({miny},{minx},{maxy},{maxx});
);
out body geom;"""
        payload = urllib.parse.urlencode({"data": query}).encode("utf-8")
        for ep in OVERPASS_ENDPOINTS:
            try:
                raw = _http_request(ep, data=payload, timeout=20, retries=1)
                res = json.loads(raw.decode("utf-8"))
                for el in res.get("elements", []):
                    if el.get("type") != "way":
                        continue
                    pts = el.get("geometry", [])
                    if len(pts) < 2:
                        continue
                    line = LineString([(p["lon"], p["lat"]) for p in pts])
                    if not line.intersects(czu_poly):
                        continue
                    tags = el.get("tags", {})
                    name = str(tags.get("name", ""))
                    ref = str(tags.get("ref", ""))
                    corridor = _classify_corridor(name, ref)
                    if corridor is None:
                        continue
                    rows.append(
                        {
                            "road_id": f"osm_{el['id']}",
                            "corridor_name": corridor,
                            "name": name,
                            "ref": ref,
                            "road_class": str(tags.get("highway", "")),
                            "source": "OSM_Overpass",
                            "geometry": line,
                        }
                    )
                if rows:
                    source_used = f"OSM_Overpass ({ep})"
                    break
            except Exception as exc:
                print(f"  Overpass {ep} unavailable ({exc}); falling back...")

        # Fallback: US Census TIGERweb Transportation (Public Domain, instant, zero rate limit)
        if not rows:
            print("  Using US Census TIGERweb Transportation (Public Domain) for CZU corridors...")
            where_clause = (
                "NAME LIKE '%Hwy 9%' OR NAME LIKE '%State Rte 9%' OR NAME LIKE '%Big Basin%' "
                "OR NAME LIKE '%Hwy 236%' OR NAME LIKE '%State Rte 236%' "
                "OR NAME LIKE '%Empire Grade%' OR NAME LIKE '%Bear Creek%' "
                "OR NAME LIKE '%Jamison Creek%' OR NAME LIKE '%Alba%'"
            )
            for lyr_id, lyr_cls in ((6, "secondary_highway"), (8, "local_arterial")):
                params = urllib.parse.urlencode(
                    {
                        "where": where_clause,
                        "geometry": f"{minx},{miny},{maxx},{maxy}",
                        "geometryType": "esriGeometryEnvelope",
                        "inSR": "4326",
                        "spatialRel": "esriSpatialRelIntersects",
                        "outFields": "OBJECTID,NAME,MTFCC",
                        "outSR": "4326",
                        "returnGeometry": "true",
                        "f": "geojson",
                    }
                )
                fc = _http_get_json(f"{TIGERWEB_TRANS_BASE}/{lyr_id}/query?{params}", timeout=30)
                sub = gpd.GeoDataFrame.from_features(fc.get("features", []), crs=WGS84)
                for _, r in sub.iterrows():
                    name = str(r.get("NAME", ""))
                    corridor = _classify_corridor(name, "")
                    if corridor is None or r.geometry is None or r.geometry.is_empty:
                        continue
                    rows.append(
                        {
                            "road_id": f"tiger_{lyr_id}_{r.get('OBJECTID', '')}",
                            "corridor_name": corridor,
                            "name": name,
                            "ref": str(r.get("MTFCC", "")),
                            "road_class": lyr_cls,
                            "source": "US_Census_TIGERweb",
                            "geometry": r.geometry,
                        }
                    )
            source_used = "US_Census_TIGERweb"

        if not rows:
            raise RuntimeError("Failed to fetch CZU evacuation corridors from both Overpass and TIGERweb")

        gdf = gpd.GeoDataFrame(rows, crs=WGS84).drop_duplicates(subset=["road_id"]).sort_values("road_id").reset_index(drop=True)
        gdf["length_km"] = (gdf.to_crs(UTM_ZONE_10N).geometry.length / 1000.0).round(4)
        gdf.to_parquet(out_path, index=False)
        print(f"[6/10 ROADS] Wrote {len(gdf)} corridor segments ({gdf['length_km'].sum():.2f} km, {source_used}) -> {out_path}")

    by_corridor = gdf.groupby("corridor_name")["length_km"].agg(["count", "sum"]).to_dict("index")
    meta = {
        "path": str(out_path),
        "sha256": _sha256_file(out_path),
        "source": str(gdf["source"].iloc[0]) if "source" in gdf.columns and len(gdf) else source_used,
        "segments": int(len(gdf)),
        "total_length_km": round(float(gdf["length_km"].sum()), 2),
        "corridors": {
            str(k): {"segments": int(v["count"]), "length_km": round(float(v["sum"]), 2)}
            for k, v in by_corridor.items()
        },
        "license": "ODbL 1.0 (OSM) / Public Domain (US Census TIGER/Line)",
    }
    print(f"  ROADS verified: {meta['segments']} segments, {meta['total_length_km']} km -> {list(meta['corridors'].keys())}")
    return out_path, meta


# ---------------------------------------------------------------------------
# 7. Pre-Fire Building Roof Polygons (Planetary Computer ms-buildings 2022-07-06)
# ---------------------------------------------------------------------------
def seed_buildings(out_dir: Path, dins_path: Path, *, force: bool = False) -> tuple[Path, dict[str, Any]]:
    out_path = out_dir / "czu_buildings.parquet"
    if out_path.exists() and not force:
        gdf = gpd.read_parquet(out_path)
        print(f"[7/10 BLDGS] Reusing cached {out_path} ({len(gdf)} roof polygons)")
    else:
        print("[7/10 BLDGS] Downloading Planetary Computer ms-buildings (2022-07-06, ODbL v1.0) for CZU...")
        item = _pc_item("ms-buildings", "United-States_2022-07-06")
        tok = _http_get_json(f"{PC_SAS_BASE}/ms-buildings", timeout=30)["token"]
        acct = item["assets"]["data"].get("table:storage_options", {}).get("account_name") or "bingmlbuildings"

        minx, miny, maxx, maxy = CZU_BBOX
        gdfs: list[gpd.GeoDataFrame] = []
        for qk in CZU_QUADKEYS:
            prefix = f"global/2022-07-06/ml-buildings.parquet/RegionName=United%20States/quadkey={qk}/"
            list_url = f"https://{acct}.blob.core.windows.net/footprints?restype=container&comp=list&prefix={prefix}&{tok}"
            xml_data = _http_request(list_url, timeout=30)
            root = ET.fromstring(xml_data)
            blobs = [el.text for el in root.findall(".//Blob/Name") if el.text and el.text.endswith(".parquet")]
            for b in blobs:
                burl = f"https://{acct}.blob.core.windows.net/footprints/{b.replace(' ', '%20')}?{tok}"
                raw = _http_request(burl, timeout=90)
                sub = gpd.read_parquet(io.BytesIO(raw))
                if sub.crs is None:
                    sub = sub.set_crs(WGS84)
                sub = sub.cx[minx:maxx, miny:maxy]
                if len(sub):
                    sub = sub[["geometry"]].copy()
                    sub["quadkey"] = qk
                    gdfs.append(sub)

        if not gdfs:
            raise RuntimeError("No building footprints found in CZU bbox")
        gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=WGS84).reset_index(drop=True)
        gdf["building_id"] = [f"ms2022_{i:06d}" for i in range(len(gdf))]
        gdf["footprint_area_m2"] = gdf.to_crs(UTM_ZONE_10N).geometry.area.round(2)
        gdf.to_parquet(out_path, index=False)
        print(f"[7/10 BLDGS] Wrote {len(gdf)} building roof polygons -> {out_path}")

    # Audit match parity against DINS Destroyed vs No Damage (anti-leakage diagnostic!)
    dins = gpd.read_parquet(dins_path)
    j = gpd.sjoin_nearest(
        dins[["label_destroyed", "geometry"]].to_crs(UTM_ZONE_10N),
        gdf[["building_id", "geometry"]].to_crs(UTM_ZONE_10N),
        how="left",
        max_distance=15.0,
        distance_col="dist_m",
    )
    j = j[~j.index.duplicated(keep="first")]
    match_destroyed = float(j[j["label_destroyed"] == 1]["dist_m"].notna().mean())
    match_intact = float(j[j["label_destroyed"] == 0]["dist_m"].notna().mean())

    meta = {
        "path": str(out_path),
        "sha256": _sha256_file(out_path),
        "records": int(len(gdf)),
        "dins_15m_match_rate_destroyed": round(match_destroyed, 4),
        "dins_15m_match_rate_no_damage": round(match_intact, 4),
        "anti_leakage_warning": (
            "NEVER use building-footprint presence/absence as an ML feature (destroyed match rate 42.3% "
            "vs intact 64.9% due to canopy occlusion & imagery vintage). Use polygons strictly as spatial "
            "masks for roof vs 0-15 m defensible-space ring feature extraction, with 6 m radius circular "
            "fallback around DINS centroids when unmatched."
        ),
        "source": "Planetary Computer ms-buildings (United-States_2022-07-06)",
        "license": "ODbL v1.0",
    }
    print(
        f"  BLDGS verified: N={meta['records']} | DINS 15m match: destroyed={match_destroyed*100:.1f}%, "
        f"no_damage={match_intact*100:.1f}%"
    )
    return out_path, meta


# ---------------------------------------------------------------------------
# 8. VIIRS 375 m 12-Hourly Observed Fire Progression (FEDS 2020 FlatGeobuf)
# ---------------------------------------------------------------------------
def seed_viirs_feds(out_dir: Path, *, force: bool = False) -> tuple[Path, dict[str, Any]]:
    out_path = out_dir / "czu_viirs_feds_progression.parquet"
    if out_path.exists() and not force:
        gdf = gpd.read_parquet(out_path)
        print(f"[8/10 FEDS] Reusing cached {out_path} ({len(gdf)} 12-hr perimeters)")
    else:
        print("[8/10 FEDS] Querying Zenodo FEDS 2020 12-hr VIIRS fire progression FlatGeobuf via /vsicurl/...")
        vsi_url = f"/vsicurl/{FEDS_PERIM_FGB}"
        info = pyogrio.read_info(vsi_url)
        tf = Transformer.from_crs(WGS84, info["crs"], always_xy=True)
        x0, y0 = tf.transform(CZU_BBOX[0], CZU_BBOX[1])
        x1, y1 = tf.transform(CZU_BBOX[2], CZU_BBOX[3])
        gdf = gpd.read_file(vsi_url, bbox=(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        if len(gdf) == 0:
            raise RuntimeError("FEDS 2020 VIIRS FlatGeobuf returned 0 features for CZU bbox")
        gdf = gdf.to_crs(WGS84)
        gdf["t_utc"] = pd.to_datetime(gdf["t"], utc=True)
        gdf = gdf.sort_values("t_utc").reset_index(drop=True)
        # Compute elapsed hours from ignition (2020-08-16T12:00Z)
        t0 = pd.Timestamp("2020-08-16T12:00:00Z")
        gdf["hours_since_ignition"] = ((gdf["t_utc"] - t0).dt.total_seconds() / 3600.0).round(2)
        gdf.to_parquet(out_path, index=False)
        print(f"[8/10 FEDS] Wrote {len(gdf)} 12-hr VIIRS perimeters -> {out_path}")

    meta = {
        "path": str(out_path),
        "sha256": _sha256_file(out_path),
        "records": int(len(gdf)),
        "fire_ids": [str(x) for x in gdf["fireID"].dropna().unique().tolist()],
        "time_range_utc": [str(gdf["t_utc"].min()), str(gdf["t_utc"].max())],
        "max_area_km2": round(float(gdf["farea"].max()), 2),
        "max_pixels": int(gdf["n_pixels"].max()),
        "source": FEDS_PERIM_FGB,
        "license": "CC BY 4.0 (FEDS CONUS 2020 VIIRS Fire Event Data Suite)",
    }
    print(f"  FEDS verified: N={meta['records']}, fireID={meta['fire_ids']}, max_area={meta['max_area_km2']} km2")
    return out_path, meta


# ---------------------------------------------------------------------------
# 9. LANDFIRE LF2016 30 m Pre-Fire Fuel & Canopy Structure (USGS LFPS v2)
# ---------------------------------------------------------------------------
LANDFIRE_LAYERS = ["LF2016_FBFM40", "LF2016_CBD", "LF2016_CBH", "LF2016_CC", "LF2016_CH", "LF2016_EVT"]


def seed_landfire_lf2016(out_dir: Path, *, force: bool = False) -> tuple[Path, dict[str, Any]]:
    out_path = out_dir / "czu_landfire_lf2016_30m.tif"
    if out_path.exists() and not force:
        print(f"[9/10 LANDFIRE] Reusing cached {out_path}")
    else:
        print("[9/10 LANDFIRE] Submitting USGS LFPS v2 clip job for LF2016 (FBFM40/CBD/CBH/CC/CH/EVT)...")
        params = urllib.parse.urlencode(
            {
                "Layer_List": ";".join(LANDFIRE_LAYERS),
                "Area_of_Interest": f"{CZU_BBOX[0]} {CZU_BBOX[1]} {CZU_BBOX[2]} {CZU_BBOX[3]}",
                "Email": "ops@honua.io",
            }
        )
        sub = _http_get_json(f"{LFPS_SUBMIT_URL}?{params}", timeout=30)
        job_id = sub.get("jobId")
        if not job_id:
            raise RuntimeError(f"LFPS v2 submit failed: {sub}")

        output_url: str | None = None
        for _ in range(40):
            st = _http_get_json(f"{LFPS_STATUS_URL}?JobId={job_id}", timeout=30)
            status = st.get("status", "")
            if status == "Succeeded" and st.get("outputFile"):
                output_url = st["outputFile"]
                break
            if status in {"Failed", "Cancelled"}:
                raise RuntimeError(f"LFPS v2 job {job_id} failed: {st}")
            time.sleep(3)

        if not output_url:
            raise RuntimeError(f"LFPS v2 job {job_id} timed out waiting for outputFile")

        zip_bytes = _http_request(output_url, timeout=90)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            tif_name = next(n for n in zf.namelist() if n.endswith(".tif"))
            with rasterio.MemoryFile(zf.read(tif_name)) as mf, mf.open() as src:
                dst_transform, dst_width, dst_height = calculate_default_transform(
                    src.crs, UTM_ZONE_10N, src.width, src.height, *src.bounds, resolution=30.0
                )
                profile = {
                    "driver": "GTiff",
                    "height": dst_height,
                    "width": dst_width,
                    "count": src.count,
                    "dtype": "int16",
                    "crs": UTM_ZONE_10N,
                    "transform": dst_transform,
                    "nodata": -9999,
                    "tiled": True,
                    "blockxsize": 256,
                    "blockysize": 256,
                    "compress": "deflate",
                }
                with rasterio.open(out_path, "w", **profile) as dst:
                    for b in range(1, src.count + 1):
                        dst_band = np.full((dst_height, dst_width), -9999, dtype=np.int16)
                        reproject(
                            source=rasterio.band(src, b),
                            destination=dst_band,
                            src_transform=src.transform,
                            src_crs=src.crs,
                            src_nodata=src.nodata,
                            dst_transform=dst_transform,
                            dst_crs=UTM_ZONE_10N,
                            dst_nodata=-9999,
                            resampling=Resampling.nearest,
                        )
                        dst.write(dst_band, b)
                        desc = src.descriptions[b - 1] if src.descriptions and len(src.descriptions) >= b else LANDFIRE_LAYERS[b - 1]
                        dst.set_band_description(b, str(desc))
                    dst.update_tags(
                        source="USGS LANDFIRE LF2016 Remap v2.0.0 via LFPS v2 API",
                        license="Public Domain (USGS / USDA Forest Service LANDFIRE)",
                        bands=",".join(LANDFIRE_LAYERS),
                    )
        print(f"[9/10 LANDFIRE] Wrote 6-band 30 m LF2016 GeoTIFF (EPSG:32610) -> {out_path}")

    with rasterio.open(out_path) as src:
        band_info = {}
        for i in range(1, src.count + 1):
            a = src.read(i)
            v = a[a != -9999]
            band_info[src.descriptions[i - 1] or f"band_{i}"] = {
                "min": int(v.min()) if v.size else None,
                "max": int(v.max()) if v.size else None,
                "valid_frac": round(float(v.size / a.size), 4),
            }
        shape = [int(src.height), int(src.width)]
    meta = {
        "path": str(out_path),
        "sha256": _sha256_file(out_path),
        "crs": UTM_ZONE_10N,
        "shape": shape,
        "bands": band_info,
        "license": "Public Domain (USGS LANDFIRE LF2016)",
    }
    print(f"  LANDFIRE verified: shape={shape}, bands={list(band_info.keys())}")
    return out_path, meta


# ---------------------------------------------------------------------------
# 10. GridMET 4 km Aug 2020 Fire Danger & DFMC (THREDDS OPeNDAP -> NetCDF4)
# ---------------------------------------------------------------------------
GRIDMET_VARS = ["erc", "bi", "fm100", "fm1000", "vpd"]


def seed_gridmet(out_dir: Path, *, force: bool = False) -> tuple[Path, dict[str, Any]]:
    out_path = out_dir / "czu_gridmet_202008.nc"
    if out_path.exists() and not force:
        print(f"[10/10 GRIDMET] Reusing cached {out_path}")
    else:
        print("[10/10 GRIDMET] Slicing Aug 2020 NorCal/Santa Cruz GridMET (erc, bi, fm100, fm1000, vpd) via OPeNDAP...")
        lon_min, lat_min, lon_max, lat_max = WIRC_CLIP_BBOX
        # 2020 is a leap year: Aug 1 = day-of-year 214 (0-based index 213), Aug 31 = index 243
        t0_idx, t1_idx = 213, 244

        lat_sub: np.ndarray | None = None
        lon_sub: np.ndarray | None = None
        day_sub: np.ndarray | None = None
        day_units = "days since 1900-01-01 00:00:00"
        data_vars: dict[str, tuple[np.ndarray, str, str]] = {}

        for short_name in GRIDMET_VARS:
            url = f"{GRIDMET_OPENDAP_BASE}/{short_name}/{short_name}_2020.nc"
            with nc.Dataset(url, "r") as ds:
                lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
                lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
                lat_idx = np.where((lat >= lat_min) & (lat <= lat_max))[0]
                lon_idx = np.where((lon >= lon_min) & (lon <= lon_max))[0]
                y0, y1 = int(lat_idx.min()), int(lat_idx.max()) + 1
                x0, x1 = int(lon_idx.min()), int(lon_idx.max()) + 1

                if lat_sub is None:
                    lat_sub = lat[y0:y1].astype(np.float32)
                    lon_sub = lon[x0:x1].astype(np.float32)
                    day_sub = np.asarray(ds.variables["day"][t0_idx:t1_idx], dtype=np.float64)
                    day_units = str(getattr(ds.variables["day"], "units", day_units))

                data_vname = next(k for k in ds.variables if k not in {"lat", "lon", "day", "crs"})
                v = ds.variables[data_vname]
                arr = np.ma.filled(v[t0_idx:t1_idx, y0:y1, x0:x1], np.nan).astype(np.float32)
                units = str(getattr(v, "units", ""))
                long_name = str(getattr(v, "description", data_vname))
                data_vars[short_name] = (arr, units, long_name)

        assert lat_sub is not None and lon_sub is not None and day_sub is not None
        with nc.Dataset(out_path, "w", format="NETCDF4") as dst:
            dst.title = "GridMET 4 km Fire Danger & Fuel Moisture — NorCal/Santa Cruz (Aug 2020)"
            dst.source = GRIDMET_OPENDAP_BASE
            dst.license = "CC0 1.0 Public Domain (Climatology Lab / University of Idaho GridMET)"
            dst.clip_bbox_wgs84 = json.dumps(WIRC_CLIP_BBOX)

            dst.createDimension("day", len(day_sub))
            dst.createDimension("lat", len(lat_sub))
            dst.createDimension("lon", len(lon_sub))

            v_d = dst.createVariable("day", "f8", ("day",))
            v_d.units = day_units
            v_d[:] = day_sub

            v_date = dst.createVariable("date_iso", str, ("day",))
            for i in range(len(day_sub)):
                v_date[i] = f"2020-08-{i + 1:02d}"

            v_lat = dst.createVariable("lat", "f4", ("lat",))
            v_lat.units = "degrees_north"
            v_lat[:] = lat_sub

            v_lon = dst.createVariable("lon", "f4", ("lon",))
            v_lon.units = "degrees_east"
            v_lon[:] = lon_sub

            for k, (arr, units, long_name) in data_vars.items():
                v = dst.createVariable(k, "f4", ("day", "lat", "lon"), fill_value=np.float32(np.nan), zlib=True, complevel=4)
                v.units = units
                v.long_name = long_name
                v[:] = arr

        print(f"[10/10 GRIDMET] Wrote {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")

    with nc.Dataset(out_path, "r") as ds:
        dims = {k: int(len(v)) for k, v in ds.dimensions.items()}
        fm100 = np.asarray(ds.variables["fm100"][:], dtype=np.float64)
        erc = np.asarray(ds.variables["erc"][:], dtype=np.float64)
        aug16_fm100 = float(np.nanmean(fm100[15]))
        aug16_erc = float(np.nanmean(erc[15]))
    meta = {
        "path": str(out_path),
        "sha256": _sha256_file(out_path),
        "size_kb": round(out_path.stat().st_size / 1e3, 1),
        "dims": dims,
        "variables": GRIDMET_VARS,
        "norcal_aug16_fm100_mean_pct": round(aug16_fm100, 2),
        "norcal_aug16_erc_mean": round(aug16_erc, 2),
        "license": "CC0 1.0 Public Domain (GridMET)",
    }
    print(f"  GRIDMET verified: dims={dims}, Aug16 mean FM100={meta['norcal_aug16_fm100_mean_pct']}%, ERC={meta['norcal_aug16_erc_mean']}")
    return out_path, meta


# ---------------------------------------------------------------------------
# S3 Upload (compact bundle only — excludes raw 1.1 GB fmrp_2020_08.nc)
# ---------------------------------------------------------------------------
COMPACT_UPLOAD_FILES = [
    "czu_dins_structures.parquet",
    "czu_mtbs_perimeter.parquet",
    "czu_mtbs_severity.tif",
    "czu_stac_manifest.json",
    "czu_dem_10m.tif",
    "czu_canopy_height_10m.tif",
    "czu_wirc_dfmc_2020_08.nc",
    "fmrp_coordinates.nc",
    "czu_hrrr_norcal_202008.nc",
    "czu_raws_obs_202008.parquet",
    "czu_station_obs_202008.parquet",
    "czu_evac_roads.parquet",
    "czu_buildings.parquet",
    "czu_viirs_feds_progression.parquet",
    "czu_landfire_lf2016_30m.tif",
    "czu_gridmet_202008.nc",
    "czu_seed_summary.json",
]


def _resolve_s3_bucket(explicit_bucket: str | None) -> str:
    if explicit_bucket:
        return explicit_bucket
    acct = os.environ.get("AWS_ACCOUNT_ID", "").strip()
    if not acct:
        acct = boto3.client("sts").get_caller_identity()["Account"]
    return f"honua-geonemo-poc-{acct}"


def upload_bundle_to_s3(out_dir: Path, *, bucket: str, prefix: str) -> list[dict[str, Any]]:
    s3 = boto3.client("s3")
    prefix = prefix.strip("/")
    uploaded: list[dict[str, Any]] = []
    for fname in COMPACT_UPLOAD_FILES:
        fpath = out_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Expected compact bundle file missing before S3 upload: {fpath}")
        key = f"{prefix}/{fname}"
        s3.upload_file(str(fpath), bucket, key)
        size_mb = round(fpath.stat().st_size / 1e6, 3)
        uri = f"s3://{bucket}/{key}"
        uploaded.append({"file": fname, "s3_uri": uri, "size_mb": size_mb})
        print(f"  [S3] Uploaded {fname} ({size_mb:.3f} MB) -> {uri}")
    return uploaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed 2020 CZU Lightning Complex open multi-modal POC datasets")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "cache")
    parser.add_argument("--force", action="store_true", help="Re-download and regenerate cached files")
    parser.add_argument("--upload-s3", action="store_true", help="Upload compact bundle to S3 inputs prefix")
    parser.add_argument(
        "--s3-bucket",
        type=str,
        default=None,
        help="Override S3 bucket (defaults to honua-geonemo-poc-${AWS_ACCOUNT_ID})",
    )
    parser.add_argument("--s3-prefix", type=str, default="benchmarks/czu-2020/inputs")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    dins_path, dins_meta = seed_dins_structures(args.out_dir, force=args.force)
    _, _, mtbs_meta = seed_mtbs_perimeter_and_severity(args.out_dir, force=args.force)
    _, lf_meta = seed_landfire_lf2016(args.out_dir, force=args.force)
    _, _, _, stac_meta = seed_stac_dem_and_canopy(args.out_dir, dins_path, force=args.force)
    _, wirc_meta = seed_wirc_dfmc(args.out_dir, force=args.force)
    _, hrrr_meta = seed_hrrr_norcal(args.out_dir, force=args.force)
    _, _, obs_meta = seed_station_and_raws_obs(args.out_dir, force=args.force)
    _, osm_meta = seed_evac_roads(args.out_dir, force=args.force)
    _, bldg_meta = seed_buildings(args.out_dir, dins_path, force=args.force)
    _, feds_meta = seed_viirs_feds(args.out_dir, force=args.force)
    _, gridmet_meta = seed_gridmet(args.out_dir, force=args.force)

    summary: dict[str, Any] = {
        "schema_version": "1.1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event": "2020 CZU Lightning Complex (Santa Cruz & San Mateo Counties, CA)",
        "czu_bbox_wgs84": CZU_BBOX,
        "cv_seed": CV_SEED,
        "cv_num_folds": CV_NUM_FOLDS,
        "datasets": {
            "dins_structures": dins_meta,
            "mtbs_and_frap": mtbs_meta,
            "stac_dem_canopy": stac_meta,
            "wirc_dfmc": wirc_meta,
            "hrrr_norcal": hrrr_meta,
            "station_and_raws_obs": obs_meta,
            "evac_roads": osm_meta,
            "buildings": bldg_meta,
            "viirs_feds_progression": feds_meta,
            "landfire_lf2016": lf_meta,
            "gridmet_202008": gridmet_meta,
        },
    }
    summary_path = args.out_dir / "czu_seed_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[seed] Wrote summary -> {summary_path}")

    if args.upload_s3:
        bucket = _resolve_s3_bucket(args.s3_bucket)
        print(f"[S3] Uploading compact CZU input bundle ({len(COMPACT_UPLOAD_FILES)} files) to s3://{bucket}/{args.s3_prefix}/ ...")
        uploaded = upload_bundle_to_s3(args.out_dir, bucket=bucket, prefix=args.s3_prefix)
        summary["s3_uploads"] = uploaded
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        boto3.client("s3").upload_file(
            str(summary_path), bucket, f"{args.s3_prefix.strip('/')}/czu_seed_summary.json"
        )
        print(f"[S3] Upload complete ({len(uploaded)} files).")


if __name__ == "__main__":
    main()
