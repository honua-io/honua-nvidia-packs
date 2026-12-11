"""Live Element 84 Sentinel-2 L2A corridor vegetation dryness & Fuel Curing Index (0..100).

Streams cloud-free Sentinel-2 L2A Cloud Optimized GeoTIFFs (``B04``, ``B08``, ``B11``,
``B12``, ``SCL``) from Element 84 Earth Search (``us-west-2`` AWS Open Data) through
``packs.common.netguard``, computes NDVI, NDMI, NBR, and a Fuel Curing Index (``0..100``)
on a 96x64 Maui grid plus per-span corridor samples, with deterministic leeward-climate
fallback when clouds obscure a corridor or STAC is offline.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

from packs.common.netguard import (
    DEFAULT_ALLOWED_STAC_HOSTS,
    hardened_gdal_env,
    https_fetch_bytes,
    reject_vsi_prefix,
    resolve_allowed_hosts,
    validate_outbound_https_url,
)

from .grid_ingest import MAUI_BBOX, MauiTerrainSpec, sample_grid_bilinear

ELEMENT84_STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
SENTINEL2_COLLECTION = "sentinel-2-l2a"
SENTINEL2_ALLOWED_HOSTS: tuple[str, ...] = DEFAULT_ALLOWED_STAC_HOSTS

FUEL_GRID_NX = 96
FUEL_GRID_NY = 64

# SCL classes considered invalid/masked for vegetation fuel analysis:
# 0=nodata, 1=saturated/defective, 2=dark/cast shadow, 3=cloud shadow,
# 6=water, 8=cloud med, 9=cloud high, 10=cirrus, 11=snow/ice
SCL_MASKED_CLASSES = (0, 1, 3, 6, 8, 9, 10, 11)


def classify_fuel_curing(score: float) -> str:
    if score >= 75.0:
        return "Critical Cured"
    if score >= 65.0:
        return "Dry Fuel (PSPS Gate)"
    if score >= 45.0:
        return "Moderate Curing"
    return "Moist / Green"


def search_latest_maui_sentinel2_item(
    bbox: tuple[float, float, float, float] = MAUI_BBOX,
    *,
    max_cloud_cover: float = 25.0,
    allowed_hosts: Iterable[str] | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Search Element 84 Earth Search for the latest low-cloud Sentinel-2 L2A tile over Maui.

    Prefers MGRS tile ``4QGJ`` (which covers West Maui, Central Maui Venturi Valley,
    and Upcountry Haleakalā in a single scene).
    """
    effective_hosts = resolve_allowed_hosts(SENTINEL2_ALLOWED_HOSTS, allowed_hosts=allowed_hosts)
    payload = {
        "collections": [SENTINEL2_COLLECTION],
        "bbox": list(bbox),
        "limit": 10,
        "query": {"eo:cloud_cover": {"lt": max_cloud_cover}},
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
    }
    raw = https_fetch_bytes(
        ELEMENT84_STAC_SEARCH_URL,
        allowed_hosts=effective_hosts,
        timeout=timeout,
        max_bytes=4 * 1024 * 1024,
        resolve_dns=True,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        accept="application/geo+json,application/json",
    )
    fc = json.loads(raw.decode("utf-8"))
    features = fc.get("features", [])
    if not features:
        raise ValueError("No low-cloud Sentinel-2 L2A items returned for Maui bbox.")

    # Prefer full-Maui tile 4QGJ covering lat 20.68..21.02
    for feat in features:
        if "4QGJ" in str(feat.get("id", "")):
            return feat
    return features[0]


def compute_curing_indices(
    red: np.ndarray,
    nir: np.ndarray,
    swir16: np.ndarray,
    swir22: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(ndvi, ndmi, nbr, fuel_curing_0_100)`` from surface reflectance bands."""
    eps = 1e-5
    ndvi = np.clip((nir - red) / (nir + red + eps), -1.0, 1.0)
    ndmi = np.clip((nir - swir16) / (nir + swir16 + eps), -1.0, 1.0)
    nbr = np.clip((nir - swir22) / (nir + swir22 + eps), -1.0, 1.0)

    # Dry fine-fuel curing model calibrated to Hawaiʻi leeward invasive grassland/shrubs:
    # - Low NDMI (canopy water deficit) is the strongest moisture predictor (55% weight)
    # - Low-to-moderate NDVI indicates cured/senescent biomass (25% weight)
    # - Low NBR indicates desiccated woody/grass surface fuels (20% weight)
    dry_moisture = np.clip((0.36 - ndmi) / 0.56, 0.0, 1.0)
    dry_veg = np.clip((0.76 - ndvi) / 0.58, 0.0, 1.0)
    dry_nbr = np.clip((0.46 - nbr) / 0.62, 0.0, 1.0)
    curing = np.clip((0.55 * dry_moisture + 0.25 * dry_veg + 0.20 * dry_nbr) * 100.0, 5.0, 98.0)

    return (
        ndvi.astype(np.float32),
        ndmi.astype(np.float32),
        nbr.astype(np.float32),
        curing.astype(np.float32),
    )


def _leeward_climatic_curing_prior(
    elev: np.ndarray,
    spec: MauiTerrainSpec,
    nx: int,
    ny: int,
) -> np.ndarray:
    """Deterministic Maui rain-shadow fuel curing prior [0..100] (0 over ocean).

    Leeward West Maui (Lahaina/Launiupoko/Olowalu), Central Maui Venturi plains,
    and lower/mid Upcountry Kula sit in the ENE trade-wind rain shadow with cured
    non-native grasses (64..82), while windward north/east flanks are moist (28..48).
    """
    lons = np.linspace(spec.west, spec.east, nx)
    lats = np.linspace(spec.north, spec.south, ny)
    prior = np.zeros((ny, nx), dtype=np.float32)

    for r in range(ny):
        lat = float(lats[r])
        for c in range(nx):
            lon = float(lons[c])
            e_m = sample_grid_bilinear(elev, spec, lon, lat)
            if e_m <= 1.0:
                prior[r, c] = 0.0
                continue
            # West Maui leeward rain shadow (west of -156.56 and south of 20.97)
            wm_lee = math.exp(-0.5 * (((lon - (-156.65)) / 0.065) ** 2 + ((lat - 20.87) / 0.075) ** 2))
            # Central-South Kihei/Maalaea rain shadow
            cs_lee = math.exp(-0.5 * (((lon - (-156.46)) / 0.075) ** 2 + ((lat - 20.79) / 0.065) ** 2))
            # Upcountry Kula / Olinda leeward slopes
            uc_lee = math.exp(-0.5 * (((lon - (-156.32)) / 0.065) ** 2 + ((lat - 20.77) / 0.075) ** 2))
            # Windward wet forest north/east Haleakalā & West Maui windward valleys
            windward_wet = math.exp(-0.5 * (((lon - (-156.25)) / 0.09) ** 2 + ((lat - 20.89) / 0.06) ** 2))

            rain_shadow = max(wm_lee, 0.92 * cs_lee, 0.88 * uc_lee)
            # High alpine Haleakalā (> 2200 m) is sparse volcanic cinder (lower continuous grass fuel)
            alpine_damp = 1.0 - 0.35 * max(0.0, min(1.0, (e_m - 1900.0) / 1100.0))
            val = (34.0 + 46.0 * rain_shadow - 22.0 * windward_wet) * alpine_damp
            prior[r, c] = float(np.clip(val, 18.0, 92.0))
    return prior


def _extract_band_hrefs(item: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, tuple[float, float]]]:
    assets = item.get("assets", {})
    aliases = {
        "red": ("red", "B04"),
        "nir": ("nir", "B08"),
        "swir16": ("swir16", "B11"),
        "swir22": ("swir22", "B12"),
        "scl": ("scl", "SCL"),
    }
    hrefs: dict[str, str] = {}
    scale_offsets: dict[str, tuple[float, float]] = {}
    for canonical, candidates in aliases.items():
        for key in candidates:
            if key in assets and "href" in assets[key]:
                asset = assets[key]
                hrefs[canonical] = str(asset["href"])
                rb = asset.get("raster:bands")
                if isinstance(rb, list) and rb and isinstance(rb[0], dict):
                    scale = float(rb[0].get("scale", 0.0001))
                    offset = float(rb[0].get("offset", 0.0))
                    scale_offsets[canonical] = (scale, offset)
                break
    return hrefs, scale_offsets


def fetch_sentinel2_fuel_curing(
    elev: np.ndarray,
    spans: Sequence[Mapping[str, Any]],
    spec: MauiTerrainSpec | None = None,
    *,
    use_live_stac: bool = True,
    nx: int = FUEL_GRID_NX,
    ny: int = FUEL_GRID_NY,
    allowed_hosts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compute live Sentinel-2 L2A Fuel Curing Index (0..100) across Maui and every span."""
    grid = spec or MauiTerrainSpec()
    prior_grid = _leeward_climatic_curing_prior(elev, grid, nx, ny)
    land_mask = prior_grid > 0.5

    stac_item_id: str | None = None
    scene_dt: str | None = None
    cloud_cover_pct: float | None = None
    band_hrefs: dict[str, str] = {}
    status = "climatic_fallback"
    fallback_reason: str | None = None
    valid_land_fraction = 0.0

    ndvi_grid = np.full((ny, nx), 0.42, dtype=np.float32)
    ndmi_grid = np.full((ny, nx), 0.04, dtype=np.float32)
    nbr_grid = np.full((ny, nx), 0.14, dtype=np.float32)
    curing_grid = prior_grid.copy()
    live_valid_mask = np.zeros((ny, nx), dtype=bool)

    if use_live_stac:
        try:
            item = search_latest_maui_sentinel2_item(
                grid.bbox, allowed_hosts=allowed_hosts
            )
            stac_item_id = str(item.get("id", "unknown-s2-item"))
            scene_dt = str(item.get("properties", {}).get("datetime", ""))
            cc = item.get("properties", {}).get("eo:cloud_cover")
            cloud_cover_pct = round(float(cc), 2) if cc is not None else None
            band_hrefs, scale_offsets = _extract_band_hrefs(item)

            required = ("red", "nir", "swir16", "swir22", "scl")
            missing = [b for b in required if b not in band_hrefs]
            if missing:
                raise ValueError(f"Sentinel-2 item {stac_item_id} missing bands: {missing}")

            effective_hosts = resolve_allowed_hosts(
                SENTINEL2_ALLOWED_HOSTS, allowed_hosts=allowed_hosts
            )
            for b in required:
                reject_vsi_prefix(band_hrefs[b])
                validate_outbound_https_url(
                    band_hrefs[b], allowed_hosts=effective_hosts, resolve_dns=True
                )

            dst_transform = from_bounds(grid.west, grid.south, grid.east, grid.north, nx, ny)
            bands_arr: dict[str, np.ndarray] = {}
            with hardened_gdal_env(CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff"):
                for b in ("red", "nir", "swir16", "swir22"):
                    dst = np.full((ny, nx), np.nan, dtype=np.float32)
                    with rasterio.open(f"/vsicurl/{band_hrefs[b]}") as src:
                        reproject(
                            source=rasterio.band(src, 1),
                            destination=dst,
                            src_transform=src.transform,
                            src_crs=src.crs,
                            src_nodata=src.nodata,
                            dst_transform=dst_transform,
                            dst_crs="EPSG:4326",
                            dst_nodata=np.nan,
                            resampling=Resampling.bilinear,
                        )
                    scale, offset = scale_offsets.get(b, (0.0001, 0.0))
                    # Element 84 Earth Search L2A COGs sometimes advertise PB04+ offset=-0.1
                    # even when pixels are already zero-offset harmonized (DN p05 < 950).
                    # Only apply negative BOA offset if valid DNs actually carry the +1000 shift.
                    valid_dn = dst[np.isfinite(dst) & (dst > 0)]
                    effective_offset = (
                        offset
                        if (offset < 0.0 and valid_dn.size > 0 and float(np.percentile(valid_dn, 5)) >= 950.0)
                        else 0.0
                    )
                    scaled = np.where(
                        np.isfinite(dst) & (dst > 0),
                        dst * scale + effective_offset,
                        np.nan,
                    )
                    bands_arr[b] = np.clip(scaled, 0.005, 1.2)

                scl_dst = np.zeros((ny, nx), dtype=np.uint8)
                with rasterio.open(f"/vsicurl/{band_hrefs['scl']}") as src:
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=scl_dst,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=dst_transform,
                        dst_crs="EPSG:4326",
                        resampling=Resampling.nearest,
                    )

            scl_bad = np.isin(scl_dst, SCL_MASKED_CLASSES)
            finite_all = (
                np.isfinite(bands_arr["red"])
                & np.isfinite(bands_arr["nir"])
                & np.isfinite(bands_arr["swir16"])
                & np.isfinite(bands_arr["swir22"])
            )
            live_valid_mask = land_mask & (~scl_bad) & finite_all

            ndvi_raw, ndmi_raw, nbr_raw, curing_raw = compute_curing_indices(
                np.nan_to_num(bands_arr["red"], nan=0.12),
                np.nan_to_num(bands_arr["nir"], nan=0.28),
                np.nan_to_num(bands_arr["swir16"], nan=0.22),
                np.nan_to_num(bands_arr["swir22"], nan=0.16),
            )

            ndvi_grid = np.where(live_valid_mask, ndvi_raw, ndvi_grid)
            ndmi_grid = np.where(live_valid_mask, ndmi_raw, ndmi_grid)
            nbr_grid = np.where(live_valid_mask, nbr_raw, nbr_grid)
            curing_grid = np.where(live_valid_mask, curing_raw, prior_grid)
            curing_grid = np.where(land_mask, curing_grid, 0.0)

            land_count = int(land_mask.sum())
            valid_land_fraction = float(live_valid_mask.sum()) / max(1, land_count)
            status = "live_sentinel2_l2a" if valid_land_fraction >= 0.25 else "partial_cloud_blended"
        except Exception as exc:
            fallback_reason = str(exc)
            status = "climatic_fallback"

    # Sample fuel curing for every overhead span corridor
    fuel_spec = MauiTerrainSpec(
        west=grid.west, south=grid.south, east=grid.east, north=grid.north, nx=nx, ny=ny
    )
    span_fuels: list[dict[str, Any]] = []
    for sp in spans:
        lon = float(sp["midLon"])
        lat = float(sp["midLat"])
        curing_val = sample_grid_bilinear(curing_grid, fuel_spec, lon, lat)
        if curing_val < 5.0:
            # Span midpoint near shoreline pixel -> sample prior directly
            curing_val = max(35.0, sample_grid_bilinear(prior_grid, fuel_spec, lon, lat))
        ndvi_v = sample_grid_bilinear(ndvi_grid, fuel_spec, lon, lat)
        ndmi_v = sample_grid_bilinear(ndmi_grid, fuel_spec, lon, lat)
        nbr_v = sample_grid_bilinear(nbr_grid, fuel_spec, lon, lat)

        col_i = int(np.clip(round(fuel_spec.lon_to_col(lon)), 0, nx - 1))
        row_i = int(np.clip(round(fuel_spec.lat_to_row(lat)), 0, ny - 1))
        is_live_px = bool(live_valid_mask[row_i, col_i])

        span_fuels.append(
            {
                "spanId": str(sp["id"]),
                "circuitId": str(sp["circuitId"]),
                "zoneId": str(sp["zoneId"]),
                "fuelCuring": round(float(np.clip(curing_val, 5.0, 98.0)), 1),
                "fuelClass": classify_fuel_curing(curing_val),
                "ndvi": round(float(ndvi_v), 3),
                "ndmi": round(float(ndmi_v), 3),
                "nbr": round(float(nbr_v), 3),
                "source": "sentinel2_l2a_live" if is_live_px else "climatic_prior",
            }
        )

    curing_scores = [s["fuelCuring"] for s in span_fuels]
    return {
        "schemaVersion": "honua.maui_psps.fuel_curing.v1",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "stacItemId": stac_item_id,
        "sceneDatetimeUtc": scene_dt,
        "cloudCoverPct": cloud_cover_pct,
        "validLandPixelFraction": round(valid_land_fraction, 3),
        "fallbackReason": fallback_reason,
        "bandsUsed": ["B04", "B08", "B11", "B12", "SCL"],
        "stacSearchUrl": ELEMENT84_STAC_SEARCH_URL,
        "bandHrefs": band_hrefs,
        "summary": {
            "meanSpanFuelCuring": round(float(np.mean(curing_scores)), 1) if curing_scores else 0.0,
            "maxSpanFuelCuring": round(float(np.max(curing_scores)), 1) if curing_scores else 0.0,
            "drySpansCount": sum(1 for v in curing_scores if v >= 65.0),
            "liveSentinel2SpanCount": sum(1 for s in span_fuels if s["source"] == "sentinel2_l2a_live"),
        },
        "spanFuel": span_fuels,
        "fuelGrid": {
            "bbox": list(grid.bbox),
            "nx": nx,
            "ny": ny,
            "rowOrder": "north_to_south",
            "colOrder": "west_to_east",
            "indexing": "flat[y * nx + x]",
            "units": "0..100 fuel curing index (0 = ocean)",
            "values": [round(float(v), 1) for v in curing_grid.reshape(-1)],
        },
    }
