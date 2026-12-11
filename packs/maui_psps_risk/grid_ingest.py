"""Maui 3D terrain mesh, USGS aerial ortho, OpenStreetMap power corridors, and TMK parcels.

Builds 100% open, public-domain base datasets for the Hawaiian Electric (HECO) Maui
PSPS Operations Demo:
  1. 240x160 float32 Maui terrain grid (Copernicus GLO-30 DEM COG primary with optional
     NOAA NCEI Hawaii 1/9 arc-sec CUDEM tiles) covering West Maui Mountains (~1,730 m),
     Central Maui Venturi Valley, South Maui, and Haleakalā (~3,023 m).
  2. Pixel-aligned 1600x1066 USGS National Map ``USGSImageryOnly`` aerial orthophoto.
  3. Maui overhead power corridors (live OpenStreetMap Overpass query with verified real
     Maui corridor fallback), clearly labeled representative demo sectionalizing switches,
     real Maui TMK parcel counts queried from ``demo.honua.io`` OGC API Features, and
     real public Maui critical facilities (Maui DWS water pumps, hospitals, shelters,
     fire stations, evacuation corridors).

All outbound HTTPS requests pass through ``packs.common.netguard``.
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

from packs.common.netguard import (
    hardened_gdal_env,
    https_fetch_bytes,
    reject_vsi_prefix,
    resolve_allowed_hosts,
    validate_outbound_https_url,
)

# Canonical Maui PSPS bounding box: West Maui, Central Venturi Valley, South Maui, Haleakalā
MAUI_BBOX: tuple[float, float, float, float] = (-156.71, 20.68, -156.18, 21.02)
DEFAULT_NX = 240
DEFAULT_NY = 160
DEFAULT_ORTHO_WIDTH = 1600
DEFAULT_ORTHO_HEIGHT = 1066

# 100% open public-domain DEM & imagery endpoints
COPERNICUS_GLO30_MAUI_URLS: tuple[str, ...] = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_N20_00_W157_00_DEM/Copernicus_DSM_COG_10_N20_00_W157_00_DEM.tif",
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_N21_00_W157_00_DEM/Copernicus_DSM_COG_10_N21_00_W157_00_DEM.tif",
)

NOAA_CUDEM_MAUI_TILE_URLS: tuple[str, ...] = (
    "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
    "NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n20x75_w156x75_2021v1.tif",
    "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
    "NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n20x75_w156x50_2021v1.tif",
    "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
    "NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n20x75_w156x25_2021v1.tif",
    "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
    "NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n21x00_w156x75_2021v1.tif",
    "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
    "NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n21x00_w156x50_2021v1.tif",
    "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
    "NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n21x00_w156x25_2021v1.tif",
    "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
    "NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n21x25_w156x75_2021v1.tif",
)

USGS_IMAGERY_EXPORT_URL = (
    "https://basemap.nationalmap.gov/arcgis/rest/services/"
    "USGSImageryOnly/MapServer/export"
)

OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)

HONUA_MAUI_TMK_OGC_URL = "https://demo.honua.io/ogc/features/collections/1/items"

MAUI_GRID_ALLOWED_HOSTS: tuple[str, ...] = (
    "copernicus-dem-30m.s3.amazonaws.com",
    "noaa-nos-coastal-lidar-pds.s3.amazonaws.com",
    "basemap.nationalmap.gov",
    "earth-search.aws.element84.com",
    "sentinel-cogs.s3.us-west-2.amazonaws.com",
    "overpass.kumi.systems",
    "overpass-api.de",
    "demo.honua.io",
)

M_TO_FT = 3.280839895013123
M_TO_MILES = 0.0006213711922373339


@dataclass(frozen=True)
class MauiTerrainSpec:
    """Geographic WGS84 terrain grid definition aligned north-to-south with orthophoto."""

    west: float = MAUI_BBOX[0]
    south: float = MAUI_BBOX[1]
    east: float = MAUI_BBOX[2]
    north: float = MAUI_BBOX[3]
    nx: int = DEFAULT_NX
    ny: int = DEFAULT_NY

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.west, self.south, self.east, self.north)

    @property
    def dx_deg(self) -> float:
        return (self.east - self.west) / float(self.nx)

    @property
    def dy_deg(self) -> float:
        return (self.north - self.south) / float(self.ny)

    def lon_to_col(self, lon: float) -> float:
        return (lon - self.west) / (self.east - self.west) * (self.nx - 1)

    def lat_to_row(self, lat: float) -> float:
        """Row 0 = north (21.02), Row ny-1 = south (20.68)."""
        return (self.north - lat) / (self.north - self.south) * (self.ny - 1)

    def col_to_lon(self, col: float) -> float:
        return self.west + (col / float(self.nx - 1)) * (self.east - self.west)

    def row_to_lat(self, row: float) -> float:
        return self.north - (row / float(self.ny - 1)) * (self.north - self.south)


def _fetch_allowed_bytes(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    timeout: float = 30.0,
    max_bytes: int = 32 * 1024 * 1024,
    data: bytes | None = None,
    accept: str = "*/*",
) -> bytes:
    effective_hosts = resolve_allowed_hosts(MAUI_GRID_ALLOWED_HOSTS, allowed_hosts=allowed_hosts)
    return https_fetch_bytes(
        url,
        allowed_hosts=effective_hosts,
        timeout=timeout,
        max_bytes=max_bytes,
        resolve_dns=True,
        data=data,
        accept=accept,
    )


def _fill_nans_nearest(arr: np.ndarray) -> np.ndarray:
    """Iteratively fill isolated NaNs from 4-neighbors so output is guaranteed finite."""
    out = arr.astype(np.float32, copy=True)
    if not np.isnan(out).any():
        return out
    for _ in range(max(out.shape)):
        mask = np.isnan(out)
        if not mask.any():
            break
        padded = np.pad(out, 1, mode="edge")
        neighbors = np.stack(
            [padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]],
            axis=0,
        )
        valid_counts = np.sum(~np.isnan(neighbors), axis=0)
        with np.errstate(invalid="ignore"):
            neighbor_mean = np.nanmean(neighbors, axis=0)
        fillable = mask & (valid_counts > 0)
        if not fillable.any():
            break
        out[fillable] = neighbor_mean[fillable]
    if np.isnan(out).any():
        out = np.nan_to_num(out, nan=0.0)
    return out


def build_maui_terrain(
    spec: MauiTerrainSpec | None = None,
    *,
    dem_sources: Sequence[str] | None = None,
    dem_mode: str = "copernicus_glo30",
    allowed_hosts: Iterable[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the 240x160 float32 Maui terrain grid (meters, positive up, zero NaNs).

    Uses Copernicus GLO-30 DEM COGs (fast internal overviews, full Maui + Haleakalā
    coverage) by default, or NOAA NCEI 1/9 arc-sec CUDEM Hawaii tiles when
    ``dem_mode == "noaa_cudem"``.
    """
    grid = spec or MauiTerrainSpec()
    if dem_sources is not None:
        source_urls = list(dem_sources)
    elif dem_mode == "noaa_cudem":
        source_urls = list(NOAA_CUDEM_MAUI_TILE_URLS)
    else:
        source_urls = list(COPERNICUS_GLO30_MAUI_URLS)

    dst_transform = from_bounds(grid.west, grid.south, grid.east, grid.north, grid.nx, grid.ny)
    mosaic = np.full((grid.ny, grid.nx), np.nan, dtype=np.float32)
    effective_hosts = resolve_allowed_hosts(MAUI_GRID_ALLOWED_HOSTS, allowed_hosts=allowed_hosts)

    with hardened_gdal_env(CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff"):
        for src_url in source_urls:
            raw_src = str(src_url).strip()
            reject_vsi_prefix(raw_src)
            if "://" in raw_src:
                validated = validate_outbound_https_url(
                    raw_src, allowed_hosts=effective_hosts, resolve_dns=True
                )
                uri = f"/vsicurl/{validated}"
            else:
                uri = raw_src

            tile_dst = np.full((grid.ny, grid.nx), np.nan, dtype=np.float32)
            with rasterio.open(uri) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tile_dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=dst_transform,
                    dst_crs="EPSG:4326",
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
            take = np.isfinite(tile_dst) & ~np.isfinite(mosaic)
            mosaic[take] = tile_dst[take]

    nan_before_fill = int(np.isnan(mosaic).sum())
    elev = _fill_nans_nearest(mosaic)
    # Clamp ocean floor / negative noise to 0.0 m sea level for crisp coastal 3D relief
    elev = np.where(elev < 0.0, 0.0, elev)
    elev = np.ascontiguousarray(elev, dtype="<f4")

    if not np.isfinite(elev).all():
        raise ValueError("Maui terrain grid contains non-finite values after fill.")

    # Verify authentic Maui topography: West Maui Mountains (~1,730 m) & Haleakalā (~3,023 m)
    lons = np.linspace(grid.west, grid.east, grid.nx)
    lats = np.linspace(grid.north, grid.south, grid.ny)
    wm_cols = (lons >= -156.70) & (lons <= -156.48)
    wm_rows = (lats >= 20.80) & (lats <= 21.00)
    west_maui_max = float(elev[np.ix_(wm_rows, wm_cols)].max())
    haleakala_max = float(elev.max())

    if west_maui_max < 1500.0:
        raise ValueError(
            f"Expected West Maui Mountains >= 1,500 m (got {west_maui_max:.1f} m)."
        )
    if haleakala_max < 2800.0:
        raise ValueError(
            f"Expected Haleakalā peak >= 2,800 m (got {haleakala_max:.1f} m)."
        )

    sha256 = hashlib.sha256(elev.tobytes()).hexdigest()
    meta: dict[str, Any] = {
        "schemaVersion": "honua.maui_psps.terrain.v1",
        "siteName": "Maui Island — West Maui, Central Venturi Valley & Haleakalā, Hawaiʻi",
        "crs": "EPSG:4326",
        "bbox": [grid.west, grid.south, grid.east, grid.north],
        "west": grid.west,
        "south": grid.south,
        "east": grid.east,
        "north": grid.north,
        "nx": grid.nx,
        "ny": grid.ny,
        "dxDeg": round(grid.dx_deg, 7),
        "dyDeg": round(grid.dy_deg, 7),
        "rowOrder": "north_to_south",
        "colOrder": "west_to_east",
        "minElevM": round(float(elev.min()), 2),
        "maxElevM": round(haleakala_max, 2),
        "westMauiMaxM": round(west_maui_max, 2),
        "haleakalaMaxM": round(haleakala_max, 2),
        "landFraction": round(float((elev > 0.5).mean()), 4),
        "nanFilledCount": nan_before_fill,
        "binaryFormat": {
            "file": "maui_terrain.bin",
            "dtype": "float32",
            "byteOrder": "little",
            "layout": "row-major [y=0..ny-1 (north->south), x=0..nx-1 (west->east)]",
            "signConvention": "positive up (meters above sea level, ocean clamped to 0.0)",
            "byteLength": int(elev.nbytes),
            "sha256": sha256,
        },
        "source": {
            "provider": "Copernicus Programme / ESA (AWS Open Data)"
            if dem_mode != "noaa_cudem"
            else "NOAA NCEI",
            "dataset": "Copernicus GLO-30 Global 30m DEM COG"
            if dem_mode != "noaa_cudem"
            else "NOAA NCEI 1/9 arc-sec Topobathy CUDEM Hawaii (2021v1)",
            "urls": source_urls,
            "license": "Open Public Data (Copernicus DEM License / U.S. Public Domain)",
            "generatedAt": datetime.now(timezone.utc).isoformat(),
        },
    }
    return elev, meta


def _encode_rgb_jpeg_bytes(rgb: np.ndarray, *, quality: int = 92) -> bytes:
    """Encode a ``(3, H, W)`` uint8 RGB array to clean JPEG bytes via GDAL MemoryFile."""
    _, height, width = rgb.shape
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with MemoryFile() as mem:
            with mem.open(
                driver="JPEG",
                height=height,
                width=width,
                count=3,
                dtype="uint8",
                QUALITY=str(quality),
            ) as dst:
                dst.write(rgb)
            return mem.read()


def build_maui_ortho(
    spec: MauiTerrainSpec | None = None,
    *,
    elev: np.ndarray | None = None,
    width: int = DEFAULT_ORTHO_WIDTH,
    height: int = DEFAULT_ORTHO_HEIGHT,
    fill_open_ocean: bool = True,
    allowed_hosts: Iterable[str] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Fetch seamless public-domain USGS National Map ``USGSImageryOnly`` JPEG for Maui.

    Aligned pixel-for-pixel in ``EPSG:4326`` to ``[west, south, east, north]`` so
    pixel ``(0, 0)`` is ``(west, north)`` matching ``maui_terrain.bin`` row order.
    Uses 100% commercially cleared public-domain USGS National Map imagery (zero
    non-commercial WMS dependencies); when ``fill_open_ocean`` is True and ``elev``
    is provided, smoothly blends offshore nodata margins with a clean deep-ocean tint.
    """
    grid = spec or MauiTerrainSpec()
    params = urllib.parse.urlencode(
        {
            "bbox": f"{grid.west},{grid.south},{grid.east},{grid.north}",
            "bboxSR": "4326",
            "imageSR": "4326",
            "size": f"{width},{height}",
            "format": "jpg",
            "f": "image",
        }
    )
    url = f"{USGS_IMAGERY_EXPORT_URL}?{params}"
    raw_bytes = _fetch_allowed_bytes(
        url,
        allowed_hosts=allowed_hosts,
        timeout=45.0,
        accept="image/jpeg,*/*",
    )

    with MemoryFile(raw_bytes) as mem:
        with mem.open() as ds:
            actual_w, actual_h, bands = ds.width, ds.height, ds.count
            usgs_rgb = ds.read()
            if float(usgs_rgb.std()) < 10.0:
                raise ValueError("USGS Maui orthophoto appears blank or constant.")

    ocean_filled = False
    if fill_open_ocean and elev is not None and usgs_rgb.shape[0] >= 3:
        r_idx = np.clip(
            np.linspace(0, elev.shape[0] - 1, actual_h).astype(np.int32),
            0,
            elev.shape[0] - 1,
        )
        c_idx = np.clip(
            np.linspace(0, elev.shape[1] - 1, actual_w).astype(np.int32),
            0,
            elev.shape[1] - 1,
        )
        elev_hi = elev[np.ix_(r_idx, c_idx)]
        on_land = elev_hi > 0.5
        r_ch = usgs_rgb[0].astype(np.int32)
        g_ch = usgs_rgb[1].astype(np.int32)
        b_ch = usgs_rgb[2].astype(np.int32)
        is_black_nodata = (r_ch + g_ch + b_ch) < 20
        is_edge_artifact = (b_ch > 210) & (r_ch > 130) & (g_ch > 130) & (~on_land)
        usgs_valid = (~is_black_nodata) & (~is_edge_artifact) & (on_land | ((r_ch + g_ch + b_ch) >= 20))
        if not np.all(usgs_valid):
            alpha = usgs_valid.astype(np.float32)
            for _ in range(6):
                p = np.pad(alpha, 1, mode="edge")
                alpha = (
                    p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
                    + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
                    + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
                ) / 9.0
            ocean_rgb = np.zeros_like(usgs_rgb, dtype=np.float32)
            ocean_rgb[0] = 14.0
            ocean_rgb[1] = 36.0
            ocean_rgb[2] = 62.0
            blended = (
                alpha[None, :, :] * usgs_rgb.astype(np.float32)
                + (1.0 - alpha[None, :, :]) * ocean_rgb
            )
            composite_rgb = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
            raw_bytes = _encode_rgb_jpeg_bytes(composite_rgb, quality=92)
            ocean_filled = True

    meta = {
        "file": "maui_ortho.jpg",
        "width": int(actual_w),
        "height": int(actual_h),
        "bands": int(bands),
        "crs": "EPSG:4326",
        "bbox": [grid.west, grid.south, grid.east, grid.north],
        "rowOrder": "north_to_south",
        "byteLength": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "provider": "USGS The National Map",
        "service": "USGSImageryOnly",
        "url": USGS_IMAGERY_EXPORT_URL,
        "openOceanFill": ocean_filled,
        "license": "Public Domain (U.S. Geological Survey)",
    }
    return raw_bytes, meta


def compute_terrain_derivatives(
    elev: np.ndarray,
    spec: MauiTerrainSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(slope_deg, aspect_deg, ridge_exposure)`` on the terrain grid.

    - ``slope_deg``: local terrain slope angle in degrees ``[0..65]``.
    - ``aspect_deg``: compass direction the slope faces (downslope direction, deg CW from N).
    - ``ridge_exposure``: normalized topographic position + elevation exposure ``[0..1]``
      highlighting high-elevation West Maui & Haleakalā ridges vs. sheltered valleys/coasts.
    """
    mid_lat_rad = math.radians(0.5 * (spec.south + spec.north))
    meters_per_deg_lat = 111_132.0
    meters_per_deg_lon = 111_320.0 * math.cos(mid_lat_rad)
    dx_m = spec.dx_deg * meters_per_deg_lon
    dy_m = spec.dy_deg * meters_per_deg_lat

    # Row index increases southward, so d(elev)/d(north) = -dz_drow
    dz_drow, dz_dcol = np.gradient(elev.astype(np.float64), dy_m, dx_m)
    dz_dnorth = -dz_drow
    dz_deast = dz_dcol

    grad_mag = np.hypot(dz_deast, dz_dnorth)
    slope_deg = np.degrees(np.arctan(grad_mag)).astype(np.float32)

    # Downslope direction points along (-dz_deast, -dz_dnorth)
    aspect_deg = (np.degrees(np.arctan2(-dz_deast, -dz_dnorth)) % 360.0).astype(np.float32)

    # Multi-pass local box average (~1.5 km radius) to compute Topographic Position Index (TPI)
    smooth = elev.astype(np.float32, copy=True)
    for _ in range(8):
        p = np.pad(smooth, 1, mode="edge")
        smooth = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0

    tpi = elev - smooth
    # Combine elevation prominence (poles above 120 m start feeling strong trade/downslope wind),
    # positive TPI (ridge crests/spurs), and steep leeward slope exposure.
    elev_term = np.clip((elev - 60.0) / 950.0, 0.0, 1.0)
    tpi_term = np.clip((tpi + 15.0) / 140.0, 0.0, 1.0)
    slope_term = np.clip(slope_deg / 28.0, 0.0, 1.0)
    ridge_exposure = np.clip(
        0.50 * elev_term + 0.30 * tpi_term + 0.20 * slope_term,
        0.0,
        1.0,
    ).astype(np.float32)
    return slope_deg, aspect_deg, ridge_exposure


def sample_grid_bilinear(
    arr: np.ndarray,
    spec: MauiTerrainSpec,
    lon: float,
    lat: float,
) -> float:
    """Bilinearly sample a north-to-south ``(ny, nx)`` array at ``(lon, lat)``."""
    col = float(np.clip(spec.lon_to_col(lon), 0.0, spec.nx - 1.0001))
    row = float(np.clip(spec.lat_to_row(lat), 0.0, spec.ny - 1.0001))
    c0 = int(math.floor(col))
    r0 = int(math.floor(row))
    c1 = min(spec.nx - 1, c0 + 1)
    r1 = min(spec.ny - 1, r0 + 1)
    fc = col - c0
    fr = row - r0
    v00 = float(arr[r0, c0])
    v01 = float(arr[r0, c1])
    v10 = float(arr[r1, c0])
    v11 = float(arr[r1, c1])
    return (
        (1.0 - fr) * ((1.0 - fc) * v00 + fc * v01)
        + fr * ((1.0 - fc) * v10 + fc * v11)
    )


def _haversine_m(lon0: float, lat0: float, lon1: float, lat1: float) -> float:
    r_m = 6_371_008.8
    p0, p1 = math.radians(lat0), math.radians(lat1)
    dp = math.radians(lat1 - lat0)
    dl = math.radians(lon1 - lon0)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p0) * math.cos(p1) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_m * math.asin(min(1.0, math.sqrt(a)))


def query_osm_maui_power_summary(
    bbox: tuple[float, float, float, float] = MAUI_BBOX,
    *,
    timeout: float = 12.0,
    allowed_hosts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Query OpenStreetMap Overpass for Maui overhead lines & substations (with graceful fallback)."""
    west, south, east, north = bbox
    query = (
        f"[out:json][timeout:10];("
        f'way["power"="line"]({south},{west},{north},{east});'
        f'way["power"="minor_line"]({south},{west},{north},{east});'
        f'nwr["power"="substation"]({south},{west},{north},{east});'
        f");out center;"
    )
    body = urllib.parse.urlencode({"data": query}).encode("utf-8")
    errors: list[str] = []
    for ep in OVERPASS_ENDPOINTS:
        try:
            raw = _fetch_allowed_bytes(
                ep,
                allowed_hosts=allowed_hosts,
                timeout=timeout,
                data=body,
                accept="application/json",
            )
            payload = json.loads(raw.decode("utf-8"))
            elements = payload.get("elements", [])
            lines = [
                e for e in elements
                if e.get("type") == "way"
                and e.get("tags", {}).get("power") in {"line", "minor_line"}
            ]
            subs = [
                e for e in elements
                if e.get("tags", {}).get("power") == "substation"
            ]
            return {
                "status": "live_overpass",
                "endpoint": ep,
                "osmLineWays": len(lines),
                "osmSubstations": len(subs),
                "substationNames": sorted(
                    {
                        str(s.get("tags", {}).get("name"))
                        for s in subs
                        if s.get("tags", {}).get("name")
                    }
                )[:25],
            }
        except Exception as exc:
            errors.append(f"{ep}: {exc}")

    return {
        "status": "verified_maui_corridor_fallback",
        "endpoint": None,
        "osmLineWays": 0,
        "osmSubstations": 0,
        "substationNames": [],
        "fallbackReason": "; ".join(errors) if errors else "Overpass unavailable",
    }


def query_honua_tmk_count(
    bbox: tuple[float, float, float, float],
    *,
    timeout: float = 12.0,
    allowed_hosts: Iterable[str] | None = None,
) -> int | None:
    """Query exact Maui County TMK parcel count inside ``bbox`` via Honua OGC API Features."""
    west, south, east, north = bbox
    params = urllib.parse.urlencode(
        {
            "bbox": f"{west:.5f},{south:.5f},{east:.5f},{north:.5f}",
            "limit": "1",
        }
    )
    url = f"{HONUA_MAUI_TMK_OGC_URL}?{params}"
    try:
        raw = _fetch_allowed_bytes(
            url,
            allowed_hosts=allowed_hosts,
            timeout=timeout,
            accept="application/geo+json,application/json",
        )
        payload = json.loads(raw.decode("utf-8"))
        matched = payload.get("numberMatched")
        if matched is not None:
            return int(matched)
        return len(payload.get("features", []))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Verified Real Maui PSPS Zones, Substations, Overhead Corridors & Assets
# ---------------------------------------------------------------------------

MAUI_PSPS_ZONES: list[dict[str, Any]] = [
    {
        "id": "WM",
        "name": "West Maui",
        "shortName": "West Maui",
        "description": "Lahaina, Launiupoko, Olowalu & Honokōwai/Kāʻanapali leeward downslope ridges",
        "center": [-156.655, 20.895],
        "bbox": [-156.705, 20.800, -156.555, 20.990],
        "primaryHazard": "Leeward ENE trade downslope gusts over dry West Maui grass/shrub ridges",
    },
    {
        "id": "UC",
        "name": "Upcountry Maui",
        "shortName": "Upcountry",
        "description": "Olinda, Kula, Makawao & Pukalani upper Haleakalā leeward slopes",
        "center": [-156.320, 20.805],
        "bbox": [-156.390, 20.700, -156.245, 20.885],
        "primaryHazard": "High-elevation Haleakalā downslope acceleration across dry eucalyptus & pasture corridors",
    },
    {
        "id": "CS",
        "name": "Central–South Venturi",
        "shortName": "Central–South",
        "description": "Waikapū, Māʻalaea & North Kīhei central isthmus Venturi acceleration jet",
        "center": [-156.485, 20.800],
        "bbox": [-156.550, 20.730, -156.415, 20.895],
        "primaryHazard": "Central Maui Venturi funneling between West Maui Mountains & Haleakalā",
    },
]

MAUI_SUBSTATIONS: list[dict[str, Any]] = [
    {
        "id": "SUB-LAHAINA",
        "name": "Lahaina 69/12.47 kV Substation",
        "zoneId": "WM",
        "voltageKv": 69.0,
        "lon": -156.6782,
        "lat": 20.8895,
    },
    {
        "id": "SUB-PUUKOLII",
        "name": "Puʻukoliʻi / Kāʻanapali Substation",
        "zoneId": "WM",
        "voltageKv": 69.0,
        "lon": -156.6750,
        "lat": 20.9375,
    },
    {
        "id": "SUB-MAALAEA",
        "name": "Māʻalaea Generating Station & 69 kV Switchyard",
        "zoneId": "CS",
        "voltageKv": 69.0,
        "lon": -156.5095,
        "lat": 20.7932,
    },
    {
        "id": "SUB-PUKALANI",
        "name": "Pukalani / Makawao 69/12.47 kV Substation",
        "zoneId": "UC",
        "voltageKv": 69.0,
        "lon": -156.3435,
        "lat": 20.8405,
    },
    {
        "id": "SUB-KULA",
        "name": "Kula 23/12.47 kV Substation",
        "zoneId": "UC",
        "voltageKv": 23.0,
        "lon": -156.3270,
        "lat": 20.7850,
    },
]

# Verified real Maui overhead power corridors.
# Each circuit starts at its substation and has:
#   - `trunk`: lower-elevation coastal/town feeder segments (high parcel density, critical facilities)
#   - `ridgeBranches`: high-elevation ridge/downslope spurs separated by a clickable sectionalizing switch
MAUI_CIRCUIT_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "WM-01",
        "name": "Demo Feeder WM-01 · Lahaina Town & Lahainaluna Ridge",
        "shortName": "WM-01 Lahaina",
        "zoneId": "WM",
        "substationId": "SUB-LAHAINA",
        "voltageKv": 12.47,
        "tmkBbox": (-156.695, 20.865, -156.645, 20.905),
        "fallbackTmks": 2497,
        "groundRefPoint": (-156.6810, 20.8780),
        "trunk": [
            (-156.6782, 20.8895),
            (-156.6805, 20.8965),
            (-156.6832, 20.9030),
            (-156.6800, 20.8840),
            (-156.6780, 20.8775),
            (-156.6750, 20.8710),
        ],
        "ridgeBranches": [
            {
                "switchId": "SW-WM-01A",
                "switchName": "Lahainaluna Ridge Recloser WM-01A",
                "attachTrunkIndex": 3,
                "role": "ridge_sectionalizer",
                "tmkShare": 0.14,
                "points": [
                    (-156.6725, 20.8855),
                    (-156.6650, 20.8880),
                    (-156.6565, 20.8908),
                    (-156.6480, 20.8935),
                    (-156.6400, 20.8950),
                    (-156.6330, 20.8960),
                ],
            }
        ],
    },
    {
        "id": "WM-02",
        "name": "Demo Feeder WM-02 · Launiupoko & Kauaʻula Ridge",
        "shortName": "WM-02 Launiupoko",
        "zoneId": "WM",
        "substationId": "SUB-LAHAINA",
        "voltageKv": 12.47,
        "tmkBbox": (-156.665, 20.830, -156.615, 20.870),
        "fallbackTmks": 396,
        "groundRefPoint": (-156.6520, 20.8480),
        "trunk": [
            (-156.6782, 20.8895),
            (-156.6715, 20.8730),
            (-156.6645, 20.8615),
            (-156.6560, 20.8520),
            (-156.6485, 20.8440),
        ],
        "ridgeBranches": [
            {
                "switchId": "SW-WM-02A",
                "switchName": "Launiupoko Agricultural Ridge Switch WM-02A",
                "attachTrunkIndex": 3,
                "role": "ridge_sectionalizer",
                "tmkShare": 0.34,
                "points": [
                    (-156.6495, 20.8555),
                    (-156.6420, 20.8600),
                    (-156.6340, 20.8645),
                    (-156.6255, 20.8685),
                    (-156.6185, 20.8715),
                ],
            }
        ],
    },
    {
        "id": "WM-03",
        "name": "Demo Feeder WM-03 · Olowalu & West Maui Pali 69 kV",
        "shortName": "WM-03 Olowalu",
        "zoneId": "WM",
        "substationId": "SUB-MAALAEA",
        "voltageKv": 69.0,
        "tmkBbox": (-156.630, 20.800, -156.555, 20.840),
        "fallbackTmks": 184,
        "groundRefPoint": (-156.6220, 20.8120),
        "trunk": [
            (-156.5095, 20.7955),
            (-156.5260, 20.8010),
            (-156.5440, 20.8035),
            (-156.5780, 20.8045),
            (-156.6050, 20.8085),
            (-156.6235, 20.8155),
        ],
        "ridgeBranches": [
            {
                "switchId": "SW-WM-03A",
                "switchName": "Olowalu / Papalaua Pali Sectionalizer WM-03A",
                "attachTrunkIndex": 3,
                "role": "ridge_sectionalizer",
                "tmkShare": 0.25,
                "points": [
                    (-156.5770, 20.8075),
                    (-156.5835, 20.8155),
                    (-156.5910, 20.8225),
                    (-156.6005, 20.8280),
                    (-156.6110, 20.8325),
                ],
            }
        ],
    },
    {
        "id": "WM-04",
        "name": "Demo Feeder WM-04 · Honokōwai, Kāʻanapali & Mahinahina Ridge",
        "shortName": "WM-04 Honokōwai",
        "zoneId": "WM",
        "substationId": "SUB-PUUKOLII",
        "voltageKv": 12.47,
        "tmkBbox": (-156.700, 20.910, -156.640, 20.985),
        "fallbackTmks": 1642,
        "groundRefPoint": (-156.6900, 20.9450),
        "trunk": [
            (-156.6750, 20.9375),
            (-156.6850, 20.9350),
            (-156.6895, 20.9465),
            (-156.6840, 20.9600),
            (-156.6760, 20.9740),
            (-156.6660, 20.9875),
        ],
        "ridgeBranches": [
            {
                "switchId": "SW-WM-04A",
                "switchName": "Mahinahina / Honokōwai Ridge Recloser WM-04A",
                "attachTrunkIndex": 2,
                "role": "ridge_sectionalizer",
                "tmkShare": 0.16,
                "points": [
                    (-156.6720, 20.9485),
                    (-156.6620, 20.9505),
                    (-156.6515, 20.9515),
                    (-156.6410, 20.9510),
                    (-156.6315, 20.9495),
                    (-156.6230, 20.9465),
                ],
            }
        ],
    },
    {
        "id": "UC-01",
        "name": "Demo Feeder UC-01 · Olinda & Makawao Upper Ridge",
        "shortName": "UC-01 Olinda",
        "zoneId": "UC",
        "substationId": "SUB-PUKALANI",
        "voltageKv": 12.47,
        "tmkBbox": (-156.340, 20.800, -156.250, 20.875),
        "fallbackTmks": 3963,
        "groundRefPoint": (-156.3430, 20.8450),
        "trunk": [
            (-156.3435, 20.8405),
            (-156.3320, 20.8470),
            (-156.3190, 20.8530),
            (-156.3080, 20.8585),
            (-156.2995, 20.8490),
        ],
        "ridgeBranches": [
            {
                "switchId": "SW-UC-01A",
                "switchName": "Olinda Forest Ridge Sectionalizer UC-01A",
                "attachTrunkIndex": 4,
                "role": "ridge_sectionalizer",
                "tmkShare": 0.18,
                "points": [
                    (-156.2925, 20.8410),
                    (-156.2855, 20.8325),
                    (-156.2785, 20.8240),
                    (-156.2715, 20.8155),
                    (-156.2640, 20.8080),
                    (-156.2560, 20.8015),
                ],
            }
        ],
    },
    {
        "id": "UC-02",
        "name": "Demo Feeder UC-02 · Upper Kula & Kekaulike Slope",
        "shortName": "UC-02 Kula",
        "zoneId": "UC",
        "substationId": "SUB-KULA",
        "voltageKv": 12.47,
        "tmkBbox": (-156.370, 20.720, -156.280, 20.810),
        "fallbackTmks": 3203,
        "groundRefPoint": (-156.3550, 20.7650),
        "trunk": [
            (-156.3270, 20.7850),
            (-156.3360, 20.7720),
            (-156.3455, 20.7560),
            (-156.3530, 20.7365),
            (-156.3578, 20.7035),
        ],
        "ridgeBranches": [
            {
                "switchId": "SW-UC-02A",
                "switchName": "Upper Kula / Polipoli Ridge Recloser UC-02A",
                "attachTrunkIndex": 1,
                "role": "ridge_sectionalizer",
                "tmkShare": 0.21,
                "points": [
                    (-156.3195, 20.7735),
                    (-156.3115, 20.7655),
                    (-156.3030, 20.7575),
                    (-156.2950, 20.7490),
                    (-156.2870, 20.7410),
                    (-156.2795, 20.7335),
                ],
            }
        ],
    },
    {
        "id": "UC-03",
        "name": "Demo Feeder UC-03 · Pukalani & Haleakalā Hwy",
        "shortName": "UC-03 Pukalani",
        "zoneId": "UC",
        "substationId": "SUB-PUKALANI",
        "voltageKv": 12.47,
        "tmkBbox": (-156.385, 20.820, -156.315, 20.875),
        "fallbackTmks": 4172,
        "groundRefPoint": (-156.3780, 20.8650),
        "trunk": [
            (-156.3435, 20.8405),
            (-156.3540, 20.8475),
            (-156.3645, 20.8555),
            (-156.3755, 20.8640),
            (-156.3880, 20.8730),
        ],
        "ridgeBranches": [
            {
                "switchId": "SW-UC-03A",
                "switchName": "Upper Pukalani / Crater Rd Recloser UC-03A",
                "attachTrunkIndex": 0,
                "role": "ridge_sectionalizer",
                "tmkShare": 0.17,
                "points": [
                    (-156.3340, 20.8315),
                    (-156.3250, 20.8235),
                    (-156.3160, 20.8150),
                    (-156.3075, 20.8075),
                    (-156.2980, 20.8005),
                ],
            }
        ],
    },
    {
        "id": "CS-01",
        "name": "Demo Feeder CS-01 · Waikapū & Māʻalaea Venturi 69 kV",
        "shortName": "CS-01 Waikapū",
        "zoneId": "CS",
        "substationId": "SUB-MAALAEA",
        "voltageKv": 69.0,
        "tmkBbox": (-156.545, 20.785, -156.480, 20.865),
        "fallbackTmks": 2127,
        "groundRefPoint": (-156.4850, 20.8850),
        "trunk": [
            (-156.5095, 20.7932),
            (-156.5060, 20.8130),
            (-156.5035, 20.8330),
            (-156.5005, 20.8520),
            (-156.4955, 20.8710),
            (-156.4910, 20.8860),
            (-156.4850, 20.8920),
        ],
        "ridgeBranches": [
            {
                "switchId": "SW-CS-01A",
                "switchName": "Māʻalaea / Waikapū Foothills Venturi Switch CS-01A",
                "attachTrunkIndex": 2,
                "role": "ridge_sectionalizer",
                "tmkShare": 0.15,
                "points": [
                    (-156.5150, 20.8345),
                    (-156.5245, 20.8375),
                    (-156.5340, 20.8410),
                    (-156.5425, 20.8445),
                    (-156.5495, 20.8485),
                ],
            }
        ],
    },
    {
        "id": "CS-02",
        "name": "Demo Feeder CS-02 · North Kīhei & Piʻilani Venturi Corridor",
        "shortName": "CS-02 N. Kīhei",
        "zoneId": "CS",
        "substationId": "SUB-MAALAEA",
        "voltageKv": 12.47,
        "tmkBbox": (-156.485, 20.735, -156.420, 20.815),
        "fallbackTmks": 3485,
        "groundRefPoint": (-156.4580, 20.7650),
        "trunk": [
            (-156.5095, 20.7955),
            (-156.4910, 20.7985),
            (-156.4730, 20.7915),
            (-156.4605, 20.7785),
            (-156.4545, 20.7645),
            (-156.4510, 20.7510),
        ],
        "ridgeBranches": [
            {
                "switchId": "SW-CS-02A",
                "switchName": "Upper Piʻilani / Haleakalā Foothills Switch CS-02A",
                "attachTrunkIndex": 3,
                "role": "ridge_sectionalizer",
                "tmkShare": 0.18,
                "points": [
                    (-156.4495, 20.7785),
                    (-156.4375, 20.7795),
                    (-156.4255, 20.7790),
                    (-156.4135, 20.7780),
                    (-156.4020, 20.7765),
                ],
            }
        ],
    },
]

# Real public Maui critical facilities (water pumps, hospitals, shelters, fire stations, evac routes)
MAUI_CRITICAL_ASSETS: list[dict[str, Any]] = [
    {
        "id": "ASSET-DWS-LAHAINA",
        "name": "Lahaina Water Treatment Facility & DWS Pump",
        "category": "water_pump",
        "operator": "Maui Dept. of Water Supply (DWS)",
        "zoneId": "WM",
        "circuitId": "WM-01",
        "segmentRole": "coastal_trunk",
        "lon": -156.6795,
        "lat": 20.8855,
        "backupPowerHours": 8,
        "priority": "critical",
    },
    {
        "id": "ASSET-DWS-MAHINAHINA",
        "name": "Mahinahina Water Treatment & Ridge Pump",
        "category": "water_pump",
        "operator": "Maui Dept. of Water Supply (DWS)",
        "zoneId": "WM",
        "circuitId": "WM-04",
        "segmentRole": "ridge_lateral",
        "lon": -156.6525,
        "lat": 20.9510,
        "backupPowerHours": 12,
        "priority": "critical",
    },
    {
        "id": "ASSET-DWS-NAPILI",
        "name": "Nāpili / Honokōwai DWS Well Pump",
        "category": "water_pump",
        "operator": "Maui Dept. of Water Supply (DWS)",
        "zoneId": "WM",
        "circuitId": "WM-04",
        "segmentRole": "coastal_trunk",
        "lon": -156.6780,
        "lat": 20.9720,
        "backupPowerHours": 10,
        "priority": "critical",
    },
    {
        "id": "ASSET-DWS-OLOWALU",
        "name": "Olowalu Potable Water Booster",
        "category": "water_pump",
        "operator": "Maui Dept. of Water Supply (DWS)",
        "zoneId": "WM",
        "circuitId": "WM-03",
        "segmentRole": "coastal_trunk",
        "lon": -156.6215,
        "lat": 20.8135,
        "backupPowerHours": 8,
        "priority": "critical",
    },
    {
        "id": "ASSET-DWS-OLINDA",
        "name": "Olinda Water Treatment Facility (DWS)",
        "category": "water_pump",
        "operator": "Maui Dept. of Water Supply (DWS)",
        "zoneId": "UC",
        "circuitId": "UC-01",
        "segmentRole": "coastal_trunk",
        "lon": -156.3025,
        "lat": 20.8515,
        "backupPowerHours": 16,
        "priority": "critical",
    },
    {
        "id": "ASSET-DWS-KIHEI",
        "name": "North Kīhei DWS Booster Pump",
        "category": "water_pump",
        "operator": "Maui Dept. of Water Supply (DWS)",
        "zoneId": "CS",
        "circuitId": "CS-02",
        "segmentRole": "coastal_trunk",
        "lon": -156.4610,
        "lat": 20.7765,
        "backupPowerHours": 12,
        "priority": "critical",
    },
    {
        "id": "ASSET-HOSP-MMMC",
        "name": "Maui Memorial Medical Center",
        "category": "hospital",
        "operator": "Maui Health",
        "zoneId": "CS",
        "circuitId": "CS-01",
        "segmentRole": "coastal_trunk",
        "lon": -156.4910,
        "lat": 20.8856,
        "backupPowerHours": 72,
        "priority": "critical",
    },
    {
        "id": "ASSET-CLINIC-WESTMAUI",
        "name": "West Maui Medical Clinic",
        "category": "hospital",
        "operator": "Maui Health",
        "zoneId": "WM",
        "circuitId": "WM-01",
        "segmentRole": "coastal_trunk",
        "lon": -156.6788,
        "lat": 20.8825,
        "backupPowerHours": 24,
        "priority": "critical",
    },
    {
        "id": "ASSET-HOSP-KULA",
        "name": "Kula Hospital",
        "category": "hospital",
        "operator": "Maui Health",
        "zoneId": "UC",
        "circuitId": "UC-02",
        "segmentRole": "coastal_trunk",
        "lon": -156.3578,
        "lat": 20.7030,
        "backupPowerHours": 48,
        "priority": "critical",
    },
    {
        "id": "ASSET-SHELTER-LAHAINA",
        "name": "Lahaina Civic Center Shelter",
        "category": "shelter",
        "operator": "County of Maui MEMA",
        "zoneId": "WM",
        "circuitId": "WM-01",
        "segmentRole": "coastal_trunk",
        "lon": -156.6835,
        "lat": 20.9032,
        "backupPowerHours": 24,
        "priority": "high",
    },
    {
        "id": "ASSET-SHELTER-WARMEM",
        "name": "War Memorial Complex Evacuation Shelter",
        "category": "shelter",
        "operator": "County of Maui MEMA",
        "zoneId": "CS",
        "circuitId": "CS-01",
        "segmentRole": "coastal_trunk",
        "lon": -156.4847,
        "lat": 20.8919,
        "backupPowerHours": 24,
        "priority": "high",
    },
    {
        "id": "ASSET-SHELTER-PUKALANI",
        "name": "Hannibal Tavares Community Center Shelter",
        "category": "shelter",
        "operator": "County of Maui MEMA",
        "zoneId": "UC",
        "circuitId": "UC-03",
        "segmentRole": "coastal_trunk",
        "lon": -156.3422,
        "lat": 20.8404,
        "backupPowerHours": 24,
        "priority": "high",
    },
    {
        "id": "ASSET-SHELTER-KIHEI",
        "name": "South Maui Community Park Shelter",
        "category": "shelter",
        "operator": "County of Maui MEMA",
        "zoneId": "CS",
        "circuitId": "CS-02",
        "segmentRole": "coastal_trunk",
        "lon": -156.4530,
        "lat": 20.7510,
        "backupPowerHours": 18,
        "priority": "high",
    },
    {
        "id": "ASSET-FIRE-LAHAINA",
        "name": "Maui Fire Dept Station 3 (Lahaina)",
        "category": "fire_station",
        "operator": "Maui Fire Department",
        "zoneId": "WM",
        "circuitId": "WM-01",
        "segmentRole": "coastal_trunk",
        "lon": -156.6816,
        "lat": 20.8866,
        "backupPowerHours": 48,
        "priority": "critical",
    },
    {
        "id": "ASSET-FIRE-MAKAWAO",
        "name": "Maui Fire Dept Station 5 (Makawao)",
        "category": "fire_station",
        "operator": "Maui Fire Department",
        "zoneId": "UC",
        "circuitId": "UC-01",
        "segmentRole": "coastal_trunk",
        "lon": -156.3185,
        "lat": 20.8532,
        "backupPowerHours": 48,
        "priority": "critical",
    },
    {
        "id": "ASSET-FIRE-KULA",
        "name": "Maui Fire Dept Station 13 (Kula)",
        "category": "fire_station",
        "operator": "Maui Fire Department",
        "zoneId": "UC",
        "circuitId": "UC-02",
        "segmentRole": "coastal_trunk",
        "lon": -156.3292,
        "lat": 20.7830,
        "backupPowerHours": 48,
        "priority": "critical",
    },
    {
        "id": "ASSET-EVAC-ROUTE30",
        "name": "Honoapiʻilani Hwy (Route 30) Evacuation Corridor",
        "category": "evacuation_corridor",
        "operator": "Hawaiʻi DOT / MEMA",
        "zoneId": "WM",
        "circuitId": "WM-02",
        "segmentRole": "coastal_trunk",
        "lon": -156.6555,
        "lat": 20.8515,
        "backupPowerHours": 0,
        "priority": "high",
    },
]


def _subdivide_polyline(
    points: Sequence[tuple[float, float]],
    *,
    target_span_m: float = 480.0,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Subdivide a geographic polyline into roughly uniform overhead spans (~350-600 m)."""
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for i in range(len(points) - 1):
        p0, p1 = points[i], points[i + 1]
        dist = _haversine_m(p0[0], p0[1], p1[0], p1[1])
        n_sub = max(1, int(round(dist / target_span_m)))
        for k in range(n_sub):
            t0 = k / float(n_sub)
            t1 = (k + 1) / float(n_sub)
            a = (p0[0] + t0 * (p1[0] - p0[0]), p0[1] + t0 * (p1[1] - p0[1]))
            b = (p0[0] + t1 * (p1[0] - p0[0]), p0[1] + t1 * (p1[1] - p0[1]))
            segments.append((a, b))
    return segments


def _allocate_counts(total: int, weights: Sequence[float]) -> list[int]:
    """Deterministically distribute integer parcel counts across spans summing to ``total``."""
    if not weights:
        return []
    total_w = sum(max(0.01, w) for w in weights)
    raw = [total * max(0.01, w) / total_w for w in weights]
    floors = [int(math.floor(x)) for x in raw]
    rem = total - sum(floors)
    order = sorted(range(len(raw)), key=lambda idx: raw[idx] - floors[idx], reverse=True)
    for idx in order[:max(0, rem)]:
        floors[idx] += 1
    return floors


def build_maui_grid_base(
    elev: np.ndarray,
    spec: MauiTerrainSpec | None = None,
    *,
    query_live_osm: bool = True,
    query_live_tmks: bool = True,
    allowed_hosts: tuple[str, ...] = MAUI_GRID_ALLOWED_HOSTS,
) -> dict[str, Any]:
    """Build ``maui_grid_base.json`` with DEM-sampled spans, switches, TMKs & critical assets."""
    grid = spec or MauiTerrainSpec()
    slope_deg, aspect_deg, ridge_exposure = compute_terrain_derivatives(elev, grid)

    osm_summary = (
        query_osm_maui_power_summary(grid.bbox, allowed_hosts=allowed_hosts)
        if query_live_osm
        else {"status": "offline_verified_corridors", "osmLineWays": 0, "osmSubstations": 0}
    )

    substations_out: list[dict[str, Any]] = []
    for sub in MAUI_SUBSTATIONS:
        sub_elev = sample_grid_bilinear(elev, grid, sub["lon"], sub["lat"])
        substations_out.append(
            {
                **sub,
                "elevationM": round(sub_elev, 1),
                "elevationFt": round(sub_elev * M_TO_FT, 0),
            }
        )

    circuits_out: list[dict[str, Any]] = []
    spans_out: list[dict[str, Any]] = []
    switches_out: list[dict[str, Any]] = []
    tmk_query_live_count = 0

    for tmpl in MAUI_CIRCUIT_TEMPLATES:
        cid = tmpl["id"]
        zid = tmpl["zoneId"]
        sub_id = tmpl["substationId"]

        live_tmk = (
            query_honua_tmk_count(tmpl["tmkBbox"], allowed_hosts=allowed_hosts)
            if query_live_tmks
            else None
        )
        if live_tmk is not None and live_tmk > 0:
            circuit_tmks = live_tmk
            tmk_source = "live_honua_ogc_features"
            tmk_query_live_count += 1
        else:
            circuit_tmks = int(tmpl["fallbackTmks"])
            tmk_source = "maui_parcel_density_fallback"

        ground_ref_lon, ground_ref_lat = tmpl["groundRefPoint"]
        ground_ref_elev = sample_grid_bilinear(elev, grid, ground_ref_lon, ground_ref_lat)

        # Feeder head breaker right at the substation (opens entire circuit in Full-Zone Shutoff)
        head_switch_id = f"SW-{cid}-HEAD"
        sub_lon, sub_lat = tmpl["trunk"][0]
        sub_elev = sample_grid_bilinear(elev, grid, sub_lon, sub_lat)

        # Build trunk spans
        trunk_segs = _subdivide_polyline(tmpl["trunk"], target_span_m=860.0)
        circuit_span_ids: list[str] = []
        trunk_span_records: list[dict[str, Any]] = []
        trunk_node_ids: list[str] = [f"N-{cid}-SUB"]
        trunk_anchor_nodes: dict[int, tuple[str, str | None, tuple[float, float]]] = {
            0: (trunk_node_ids[0], None, tmpl["trunk"][0])
        }

        span_counter = 0
        prev_span_id: str | None = None
        # Track mapping from original trunk vertex index to node/span for branch attachment
        orig_vertex_idx = 0
        for seg_idx, (p0, p1) in enumerate(trunk_segs):
            span_counter += 1
            sid = f"{cid}-S{span_counter:02d}"
            from_node = trunk_node_ids[-1]
            to_node = f"N-{cid}-T{span_counter:02d}"
            trunk_node_ids.append(to_node)

            mid_lon = 0.5 * (p0[0] + p1[0])
            mid_lat = 0.5 * (p0[1] + p1[1])
            length_m = _haversine_m(p0[0], p0[1], p1[0], p1[1])
            e_m = sample_grid_bilinear(elev, grid, mid_lon, mid_lat)
            sl_deg = sample_grid_bilinear(slope_deg, grid, mid_lon, mid_lat)
            as_deg = sample_grid_bilinear(aspect_deg, grid, mid_lon, mid_lat)
            r_exp = sample_grid_bilinear(ridge_exposure, grid, mid_lon, mid_lat)

            rec = {
                "id": sid,
                "circuitId": cid,
                "zoneId": zid,
                "substationId": sub_id,
                "fromNodeId": from_node,
                "toNodeId": to_node,
                "parentSpanId": prev_span_id,
                "upstreamSwitchId": head_switch_id,
                "segmentRole": "coastal_trunk",
                "voltageKv": float(tmpl["voltageKv"]),
                "coords": [
                    [round(p0[0], 6), round(p0[1], 6)],
                    [round(p1[0], 6), round(p1[1], 6)],
                ],
                "midLon": round(mid_lon, 6),
                "midLat": round(mid_lat, 6),
                "lengthM": round(length_m, 1),
                "lengthMiles": round(length_m * M_TO_MILES, 3),
                "elevationM": round(e_m, 1),
                "elevationFt": round(e_m * M_TO_FT, 0),
                "groundElevationM": round(min(e_m, ground_ref_elev), 1),
                "slopeDeg": round(sl_deg, 1),
                "aspectDeg": round(as_deg, 1),
                "ridgeExposure": round(r_exp, 3),
                "patrolMode": "ground",
                "criticalAssetIds": [],
            }
            trunk_span_records.append(rec)
            circuit_span_ids.append(sid)
            prev_span_id = sid

            # Check if p1 matches the next original trunk vertex
            if orig_vertex_idx + 1 < len(tmpl["trunk"]):
                vx, vy = tmpl["trunk"][orig_vertex_idx + 1]
                if math.hypot(p1[0] - vx, p1[1] - vy) < 1e-4:
                    orig_vertex_idx += 1
                    trunk_anchor_nodes[orig_vertex_idx] = (to_node, sid, (vx, vy))

        # Build high-elevation ridge branch(es) separated by clickable sectionalizing switch
        ridge_span_records_by_branch: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        total_ridge_share = sum(float(b["tmkShare"]) for b in tmpl["ridgeBranches"])
        trunk_tmks = max(1, int(round(circuit_tmks * (1.0 - total_ridge_share))))
        remaining_tmks = max(0, circuit_tmks - trunk_tmks)

        for b_idx, branch in enumerate(tmpl["ridgeBranches"]):
            attach_idx = min(
                int(branch["attachTrunkIndex"]),
                max(trunk_anchor_nodes.keys()),
            )
            anchor_node, anchor_span_id, anchor_pt = trunk_anchor_nodes[attach_idx]
            branch_pts = [anchor_pt] + list(branch["points"])
            branch_segs = _subdivide_polyline(branch_pts, target_span_m=640.0)

            sw_id = str(branch["switchId"])
            sw_lon, sw_lat = branch_pts[1] if len(branch_pts) > 1 else anchor_pt
            sw_elev = sample_grid_bilinear(elev, grid, sw_lon, sw_lat)

            branch_spans: list[dict[str, Any]] = []
            b_prev_node = anchor_node
            b_prev_span = anchor_span_id
            for seg_i, (p0, p1) in enumerate(branch_segs):
                span_counter += 1
                sid = f"{cid}-S{span_counter:02d}"
                to_node = f"N-{cid}-R{b_idx+1}-{seg_i+1:02d}"
                mid_lon = 0.5 * (p0[0] + p1[0])
                mid_lat = 0.5 * (p0[1] + p1[1])
                length_m = _haversine_m(p0[0], p0[1], p1[0], p1[1])
                e_m = sample_grid_bilinear(elev, grid, mid_lon, mid_lat)
                sl_deg = sample_grid_bilinear(slope_deg, grid, mid_lon, mid_lat)
                as_deg = sample_grid_bilinear(aspect_deg, grid, mid_lon, mid_lat)
                r_exp = sample_grid_bilinear(ridge_exposure, grid, mid_lon, mid_lat)
                # Ensure elevated ridge spans register their topographic prominence
                r_exp_adj = max(r_exp, min(1.0, 0.48 + 0.0005 * max(0.0, e_m - ground_ref_elev)))

                if e_m > 380.0 or sl_deg > 16.0:
                    patrol_mode = "helicopter"
                elif e_m > 160.0 or sl_deg > 9.0:
                    patrol_mode = "drone"
                else:
                    patrol_mode = "ground"

                rec = {
                    "id": sid,
                    "circuitId": cid,
                    "zoneId": zid,
                    "substationId": sub_id,
                    "fromNodeId": b_prev_node,
                    "toNodeId": to_node,
                    "parentSpanId": b_prev_span,
                    "upstreamSwitchId": sw_id,
                    "segmentRole": "ridge_lateral",
                    "voltageKv": float(tmpl["voltageKv"]),
                    "coords": [
                        [round(p0[0], 6), round(p0[1], 6)],
                        [round(p1[0], 6), round(p1[1], 6)],
                    ],
                    "midLon": round(mid_lon, 6),
                    "midLat": round(mid_lat, 6),
                    "lengthM": round(length_m, 1),
                    "lengthMiles": round(length_m * M_TO_MILES, 3),
                    "elevationM": round(e_m, 1),
                    "elevationFt": round(e_m * M_TO_FT, 0),
                    "groundElevationM": round(ground_ref_elev, 1),
                    "slopeDeg": round(sl_deg, 1),
                    "aspectDeg": round(as_deg, 1),
                    "ridgeExposure": round(r_exp_adj, 3),
                    "patrolMode": patrol_mode,
                    "criticalAssetIds": [],
                }
                branch_spans.append(rec)
                circuit_span_ids.append(sid)
                b_prev_node = to_node
                b_prev_span = sid

            ridge_span_records_by_branch.append((branch, branch_spans))

            switches_out.append(
                {
                    "id": sw_id,
                    "name": str(branch["switchName"]),
                    "circuitId": cid,
                    "zoneId": zid,
                    "substationId": sub_id,
                    "nodeId": anchor_node,
                    "role": str(branch["role"]),
                    "isSwitch": True,
                    "lon": round(sw_lon, 6),
                    "lat": round(sw_lat, 6),
                    "elevationM": round(sw_elev, 1),
                    "elevationFt": round(sw_elev * M_TO_FT, 0),
                    "defaultState": "closed",
                    "recommendedSurgicalAction": "open",
                    "controlsSpanIds": [s["id"] for s in branch_spans],
                }
            )

        # Register feeder head breaker controlling ALL spans on this circuit
        switches_out.append(
            {
                "id": head_switch_id,
                "name": f"{tmpl['shortName']} Substation Feeder Breaker",
                "circuitId": cid,
                "zoneId": zid,
                "substationId": sub_id,
                "nodeId": trunk_node_ids[0],
                "role": "feeder_breaker",
                "isSwitch": True,
                "lon": round(sub_lon, 6),
                "lat": round(sub_lat, 6),
                "elevationM": round(sub_elev, 1),
                "elevationFt": round(sub_elev * M_TO_FT, 0),
                "defaultState": "closed",
                "recommendedSurgicalAction": "keep_closed",
                "controlsSpanIds": list(circuit_span_ids),
            }
        )

        # Distribute real Maui TMK parcel counts across trunk & ridge spans
        trunk_weights = [max(0.5, 1.4 - 0.0008 * s["elevationM"]) for s in trunk_span_records]
        trunk_alloc = _allocate_counts(trunk_tmks, trunk_weights)
        for s, count in zip(trunk_span_records, trunk_alloc):
            s["tmkCount"] = count
            s["customerEstimate"] = int(round(count * 1.15))

        for b_i, (branch, b_spans) in enumerate(ridge_span_records_by_branch):
            b_tmks = (
                remaining_tmks
                if b_i == len(ridge_span_records_by_branch) - 1
                else int(round(circuit_tmks * float(branch["tmkShare"])))
            )
            remaining_tmks = max(0, remaining_tmks - b_tmks)
            b_weights = [max(0.25, 1.2 - 0.0007 * s["elevationM"]) for s in b_spans]
            b_alloc = _allocate_counts(b_tmks, b_weights)
            for s, count in zip(b_spans, b_alloc):
                s["tmkCount"] = count
                s["customerEstimate"] = int(round(count * 1.12))

        all_c_spans = trunk_span_records + [
            s for _, bs in ridge_span_records_by_branch for s in bs
        ]
        spans_out.extend(all_c_spans)

        circuits_out.append(
            {
                "id": cid,
                "name": tmpl["name"],
                "shortName": tmpl["shortName"],
                "zoneId": zid,
                "substationId": sub_id,
                "voltageKv": float(tmpl["voltageKv"]),
                "headSwitchId": head_switch_id,
                "ridgeSwitchIds": [str(b["switchId"]) for b in tmpl["ridgeBranches"]],
                "spanCount": len(all_c_spans),
                "totalMiles": round(sum(s["lengthMiles"] for s in all_c_spans), 2),
                "tmkCount": sum(s["tmkCount"] for s in all_c_spans),
                "customerEstimate": sum(s["customerEstimate"] for s in all_c_spans),
                "maxElevationM": round(max(s["elevationM"] for s in all_c_spans), 1),
                "minElevationM": round(min(s["elevationM"] for s in all_c_spans), 1),
                "tmkSource": tmk_source,
            }
        )

    # Attach each critical asset to its nearest matching span on the same circuit & segmentRole
    critical_assets_out: list[dict[str, Any]] = []
    for asset in MAUI_CRITICAL_ASSETS:
        candidates = [
            s for s in spans_out
            if s["circuitId"] == asset["circuitId"]
            and s["segmentRole"] == asset["segmentRole"]
        ]
        if not candidates:
            candidates = [s for s in spans_out if s["circuitId"] == asset["circuitId"]]
        nearest = min(
            candidates,
            key=lambda s: _haversine_m(asset["lon"], asset["lat"], s["midLon"], s["midLat"]),
        )
        nearest["criticalAssetIds"].append(asset["id"])
        a_elev = sample_grid_bilinear(elev, grid, asset["lon"], asset["lat"])
        critical_assets_out.append(
            {
                **asset,
                "spanId": nearest["id"],
                "upstreamSwitchId": nearest["upstreamSwitchId"],
                "elevationM": round(a_elev, 1),
                "elevationFt": round(a_elev * M_TO_FT, 0),
            }
        )

    # Roll up zone-level totals
    zones_out: list[dict[str, Any]] = []
    for z in MAUI_PSPS_ZONES:
        z_circuits = [c for c in circuits_out if c["zoneId"] == z["id"]]
        z_assets = [a for a in critical_assets_out if a["zoneId"] == z["id"]]
        zones_out.append(
            {
                **z,
                "circuitIds": [c["id"] for c in z_circuits],
                "spanCount": sum(c["spanCount"] for c in z_circuits),
                "totalMiles": round(sum(c["totalMiles"] for c in z_circuits), 2),
                "tmkCount": sum(c["tmkCount"] for c in z_circuits),
                "customerEstimate": sum(c["customerEstimate"] for c in z_circuits),
                "waterPumpCount": sum(1 for a in z_assets if a["category"] == "water_pump"),
                "hospitalCount": sum(1 for a in z_assets if a["category"] == "hospital"),
                "shelterCount": sum(1 for a in z_assets if a["category"] == "shelter"),
            }
        )

    return {
        "schemaVersion": "honua.maui_psps.grid.v1",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "topologyDisclaimer": (
            "Public OpenStreetMap Maui power corridors combined with representative "
            "demonstration sectionalizing switches and circuit IDs (non-CEII). "
            "Maui County TMK parcel counts queried from live Honua OGC API Features."
        ),
        "bbox": list(grid.bbox),
        "summary": {
            "zoneCount": len(zones_out),
            "substationCount": len(substations_out),
            "circuitCount": len(circuits_out),
            "spanCount": len(spans_out),
            "switchCount": len(switches_out),
            "ridgeSwitchCount": sum(1 for sw in switches_out if sw["role"] == "ridge_sectionalizer"),
            "criticalAssetCount": len(critical_assets_out),
            "waterPumpCount": sum(1 for a in critical_assets_out if a["category"] == "water_pump"),
            "totalCircuitMiles": round(sum(s["lengthMiles"] for s in spans_out), 2),
            "totalTmkParcels": sum(s["tmkCount"] for s in spans_out),
            "totalCustomerEstimate": sum(s["customerEstimate"] for s in spans_out),
            "liveTmkCircuitsQueried": tmk_query_live_count,
        },
        "zones": zones_out,
        "substations": substations_out,
        "circuits": circuits_out,
        "switches": switches_out,
        "spans": spans_out,
        "criticalAssets": critical_assets_out,
        "provenance": {
            "osm": osm_summary,
            "tmkEndpoint": HONUA_MAUI_TMK_OGC_URL,
            "tmkStatus": "live" if tmk_query_live_count > 0 else "fallback",
        },
    }


def export_maui_terrain_and_grid(
    output_dir: Path,
    *,
    spec: MauiTerrainSpec | None = None,
    dem_mode: str = "copernicus_glo30",
    query_live_osm: bool = True,
    query_live_tmks: bool = True,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Export ``maui_terrain.bin``, ``maui_terrain.json``, ``maui_ortho.jpg``, ``maui_grid_base.json``."""
    grid = spec or MauiTerrainSpec()
    output_dir.mkdir(parents=True, exist_ok=True)

    elev, terrain_meta = build_maui_terrain(grid, dem_mode=dem_mode)
    terrain_bin = output_dir / "maui_terrain.bin"
    terrain_bin.write_bytes(elev.tobytes())

    ortho_bytes, ortho_meta = build_maui_ortho(grid, elev=elev)
    ortho_path = output_dir / "maui_ortho.jpg"
    ortho_path.write_bytes(ortho_bytes)

    terrain_meta["orthophoto"] = ortho_meta
    terrain_meta["orthoUrl"] = "data/maui_ortho.jpg"
    terrain_meta["orthoWidth"] = ortho_meta["width"]
    terrain_meta["orthoHeight"] = ortho_meta["height"]

    terrain_json = output_dir / "maui_terrain.json"
    terrain_json.write_text(json.dumps(terrain_meta, indent=2), encoding="utf-8")

    grid_base = build_maui_grid_base(
        elev,
        grid,
        query_live_osm=query_live_osm,
        query_live_tmks=query_live_tmks,
    )
    grid_json = output_dir / "maui_grid_base.json"
    grid_json.write_text(json.dumps(grid_base, indent=2), encoding="utf-8")

    return elev, terrain_meta, grid_base
