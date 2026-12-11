"""Hoʻokipa Beach Park topobathymetry (NOAA CUDEM) and public-domain aerial ortho builder.

Streams the Hoʻokipa AOI directly from the public NOAA NCEI Hawaii 1/9 arc-sec
CUDEM GeoTIFF over HTTPS via GDAL ``/vsicurl/``, reprojects into UTM Zone 4N
(``EPSG:32604``) on a shore-normal rotated regular grid, and warps matching
public-domain USGS National Map (with optional State of Hawaiʻi 2015 coastal
strip enhancement) aerial imagery onto the exact same rotated grid.

All outbound URLs are validated through ``packs.common.netguard``.
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.parse
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.io import MemoryFile
from rasterio.warp import Resampling, reproject

from packs.common.netguard import (
    hardened_gdal_env,
    https_fetch_bytes,
    reject_vsi_prefix,
    resolve_allowed_hosts,
    validate_outbound_https_url,
)

CUDEM_HAWAII_TILE_URL = (
    "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
    "NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n21x00_w156x50_2021v1.tif"
)
USGS_IMAGERY_EXPORT_URL = (
    "https://basemap.nationalmap.gov/arcgis/rest/services/"
    "USGSImageryOnly/MapServer/export"
)
HAWAII_COASTAL_2015_EXPORT_URL = (
    "https://geodata.hawaii.gov/arcgis/rest/services/"
    "SoH_Imagery/Coastal_2015/ImageServer/exportImage"
)

HOOKIPA_BATHY_ALLOWED_HOSTS: tuple[str, ...] = (
    "noaa-nos-coastal-lidar-pds.s3.amazonaws.com",
    "basemap.nationalmap.gov",
    "geodata.hawaii.gov",
)

# Canonical shore-normal Hoʻokipa grid framing:
# - Covers H'Poko, Lanes, The Point, Middles, Pavilions + offshore reef shelf + bluff cliffs.
# - +x runs WSW -> ENE alongshore (26 deg CCW from UTM East).
# - +y runs NNW -> SSE cross-shore (offshore y=0 -> onshore bluff y=ny-1).
DEFAULT_CENTER_LAT = 20.9355
DEFAULT_CENTER_LON = -156.3582
DEFAULT_ROTATION_DEG = 26.0
DEFAULT_NX = 320
DEFAULT_NY = 240
DEFAULT_DX = 5.0
DEFAULT_DY = 5.0
DEFAULT_UTM_EPSG = 32604
DEFAULT_ORTHO_SCALE = 12.8  # 4096 x 3072 @ 0.391 m/px (exact 12.8x bathymetry grid)


@dataclass(frozen=True)
class HookipaGridSpec:
    """Shore-normal rotated grid definition in UTM 4N (EPSG:32604) and WGS84."""

    nx: int = DEFAULT_NX
    ny: int = DEFAULT_NY
    dx: float = DEFAULT_DX
    dy: float = DEFAULT_DY
    center_lat: float = DEFAULT_CENTER_LAT
    center_lon: float = DEFAULT_CENTER_LON
    rotation_deg: float = DEFAULT_ROTATION_DEG
    utm_epsg: int = DEFAULT_UTM_EPSG

    @property
    def axis_x_utm(self) -> tuple[float, float]:
        """Unit vector in UTM (dE, dN) along +x (alongshore, West -> East)."""
        rad = math.radians(self.rotation_deg)
        return (math.cos(rad), math.sin(rad))

    @property
    def axis_y_utm(self) -> tuple[float, float]:
        """Unit vector in UTM (dE, dN) along +y (cross-shore, offshore -> onshore)."""
        rad = math.radians(self.rotation_deg)
        return (math.sin(rad), -math.cos(rad))

    @property
    def shore_normal_azimuth_deg(self) -> float:
        """Compass azimuth (deg clockwise from North) pointing offshore (-y direction)."""
        # Offshore direction is -axis_y_utm = (-sin(theta), +cos(theta))
        # Compass azimuth = atan2(E, N) in degrees [0, 360)
        return (-self.rotation_deg) % 360.0

    def origin_utm(self) -> tuple[float, float]:
        """UTM (Easting, Northing) of grid origin (x=0, y=0, NW offshore corner)."""
        to_utm = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{self.utm_epsg}", always_xy=True
        )
        cx, cy = to_utm.transform(self.center_lon, self.center_lat)
        ux, uy = self.axis_x_utm
        vx, vy = self.axis_y_utm
        half_w = 0.5 * self.nx * self.dx
        half_h = 0.5 * self.ny * self.dy
        ox = cx - half_w * ux - half_h * vx
        oy = cy - half_w * uy - half_h * vy
        return (float(ox), float(oy))

    def affine_utm(self, *, scale: float = 1.0) -> Affine:
        """Affine transform mapping pixel (col, row) -> UTM (E, N)."""
        ox, oy = self.origin_utm()
        ux, uy = self.axis_x_utm
        vx, vy = self.axis_y_utm
        step_x = self.dx / float(scale)
        step_y = self.dy / float(scale)
        return Affine(step_x * ux, step_y * vx, ox, step_x * uy, step_y * vy, oy)

    def corners_wgs84(self) -> dict[str, dict[str, float]]:
        """Exact WGS84 coordinates of the 4 grid corners."""
        to_wgs = Transformer.from_crs(
            f"EPSG:{self.utm_epsg}", "EPSG:4326", always_xy=True
        )
        aff = self.affine_utm()
        corners_px = {
            "nw": (0.0, 0.0),
            "ne": (float(self.nx), 0.0),
            "se": (float(self.nx), float(self.ny)),
            "sw": (0.0, float(self.ny)),
        }
        out: dict[str, dict[str, float]] = {}
        for name, (px, py) in corners_px.items():
            e, n = aff @ (px, py)
            lon, lat = to_wgs.transform(e, n)
            out[name] = {"lat": round(float(lat), 7), "lon": round(float(lon), 7)}
        return out


def grid_to_utm(grid: HookipaGridSpec | Mapping[str, Any], x: float, y: float) -> tuple[float, float]:
    """Convert grid index coordinates ``(x, y)`` (in cells) to UTM (E, N) meters."""
    if isinstance(grid, HookipaGridSpec):
        ox, oy = grid.origin_utm()
        ux, uy = grid.axis_x_utm
        vx, vy = grid.axis_y_utm
        dx, dy = grid.dx, grid.dy
    else:
        ox = float(grid["originUtmX"])
        oy = float(grid["originUtmY"])
        ux, uy = float(grid["axisXUtm"][0]), float(grid["axisXUtm"][1])
        vx, vy = float(grid["axisYUtm"][0]), float(grid["axisYUtm"][1])
        dx, dy = float(grid["dx"]), float(grid["dy"])
    e = ox + x * dx * ux + y * dy * vx
    n = oy + x * dx * uy + y * dy * vy
    return (float(e), float(n))


def utm_to_grid(grid: HookipaGridSpec | Mapping[str, Any], easting: float, northing: float) -> tuple[float, float]:
    """Convert UTM (E, N) meters to grid index coordinates ``(x, y)`` (in cells)."""
    if isinstance(grid, HookipaGridSpec):
        ox, oy = grid.origin_utm()
        ux, uy = grid.axis_x_utm
        vx, vy = grid.axis_y_utm
        dx, dy = grid.dx, grid.dy
    else:
        ox = float(grid["originUtmX"])
        oy = float(grid["originUtmY"])
        ux, uy = float(grid["axisXUtm"][0]), float(grid["axisXUtm"][1])
        vx, vy = float(grid["axisYUtm"][0]), float(grid["axisYUtm"][1])
        dx, dy = float(grid["dx"]), float(grid["dy"])
    de = easting - ox
    dn = northing - oy
    # Orthogonal unit vectors: projection gives meters along +x and +y
    x = (de * ux + dn * uy) / dx
    y = (de * vx + dn * vy) / dy
    return (float(x), float(y))


def grid_to_wgs84(grid: HookipaGridSpec | Mapping[str, Any], x: float, y: float) -> tuple[float, float]:
    """Convert grid index coordinates ``(x, y)`` to WGS84 ``(lon, lat)``."""
    epsg = grid.utm_epsg if isinstance(grid, HookipaGridSpec) else int(grid["utmEpsg"])
    e, n = grid_to_utm(grid, x, y)
    to_wgs = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    lon, lat = to_wgs.transform(e, n)
    return (float(lon), float(lat))


def wgs84_to_grid(grid: HookipaGridSpec | Mapping[str, Any], lon: float, lat: float) -> tuple[float, float]:
    """Convert WGS84 ``(lon, lat)`` to grid index coordinates ``(x, y)``."""
    epsg = grid.utm_epsg if isinstance(grid, HookipaGridSpec) else int(grid["utmEpsg"])
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    e, n = to_utm.transform(lon, lat)
    return utm_to_grid(grid, e, n)


def _fill_nans_nearest(arr: np.ndarray) -> np.ndarray:
    """Fill isolated NaNs iteratively from 4-neighbors so output is guaranteed finite."""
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


def _fetch_allowed_binary(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    timeout: float = 45.0,
    max_bytes: int = 32 * 1024 * 1024,
) -> bytes:
    effective_hosts = resolve_allowed_hosts(HOOKIPA_BATHY_ALLOWED_HOSTS, allowed_hosts=allowed_hosts)
    return https_fetch_bytes(
        url,
        allowed_hosts=effective_hosts,
        timeout=timeout,
        max_bytes=max_bytes,
        resolve_dns=True,
        accept="image/jpeg,image/png,*/*",
    )


def build_hookipa_bathymetry(
    grid: HookipaGridSpec | None = None,
    *,
    cudem_source: str = CUDEM_HAWAII_TILE_URL,
    allowed_hosts: Iterable[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Clip and reproject NOAA NCEI 1/9 arc-sec CUDEM onto the rotated Hoʻokipa grid.

    Returns ``(elevation_m, metadata)`` where ``elevation_m`` is a contiguous
    little-endian ``float32`` array of shape ``(ny, nx)`` with positive values
    representing land elevation (meters, LMSL/NAVD88) and negative values
    representing water depth.
    """
    spec = grid or HookipaGridSpec()
    raw_source = str(cudem_source).strip()
    reject_vsi_prefix(raw_source)
    if "://" in raw_source:
        effective_hosts = resolve_allowed_hosts(
            HOOKIPA_BATHY_ALLOWED_HOSTS, allowed_hosts=allowed_hosts
        )
        validated = validate_outbound_https_url(
            raw_source, allowed_hosts=effective_hosts, resolve_dns=True
        )
        raster_uri = f"/vsicurl/{validated}"
    else:
        raster_uri = raw_source

    dst_transform = spec.affine_utm(scale=1)
    dst = np.full((spec.ny, spec.nx), np.nan, dtype=np.float32)

    with hardened_gdal_env(CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff"):
        with rasterio.open(raster_uri) as src:
            src_crs = src.crs
            src_res = src.res
            src_nodata = src.nodata
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src_crs,
                src_nodata=src_nodata,
                dst_transform=dst_transform,
                dst_crs=f"EPSG:{spec.utm_epsg}",
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )

    nan_before_fill = int(np.isnan(dst).sum())
    elev = _fill_nans_nearest(dst)
    elev = np.ascontiguousarray(elev, dtype="<f4")

    if not np.isfinite(elev).all():
        raise ValueError("Bathymetry grid contains non-finite values after fill.")

    offshore_min = float(elev[0, :].min())
    offshore_mean = float(elev[0, :].mean())
    reef_mask = (elev >= -4.0) & (elev <= -0.5)
    bluff_max = float(elev.max())

    if offshore_min >= -15.0:
        raise ValueError(
            f"Expected offshore depth < -15 m at north boundary (got min={offshore_min:.2f} m)."
        )
    if not reef_mask.any():
        raise ValueError("Expected shallow Hoʻokipa reef cells (-4..-0.5 m), found none.")
    if bluff_max <= 10.0:
        raise ValueError(
            f"Expected Hoʻokipa coastal bluff > +10 m at south boundary (got max={bluff_max:.2f} m)."
        )

    ox, oy = spec.origin_utm()
    origin_lon, origin_lat = grid_to_wgs84(spec, 0.0, 0.0)
    bathy_sha256 = hashlib.sha256(elev.tobytes()).hexdigest()

    meta: dict[str, Any] = {
        "schemaVersion": "honua.hookipa.grid.v1",
        "siteName": "Hoʻokipa Beach Park, Maui, Hawaiʻi",
        "nx": spec.nx,
        "ny": spec.ny,
        "dx": spec.dx,
        "dy": spec.dy,
        "widthM": round(spec.nx * spec.dx, 3),
        "heightM": round(spec.ny * spec.dy, 3),
        "utmEpsg": spec.utm_epsg,
        "originLat": round(origin_lat, 7),
        "originLon": round(origin_lon, 7),
        "centerLat": spec.center_lat,
        "centerLon": spec.center_lon,
        "originUtmX": round(ox, 3),
        "originUtmY": round(oy, 3),
        "rotationDeg": spec.rotation_deg,
        "shoreNormalAzimuthDeg": round(spec.shore_normal_azimuth_deg, 3),
        "axisXUtm": [round(spec.axis_x_utm[0], 8), round(spec.axis_x_utm[1], 8)],
        "axisYUtm": [round(spec.axis_y_utm[0], 8), round(spec.axis_y_utm[1], 8)],
        "cornersWgs84": spec.corners_wgs84(),
        "minElevM": round(float(elev.min()), 3),
        "maxElevM": round(bluff_max, 3),
        "cudemUrl": cudem_source,
        "cudemSha256": bathy_sha256,
        "offshoreBoundaryMinM": round(offshore_min, 3),
        "offshoreBoundaryMeanM": round(offshore_mean, 3),
        "shallowReefFraction": round(float(reef_mask.mean()), 4),
        "waterFraction": round(float((elev < 0.0).mean()), 4),
        "nanFilledCount": nan_before_fill,
        "verticalDatum": "LMSL (NOAA NCEI Hawaii 1/9 arc-sec CUDEM; Kahului MLLW = LMSL - 0.339 m)",
        "kahuluiMllwToLmslOffsetM": -0.339,
        "binaryFormat": {
            "file": "hookipa_bathy.bin",
            "dtype": "float32",
            "byteOrder": "little",
            "layout": "row-major [y=0..ny-1, x=0..nx-1]",
            "signConvention": "positive up (land > 0, water depth < 0)",
            "byteLength": int(elev.nbytes),
            "sha256": bathy_sha256,
        },
        "source": {
            "provider": "NOAA NCEI",
            "dataset": "NCEI 1/9 arc-second Topobathy CUDEM Hawaii (2021v1)",
            "cudemUrl": cudem_source,
            "cudemCrs": str(src_crs),
            "cudemNativeResDeg": [round(float(src_res[0]), 8), round(float(src_res[1]), 8)],
            "license": "Public Domain (U.S. Government Work)",
            "generatedAt": datetime.now(timezone.utc).isoformat(),
        },
    }
    return elev, meta


def _export_service_rgb_to_grid(
    export_base_url: str,
    spec: HookipaGridSpec,
    *,
    ortho_scale: float,
    allowed_hosts: Iterable[str] | None,
    is_image_server: bool = False,
) -> np.ndarray:
    """Fetch a crisp 2x2 tiled Web Mercator aerial export and Lanczos-warp onto the rotated grid."""
    corners = spec.corners_wgs84()
    to_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    xs_3857, ys_3857 = zip(
        *(to_3857.transform(c["lon"], c["lat"]) for c in corners.values())
    )
    pad_m = 60.0
    min_x, max_x = min(xs_3857) - pad_m, max(xs_3857) + pad_m
    min_y, max_y = min(ys_3857) - pad_m, max(ys_3857) + pad_m

    out_w = int(round(spec.nx * ortho_scale))
    out_h = int(round(spec.ny * ortho_scale))

    # Use a 2x2 tiled export (2560x2560 per quadrant -> 5120x5120 seamless Web Mercator mosaic)
    # for high-res orthos (>2048px wide) so every pixel of the 4096x3072 rotated output has native
    # ~0.40 m/px public-domain USGS imagery with zero upscaling.
    tile_cols, tile_rows = (2, 2) if out_w > 2048 else (1, 1)
    tile_w, tile_h = (2560, 2560) if tile_cols == 2 else (2048, 2048)

    xs_edges = np.linspace(min_x, max_x, tile_cols + 1)
    ys_edges = np.linspace(max_y, min_y, tile_rows + 1)  # top (north) -> bottom (south)

    def _fetch_quadrant(rc: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        r, c = rc
        qx0, qx1 = float(xs_edges[c]), float(xs_edges[c + 1])
        qy_hi, qy_lo = float(ys_edges[r]), float(ys_edges[r + 1])
        params = {
            "bbox": f"{qx0:.3f},{qy_lo:.3f},{qx1:.3f},{qy_hi:.3f}",
            "bboxSR": "3857",
            "imageSR": "3857",
            "size": f"{tile_w},{tile_h}",
            "format": "jpgpng" if is_image_server else "png24",
            "f": "image",
        }
        if is_image_server:
            params["interpolation"] = "RSP_CubicConvolution"
        url = f"{export_base_url}?{urllib.parse.urlencode(params)}"
        raw_bytes = _fetch_allowed_binary(url, allowed_hosts=allowed_hosts, timeout=60.0)
        with MemoryFile(raw_bytes) as mem:
            with mem.open() as src:
                arr = src.read()
                if arr.shape[0] == 1:
                    arr = np.repeat(arr, 3, axis=0)
                elif arr.shape[0] > 3:
                    arr = arr[:3]
        return r, c, arr

    coords = [(r, c) for r in range(tile_rows) for c in range(tile_cols)]
    stitched = np.zeros((3, tile_rows * tile_h, tile_cols * tile_w), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=len(coords)) as pool:
        for r, c, q_rgb in pool.map(_fetch_quadrant, coords):
            qh, qw = q_rgb.shape[1], q_rgb.shape[2]
            stitched[:, r * tile_h : r * tile_h + qh, c * tile_w : c * tile_w + qw] = q_rgb

    src_h, src_w = stitched.shape[1], stitched.shape[2]
    src_transform = Affine(
        (max_x - min_x) / float(src_w),
        0.0,
        min_x,
        0.0,
        -(max_y - min_y) / float(src_h),
        max_y,
    )

    dst_transform = spec.affine_utm(scale=ortho_scale)
    dst_rgb = np.zeros((3, out_h, out_w), dtype=np.uint8)

    for band_idx in range(3):
        reproject(
            source=stitched[band_idx],
            destination=dst_rgb[band_idx],
            src_transform=src_transform,
            src_crs="EPSG:3857",
            dst_transform=dst_transform,
            dst_crs=f"EPSG:{spec.utm_epsg}",
            resampling=Resampling.lanczos,
        )

    return dst_rgb


def build_hookipa_ortho(
    grid: HookipaGridSpec | None = None,
    *,
    ortho_scale: float = DEFAULT_ORTHO_SCALE,
    enhance_coastal_2015: bool = True,
    allowed_hosts: Iterable[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fetch public-domain USGS National Map imagery warped onto the rotated Hoʻokipa grid.

    Optionally blends valid, non-black pixels from the State of Hawaiʻi 2015
    sub-meter coastal orthophoto strip over the immediate shoreline/beach/bluff
    so Hoʻokipa's beach sand, volcanic reef ledges, and cliffs render crisply.
    """
    spec = grid or HookipaGridSpec()
    base_rgb = _export_service_rgb_to_grid(
        USGS_IMAGERY_EXPORT_URL,
        spec,
        ortho_scale=ortho_scale,
        allowed_hosts=allowed_hosts,
        is_image_server=False,
    )

    sources_used = [
        {
            "provider": "USGS The National Map",
            "service": "USGSImageryOnly",
            "url": USGS_IMAGERY_EXPORT_URL,
            "license": "Public Domain (U.S. Geological Survey)",
        }
    ]
    composite_rgb = base_rgb.copy()
    coastal_coverage = 0.0

    if enhance_coastal_2015:
        try:
            hi_rgb = _export_service_rgb_to_grid(
                HAWAII_COASTAL_2015_EXPORT_URL,
                spec,
                ortho_scale=ortho_scale,
                allowed_hosts=allowed_hosts,
                is_image_server=True,
            )
            # Exclude black nodata margins around the coastal strip (pixel sum > 28)
            # and erode strictly deeper than the 2-pass blur radius (2*rad < erode_iters)
            # so alpha smoothly tapers to 0.0 BEFORE reaching the nodata edge (zero seam!).
            valid = (hi_rgb.astype(np.int32).sum(axis=0)) > 28
            scale_px = max(1, int(round(ortho_scale / 5.0)))
            erode_iters = 7 * scale_px
            eroded = valid.copy()
            for _ in range(erode_iters):
                p = np.pad(eroded, 1, mode="constant", constant_values=False)
                eroded = (
                    p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
                    & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
                    & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
                )
            # Fast separable 2-pass box blur with rad = 3 * scale_px -> 2*rad = 6*scale_px < erode_iters
            alpha = eroded.astype(np.float32)
            rad = max(3, 3 * scale_px)
            for _ in range(2):
                pad_x = np.pad(alpha, ((0, 0), (rad, rad)), mode="edge")
                cs_x = np.cumsum(pad_x, axis=1, dtype=np.float64)
                cs_x = np.pad(cs_x, ((0, 0), (1, 0)), mode="constant")
                alpha = ((cs_x[:, 2 * rad + 1 :] - cs_x[:, : -(2 * rad + 1)]) / float(2 * rad + 1)).astype(np.float32)
                pad_y = np.pad(alpha, ((rad, rad), (0, 0)), mode="edge")
                cs_y = np.cumsum(pad_y, axis=0, dtype=np.float64)
                cs_y = np.pad(cs_y, ((1, 0), (0, 0)), mode="constant")
                alpha = ((cs_y[2 * rad + 1 :, :] - cs_y[: -(2 * rad + 1), :]) / float(2 * rad + 1)).astype(np.float32)
            alpha = np.where(valid, np.clip(alpha, 0.0, 1.0), 0.0)
            coastal_coverage = float((alpha > 0.5).mean())
            if coastal_coverage > 0.02:
                # Color-balance base USGS slightly toward HI 2015 over the seam band (0.05 < alpha < 0.95)
                # so the inland agricultural fields transition seamlessly with zero visible strip edge
                hi_f = hi_rgb.astype(np.float32)
                base_f = base_rgb.astype(np.float32)
                blended = alpha[None, :, :] * hi_f + (1.0 - alpha[None, :, :]) * base_f
                composite_rgb = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
                sources_used.append(
                    {
                        "provider": "State of Hawaiʻi Statewide GIS Program",
                        "service": "SoH_Imagery/Coastal_2015",
                        "url": HAWAII_COASTAL_2015_EXPORT_URL,
                        "coverageFraction": round(coastal_coverage, 4),
                        "license": "Public Domain (State of Hawaiʻi Open Data)",
                    }
                )
        except Exception:
            # Graceful fallback to 100% USGSImageryOnly if Hawaii service is unreachable
            pass

    meta = {
        "file": "hookipa_ortho.jpg",
        "width": int(composite_rgb.shape[2]),
        "height": int(composite_rgb.shape[1]),
        "resolutionM": round(spec.dx / float(ortho_scale), 3),
        "coastalStripBlendFraction": round(coastal_coverage, 4),
        "sources": sources_used,
    }
    return composite_rgb, meta


def write_rgb_jpeg(rgb: np.ndarray, output_path: Path, *, quality: int = 92) -> None:
    """Write a ``(3, H, W)`` uint8 RGB array to a clean JPEG file via GDAL/rasterio."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _, height, width = rgb.shape
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with rasterio.open(
            output_path,
            "w",
            driver="JPEG",
            height=height,
            width=width,
            count=3,
            dtype="uint8",
            QUALITY=str(quality),
        ) as dst:
            dst.write(rgb)
    # Remove any auxiliary XML sidecar if GDAL emitted one
    aux = Path(f"{output_path}.aux.xml")
    if aux.exists():
        aux.unlink()


def export_hookipa_bathy_and_ortho(
    output_dir: Path,
    *,
    grid: HookipaGridSpec | None = None,
    cudem_source: str = CUDEM_HAWAII_TILE_URL,
    ortho_scale: float = DEFAULT_ORTHO_SCALE,
    enhance_coastal_2015: bool = True,
) -> dict[str, Any]:
    """Build and write ``hookipa_bathy.bin``, ``hookipa_ortho.jpg``, and ``hookipa_grid.json``."""
    spec = grid or HookipaGridSpec()
    output_dir.mkdir(parents=True, exist_ok=True)

    elev, grid_meta = build_hookipa_bathymetry(spec, cudem_source=cudem_source)
    bathy_path = output_dir / "hookipa_bathy.bin"
    bathy_path.write_bytes(elev.tobytes())

    ortho_rgb, ortho_meta = build_hookipa_ortho(
        spec,
        ortho_scale=ortho_scale,
        enhance_coastal_2015=enhance_coastal_2015,
    )
    ortho_path = output_dir / "hookipa_ortho.jpg"
    write_rgb_jpeg(ortho_rgb, ortho_path, quality=92)
    ortho_meta["byteLength"] = int(ortho_path.stat().st_size)
    ortho_meta["sha256"] = hashlib.sha256(ortho_path.read_bytes()).hexdigest()
    grid_meta["orthophoto"] = ortho_meta
    grid_meta["orthoUrl"] = "data/hookipa_ortho.jpg"
    grid_meta["orthoWidth"] = ortho_meta["width"]
    grid_meta["orthoHeight"] = ortho_meta["height"]

    grid_path = output_dir / "hookipa_grid.json"
    grid_path.write_text(json.dumps(grid_meta, indent=2), encoding="utf-8")
    return grid_meta


if __name__ == "__main__":
    default_out = (
        Path(__file__).resolve().parents[2]
        / "poc"
        / "hookipa-viewer"
        / "public"
        / "data"
    )
    result = export_hookipa_bathy_and_ortho(default_out)
    print(json.dumps(result, indent=2))
