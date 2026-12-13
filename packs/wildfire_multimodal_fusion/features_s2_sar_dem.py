"""Aligned 10 m Sentinel-2 (spectral + Clay v1.5), Sentinel-1 C-band SAR, and USGS 3DEP DEM features.

Extracts both:
  1. Per-structure aligned 10 m features for all CAL FIRE DINS points:
     - Sentinel-2: `dNBR`, `RdNBR`, `RBR`, `dNDVI`, `dNDMI`, `dSWIR2`, `pre_ndvi`,
       `post_ndvi`, `scl_cloud_frac`, plus 10 m 10-band Clay v1.5 (`emb_s2_pre`,
       `emb_s2_post`, `clay_s2_cos_dist`).
     - Sentinel-1 C-band SAR: `dVH_dB`, `dVV_dB`, `dVH_VV_ratio`, `dRVI`, `pre_vh_db`.
     - USGS 3DEP DEM: `elevation_m`, `slope_deg`, `aspect_sin`, `aspect_cos`, `tpi_90m`.
  2. Full-footprint 10 m raster arrays on a canonical `EPSG:32610` (UTM 10N) grid so
     the fusion pack can emit `czu_fused_burn_severity.tif` and compute landscape
     perimeter IoU/F1 against the official CZU perimeter & USGS MTBS.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds

from ..common.clay_multisensor import (
    DEFAULT_SUBPATCH_CROP_SIZE,
    DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
    S2_PHYSICAL_GSD_M,
    TokenPoolingMode,
    apply_spatial_shift_placebo,
    compute_subpixel_grid_coords,
    cosine_distance_rows,
    extract_subpatch_crops,
    harmonize_s2_boa_reflectance,
    resolve_token_pooling_mode,
)
from ..common.netguard import hardened_gdal_env
from .features_naip_clay import (
    CLAY_CHIP_SIZE,
    CLAY_EMBEDDING_DIM,
    MultiSensorClayEncoder,
    PlanetaryComputerSigner,
    encode_clay_location,
    encode_clay_time,
)

# Canonical 10-band Sentinel-2 L2A order matching `geonemo.packs.clay.profile.BANDS`
S2_10BAND_NAMES = (
    "blue",
    "green",
    "red",
    "rededge1",
    "rededge2",
    "rededge3",
    "nir",
    "nir08",
    "swir16",
    "swir22",
)
S2_BAND_ALIASES: dict[str, tuple[str, ...]] = {
    "blue": ("blue", "B02"),
    "green": ("green", "B03"),
    "red": ("red", "B04"),
    "rededge1": ("rededge1", "B05"),
    "rededge2": ("rededge2", "B06"),
    "rededge3": ("rededge3", "B07"),
    "nir": ("nir", "B08"),
    "nir08": ("nir08", "B8A"),
    "swir16": ("swir16", "B11"),
    "swir22": ("swir22", "B12"),
    "scl": ("scl", "SCL"),
}
SCL_CLOUD_CLASSES = (3, 8, 9, 10)  # cloud shadow, medium/high prob cloud, cirrus
SCL_INVALID_CLASSES = (0, 1, 3, 6, 8, 9, 10)  # nodata, saturated, shadow, water, cloud, cirrus


@dataclass(frozen=True)
class CanonicalGrid:
    """Canonical 10 m UTM Zone 10N (`EPSG:32610`) raster grid over the CZU AOI."""

    crs: str
    transform: Affine
    width: int
    height: int
    res_m: float
    bounds_wgs84: tuple[float, float, float, float]


@dataclass
class S2SarDemFeatures:
    """Per-structure and full-footprint aligned 10 m features."""

    grid: CanonicalGrid
    # Per-structure (N,) arrays
    dnbr: np.ndarray
    rdnbr: np.ndarray
    rbr: np.ndarray
    dndvi: np.ndarray
    dndmi: np.ndarray
    dswir2: np.ndarray
    pre_ndvi: np.ndarray
    post_ndvi: np.ndarray
    scl_cloud_frac: np.ndarray
    clay_s2_cos_dist: np.ndarray
    emb_s2_pre: np.ndarray  # (N, 1024) float32
    emb_s2_post: np.ndarray  # (N, 1024) float32
    dvh_db: np.ndarray
    dvv_db: np.ndarray
    dvh_vv_ratio: np.ndarray
    drvi: np.ndarray
    pre_vh_db: np.ndarray
    clay_s1_cos_dist: np.ndarray
    elevation_m: np.ndarray
    slope_deg: np.ndarray
    aspect_sin: np.ndarray
    aspect_cos: np.ndarray
    tpi_90m: np.ndarray
    # Optional April-2020 2 m USGS 3DEP LiDAR HAG & LANDFIRE LF2016 canopy/fuel structure
    lidar_hag_m: np.ndarray
    lidar_hag_ring_m: np.ndarray
    lidar_hag_valid: np.ndarray
    lf_cc: np.ndarray
    lf_cbd: np.ndarray
    lf_ch: np.ndarray
    lf_fbfm40: np.ndarray
    # Full-footprint (H, W) float32 grids for raster output & perimeter IoU
    grid_dnbr: np.ndarray
    grid_rdnbr: np.ndarray
    grid_rbr: np.ndarray
    grid_dndvi: np.ndarray
    grid_dndmi: np.ndarray
    grid_clay_s2_cos_dist: np.ndarray
    grid_dvh_db: np.ndarray
    grid_drvi: np.ndarray
    grid_pre_ndvi: np.ndarray
    grid_pre_vh_db: np.ndarray
    grid_valid_mask: np.ndarray  # (H, W) bool
    # Optional 4x sub-patch GeoNeMo metadata & focal/contrastive cosine distances
    s2_subpatch_config: dict[str, Any] | None = None
    clay_s2_ctr1_cos_dist: np.ndarray | None = None
    clay_s2_ctr1_minus_ring_cos_dist: np.ndarray | None = None


def build_canonical_grid(
    bounds_wgs84: tuple[float, float, float, float],
    *,
    res_m: float = 10.0,
    crs: str = "EPSG:32610",
) -> CanonicalGrid:
    """Construct a crisp `res_m`-aligned UTM grid covering `bounds_wgs84`."""
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", crs, *bounds_wgs84)
    minx = math.floor(minx / res_m) * res_m
    miny = math.floor(miny / res_m) * res_m
    maxx = math.ceil(maxx / res_m) * res_m
    maxy = math.ceil(maxy / res_m) * res_m
    width = max(16, int(round((maxx - minx) / res_m)))
    height = max(16, int(round((maxy - miny) / res_m)))
    transform = Affine(res_m, 0.0, minx, 0.0, -res_m, maxy)
    return CanonicalGrid(
        crs=crs,
        transform=transform,
        width=width,
        height=height,
        res_m=float(res_m),
        bounds_wgs84=tuple(map(float, bounds_wgs84)),  # type: ignore[arg-type]
    )


def _sample_grid_window_mean(
    grid_2d: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    radius: int = 1,
    default: float = 0.0,
) -> np.ndarray:
    """Sample `(2*radius+1) x (2*radius+1)` mean around each `(row, col)` (ignoring NaNs)."""
    h, w = grid_2d.shape
    n = len(rows)
    out = np.full(n, default, dtype=np.float32)
    for i in range(n):
        r = int(rows[i])
        c = int(cols[i])
        if r < 0 or r >= h or c < 0 or c >= w:
            continue
        r0 = max(0, r - radius)
        r1 = min(h, r + radius + 1)
        c0 = max(0, c - radius)
        c1 = min(w, c + radius + 1)
        patch = grid_2d[r0:r1, c0:c1]
        finite = np.isfinite(patch)
        if np.any(finite):
            out[i] = float(np.mean(patch[finite]))
    return out


def compute_terrain_derivatives(
    elev: np.ndarray,
    *,
    res_m: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Horn 3x3 slope (deg), aspect sin/cos, and 90m TPI from a 10 m DEM."""
    z = np.nan_to_num(elev.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    padded = np.pad(z, ((1, 1), (1, 1)), mode="edge")
    a = padded[:-2, :-2]
    b = padded[:-2, 1:-1]
    c = padded[:-2, 2:]
    d = padded[1:-1, :-2]
    f = padded[1:-1, 2:]
    g = padded[2:, :-2]
    h = padded[2:, 1:-1]
    i = padded[2:, 2:]

    dz_dx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * res_m)
    dz_dy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) / (8.0 * res_m)

    slope_rad = np.arctan(np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy))
    slope_deg = np.degrees(slope_rad).astype(np.float32)

    # Geographic aspect: 0=North, pi/2=East, pi=South, 3pi/2=West
    aspect_rad = np.arctan2(dz_dx, -dz_dy)
    flat = (dz_dx * dz_dx + dz_dy * dz_dy) < 1e-12
    aspect_sin = np.where(flat, 0.0, np.sin(aspect_rad)).astype(np.float32)
    aspect_cos = np.where(flat, 0.0, np.cos(aspect_rad)).astype(np.float32)

    # 90 m Topographic Position Index via separable box filter (radius = max(1, round(45/res_m)))
    rad = max(1, int(round(45.0 / res_m)))
    win = 2 * rad + 1
    # Fast exact O(HW) box blur using integral-image / cumsum
    pz = np.pad(z, ((rad, rad), (rad, rad)), mode="edge")
    cs = np.cumsum(pz, axis=0)
    cs = np.vstack([np.zeros((1, cs.shape[1]), dtype=np.float64), cs])
    v_sum = cs[win:, :] - cs[:-win, :]
    cs2 = np.cumsum(v_sum, axis=1)
    cs2 = np.hstack([np.zeros((cs2.shape[0], 1), dtype=np.float64), cs2])
    mean_90m = (cs2[:, win:] - cs2[:, :-win]) / float(win * win)
    tpi_90m = (z - mean_90m).astype(np.float32)

    return slope_deg, aspect_sin, aspect_cos, tpi_90m


def compute_s2_spectral_indices(
    pre_10: np.ndarray,
    post_10: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute Sentinel-2 burn & canopy indices from (10, H, W) BOA reflectance in [0, 1.5].

    Band indices: 0=blue, 1=green, 2=red, 6=nir, 8=swir16, 9=swir22.
    """
    pre_red, pre_nir, pre_swir1, pre_swir2 = pre_10[2], pre_10[6], pre_10[8], pre_10[9]
    post_red, post_nir, post_swir1, post_swir2 = post_10[2], post_10[6], post_10[8], post_10[9]

    def _safe_norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        denom = a + b
        return np.divide(
            a - b,
            denom,
            out=np.zeros_like(a, dtype=np.float32),
            where=np.abs(denom) > 1e-5,
        )

    pre_nbr = _safe_norm_diff(pre_nir, pre_swir2)
    post_nbr = _safe_norm_diff(post_nir, post_swir2)
    dnbr = (pre_nbr - post_nbr).astype(np.float32)

    # Miller & Thode (2007) RdNBR (clamped for stability on low-vegetation pixels)
    rdnbr_denom = np.sqrt(np.maximum(np.abs(pre_nbr), 0.01))
    rdnbr = np.clip(dnbr / rdnbr_denom, -4.0, 4.0).astype(np.float32)

    # Parks et al. (2014) Relativized Burn Ratio (RBR)
    rbr = np.clip(dnbr / np.maximum(pre_nbr + 1.001, 0.05), -2.5, 2.5).astype(np.float32)

    pre_ndvi = _safe_norm_diff(pre_nir, pre_red)
    post_ndvi = _safe_norm_diff(post_nir, post_red)
    dndvi = (pre_ndvi - post_ndvi).astype(np.float32)

    pre_ndmi = _safe_norm_diff(pre_nir, pre_swir1)
    post_ndmi = _safe_norm_diff(post_nir, post_swir1)
    dndmi = (pre_ndmi - post_ndmi).astype(np.float32)

    dswir2 = (post_swir2 - pre_swir2).astype(np.float32)

    return {
        "dnbr": dnbr,
        "rdnbr": rdnbr,
        "rbr": rbr,
        "dndvi": dndvi,
        "dndmi": dndmi,
        "dswir2": dswir2,
        "pre_ndvi": pre_ndvi,
        "post_ndvi": post_ndvi,
    }


def sar_to_db_and_linear(arr: np.ndarray, *, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert Sentinel-1 GRD (uint16 amplitude DN), RTC (linear power), or dB to (dB, linear)."""
    x = arr.astype(np.float32)
    vals = x[valid_mask & np.isfinite(x)]
    if vals.size == 0:
        zeros = np.zeros_like(x, dtype=np.float32)
        return zeros, np.full_like(x, 1e-4, dtype=np.float32)

    med = float(np.median(vals))
    if med < 0.0:
        # Already in dB (e.g. -25 to 0 dB)
        db = np.clip(x, -40.0, 10.0)
        lin = np.power(10.0, db / 10.0).astype(np.float32)
    elif med > 5.0:
        # Sentinel-1 GRD uint16 amplitude DN -> power ~ DN^2; nominal GRD cal offset -65 dB
        safe = np.maximum(x, 1.0)
        db = (20.0 * np.log10(safe) - 65.0).astype(np.float32)
        db = np.clip(db, -40.0, 10.0)
        lin = np.power(10.0, db / 10.0).astype(np.float32)
    else:
        # Sentinel-1 RTC linear gamma0 backscatter power
        lin = np.maximum(x, 1e-6).astype(np.float32)
        db = np.clip(10.0 * np.log10(lin), -40.0, 10.0).astype(np.float32)

    db = np.where(valid_mask, db, np.nan).astype(np.float32)
    lin = np.where(valid_mask, lin, np.nan).astype(np.float32)
    return db, lin


def compute_sar_change_grids(
    pre_vv: np.ndarray,
    pre_vh: np.ndarray,
    post_vv: np.ndarray,
    post_vh: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute orbit-matched Sentinel-1 C-band SAR change grids."""
    pre_v = np.isfinite(pre_vv) & np.isfinite(pre_vh) & (pre_vv != 0) & (pre_vh != 0)
    post_v = np.isfinite(post_vv) & np.isfinite(post_vh) & (post_vv != 0) & (post_vh != 0)
    both_v = pre_v & post_v

    pre_vv_db, pre_vv_lin = sar_to_db_and_linear(pre_vv, valid_mask=pre_v)
    pre_vh_db, pre_vh_lin = sar_to_db_and_linear(pre_vh, valid_mask=pre_v)
    post_vv_db, post_vv_lin = sar_to_db_and_linear(post_vv, valid_mask=post_v)
    post_vh_db, post_vh_lin = sar_to_db_and_linear(post_vh, valid_mask=post_v)

    dvh_db = np.where(both_v, post_vh_db - pre_vh_db, 0.0).astype(np.float32)
    dvv_db = np.where(both_v, post_vv_db - pre_vv_db, 0.0).astype(np.float32)
    dvh_vv_ratio = np.where(
        both_v,
        (post_vh_db - post_vv_db) - (pre_vh_db - pre_vv_db),
        0.0,
    ).astype(np.float32)

    pre_rvi = np.divide(
        4.0 * pre_vh_lin,
        pre_vv_lin + pre_vh_lin,
        out=np.zeros_like(pre_vh_lin, dtype=np.float32),
        where=both_v & ((pre_vv_lin + pre_vh_lin) > 1e-6),
    )
    post_rvi = np.divide(
        4.0 * post_vh_lin,
        post_vv_lin + post_vh_lin,
        out=np.zeros_like(post_vh_lin, dtype=np.float32),
        where=both_v & ((post_vv_lin + post_vh_lin) > 1e-6),
    )
    drvi = np.where(both_v, pre_rvi - post_rvi, 0.0).astype(np.float32)
    pre_vh_out = np.where(pre_v, pre_vh_db, -18.0).astype(np.float32)

    return {
        "dvh_db": dvh_db,
        "dvv_db": dvv_db,
        "dvh_vv_ratio": dvh_vv_ratio,
        "drvi": drvi,
        "pre_vh_db": pre_vh_out,
        "pre_vv_db": np.where(pre_v, pre_vv_db, -12.0).astype(np.float32),
        "post_vv_db": np.where(post_v, post_vv_db, -12.0).astype(np.float32),
        "post_vh_db": np.where(post_v, post_vh_db, -18.0).astype(np.float32),
    }


def _mosaic_band_to_grid(
    items: list[dict[str, Any]],
    band_keys: tuple[str, ...],
    grid: CanonicalGrid,
    *,
    signer: PlanetaryComputerSigner | None,
    collection: str,
    resampling: Resampling = Resampling.bilinear,
    dtype: Any = np.float32,
    nodata_val: float = 0.0,
    scale_factor: float = 1.0,
    offset: float = 0.0,
    harmonize_s2_boa: bool = False,
) -> np.ndarray:
    """Warp & composite one band across 1+ STAC items onto `grid`."""
    out = np.full((grid.height, grid.width), nodata_val, dtype=dtype)
    filled = np.zeros((grid.height, grid.width), dtype=bool)

    with hardened_gdal_env():
        for item in items:
            assets = item.get("assets", {})
            href: str | None = None
            item_scale = scale_factor
            item_offset = offset
            for k in band_keys:
                if k in assets:
                    val = assets[k]
                    if isinstance(val, str):
                        href = val
                    elif isinstance(val, dict) and "href" in val:
                        href = str(val["href"])
                        rb = val.get("raster:bands")
                        if isinstance(rb, list) and rb and isinstance(rb[0], dict):
                            item_scale = float(rb[0].get("scale", scale_factor))
                            item_offset = float(rb[0].get("offset", offset))
                    break
            if not href:
                continue

            signed = signer.sign_url(href, collection) if signer is not None else href
            tmp = np.full((grid.height, grid.width), nodata_val, dtype=dtype)
            with rasterio.open(signed) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tmp,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata if src.nodata is not None else 0,
                    dst_transform=grid.transform,
                    dst_crs=grid.crs,
                    dst_nodata=nodata_val,
                    resampling=resampling,
                )
            has_val = np.isfinite(tmp) & (tmp != nodata_val)
            write_mask = (~filled) & has_val
            if np.any(write_mask):
                if harmonize_s2_boa and dtype == np.float32:
                    # Harmonize ESA PB >= 04.00 -1000 BOA offset in DN space without double-subtracting.
                    harm = harmonize_s2_boa_reflectance(
                        tmp,
                        stac_item=item,
                        scale="dn_10000",
                        nodata_value=float(nodata_val),
                    )
                    assert isinstance(harm, np.ndarray)
                    out[write_mask] = harm[write_mask] * item_scale
                elif dtype == np.float32 and (item_scale != 1.0 or item_offset != 0.0):
                    out[write_mask] = tmp[write_mask] * item_scale + item_offset
                else:
                    out[write_mask] = tmp[write_mask]
                filled |= write_mask
            if np.all(filled):
                break
    return out


def _read_s2_stack_to_grid(
    items: list[dict[str, Any]],
    grid: CanonicalGrid,
    *,
    signer: PlanetaryComputerSigner | None,
    collection: str = "sentinel-2-l2a",
) -> tuple[np.ndarray, np.ndarray]:
    """Read & mosaic PB04+-harmonized 10-band Sentinel-2 BOA reflectance (0..1.5) + SCL onto `grid`."""
    stack = np.zeros((10, grid.height, grid.width), dtype=np.float32)
    for bi, bname in enumerate(S2_10BAND_NAMES):
        band = _mosaic_band_to_grid(
            items,
            S2_BAND_ALIASES[bname],
            grid,
            signer=signer,
            collection=collection,
            resampling=Resampling.bilinear,
            dtype=np.float32,
            nodata_val=0.0,
            scale_factor=0.0001,
            offset=0.0,
            harmonize_s2_boa=True,
        )
        stack[bi] = np.clip(band, 0.0, 1.5)

    scl = _mosaic_band_to_grid(
        items,
        S2_BAND_ALIASES["scl"],
        grid,
        signer=signer,
        collection=collection,
        resampling=Resampling.nearest,
        dtype=np.uint8,
        nodata_val=0,
        scale_factor=1.0,
        offset=0.0,
    )
    return stack, scl


def _run_s2_clay_full_grid_and_structures(
    pre_10: np.ndarray,
    post_10: np.ndarray,
    struct_rows: np.ndarray,
    struct_cols: np.ndarray,
    struct_lons: np.ndarray,
    struct_lats: np.ndarray,
    grid: CanonicalGrid,
    encoder: MultiSensorClayEncoder,
    *,
    pre_datetime: str = "2020-06-18T18:59:21Z",
    post_datetime: str = "2020-10-26T19:05:11Z",
    extract_structure_chips: bool = True,
    struct_xs: np.ndarray | None = None,
    struct_ys: np.ndarray | None = None,
    subpatch_upsample_factor: int = DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
    token_pooling: str | TokenPoolingMode = TokenPoolingMode.CTR1_PLUS_RING,
    placebo_shift_m: float = 0.0,
    require_native_bf16: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Run 10 m 10-band Clay v1.5 for both full-footprint raster & structure centers.

    Defaults to the audited Wave-2/3 4x sub-patch recipe (``subpatch_upsample_factor=4``,
    ``token_pooling="ctr1_plus_ring"``, true physical ``gsd=10.0`` m metadata).

    Returns:
        ``(grid_cos_dist, struct_cos_dist, emb_pre, emb_post, ctr1_cos_dist, ctr1_minus_ring_cos_dist)``
    """
    _, h, w = pre_10.shape
    chip_size = CLAY_CHIP_SIZE
    half = chip_size // 2
    pool_mode = resolve_token_pooling_mode(token_pooling)
    if subpatch_upsample_factor < 1:
        raise ValueError(
            f"subpatch_upsample_factor must be >= 1; got {subpatch_upsample_factor}."
        )

    # GeoNeMo `packs/clay/profile.py` expects 10000 * BOA reflectance FP32
    pre_scaled = np.nan_to_num(pre_10 * 10000.0, nan=0.0, posinf=15000.0, neginf=0.0).astype(
        np.float32
    )
    post_scaled = np.nan_to_num(post_10 * 10000.0, nan=0.0, posinf=15000.0, neginf=0.0).astype(
        np.float32
    )

    # 1. Full-footprint sliding 256x256 (stride 128) Hann-blended Clay cosine distance grid
    pad_h = max(0, chip_size - h)
    pad_w = max(0, chip_size - w)
    pre_p = (
        np.pad(pre_scaled, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        if (pad_h or pad_w)
        else pre_scaled
    )
    post_p = (
        np.pad(post_scaled, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        if (pad_h or pad_w)
        else post_scaled
    )
    ph, pw = pre_p.shape[1], pre_p.shape[2]
    stride = 128
    r_starts = list(range(0, max(1, ph - chip_size + 1), stride))
    if r_starts[-1] != ph - chip_size:
        r_starts.append(ph - chip_size)
    c_starts = list(range(0, max(1, pw - chip_size + 1), stride))
    if c_starts[-1] != pw - chip_size:
        c_starts.append(pw - chip_size)

    t_pre_vec = encode_clay_time(pre_datetime)
    t_post_vec = encode_clay_time(post_datetime)
    mid_lon = 0.5 * (grid.bounds_wgs84[0] + grid.bounds_wgs84[2])
    mid_lat = 0.5 * (grid.bounds_wgs84[1] + grid.bounds_wgs84[3])
    loc_mid = encode_clay_location(mid_lat, mid_lon)

    tile_coords = [(r, c) for r in r_starts for c in c_starts]
    n_tiles = len(tile_coords)
    pre_tile_chips = np.stack(
        [pre_p[:, r : r + chip_size, c : c + chip_size] for r, c in tile_coords], axis=0
    )
    post_tile_chips = np.stack(
        [post_p[:, r : r + chip_size, c : c + chip_size] for r, c in tile_coords], axis=0
    )
    t_pre_b = np.repeat(t_pre_vec[None, :], n_tiles, axis=0)
    t_post_b = np.repeat(t_post_vec[None, :], n_tiles, axis=0)
    loc_b = np.repeat(loc_mid[None, :], n_tiles, axis=0)

    tile_emb_pre = encoder.encode_s2_chips(pre_tile_chips, t_pre_b, loc_b, batch_size=4)
    tile_emb_post = encoder.encode_s2_chips(post_tile_chips, t_post_b, loc_b, batch_size=4)

    tile_cos = cosine_distance_rows(tile_emb_pre, tile_emb_post)

    hann = np.hanning(chip_size + 2)[1:-1]
    win_2d = np.outer(hann, hann) + 0.05
    accum = np.zeros((ph, pw), dtype=np.float64)
    wt = np.zeros((ph, pw), dtype=np.float64)
    for (r, c), score in zip(tile_coords, tile_cos):
        accum[r : r + chip_size, c : c + chip_size] += float(score) * win_2d
        wt[r : r + chip_size, c : c + chip_size] += win_2d
    grid_cos_dist = (accum / np.where(wt > 0, wt, 1.0))[:h, :w].astype(np.float32)

    # 2. Per-structure 10 m Clay embeddings
    n_struct = len(struct_rows)
    if n_struct == 0:
        out_dim = CLAY_EMBEDDING_DIM * 2 if pool_mode is TokenPoolingMode.CTR1_PLUS_RING else CLAY_EMBEDDING_DIM
        return (
            grid_cos_dist,
            np.zeros(0, dtype=np.float32),
            np.zeros((0, out_dim), dtype=np.float32),
            np.zeros((0, out_dim), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )

    ctr1_cos_dist: np.ndarray | None = None
    ctr1_minus_ring_cos_dist: np.ndarray | None = None

    if extract_structure_chips:
        if subpatch_upsample_factor == 1 and pool_mode is TokenPoolingMode.CLS and placebo_shift_m <= 0.0:
            # Legacy 320 m deduplicated CLS mode (kept for explicit ablation comparison)
            pre_pad = np.pad(pre_scaled, ((0, 0), (half, half), (half, half)), mode="edge")
            post_pad = np.pad(post_scaled, ((0, 0), (half, half), (half, half)), mode="edge")

            cell_px = 32
            cell_keys: dict[tuple[int, int], int] = {}
            unique_cells: list[tuple[int, int, float, float]] = []
            struct_to_cell = np.empty(n_struct, dtype=np.int64)
            for idx in range(n_struct):
                rr = int(np.clip(struct_rows[idx], 0, h - 1))
                cc = int(np.clip(struct_cols[idx], 0, w - 1))
                ck = (rr // cell_px, cc // cell_px)
                cid = cell_keys.get(ck)
                if cid is None:
                    cid = len(unique_cells)
                    cell_keys[ck] = cid
                    cr = min(h - 1, ck[0] * cell_px + cell_px // 2)
                    cc_mid = min(w - 1, ck[1] * cell_px + cell_px // 2)
                    unique_cells.append((cr, cc_mid, float(struct_lats[idx]), float(struct_lons[idx])))
                struct_to_cell[idx] = cid

            n_cells = len(unique_cells)
            cell_emb_pre = np.empty((n_cells, CLAY_EMBEDDING_DIM), dtype=np.float32)
            cell_emb_post = np.empty((n_cells, CLAY_EMBEDDING_DIM), dtype=np.float32)
            chunk = 64
            for start in range(0, n_cells, chunk):
                end = min(start + chunk, n_cells)
                m = end - start
                c_pre = np.empty((m, 10, chip_size, chip_size), dtype=np.float32)
                c_post = np.empty((m, 10, chip_size, chip_size), dtype=np.float32)
                locs = np.empty((m, 4), dtype=np.float32)
                for j, ci in enumerate(range(start, end)):
                    cr, cc_mid, la, lo = unique_cells[ci]
                    c_pre[j] = pre_pad[:, cr : cr + chip_size, cc_mid : cc_mid + chip_size]
                    c_post[j] = post_pad[:, cr : cr + chip_size, cc_mid : cc_mid + chip_size]
                    locs[j] = encode_clay_location(la, lo)
                tp = np.repeat(t_pre_vec[None, :], m, axis=0)
                tq = np.repeat(t_post_vec[None, :], m, axis=0)
                cell_emb_pre[start:end] = encoder.encode_s2_chips(c_pre, tp, locs, batch_size=4)
                cell_emb_post[start:end] = encoder.encode_s2_chips(c_post, tq, locs, batch_size=4)

            s_emb_pre = cell_emb_pre[struct_to_cell]
            s_emb_post = cell_emb_post[struct_to_cell]
            struct_cos_dist = cosine_distance_rows(s_emb_pre, s_emb_post)
        else:
            # Audited 4x sub-patch GeoNeMo unlock: per-building sub-pixel centered crops -> 256x256
            if struct_xs is not None and struct_ys is not None:
                rr_arr, cc_arr, subpx, _, _ = compute_subpixel_grid_coords(
                    struct_xs, struct_ys, grid.transform, height=h, width=w
                )
            else:
                rr_arr = np.clip(np.asarray(struct_rows, dtype=np.int64), 0, h - 1)
                cc_arr = np.clip(np.asarray(struct_cols, dtype=np.int64), 0, w - 1)
                subpx = np.zeros((n_struct, 2), dtype=np.float32)

            eval_lons = np.asarray(struct_lons, dtype=np.float64)
            eval_lats = np.asarray(struct_lats, dtype=np.float64)
            if placebo_shift_m > 0.0:
                rr_arr, cc_arr, eval_lons, eval_lats = apply_spatial_shift_placebo(
                    rr_arr,
                    cc_arr,
                    eval_lons,
                    eval_lats,
                    width=w,
                    shift_m=placebo_shift_m,
                    gsd_m=grid.res_m,
                )

            if subpatch_upsample_factor == 4:
                crop_size = DEFAULT_SUBPATCH_CROP_SIZE  # exact 72x72
            elif subpatch_upsample_factor == 1:
                crop_size = chip_size
            else:
                crop_size = int(math.ceil(chip_size / float(subpatch_upsample_factor) / 2.0) * 2) + 8

            out_dim = (
                CLAY_EMBEDDING_DIM * 2
                if pool_mode is TokenPoolingMode.CTR1_PLUS_RING
                else CLAY_EMBEDDING_DIM
            )
            s_emb_pre = np.empty((n_struct, out_dim), dtype=np.float32)
            s_emb_post = np.empty((n_struct, out_dim), dtype=np.float32)
            struct_cos_dist = np.empty(n_struct, dtype=np.float32)
            ctr1_cos_dist = np.empty(n_struct, dtype=np.float32)
            ctr1_minus_ring_cos_dist = np.empty(n_struct, dtype=np.float32)

            locs_all = np.vstack(
                [encode_clay_location(float(la), float(lo)) for la, lo in zip(eval_lats, eval_lons)]
            )
            chunk = 256
            for start in range(0, n_struct, chunk):
                end = min(start + chunk, n_struct)
                m = end - start
                c_pre = extract_subpatch_crops(
                    pre_scaled, rr_arr[start:end], cc_arr[start:end], crop_size=crop_size
                )
                c_post = extract_subpatch_crops(
                    post_scaled, rr_arr[start:end], cc_arr[start:end], crop_size=crop_size
                )
                tp = np.repeat(t_pre_vec[None, :], m, axis=0)
                tq = np.repeat(t_post_vec[None, :], m, axis=0)
                sp_pre = encoder.encode_s2_subpatch_chips(
                    c_pre,
                    tp,
                    locs_all[start:end],
                    subpx_offsets=subpx[start:end],
                    subpatch_upsample_factor=subpatch_upsample_factor,
                    physical_gsd_m=S2_PHYSICAL_GSD_M,
                    batch_size=64,
                    require_native_bf16=require_native_bf16,
                )
                sp_post = encoder.encode_s2_subpatch_chips(
                    c_post,
                    tq,
                    locs_all[start:end],
                    subpx_offsets=subpx[start:end],
                    subpatch_upsample_factor=subpatch_upsample_factor,
                    physical_gsd_m=S2_PHYSICAL_GSD_M,
                    batch_size=64,
                    require_native_bf16=require_native_bf16,
                )
                s_emb_pre[start:end] = sp_pre.select(pool_mode)
                s_emb_post[start:end] = sp_post.select(pool_mode)
                ctr1_cos_dist[start:end] = cosine_distance_rows(sp_pre.ctr1, sp_post.ctr1)
                ctr1_minus_ring_cos_dist[start:end] = cosine_distance_rows(
                    sp_pre.ctr1_minus_ring, sp_post.ctr1_minus_ring
                )
                if pool_mode is TokenPoolingMode.CLS:
                    struct_cos_dist[start:end] = cosine_distance_rows(sp_pre.cls, sp_post.cls)
                elif pool_mode is TokenPoolingMode.CTR1_MINUS_RING:
                    struct_cos_dist[start:end] = ctr1_minus_ring_cos_dist[start:end]
                elif pool_mode is TokenPoolingMode.CTR2X2:
                    struct_cos_dist[start:end] = cosine_distance_rows(sp_pre.ctr2x2, sp_post.ctr2x2)
                elif pool_mode is TokenPoolingMode.RING3:
                    struct_cos_dist[start:end] = cosine_distance_rows(sp_pre.ring3, sp_post.ring3)
                else:
                    struct_cos_dist[start:end] = ctr1_cos_dist[start:end]
    else:
        # Fast fallback: assign each structure the nearest tile embedding
        tile_centers = np.array([[r + half, c + half] for r, c in tile_coords], dtype=np.float32)
        s_emb_pre = np.empty((n_struct, CLAY_EMBEDDING_DIM), dtype=np.float32)
        s_emb_post = np.empty((n_struct, CLAY_EMBEDDING_DIM), dtype=np.float32)
        for idx in range(n_struct):
            d2 = (tile_centers[:, 0] - struct_rows[idx]) ** 2 + (
                tile_centers[:, 1] - struct_cols[idx]
            ) ** 2
            best = int(np.argmin(d2))
            s_emb_pre[idx] = tile_emb_pre[best]
            s_emb_post[idx] = tile_emb_post[best]
        struct_cos_dist = cosine_distance_rows(s_emb_pre, s_emb_post)

    return (
        grid_cos_dist,
        struct_cos_dist,
        s_emb_pre,
        s_emb_post,
        ctr1_cos_dist,
        ctr1_minus_ring_cos_dist,
    )


def _run_s1_clay_structures(
    pre_vv_db: np.ndarray,
    pre_vh_db: np.ndarray,
    post_vv_db: np.ndarray,
    post_vh_db: np.ndarray,
    struct_rows: np.ndarray,
    struct_cols: np.ndarray,
    struct_lons: np.ndarray,
    struct_lats: np.ndarray,
    encoder: MultiSensorClayEncoder,
    *,
    pre_datetime: str = "2020-08-13T02:07:42Z",
    post_datetime: str = "2020-09-18T02:07:44Z",
    extract_chips: bool = True,
) -> np.ndarray:
    """Compute per-structure 10 m Sentinel-1 SAR Clay v1.5 cosine distance on [VV_dB, VH_dB]."""
    n_struct = len(struct_rows)
    if n_struct == 0 or not extract_chips:
        return np.zeros(n_struct, dtype=np.float32)
    h, w = pre_vv_db.shape
    half = CLAY_CHIP_SIZE // 2
    pre_stack = np.stack([pre_vv_db, pre_vh_db], axis=0)
    post_stack = np.stack([post_vv_db, post_vh_db], axis=0)
    pre_pad = np.pad(pre_stack, ((0, 0), (half, half), (half, half)), mode="edge")
    post_pad = np.pad(post_stack, ((0, 0), (half, half), (half, half)), mode="edge")

    t_pre_v = encode_clay_time(pre_datetime)
    t_post_v = encode_clay_time(post_datetime)

    # Deduplicate 10 m S1 SAR chips to 320 m cells (matching S2 2.56 km chip spatial footprint)
    cell_px = 32
    cell_keys: dict[tuple[int, int], int] = {}
    unique_cells: list[tuple[int, int, float, float]] = []
    struct_to_cell = np.empty(n_struct, dtype=np.int64)
    for idx in range(n_struct):
        rr = int(np.clip(struct_rows[idx], 0, h - 1))
        cc = int(np.clip(struct_cols[idx], 0, w - 1))
        ck = (rr // cell_px, cc // cell_px)
        cid = cell_keys.get(ck)
        if cid is None:
            cid = len(unique_cells)
            cell_keys[ck] = cid
            cr = min(h - 1, ck[0] * cell_px + cell_px // 2)
            cc_mid = min(w - 1, ck[1] * cell_px + cell_px // 2)
            unique_cells.append((cr, cc_mid, float(struct_lats[idx]), float(struct_lons[idx])))
        struct_to_cell[idx] = cid

    n_cells = len(unique_cells)
    cell_cos = np.zeros(n_cells, dtype=np.float32)
    chunk = 64
    for start in range(0, n_cells, chunk):
        end = min(start + chunk, n_cells)
        m = end - start
        c_pre = np.empty((m, 2, CLAY_CHIP_SIZE, CLAY_CHIP_SIZE), dtype=np.float32)
        c_post = np.empty((m, 2, CLAY_CHIP_SIZE, CLAY_CHIP_SIZE), dtype=np.float32)
        locs = np.empty((m, 4), dtype=np.float32)
        for j, ci in enumerate(range(start, end)):
            cr, cc_mid, la, lo = unique_cells[ci]
            c_pre[j] = pre_pad[:, cr : cr + CLAY_CHIP_SIZE, cc_mid : cc_mid + CLAY_CHIP_SIZE]
            c_post[j] = post_pad[:, cr : cr + CLAY_CHIP_SIZE, cc_mid : cc_mid + CLAY_CHIP_SIZE]
            locs[j] = encode_clay_location(la, lo)
        tp = np.repeat(t_pre_v[None, :], m, axis=0)
        tq = np.repeat(t_post_v[None, :], m, axis=0)
        ep = encoder.encode_s1_chips(c_pre, tp, locs, batch_size=16)
        eq = encoder.encode_s1_chips(c_post, tq, locs, batch_size=16)
        ep_n = ep / np.maximum(np.linalg.norm(ep, axis=1, keepdims=True), 1e-6)
        eq_n = eq / np.maximum(np.linalg.norm(eq, axis=1, keepdims=True), 1e-6)
        cell_cos[start:end] = np.clip(1.0 - np.sum(ep_n * eq_n, axis=1), 0.0, 2.0).astype(
            np.float32
        )
    return cell_cos[struct_to_cell]


def _sample_lidar_hag(
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    lidar_hag_path: Path | None = None,
    lidar_hag_items: list[dict[str, Any]] | None = None,
    signer: PlanetaryComputerSigner | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample April-2020 2 m USGS 3DEP LiDAR HAG canopy height at roof & 0-15 m defensible ring."""
    n = len(lons)
    hag_roof = np.full(n, np.nan, dtype=np.float32)
    hag_ring = np.full(n, np.nan, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)

    sources: list[tuple[str, list[float] | None]] = []
    if lidar_hag_path is not None and Path(lidar_hag_path).is_file():
        sources.append((str(lidar_hag_path), None))
    elif lidar_hag_items:
        for item in lidar_hag_items:
            href = item.get("href")
            if not href:
                assets = item.get("assets", {})
                for k in ("data", "hag", "image"):
                    v = assets.get(k)
                    if isinstance(v, str):
                        href = v
                        break
                    if isinstance(v, dict) and "href" in v:
                        href = str(v["href"])
                        break
            if href:
                col = str(item.get("collection", "3dep-lidar-hag"))
                signed = signer.sign_url(str(href), col) if signer is not None else str(href)
                sources.append((signed, item.get("bbox")))

    if not sources:
        return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), valid

    with hardened_gdal_env():
        for src_uri, bbox in sources:
            if bbox is not None and len(bbox) == 4:
                cand = np.flatnonzero(
                    (~valid)
                    & (lons >= float(bbox[0]) - 0.001)
                    & (lons <= float(bbox[2]) + 0.001)
                    & (lats >= float(bbox[1]) - 0.001)
                    & (lats <= float(bbox[3]) + 0.001)
                )
            else:
                cand = np.flatnonzero(~valid)
            if len(cand) == 0:
                continue
            try:
                with rasterio.open(src_uri) as src:
                    tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                    xs, ys = tf.transform(lons[cand], lats[cand])
                    rows_f, cols_f = rasterio.transform.rowcol(src.transform, xs, ys, op=round)
                    rr = np.asarray(rows_f, dtype=np.int64)
                    cc = np.asarray(cols_f, dtype=np.int64)
                    in_b = (rr >= 0) & (rr < src.height) & (cc >= 0) & (cc < src.width)
                    if not np.any(in_b):
                        continue
                    hits = cand[in_b]
                    hr = rr[in_b]
                    hc = cc[in_b]
                    res = max(0.5, abs(float(src.transform.a)))
                    rad_ring = max(2, int(round(15.0 / res)))
                    rad_roof = max(1, int(round(5.0 / res)))
                    r0 = max(0, int(hr.min()) - rad_ring)
                    r1 = min(src.height, int(hr.max()) + rad_ring + 1)
                    c0 = max(0, int(hc.min()) - rad_ring)
                    c1 = min(src.width, int(hc.max()) + rad_ring + 1)
                    block = src.read(1, window=rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)).astype(
                        np.float32
                    )
                    nd = src.nodata
                    if nd is not None:
                        block = np.where(np.isclose(block, float(nd)), np.nan, block)
                    block = np.where((block < -5.0) | (block > 120.0), np.nan, block)
                    bh, bw = block.shape
                    for idx, ri, ci in zip(hits, hr - r0, hc - c0):
                        p_roof = block[
                            max(0, ri - rad_roof) : min(bh, ri + rad_roof + 1),
                            max(0, ci - rad_roof) : min(bw, ci + rad_roof + 1),
                        ]
                        p_ring = block[
                            max(0, ri - rad_ring) : min(bh, ri + rad_ring + 1),
                            max(0, ci - rad_ring) : min(bw, ci + rad_ring + 1),
                        ]
                        if np.any(np.isfinite(p_roof)):
                            hag_roof[idx] = float(np.nanpercentile(p_roof, 90))
                            hag_ring[idx] = float(np.nanpercentile(p_ring, 90))
                            valid[idx] = True
            except Exception:
                continue

    return (
        np.nan_to_num(hag_roof, nan=0.0).astype(np.float32),
        np.nan_to_num(hag_ring, nan=0.0).astype(np.float32),
        valid,
    )


def _sample_landfire_stack(
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    landfire_paths: dict[str, Path] | None = None,
    landfire_multiband_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Sample optional LANDFIRE LF2016 30 m fuel/canopy GeoTIFFs (`cc`, `cbd`, `ch`, `fbfm40`).

    Supports either a single 6-band GeoTIFF (`FBFM40, CBD, CBH, CC, CH, EVT`) or per-band files.
    """
    n = len(lons)
    out = {k: np.zeros(n, dtype=np.float32) for k in ("cc", "cbd", "ch", "fbfm40")}
    if landfire_multiband_path is not None and Path(landfire_multiband_path).is_file():
        try:
            with rasterio.open(landfire_multiband_path) as src:
                tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                xs, ys = tf.transform(lons, lats)
                samples = np.array(list(src.sample(zip(xs, ys))), dtype=np.float32)  # (N, B)
                nd = src.nodata
                if nd is not None:
                    samples = np.where(np.isclose(samples, float(nd)), 0.0, samples)
                samples = np.where(samples < -100.0, 0.0, np.nan_to_num(samples, nan=0.0))
                # Canonical 6-band order from `czu_landfire_lf2016_30m.tif`:
                # 0=FBFM40, 1=CBD, 2=CBH, 3=CC, 4=CH, 5=EVT
                band_map = {"fbfm40": 0, "cbd": 1, "cc": 3, "ch": 4}
                for key, bi in band_map.items():
                    if bi < samples.shape[1]:
                        out[key] = samples[:, bi].astype(np.float32)
            return out
        except Exception:
            pass
    if not landfire_paths:
        return out
    for key, path in landfire_paths.items():
        lk = key.lower()
        if lk not in out or not Path(path).is_file():
            continue
        try:
            with rasterio.open(path) as src:
                tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                xs, ys = tf.transform(lons, lats)
                vals = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype=np.float32)
                nd = src.nodata
                if nd is not None:
                    vals = np.where(np.isclose(vals, float(nd)), 0.0, vals)
                vals = np.where(vals < -100.0, 0.0, vals)
                out[lk] = np.nan_to_num(vals, nan=0.0).astype(np.float32)
        except Exception:
            continue
    return out


def extract_s2_sar_dem_features(
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    grid: CanonicalGrid,
    encoder: MultiSensorClayEncoder,
    s2_pre_items: list[dict[str, Any]] | None = None,
    s2_post_items: list[dict[str, Any]] | None = None,
    s1_pre_items: list[dict[str, Any]] | None = None,
    s1_post_items: list[dict[str, Any]] | None = None,
    s1_collection: str = "sentinel-1-rtc",
    dem_path: Path | None = None,
    dem_items: list[dict[str, Any]] | None = None,
    lidar_hag_path: Path | None = None,
    lidar_hag_items: list[dict[str, Any]] | None = None,
    landfire_paths: dict[str, Path] | None = None,
    landfire_multiband_path: Path | None = None,
    signer: PlanetaryComputerSigner | None = None,
    s2_pre_datetime: str = "2020-06-18T18:59:21Z",
    s2_post_datetime: str = "2020-10-26T19:05:11Z",
    extract_structure_s2_chips: bool = True,
    extract_structure_s1_chips: bool = True,
    subpatch_upsample_factor: int = DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
    token_pooling: str | TokenPoolingMode = TokenPoolingMode.CTR1_PLUS_RING,
    placebo_shift_m: float = 0.0,
    require_native_bf16: bool = False,
    # Direct in-memory overrides for fast deterministic offline unit tests
    s2_pre_override: np.ndarray | None = None,
    s2_post_override: np.ndarray | None = None,
    s2_pre_scl_override: np.ndarray | None = None,
    s2_post_scl_override: np.ndarray | None = None,
    sar_override: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    dem_override: np.ndarray | None = None,
) -> S2SarDemFeatures:
    """Extract aligned 10 m Sentinel-2, Sentinel-1 SAR, and 3DEP DEM features."""
    lons_arr = np.asarray(lons, dtype=np.float64)
    lats_arr = np.asarray(lats, dtype=np.float64)
    tf = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    xs, ys = tf.transform(lons_arr, lats_arr)
    rows_f, cols_f = rasterio.transform.rowcol(grid.transform, xs, ys, op=round)
    struct_rows = np.asarray(rows_f, dtype=np.int64)
    struct_cols = np.asarray(cols_f, dtype=np.int64)

    # 1. Sentinel-2 10-band pre & post stacks
    if s2_pre_override is not None and s2_post_override is not None:
        s2_pre = np.asarray(s2_pre_override, dtype=np.float32)
        s2_post = np.asarray(s2_post_override, dtype=np.float32)
        pre_scl = (
            np.asarray(s2_pre_scl_override, dtype=np.uint8)
            if s2_pre_scl_override is not None
            else np.full((grid.height, grid.width), 4, dtype=np.uint8)
        )
        post_scl = (
            np.asarray(s2_post_scl_override, dtype=np.uint8)
            if s2_post_scl_override is not None
            else np.full((grid.height, grid.width), 4, dtype=np.uint8)
        )
    else:
        s2_pre, pre_scl = _read_s2_stack_to_grid(
            s2_pre_items or [], grid, signer=signer, collection="sentinel-2-l2a"
        )
        s2_post, post_scl = _read_s2_stack_to_grid(
            s2_post_items or [], grid, signer=signer, collection="sentinel-2-l2a"
        )

    s2_idx = compute_s2_spectral_indices(s2_pre, s2_post)
    cloud_grid = (
        np.isin(pre_scl, SCL_CLOUD_CLASSES) | np.isin(post_scl, SCL_CLOUD_CLASSES)
    ).astype(np.float32)
    valid_grid = (~np.isin(pre_scl, SCL_INVALID_CLASSES)) & (
        ~np.isin(post_scl, SCL_INVALID_CLASSES)
    )
    # Also ensure reflectance exists (non-zero NIR in pre)
    valid_grid &= (s2_pre[6] > 1e-4) & (s2_post[6] > 1e-4)

    # 2. Sentinel-2 10 m 10-band Clay v1.5 (with 4x sub-patch spatial-token unlock)
    pool_mode = resolve_token_pooling_mode(token_pooling)
    (
        grid_clay_s2,
        struct_clay_s2,
        emb_s2_pre,
        emb_s2_post,
        ctr1_cos_dist,
        ctr1_minus_ring_cos_dist,
    ) = _run_s2_clay_full_grid_and_structures(
        s2_pre,
        s2_post,
        struct_rows,
        struct_cols,
        lons_arr,
        lats_arr,
        grid,
        encoder,
        pre_datetime=s2_pre_datetime,
        post_datetime=s2_post_datetime,
        extract_structure_chips=extract_structure_s2_chips,
        struct_xs=np.asarray(xs, dtype=np.float64),
        struct_ys=np.asarray(ys, dtype=np.float64),
        subpatch_upsample_factor=subpatch_upsample_factor,
        token_pooling=pool_mode,
        placebo_shift_m=placebo_shift_m,
        require_native_bf16=require_native_bf16,
    )
    subpatch_cfg = {
        "subpatch_upsample_factor": int(subpatch_upsample_factor),
        "token_pooling": pool_mode.value,
        "placebo_shift_m": float(placebo_shift_m),
        "physical_gsd_m": S2_PHYSICAL_GSD_M,
        "effective_vit_patch_m": round((8.0 * S2_PHYSICAL_GSD_M) / float(subpatch_upsample_factor), 2),
    }

    # 3. Sentinel-1 C-band SAR (10 m VV & VH, RTC preferred over GRD)
    if sar_override is not None:
        s1_pre_vv, s1_pre_vh, s1_post_vv, s1_post_vh = sar_override
    else:
        s1_pre_vv = _mosaic_band_to_grid(
            s1_pre_items or [], ("vv", "VV"), grid, signer=signer, collection=s1_collection
        )
        s1_pre_vh = _mosaic_band_to_grid(
            s1_pre_items or [], ("vh", "VH"), grid, signer=signer, collection=s1_collection
        )
        s1_post_vv = _mosaic_band_to_grid(
            s1_post_items or [], ("vv", "VV"), grid, signer=signer, collection=s1_collection
        )
        s1_post_vh = _mosaic_band_to_grid(
            s1_post_items or [], ("vh", "VH"), grid, signer=signer, collection=s1_collection
        )
    sar_grids = compute_sar_change_grids(s1_pre_vv, s1_pre_vh, s1_post_vv, s1_post_vh)

    # Native 10 m Sentinel-1 SAR Clay v1.5 cosine distance (VV/VH dB)
    clay_s1_cos_dist = _run_s1_clay_structures(
        sar_grids["pre_vv_db"],
        sar_grids["pre_vh_db"],
        sar_grids["post_vv_db"],
        sar_grids["post_vh_db"],
        struct_rows,
        struct_cols,
        lons_arr,
        lats_arr,
        encoder,
        extract_chips=extract_structure_s1_chips,
    )

    # 4. USGS 3DEP 10 m DEM
    if dem_override is not None:
        dem_grid = np.asarray(dem_override, dtype=np.float32)
    elif dem_path is not None and Path(dem_path).is_file():
        dem_grid = np.zeros((grid.height, grid.width), dtype=np.float32)
        with rasterio.open(dem_path) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dem_grid,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=0.0,
                resampling=Resampling.bilinear,
            )
    elif dem_items:
        dem_grid = _mosaic_band_to_grid(
            dem_items, ("data", "elevation", "dem"), grid, signer=signer, collection="3dep-seamless"
        )
    else:
        dem_grid = np.zeros((grid.height, grid.width), dtype=np.float32)

    slope_grid, aspect_sin_grid, aspect_cos_grid, tpi_grid = compute_terrain_derivatives(
        dem_grid, res_m=grid.res_m
    )

    # 5. Optional April-2020 2 m USGS 3DEP LiDAR HAG & LANDFIRE LF2016 canopy/fuel structure
    lidar_hag_m, lidar_hag_ring_m, lidar_hag_valid = _sample_lidar_hag(
        lons_arr,
        lats_arr,
        lidar_hag_path=lidar_hag_path,
        lidar_hag_items=lidar_hag_items,
        signer=signer,
    )
    lf_feats = _sample_landfire_stack(
        lons_arr,
        lats_arr,
        landfire_paths=landfire_paths,
        landfire_multiband_path=landfire_multiband_path,
    )

    # Sample all aligned 10 m layers at every structure (3x3 = 30m window for speckle/coreg stability)
    return S2SarDemFeatures(
        grid=grid,
        dnbr=_sample_grid_window_mean(s2_idx["dnbr"], struct_rows, struct_cols, radius=1),
        rdnbr=_sample_grid_window_mean(s2_idx["rdnbr"], struct_rows, struct_cols, radius=1),
        rbr=_sample_grid_window_mean(s2_idx["rbr"], struct_rows, struct_cols, radius=1),
        dndvi=_sample_grid_window_mean(s2_idx["dndvi"], struct_rows, struct_cols, radius=1),
        dndmi=_sample_grid_window_mean(s2_idx["dndmi"], struct_rows, struct_cols, radius=1),
        dswir2=_sample_grid_window_mean(s2_idx["dswir2"], struct_rows, struct_cols, radius=1),
        pre_ndvi=_sample_grid_window_mean(s2_idx["pre_ndvi"], struct_rows, struct_cols, radius=1),
        post_ndvi=_sample_grid_window_mean(s2_idx["post_ndvi"], struct_rows, struct_cols, radius=1),
        scl_cloud_frac=_sample_grid_window_mean(cloud_grid, struct_rows, struct_cols, radius=1),
        clay_s2_cos_dist=struct_clay_s2,
        emb_s2_pre=emb_s2_pre,
        emb_s2_post=emb_s2_post,
        dvh_db=_sample_grid_window_mean(sar_grids["dvh_db"], struct_rows, struct_cols, radius=1),
        dvv_db=_sample_grid_window_mean(sar_grids["dvv_db"], struct_rows, struct_cols, radius=1),
        dvh_vv_ratio=_sample_grid_window_mean(
            sar_grids["dvh_vv_ratio"], struct_rows, struct_cols, radius=1
        ),
        drvi=_sample_grid_window_mean(sar_grids["drvi"], struct_rows, struct_cols, radius=1),
        pre_vh_db=_sample_grid_window_mean(
            sar_grids["pre_vh_db"], struct_rows, struct_cols, radius=1, default=-18.0
        ),
        clay_s1_cos_dist=clay_s1_cos_dist,
        elevation_m=_sample_grid_window_mean(dem_grid, struct_rows, struct_cols, radius=0),
        slope_deg=_sample_grid_window_mean(slope_grid, struct_rows, struct_cols, radius=1),
        aspect_sin=_sample_grid_window_mean(aspect_sin_grid, struct_rows, struct_cols, radius=1),
        aspect_cos=_sample_grid_window_mean(aspect_cos_grid, struct_rows, struct_cols, radius=1),
        tpi_90m=_sample_grid_window_mean(tpi_grid, struct_rows, struct_cols, radius=0),
        lidar_hag_m=lidar_hag_m,
        lidar_hag_ring_m=lidar_hag_ring_m,
        lidar_hag_valid=lidar_hag_valid,
        lf_cc=lf_feats["cc"],
        lf_cbd=lf_feats["cbd"],
        lf_ch=lf_feats["ch"],
        lf_fbfm40=lf_feats["fbfm40"],
        grid_dnbr=s2_idx["dnbr"],
        grid_rdnbr=s2_idx["rdnbr"],
        grid_rbr=s2_idx["rbr"],
        grid_dndvi=s2_idx["dndvi"],
        grid_dndmi=s2_idx["dndmi"],
        grid_clay_s2_cos_dist=grid_clay_s2,
        grid_dvh_db=sar_grids["dvh_db"],
        grid_drvi=sar_grids["drvi"],
        grid_pre_ndvi=s2_idx["pre_ndvi"],
        grid_pre_vh_db=sar_grids["pre_vh_db"],
        grid_valid_mask=valid_grid,
        s2_subpatch_config=subpatch_cfg,
        clay_s2_ctr1_cos_dist=ctr1_cos_dist,
        clay_s2_ctr1_minus_ring_cos_dist=ctr1_minus_ring_cos_dist,
    )
