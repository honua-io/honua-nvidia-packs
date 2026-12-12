"""Bounded-memory tiled GDAL/rasterio I/O, netguard URL validation, and COG writer.

Streams configurable ``tile_px x tile_px`` windows (default ``2048x2048``) with
exact halo overlap (``halo_px = 2`` for 3x3 focal kernels, radius-bounded ROI
windows for viewshed, ``halo_px = 0`` for zonal aggregations), enforces strict
NoData propagation, validates any remote COG URL through ``packs.common.netguard``,
and writes tiled LZW/DEFLATE Cloud Optimized GeoTIFFs via uncompressed staging
followed by single-pass multi-threaded COG compression.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import importlib.util
import math
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import rasterio
import rasterio.shutil
from affine import Affine
from rasterio.crs import CRS
from rasterio.windows import Window, transform as window_transform

from ..common.netguard import (
    DEFAULT_ALLOWED_STAC_HOSTS,
    LocalPathRejectedError,
    OutboundUrlRejectedError,
    hardened_gdal_env,
    parse_allowed_hosts,
    reject_vsi_prefix,
    validate_local_input_path,
    validate_outbound_https_url,
)

DEFAULT_TILE_PX = 2048
DEFAULT_HILLSHADE_HALO_PX = 2
DEFAULT_COG_BLOCK_PX = 256
SUPPORTED_COG_RESAMPLING: frozenset[str] = frozenset(
    {"AVERAGE", "NEAREST", "BILINEAR", "CUBIC", "MODE"}
)

DEFAULT_ALLOWED_RASTER_HOSTS: tuple[str, ...] = (
    *DEFAULT_ALLOWED_STAC_HOSTS,
    "copernicus-dem-30m.s3.amazonaws.com",
    "noaa-nos-coastal-lidar-pds.s3.amazonaws.com",
    "prd-tnm.s3.amazonaws.com",
)


@dataclass(frozen=True)
class RasterTileWindow:
    """One core output tile paired with its halo-padded read window and affines."""

    tile_id: str
    row_idx: int
    col_idx: int
    core_window: Window
    read_window: Window
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int
    core_transform: Affine
    read_transform: Affine

    @property
    def core_slice_in_read(self) -> tuple[slice, slice]:
        """Slice extracting the non-overlapping core region from the padded read tile."""
        r0 = int(self.core_window.row_off - self.read_window.row_off)
        c0 = int(self.core_window.col_off - self.read_window.col_off)
        r1 = r0 + int(self.core_window.height)
        c1 = c0 + int(self.core_window.width)
        return (slice(r0, r1), slice(c0, c1))

    @property
    def core_bounds(self) -> tuple[float, float, float, float]:
        """Return (minx, miny, maxx, maxy) of the core window in raster CRS."""
        w = int(self.core_window.width)
        h = int(self.core_window.height)
        x0, y0 = self.core_transform @ (0, 0)
        x1, y1 = self.core_transform @ (w, h)
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


@dataclass(frozen=True)
class TorchDeviceTelemetry:
    """Resolved PyTorch device and runtime telemetry."""

    device_str: str
    device_name: str
    torch_version: str
    cuda_available: bool
    cuda_version: str | None
    fallback_reason: str | None = None


@dataclass(frozen=True)
class CogCodecBackendInfo:
    """Runtime COG compression/codec backend detection summary (RS-08)."""

    codec_backend: Literal["gdal-mt-cpu", "nvtiff-gpu"]
    nvtiff_available: bool
    nvcomp_available: bool
    cuda_available: bool
    gdal_num_threads: str = "ALL_CPUS"


def _module_spec_exists(name: str) -> bool:
    """Return True if an optional module can be located without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def detect_cog_codec_backend(*, num_threads: str = "ALL_CPUS") -> CogCodecBackendInfo:
    """Detect optional NVIDIA nvTIFF/nvCOMP GPU codec availability vs. multi-threaded GDAL CPU.

    Returns ``codec_backend="nvtiff-gpu"`` only when an ``nvtiff`` runtime module
    AND a CUDA device are both available; otherwise falls back cleanly to
    ``"gdal-mt-cpu"`` (uncompressed tiled staging + ``GDAL_NUM_THREADS=ALL_CPUS``).
    """
    nvtiff_avail = _module_spec_exists("nvtiff") or _module_spec_exists("nvidia.nvtiff")
    nvcomp_avail = _module_spec_exists("nvcomp") or _module_spec_exists("nvidia.nvcomp")
    try:
        import torch

        cuda_avail = bool(torch.cuda.is_available())
    except Exception:
        cuda_avail = False

    backend: Literal["gdal-mt-cpu", "nvtiff-gpu"] = (
        "nvtiff-gpu" if (nvtiff_avail and cuda_avail) else "gdal-mt-cpu"
    )
    return CogCodecBackendInfo(
        codec_backend=backend,
        nvtiff_available=nvtiff_avail,
        nvcomp_available=nvcomp_avail,
        cuda_available=cuda_avail,
        gdal_num_threads=str(num_threads),
    )


def resolve_torch_device(preferred: str = "auto") -> tuple[Any, TorchDeviceTelemetry]:
    """Resolve PyTorch compute device (`auto` falls back to CPU; explicit `cuda` fails fast)."""
    import torch

    pref = (preferred or "auto").strip().lower()
    if pref not in {"auto", "cuda", "gpu", "cpu"}:
        raise ValueError(f"Unsupported device preference {preferred!r}; expected auto|cuda|cpu.")

    cuda_avail = bool(torch.cuda.is_available())
    cuda_ver = getattr(torch.version, "cuda", None)
    fallback_reason: str | None = None

    if pref == "cpu":
        device = torch.device("cpu")
        dev_name = "cpu"
    elif cuda_avail:
        device = torch.device("cuda", 0)
        dev_name = str(torch.cuda.get_device_name(0))
    elif pref in {"cuda", "gpu"}:
        raise RuntimeError(
            f"Explicit GPU device {preferred!r} requested, but CUDA is unavailable "
            f"(torch={torch.__version__}, cuda={cuda_ver!r})."
        )
    else:
        device = torch.device("cpu")
        dev_name = "cpu"
        fallback_reason = "no-local-cuda-device"

    telemetry = TorchDeviceTelemetry(
        device_str=str(device),
        device_name=dev_name,
        torch_version=str(torch.__version__),
        cuda_available=cuda_avail,
        cuda_version=str(cuda_ver) if cuda_ver else None,
        fallback_reason=fallback_reason,
    )
    return device, telemetry


def reset_gpu_peak_memory(device: Any) -> None:
    """Reset PyTorch CUDA peak memory statistics when running on CUDA."""
    import torch

    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def read_gpu_peak_vram_mb(device: Any) -> float:
    """Read peak allocated CUDA VRAM in MiB (0.0 on CPU)."""
    import torch

    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 3)
    return 0.0


def sync_device(device: Any) -> None:
    """Synchronize CUDA stream for accurate timing."""
    import torch

    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def resolve_allowed_raster_hosts(
    allowed_hosts: Iterable[str] | None = None,
) -> frozenset[str]:
    """Resolve outbound host allowlist for remote COG reads from operator env or defaults."""
    if allowed_hosts is not None:
        return frozenset(h.strip().lower().rstrip(".") for h in allowed_hosts if h.strip())
    env_raster = os.environ.get("HONUA_ALLOWED_RASTER_HOSTS")
    if env_raster is not None:
        return parse_allowed_hosts(env_raster)
    env_stac = os.environ.get("HONUA_ALLOWED_STAC_HOSTS")
    if env_stac is not None:
        return parse_allowed_hosts(env_stac)
    return frozenset(DEFAULT_ALLOWED_RASTER_HOSTS)


def validate_raster_source(
    source: str | Path,
    *,
    allowed_hosts: Iterable[str] | None = None,
    resolve_dns: bool = True,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict_local: bool | None = None,
) -> str:
    """Validate a local raster path or remote HTTPS COG URL via ``packs.common.netguard``.

    Rejects all GDAL ``/vsi*`` virtual filesystem prefixes before URL parsing.
    Remote ``https://`` URLs are normalized to ``/vsicurl/https://...`` only after
    strict HTTPS, host-allowlist, and global-IP DNS checks pass. Local paths are
    confined to ``workdir`` / ``inputs`` when running in strict/brokered mode.
    """
    raw = str(source).strip()
    if not raw:
        raise ValueError("Raster source must be a non-empty file path or HTTPS COG URL.")

    # Reject any caller-supplied GDAL virtual filesystem prefix (/vsicurl/, /vsis3/, /vsizip/, ...)
    reject_vsi_prefix(raw)

    if "://" in raw:
        validated = validate_outbound_https_url(
            raw,
            allowed_hosts=resolve_allowed_raster_hosts(allowed_hosts),
            resolve_dns=resolve_dns,
        )
        return f"/vsicurl/{validated}"

    path = validate_local_input_path(raw, workdir=workdir, inputs=inputs, strict=strict_local)
    if not path.is_file():
        raise FileNotFoundError(f"Local raster source does not exist: {path}")
    return str(path)


def gdal_vsicurl_env() -> rasterio.Env:
    """Return a hardened rasterio Env for bounded COG HTTP range reads (no redirects, no .vrt)."""
    return hardened_gdal_env()


def validate_band(src: rasterio.DatasetReader, band: int) -> int:
    """Validate that 1-based ``band`` lies within ``1..src.count``."""
    b = int(band)
    if b < 1 or b > int(src.count):
        raise ValueError(f"Band index {b} out of range for raster with {src.count} band(s).")
    return b


def validate_north_up_transform(transform: Affine) -> None:
    """Reject rotated or sheared GeoTIFFs where ``transform.b != 0`` or ``transform.d != 0``."""
    if abs(float(transform.b)) > 1e-12 or abs(float(transform.d)) > 1e-12:
        raise ValueError(
            "Rotated or sheared GeoTIFF transforms are not supported "
            f"(transform.b={transform.b!r}, transform.d={transform.d!r}); "
            "warp to a north-up grid first."
        )


def iter_raster_tiles(
    height: int,
    width: int,
    transform: Affine,
    *,
    tile_px: int = DEFAULT_TILE_PX,
    halo_px: int = DEFAULT_HILLSHADE_HALO_PX,
) -> Iterator[RasterTileWindow]:
    """Yield bounded ``tile_px x tile_px`` windows with exact clamped halo padding."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Raster dimensions must be positive; got ({height}, {width}).")
    if tile_px <= 0:
        raise ValueError(f"tile_px must be positive; got {tile_px}.")
    if halo_px < 0:
        raise ValueError(f"halo_px must be non-negative; got {halo_px}.")

    tile_num = 0
    for row_idx, row_off in enumerate(range(0, height, tile_px)):
        core_h = min(tile_px, height - row_off)
        for col_idx, col_off in enumerate(range(0, width, tile_px)):
            core_w = min(tile_px, width - col_off)
            tile_num += 1

            read_row_off = max(0, row_off - halo_px)
            read_col_off = max(0, col_off - halo_px)
            read_row_end = min(height, row_off + core_h + halo_px)
            read_col_end = min(width, col_off + core_w + halo_px)

            core_win = Window(col_off=col_off, row_off=row_off, width=core_w, height=core_h)
            read_win = Window(
                col_off=read_col_off,
                row_off=read_row_off,
                width=read_col_end - read_col_off,
                height=read_row_end - read_row_off,
            )

            yield RasterTileWindow(
                tile_id=f"TILE-{tile_num:04d}",
                row_idx=row_idx,
                col_idx=col_idx,
                core_window=core_win,
                read_window=read_win,
                pad_top=row_off - read_row_off,
                pad_bottom=read_row_end - (row_off + core_h),
                pad_left=col_off - read_col_off,
                pad_right=read_col_end - (col_off + core_w),
                core_transform=window_transform(core_win, transform),
                read_transform=window_transform(read_win, transform),
            )


def compute_viewshed_roi_window(
    height: int,
    width: int,
    *,
    obs_row: int,
    obs_col: int,
    max_radius_row_px: int | None,
    max_radius_col_px: int | None,
) -> Window:
    """Compute a radius-bounded read window around the observer clamped to raster bounds."""
    if not (0 <= obs_row < height and 0 <= obs_col < width):
        raise ValueError(
            f"Observer pixel ({obs_row}, {obs_col}) is outside raster bounds ({height}, {width})."
        )
    if max_radius_row_px is None or max_radius_col_px is None:
        return Window(col_off=0, row_off=0, width=width, height=height)

    r0 = max(0, obs_row - max_radius_row_px)
    r1 = min(height, obs_row + max_radius_row_px + 1)
    c0 = max(0, obs_col - max_radius_col_px)
    c1 = min(width, obs_col + max_radius_col_px + 1)
    return Window(col_off=c0, row_off=r0, width=c1 - c0, height=r1 - r0)


def _needs_float64_precision(dtype: np.dtype[Any]) -> bool:
    """Return True when input dtype exceeds float32's 24-bit mantissa precision."""
    return dtype in (
        np.dtype(np.float64),
        np.dtype(np.int32),
        np.dtype(np.uint32),
        np.dtype(np.int64),
        np.dtype(np.uint64),
    )


def read_tile_array(
    src: rasterio.DatasetReader,
    window: Window,
    *,
    band: int = 1,
    preserve_precision: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a raster window plus strict boolean valid-pixel mask using GDAL masks + dtype-matched NoData.

    Uses ``src.read_masks(band, window=window)`` (honoring internal masks, alpha, and per-band
    NoData) AND applies dtype-matched comparison against ``src.nodatavals[band - 1]`` so
    non-exact float32 NoData values (such as ``-9999.9`` or ``-3.4e38``) are never missed.

    When ``preserve_precision=True`` and the input dtype exceeds ``float32`` precision
    (``float64``, ``int32``, ``uint32``, ``int64``, ``uint64``), returns ``float64``;
    otherwise returns ``float32``.
    """
    b = validate_band(src, band)
    raw = src.read(b, window=window, masked=False)
    gdal_mask = src.read_masks(b, window=window)
    valid = gdal_mask != 0

    if np.issubdtype(raw.dtype, np.floating):
        valid &= np.isfinite(raw)

    nodatavals = getattr(src, "nodatavals", None)
    nodata = nodatavals[b - 1] if (nodatavals and len(nodatavals) >= b) else src.nodata
    if nodata is not None:
        if np.issubdtype(raw.dtype, np.floating):
            nd_f = float(nodata)
            if math.isnan(nd_f):
                valid &= ~np.isnan(raw)
            else:
                # Cast NoData to the exact raster float dtype (e.g. float32 -9999.9 / -3.4e38)
                nd_typed = np.asarray(nd_f, dtype=raw.dtype).item()
                valid &= raw != nd_typed
        elif np.issubdtype(raw.dtype, np.integer):
            info = np.iinfo(raw.dtype)
            nd_f = float(nodata)
            if math.isfinite(nd_f) and info.min <= nd_f <= info.max and nd_f == math.trunc(nd_f):
                nd_int = np.asarray(int(nd_f), dtype=raw.dtype).item()
                valid &= raw != nd_int

    target_dtype = np.float64 if (preserve_precision and _needs_float64_precision(raw.dtype)) else np.float32
    arr = raw.astype(target_dtype, copy=False)
    valid &= np.isfinite(arr)
    return arr, valid


def read_tile_float32(
    src: rasterio.DatasetReader,
    window: Window,
    *,
    band: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a raster window as float32 plus a strict boolean valid-pixel mask."""
    return read_tile_array(src, window, band=band, preserve_precision=False)


def read_tile_bands_float32(
    src: rasterio.DatasetReader,
    window: Window,
    bands: Sequence[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Read multiple 1-based bands for a tile window as float32 arrays + strict valid masks."""
    arrays: dict[int, np.ndarray] = {}
    valids: dict[int, np.ndarray] = {}
    for band in bands:
        b = validate_band(src, band)
        if b not in arrays:
            arr, valid = read_tile_float32(src, window, band=b)
            arrays[b] = arr
            valids[b] = valid
    return arrays, valids


def resolve_pixel_spacing_m(
    crs: CRS | None,
    transform: Affine,
    height: int,
    width: int,
) -> tuple[float, float, bool]:
    """Return ``(dx_m, dy_m, is_geographic)`` pixel spacing in meters.

    Rejects rotated/sheared GeoTIFFs. Handles projected CRS (including non-meter
    linear units such as US Survey / International feet) as well as geographic or
    compound geographic-horizontal CRS (such as EPSG:4326, EPSG:4269, EPSG:9705).
    """
    validate_north_up_transform(transform)
    raw_dx = abs(float(transform.a))
    raw_dy = abs(float(transform.e))
    if raw_dx <= 0.0 or raw_dy <= 0.0:
        raise ValueError(f"Degenerate raster transform pixel spacing: ({raw_dx}, {raw_dy}).")

    if crs is None:
        return raw_dx, raw_dy, False

    if crs.is_projected:
        unit_factor = float(crs.linear_units_factor[1]) if crs.linear_units_factor else 1.0
        return raw_dx * unit_factor, raw_dy * unit_factor, False

    # Geographic or compound CRS with geographic horizontal axes (degrees -> meters at center lat)
    _, center_lat = transform @ (width * 0.5, height * 0.5)
    lat_rad = math.radians(max(-89.9, min(89.9, float(center_lat))))
    meters_per_deg_lat = (
        111132.92 - 559.82 * math.cos(2.0 * lat_rad) + 1.175 * math.cos(4.0 * lat_rad)
    )
    meters_per_deg_lon = 111412.84 * math.cos(lat_rad) - 93.5 * math.cos(3.0 * lat_rad)
    return raw_dx * meters_per_deg_lon, raw_dy * meters_per_deg_lat, True


def _choose_block_size(dim: int, target: int = DEFAULT_COG_BLOCK_PX) -> int:
    """Choose a valid GDAL GeoTIFF block dimension (multiple of 16, <= target)."""
    if dim >= target:
        return target
    if dim >= 16:
        return (dim // 16) * 16
    return 16


class TiledCogWriter:
    """Stream tiled raster outputs to an uncompressed staging GeoTIFF and finalize as a COG.

    Aligns with ``packs.common.fast_io.write_cog_fast`` (RS-08 / RS-18):
      - When ``as_cog=True`` and ``stage_uncompressed=True`` (default), writes an
        uncompressed tiled staging GeoTIFF to eliminate double-DEFLATE CPU overhead.
      - Finalizes in a single multi-threaded (``GDAL_NUM_THREADS=ALL_CPUS``) COG pass
        preserving ``RESAMPLING="AVERAGE"`` for continuous rasters and ``"NEAREST"``
        for categorical/viewshed/reclassify outputs, then promotes atomically via
        ``os.replace``.
      - Probes optional ``nvtiff``/``nvcomp`` runtime availability and records
        ``codec_backend`` (``"gdal-mt-cpu"`` | ``"nvtiff-gpu"``) in metadata and tags.
    """

    def __init__(
        self,
        output_path: Path,
        *,
        height: int,
        width: int,
        dtype: str,
        crs: Any,
        transform: Affine,
        nodata: float | int | None,
        compression: str = "DEFLATE",
        block_px: int = DEFAULT_COG_BLOCK_PX,
        as_cog: bool = True,
        resampling: str = "AVERAGE",
        num_threads: str = "ALL_CPUS",
        stage_uncompressed: bool = True,
        tags: dict[str, str] | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.height = int(height)
        self.width = int(width)
        self.dtype = str(dtype)
        self.crs = crs
        self.transform = transform
        self.nodata = nodata
        self.compression = compression.upper()
        if self.compression not in {"DEFLATE", "LZW"}:
            raise ValueError(f"Unsupported COG compression {compression!r}; use DEFLATE or LZW.")
        self.resampling = resampling.upper()
        if self.resampling not in SUPPORTED_COG_RESAMPLING:
            raise ValueError(
                f"Unsupported COG resampling {resampling!r}; expected one of {sorted(SUPPORTED_COG_RESAMPLING)}."
            )
        self.block_px = int(block_px)
        self.as_cog = bool(as_cog)
        self.num_threads = str(num_threads)
        self.stage_uncompressed = bool(stage_uncompressed)
        self.codec_info = detect_cog_codec_backend(num_threads=self.num_threads)
        self.codec_backend: Literal["gdal-mt-cpu", "nvtiff-gpu"] = self.codec_info.codec_backend
        self.tags = dict(tags or {})
        self.tags.setdefault("codec_backend", self.codec_backend)
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._stage_path: Path | None = None
        self._dst: rasterio.io.DatasetWriter | None = None
        self._stage_compression: str = (
            "NONE" if (self.as_cog and self.stage_uncompressed) else self.compression
        )

    def __enter__(self) -> "TiledCogWriter":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.as_cog:
            self._tmp_dir = tempfile.TemporaryDirectory(
                prefix="honua_cog_", dir=str(self.output_path.parent)
            )
            self._stage_path = Path(self._tmp_dir.name) / f"{self.output_path.stem}_stage.tif"
        else:
            self._stage_path = self.output_path

        blk_x = _choose_block_size(self.width, self.block_px)
        blk_y = _choose_block_size(self.height, self.block_px)

        profile: dict[str, Any] = {
            "driver": "GTiff",
            "height": self.height,
            "width": self.width,
            "count": 1,
            "dtype": self.dtype,
            "crs": self.crs,
            "transform": self.transform,
            "tiled": True,
            "blockxsize": blk_x,
            "blockysize": blk_y,
            "BIGTIFF": "IF_SAFER",
        }
        # Only compress directly when NOT writing an uncompressed staging file for COG conversion
        if not (self.as_cog and self.stage_uncompressed):
            predictor = 3 if self.dtype in {"float32", "float64"} else 2
            profile["compress"] = self.compression
            profile["predictor"] = predictor
            profile["NUM_THREADS"] = self.num_threads
            self._stage_compression = self.compression
        else:
            self._stage_compression = "NONE"
        if self.nodata is not None:
            profile["nodata"] = self.nodata

        with rasterio.Env(GDAL_NUM_THREADS=self.num_threads):
            self._dst = rasterio.open(self._stage_path, "w", **profile)
        if self.tags:
            self._dst.update_tags(**self.tags)
        return self

    def write_window(self, data: np.ndarray, window: Window) -> None:
        if self._dst is None:
            raise RuntimeError("TiledCogWriter must be used as a context manager.")
        arr = np.asarray(data, dtype=self.dtype)
        expected = (int(window.height), int(window.width))
        if arr.shape != expected:
            raise ValueError(f"Window write shape {arr.shape} does not match {expected}.")
        self._dst.write(arr, 1, window=window)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        tmp_cog: Path | None = None
        try:
            if self._dst is not None:
                self._dst.close()
                self._dst = None
            if exc_type is None and self.as_cog and self._stage_path is not None:
                predictor = "FLOATING_POINT" if self.dtype in {"float32", "float64"} else "STANDARD"
                tmp_cog = self.output_path.parent / f".{self.output_path.name}.{os.getpid()}.cog.part"
                with rasterio.Env(GDAL_NUM_THREADS=self.num_threads) as env:
                    has_cog = "COG" in env.drivers()
                    if has_cog:
                        # GDAL COG driver requires BLOCKSIZE in [64, 128, 256, 512, 1024]
                        blocksize = "128" if min(self.width, self.height) < 128 else "256"
                        rasterio.shutil.copy(
                            self._stage_path,
                            tmp_cog,
                            driver="COG",
                            COMPRESS=self.compression,
                            PREDICTOR=predictor,
                            BLOCKSIZE=blocksize,
                            OVERVIEWS="AUTO",
                            RESAMPLING=self.resampling,
                            NUM_THREADS=self.num_threads,
                            BIGTIFF="IF_SAFER",
                        )
                    else:
                        gtiff_pred = "3" if self.dtype in {"float32", "float64"} else "2"
                        rasterio.shutil.copy(
                            self._stage_path,
                            tmp_cog,
                            driver="GTiff",
                            TILED="YES",
                            COMPRESS=self.compression,
                            PREDICTOR=gtiff_pred,
                            NUM_THREADS=self.num_threads,
                            BIGTIFF="IF_SAFER",
                        )
                os.replace(tmp_cog, self.output_path)
                tmp_cog = None
        finally:
            if tmp_cog is not None:
                tmp_cog.unlink(missing_ok=True)
            if self._tmp_dir is not None:
                self._tmp_dir.cleanup()
                self._tmp_dir = None


__all__ = [
    "CogCodecBackendInfo",
    "DEFAULT_ALLOWED_RASTER_HOSTS",
    "DEFAULT_COG_BLOCK_PX",
    "DEFAULT_HILLSHADE_HALO_PX",
    "DEFAULT_TILE_PX",
    "LocalPathRejectedError",
    "OutboundUrlRejectedError",
    "RasterTileWindow",
    "SUPPORTED_COG_RESAMPLING",
    "TiledCogWriter",
    "TorchDeviceTelemetry",
    "compute_viewshed_roi_window",
    "detect_cog_codec_backend",
    "gdal_vsicurl_env",
    "iter_raster_tiles",
    "read_gpu_peak_vram_mb",
    "read_tile_array",
    "read_tile_bands_float32",
    "read_tile_float32",
    "reset_gpu_peak_memory",
    "resolve_allowed_raster_hosts",
    "resolve_pixel_spacing_m",
    "resolve_torch_device",
    "sync_device",
    "validate_band",
    "validate_north_up_transform",
    "validate_raster_source",
]
