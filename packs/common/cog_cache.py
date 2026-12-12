"""Thread-safe, disk-budgeted concurrent COG prefetch and local NVMe cache.

Eliminates cross-cloud serial HTTP range-read GPU starvation (e.g., Azure -> AWS
``us-west-2`` per-chip reads on large >64 Mpx NAIP/Sentinel-2 COGs) by prefetching
validated COG URLs concurrently into a local NVMe cache directory (default
``/work/cog_cache``) under a strict ``max_bytes`` LRU disk budget.

Security posture (defense-in-depth):
  - Every remote URL is validated via ``packs.common.netguard.validate_outbound_https_url``
    before network access or cache lookup bypass (HTTPS-only, allowlisted hosts,
    no ``/vsi*``, no raw IPs, no private/IMDS/loopback DNS resolutions).
  - HTTP 30x redirects are disabled via ``_NoRedirectHandler``.
  - Streaming downloads enforce ``max_bytes`` incrementally and write to temporary
    ``.part`` files before atomic ``os.replace`` promotion.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .netguard import (
    _NoRedirectHandler,
    validate_local_input_path,
    validate_outbound_https_url,
)

DEFAULT_COG_CACHE_DIR = "/work/cog_cache"
DEFAULT_MAX_CACHE_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB

# Transient auth/signature query parameters stripped when deriving cache keys so
# re-signed Planetary Computer SAS or S3 presigned URLs for the same COG hit cache.
_AUTH_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        # Azure Blob SAS tokens (Microsoft Planetary Computer)
        "st",
        "se",
        "sp",
        "sv",
        "sr",
        "sig",
        "skoid",
        "sktid",
        "skt",
        "ske",
        "sks",
        "skv",
        "rsct",
        "rscd",
        # AWS S3 presigned URL query parameters
        "x-amz-algorithm",
        "x-amz-credential",
        "x-amz-date",
        "x-amz-expires",
        "x-amz-security-token",
        "x-amz-signature",
        "x-amz-signedheaders",
        "awsaccesskeyid",
        "expires",
        "signature",
    }
)


class CogCacheBudgetExceededError(RuntimeError):
    """Raised when an artifact exceeds ``max_bytes`` or pinned entries block eviction."""


@dataclass(frozen=True)
class CogCacheEntry:
    """Metadata returned for a cached or freshly prefetched COG."""

    url: str
    cache_key: str
    path: Path
    size_bytes: int
    sha256: str
    hit: bool
    elapsed_s: float


@dataclass(frozen=True)
class CogCacheStats:
    """Point-in-time snapshot of cache utilization and hit/eviction counters."""

    hits: int
    misses: int
    evictions: int
    bytes_downloaded: int
    bytes_cached: int
    max_bytes: int
    entry_count: int


@dataclass
class _CachedRecord:
    cache_key: str
    path: Path
    size_bytes: int
    sha256: str


@dataclass
class _InflightDownload:
    event: threading.Event
    entry: CogCacheEntry | None = None
    error: BaseException | None = None


def canonical_cog_cache_key(url: str, *, strip_auth_query_params: bool = True) -> str:
    """Return a deterministic SHA-256 hex cache key for a remote COG URL."""
    raw = str(url).strip()
    if strip_auth_query_params:
        parsed = urlparse(raw)
        if parsed.query:
            kept = [
                (k, v)
                for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                if k.lower() not in _AUTH_QUERY_PARAMS
            ]
            kept.sort()
            raw = urlunparse(parsed._replace(query=urlencode(kept, doseq=True)))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sha256_path(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class CogCache:
    """Thread-safe, LRU disk-budgeted COG prefetch cache honoring ``netguard.py``."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        max_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        max_workers: int = 8,
        allowed_hosts: Iterable[str] | None = None,
        allowed_host_suffixes: Iterable[str] | None = None,
        timeout: float = 120.0,
        chunk_bytes: int = 1024 * 1024,
        resolve_dns: bool = True,
        strip_auth_query_params: bool = True,
        headers: Mapping[str, str] | None = None,
        opener_factory: Callable[[], Any] | None = None,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive; got {max_bytes}.")
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1; got {max_workers}.")
        if chunk_bytes <= 0:
            raise ValueError(f"chunk_bytes must be positive; got {chunk_bytes}.")
        if timeout <= 0:
            raise ValueError(f"timeout must be positive; got {timeout}.")

        resolved_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path(os.environ.get("HONUA_COG_CACHE_DIR", DEFAULT_COG_CACHE_DIR))
        )
        resolved_dir.mkdir(parents=True, exist_ok=True)

        self.cache_dir = resolved_dir
        self.max_bytes = int(max_bytes)
        self.max_workers = int(max_workers)
        self.allowed_hosts = tuple(allowed_hosts) if allowed_hosts is not None else None
        self.allowed_host_suffixes = (
            tuple(allowed_host_suffixes) if allowed_host_suffixes is not None else None
        )
        self.timeout = float(timeout)
        self.chunk_bytes = int(chunk_bytes)
        self.resolve_dns = bool(resolve_dns)
        self.strip_auth_query_params = bool(strip_auth_query_params)
        self.default_headers = dict(headers) if headers else {}
        self._opener_factory = opener_factory

        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _CachedRecord] = OrderedDict()
        self._pinned: dict[str, int] = {}
        self._inflight: dict[str, _InflightDownload] = {}
        self._bytes_cached = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._bytes_downloaded = 0

        self._scan_existing_cache()

    def _scan_existing_cache(self) -> None:
        """Index any pre-existing ``*.tif`` files in ``cache_dir`` ordered by mtime."""
        candidates: list[tuple[float, Path]] = []
        for path in self.cache_dir.iterdir():
            if not path.is_file():
                continue
            if path.name.endswith(".part"):
                # Clean up orphaned partial downloads from a prior crashed process.
                path.unlink(missing_ok=True)
                continue
            if path.suffix.lower() != ".tif":
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            candidates.append((st.st_mtime, path))

        candidates.sort(key=lambda item: item[0])
        for _, path in candidates:
            key = path.stem
            size = path.stat().st_size
            self._entries[key] = _CachedRecord(
                cache_key=key,
                path=path,
                size_bytes=size,
                sha256="",
            )
            self._bytes_cached += size

        # Enforce max_bytes on startup if pre-existing directory exceeds current budget.
        self._evict_until_fits_locked(needed_bytes=0)

    def _validate_url(self, url: str) -> str:
        return validate_outbound_https_url(
            url,
            allowed_hosts=self.allowed_hosts,
            allowed_host_suffixes=self.allowed_host_suffixes,
            resolve_dns=self.resolve_dns,
        )

    def _derive_key(self, validated_url: str, cache_key: str | None) -> str:
        if cache_key is not None:
            cleaned = str(cache_key).strip()
            if not cleaned:
                raise ValueError("cache_key must not be empty.")
            return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        return canonical_cog_cache_key(
            validated_url,
            strip_auth_query_params=self.strip_auth_query_params,
        )

    def _evict_until_fits_locked(self, needed_bytes: int) -> None:
        """Evict least-recently-used unpinned entries until ``bytes_cached + needed_bytes <= max_bytes``."""
        if needed_bytes > self.max_bytes:
            raise CogCacheBudgetExceededError(
                f"COG size ({needed_bytes} bytes) exceeds total cache budget ({self.max_bytes} bytes)."
            )
        if self._bytes_cached + needed_bytes <= self.max_bytes:
            return

        to_remove: list[str] = []
        projected = self._bytes_cached
        for key, rec in self._entries.items():
            if projected + needed_bytes <= self.max_bytes:
                break
            if self._pinned.get(key, 0) > 0:
                continue
            to_remove.append(key)
            projected -= rec.size_bytes

        if projected + needed_bytes > self.max_bytes:
            raise CogCacheBudgetExceededError(
                f"Cannot fit {needed_bytes} bytes into COG cache budget ({self.max_bytes} bytes) "
                f"because pinned entries hold {projected} bytes."
            )

        for key in to_remove:
            rec = self._entries.pop(key)
            rec.path.unlink(missing_ok=True)
            self._bytes_cached -= rec.size_bytes
            self._evictions += 1

    def _stream_download(
        self,
        validated_url: str,
        key: str,
        *,
        timeout: float,
        headers: Mapping[str, str] | None,
    ) -> tuple[Path, int, str]:
        req_headers: dict[str, str] = {
            "User-Agent": "honua-nvidia-packs/0.2",
            "Accept": "*/*",
        }
        req_headers.update(self.default_headers)
        if headers:
            req_headers.update(headers)

        opener = (
            self._opener_factory()
            if self._opener_factory is not None
            else urllib.request.build_opener(_NoRedirectHandler())
        )
        req = urllib.request.Request(validated_url, headers=req_headers, method="GET")

        tmp_path = self.cache_dir / f".{key}.{threading.get_ident()}.{time.monotonic_ns()}.part"
        hasher = hashlib.sha256()
        total = 0

        try:
            with opener.open(req, timeout=timeout) as resp:
                content_length_raw = None
                if hasattr(resp, "headers") and resp.headers is not None:
                    content_length_raw = resp.headers.get("Content-Length")
                if content_length_raw is not None:
                    try:
                        expected_len = int(content_length_raw)
                    except ValueError:
                        expected_len = -1
                    if expected_len > self.max_bytes:
                        raise CogCacheBudgetExceededError(
                            f"Remote COG Content-Length ({expected_len} bytes) exceeds "
                            f"cache budget ({self.max_bytes} bytes)."
                        )

                with tmp_path.open("wb") as fh:
                    while True:
                        chunk = resp.read(self.chunk_bytes)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > self.max_bytes:
                            raise CogCacheBudgetExceededError(
                                f"Remote COG download exceeded cache budget ({self.max_bytes} bytes)."
                            )
                        fh.write(chunk)
                        hasher.update(chunk)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        return tmp_path, total, hasher.hexdigest()

    def get(
        self,
        url: str,
        *,
        cache_key: str | None = None,
        timeout: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> CogCacheEntry:
        """Return a cached local path for ``url``, downloading under single-flight locking on miss."""
        t0 = time.perf_counter()
        validated_url = self._validate_url(url)
        key = self._derive_key(validated_url, cache_key)
        eff_timeout = self.timeout if timeout is None else float(timeout)

        leader = False
        inflight: _InflightDownload | None = None

        with self._lock:
            existing = self._entries.get(key)
            if existing is not None and existing.path.is_file():
                self._entries.move_to_end(key)
                self._hits += 1
                digest = existing.sha256 or _sha256_path(existing.path, self.chunk_bytes)
                existing.sha256 = digest
                try:
                    os.utime(existing.path, None)
                except OSError:
                    pass
                return CogCacheEntry(
                    url=validated_url,
                    cache_key=key,
                    path=existing.path,
                    size_bytes=existing.size_bytes,
                    sha256=digest,
                    hit=True,
                    elapsed_s=time.perf_counter() - t0,
                )
            if existing is not None:
                # Backing file disappeared on disk; remove stale index entry.
                self._entries.pop(key, None)
                self._bytes_cached = max(0, self._bytes_cached - existing.size_bytes)

            inflight = self._inflight.get(key)
            if inflight is None:
                inflight = _InflightDownload(event=threading.Event())
                self._inflight[key] = inflight
                leader = True

        if not leader:
            assert inflight is not None
            inflight.event.wait()
            if inflight.error is not None:
                raise inflight.error
            assert inflight.entry is not None
            with self._lock:
                self._hits += 1
                if key in self._entries:
                    self._entries.move_to_end(key)
            return CogCacheEntry(
                url=validated_url,
                cache_key=key,
                path=inflight.entry.path,
                size_bytes=inflight.entry.size_bytes,
                sha256=inflight.entry.sha256,
                hit=True,
                elapsed_s=time.perf_counter() - t0,
            )

        assert inflight is not None
        tmp_path: Path | None = None
        try:
            tmp_path, size_bytes, digest = self._stream_download(
                validated_url,
                key,
                timeout=eff_timeout,
                headers=headers,
            )
            final_path = self.cache_dir / f"{key}.tif"

            with self._lock:
                prev = self._entries.pop(key, None)
                if prev is not None:
                    self._bytes_cached = max(0, self._bytes_cached - prev.size_bytes)
                self._evict_until_fits_locked(needed_bytes=size_bytes)
                os.replace(tmp_path, final_path)
                tmp_path = None
                rec = _CachedRecord(
                    cache_key=key,
                    path=final_path,
                    size_bytes=size_bytes,
                    sha256=digest,
                )
                self._entries[key] = rec
                self._bytes_cached += size_bytes
                self._misses += 1
                self._bytes_downloaded += size_bytes

            entry = CogCacheEntry(
                url=validated_url,
                cache_key=key,
                path=final_path,
                size_bytes=size_bytes,
                sha256=digest,
                hit=False,
                elapsed_s=time.perf_counter() - t0,
            )
            inflight.entry = entry
            return entry
        except BaseException as exc:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            inflight.error = exc
            raise
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            inflight.event.set()

    def prefetch(
        self,
        urls: Iterable[str],
        *,
        max_workers: int | None = None,
        timeout: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, CogCacheEntry]:
        """Validate and concurrently prefetch multiple COG URLs into the local NVMe cache."""
        ordered_urls: list[str] = []
        seen: set[str] = set()
        for url in urls:
            # Validate all URLs upfront (fail closed before spinning up worker threads).
            validated = self._validate_url(url)
            if validated not in seen:
                seen.add(validated)
                ordered_urls.append(validated)

        if not ordered_urls:
            return {}

        workers = min(
            len(ordered_urls),
            self.max_workers if max_workers is None else int(max_workers),
        )
        if workers <= 1:
            return {
                u: self.get(u, timeout=timeout, headers=headers)
                for u in ordered_urls
            }

        results: dict[str, CogCacheEntry] = {}
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cog-prefetch") as pool:
            futures = {
                pool.submit(self.get, u, timeout=timeout, headers=headers): u
                for u in ordered_urls
            }
            for fut in as_completed(futures):
                u = futures[fut]
                results[u] = fut.result()

        return {u: results[u] for u in ordered_urls}

    def prefetch_paths(
        self,
        urls: Iterable[str],
        *,
        max_workers: int | None = None,
        timeout: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Path]:
        """Convenience wrapper returning ``{url: local_nvme_path}`` for prefetched COGs."""
        entries = self.prefetch(urls, max_workers=max_workers, timeout=timeout, headers=headers)
        return {url: entry.path for url, entry in entries.items()}

    def resolve_or_prefetch(
        self,
        path_or_url: str | Path,
        *,
        workdir: Path | None = None,
        inputs: Mapping[str, Path] | None = None,
        strict: bool | None = None,
        timeout: float | None = None,
    ) -> Path:
        """Resolve a local path (confined via ``netguard``) or prefetch a remote HTTPS COG."""
        raw = str(path_or_url).strip()
        parsed = urlparse(raw)
        if parsed.scheme.lower() in {"http", "https"} or raw.lower().startswith("/vsi"):
            return self.get(raw, timeout=timeout).path
        return validate_local_input_path(
            path_or_url,
            workdir=workdir,
            inputs=inputs,
            strict=strict,
        )

    @contextmanager
    def pin(self, url_or_key: str, *, is_cache_key: bool = False) -> Iterator[str]:
        """Pin an entry against LRU eviction while an open file handle reads it."""
        key = (
            url_or_key
            if is_cache_key
            else canonical_cog_cache_key(
                url_or_key,
                strip_auth_query_params=self.strip_auth_query_params,
            )
        )
        with self._lock:
            self._pinned[key] = self._pinned.get(key, 0) + 1
        try:
            yield key
        finally:
            with self._lock:
                remaining = self._pinned.get(key, 1) - 1
                if remaining <= 0:
                    self._pinned.pop(key, None)
                else:
                    self._pinned[key] = remaining

    def stats(self) -> CogCacheStats:
        """Return a thread-safe snapshot of cache utilization and counters."""
        with self._lock:
            return CogCacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                bytes_downloaded=self._bytes_downloaded,
                bytes_cached=self._bytes_cached,
                max_bytes=self.max_bytes,
                entry_count=len(self._entries),
            )

    def clear(self) -> int:
        """Remove all unpinned entries from the cache and return bytes reclaimed."""
        reclaimed = 0
        with self._lock:
            removable = [k for k in self._entries if self._pinned.get(k, 0) == 0]
            for key in removable:
                rec = self._entries.pop(key)
                rec.path.unlink(missing_ok=True)
                self._bytes_cached = max(0, self._bytes_cached - rec.size_bytes)
                reclaimed += rec.size_bytes
        return reclaimed


_FORBIDDEN_CLEAR_ROOTS: frozenset[str] = frozenset(
    {"/", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/opt", "/proc", "/root", "/sbin", "/sys", "/usr", "/var"}
)

DEFAULT_ML_CACHE_ENV_VARS: tuple[str, ...] = (
    "HF_HOME",
    "EARTH2STUDIO_CACHE",
    "TORCH_HOME",
    "XDG_CACHE_HOME",
)


def _dir_size_bytes(root: Path) -> int:
    total = 0
    for item in root.rglob("*"):
        if item.is_file() and not item.is_symlink():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _clear_directory_contents(directory: Path) -> int:
    resolved = directory.resolve(strict=False)
    if str(resolved) in _FORBIDDEN_CLEAR_ROOTS or len(resolved.parts) <= 1:
        raise ValueError(f"Refusing to clear protected system directory: {resolved}")
    if not resolved.exists():
        return 0
    if not resolved.is_dir():
        raise ValueError(f"Expected a directory to clear; got {resolved}")

    reclaimed = 0
    for child in list(resolved.iterdir()):
        try:
            if child.is_symlink() or child.is_file():
                size = 0 if child.is_symlink() else child.stat().st_size
                child.unlink(missing_ok=True)
                reclaimed += size
            elif child.is_dir():
                size = _dir_size_bytes(child)
                shutil.rmtree(child, ignore_errors=False)
                reclaimed += size
        except OSError:
            pass
    return reclaimed


def clear_stage_cache(
    stage_dirs: Iterable[str | Path] | None = None,
    *,
    cog_cache: CogCache | None = None,
    include_env_caches: bool = False,
    env_cache_vars: tuple[str, ...] = DEFAULT_ML_CACHE_ENV_VARS,
) -> dict[str, int]:
    """Evict Stage A caches before loading Stage B to prevent overlay/scratch ``ENOSPC`` (RS-16).

    Clears unpinned entries from ``cog_cache`` (if supplied), empties any explicitly listed
    ``stage_dirs`` (leaving the directories themselves intact), and optionally clears
    environment-configured ML cache directories (``HF_HOME``, ``EARTH2STUDIO_CACHE``,
    ``TORCH_HOME``, ``XDG_CACHE_HOME``). Returns ``{label: bytes_reclaimed}``.
    """
    report: dict[str, int] = {}
    if cog_cache is not None:
        report["cog_cache"] = cog_cache.clear()

    seen_dirs: set[Path] = set()
    for raw_dir in stage_dirs or ():
        target = Path(raw_dir)
        resolved = target.resolve(strict=False)
        if resolved in seen_dirs:
            continue
        seen_dirs.add(resolved)
        report[str(target)] = _clear_directory_contents(target)

    if include_env_caches:
        for var in env_cache_vars:
            raw = os.environ.get(var, "").strip()
            if not raw:
                continue
            target = Path(raw)
            resolved = target.resolve(strict=False)
            if resolved in seen_dirs:
                continue
            seen_dirs.add(resolved)
            report[var] = _clear_directory_contents(target)

    return report


# ---------------------------------------------------------------------------
# RS-20: Hardened GDAL Env, Safe Window Reads, and Zero-Feature Tile Filtering
# ---------------------------------------------------------------------------
HARDENED_GDAL_ENV_DEFAULTS: dict[str, str] = {
    "GDAL_HTTP_TIMEOUT": "45",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_NETCDF_BOTTOMUP": "NO",
}


def hardened_gdal_env(**overrides: Any) -> Any:
    """Return a hardened ``rasterio.Env`` context manager for remote COGs and NetCDFs (RS-20).

    Applies ``HARDENED_GDAL_ENV_DEFAULTS`` (bounded HTTP timeouts/retries, no
    remote directory scans on open, and ``GDAL_NETCDF_BOTTOMUP="NO"``) with
    optional caller overrides.
    """
    import rasterio

    opts: dict[str, Any] = dict(HARDENED_GDAL_ENV_DEFAULTS)
    opts.update(overrides)
    return rasterio.Env(**opts)


def safe_window_read(
    dataset: Any,
    window_or_bounds: Any,
    *,
    bands: int | list[int] | tuple[int, ...] | None = None,
    bounds_crs: Any | None = None,
) -> tuple[Any, Any, Any] | None:
    """Read a raster window clipped via ``win.intersection`` to prevent negative ``col_off`` hangs (RS-20).

    Accepts either a ``rasterio.windows.Window`` or a 4-tuple ``(minx, miny, maxx, maxy)``
    (optionally reprojected from ``bounds_crs`` to ``dataset.crs``). Clamps the window to
    ``Window(0, 0, dataset.width, dataset.height)`` via ``win.intersection`` so boundless
    negative-offset reads never stall GDAL on remote COGs. Returns
    ``(array, window_transform, clipped_window)`` or ``None`` if disjoint.
    """
    from rasterio.errors import WindowError
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    if isinstance(window_or_bounds, Window):
        win = window_or_bounds.round_offsets().round_lengths()
    else:
        minx, miny, maxx, maxy = (float(v) for v in window_or_bounds)
        if bounds_crs is not None and dataset.crs is not None and str(bounds_crs) != str(dataset.crs):
            minx, miny, maxx, maxy = transform_bounds(bounds_crs, dataset.crs, minx, miny, maxx, maxy)
        win = from_bounds(minx, miny, maxx, maxy, dataset.transform).round_offsets().round_lengths()

    full = Window(0, 0, dataset.width, dataset.height)
    try:
        clipped = win.intersection(full)
    except WindowError:
        return None

    if clipped.width <= 0 or clipped.height <= 0:
        return None

    if bands is None:
        arr = dataset.read(window=clipped, boundless=False)
    else:
        arr = dataset.read(bands, window=clipped, boundless=False)
    return arr, dataset.window_transform(clipped), clipped


def _extract_tile_bounds(tile: Any, tile_bounds_fn: Callable[[Any], tuple[float, float, float, float]] | None) -> tuple[float, float, float, float]:
    if tile_bounds_fn is not None:
        b = tile_bounds_fn(tile)
        return float(b[0]), float(b[1]), float(b[2]), float(b[3])
    if isinstance(tile, Mapping):
        for key in ("bbox", "bounds"):
            if key in tile and tile[key] is not None:
                b = tile[key]
                return float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if "geometry" in tile and tile["geometry"] is not None:
            geom = tile["geometry"]
            if hasattr(geom, "bounds"):
                b = geom.bounds
                return float(b[0]), float(b[1]), float(b[2]), float(b[3])
    if hasattr(tile, "bounds"):
        b = tile.bounds
        return float(b[0]), float(b[1]), float(b[2]), float(b[3])
    if isinstance(tile, (tuple, list)) and len(tile) == 4:
        return float(tile[0]), float(tile[1]), float(tile[2]), float(tile[3])
    raise ValueError(f"Cannot extract (minx, miny, maxx, maxy) bounds from tile: {tile!r}")


def filter_tiles_intersecting_points(
    tiles: Iterable[Any],
    points_xy: Any,
    *,
    pad_m: float = 0.0,
    tile_bounds_fn: Callable[[Any], tuple[float, float, float, float]] | None = None,
) -> list[Any]:
    """Drop zero-feature edge tiles whose padded bounding box contains no target points (RS-20).

    Parameters
    ----------
    tiles:
        Sequence of tile dicts (with ``bbox``/``bounds``), shapely geometries,
        or ``(minx, miny, maxx, maxy)`` tuples.
    points_xy:
        Array-like of shape ``(N, 2)`` containing ``(x, y)`` point coordinates in
        the same CRS as the tile bounds.
    pad_m:
        Optional symmetric buffer added around each tile's bounds before testing
        point containment (e.g., chip radius in meters or degrees).
    """
    import numpy as np

    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.size == 0:
        return []
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points_xy must have shape (N, 2), got {pts.shape}")

    finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    pts = pts[finite]
    if pts.shape[0] == 0:
        return []

    px = pts[:, 0]
    py = pts[:, 1]
    pad = float(pad_m)
    kept: list[Any] = []
    for tile in tiles:
        minx, miny, maxx, maxy = _extract_tile_bounds(tile, tile_bounds_fn)
        hits = (px >= minx - pad) & (px <= maxx + pad) & (py >= miny - pad) & (py <= maxy + pad)
        if bool(np.any(hits)):
            kept.append(tile)
    return kept
