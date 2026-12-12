"""Unit tests for ``packs.common.cog_cache`` (RS-03)."""

from __future__ import annotations

import hashlib
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from packs.common.cog_cache import (
    CogCache,
    CogCacheBudgetExceededError,
    canonical_cog_cache_key,
)
from packs.common.netguard import LocalPathRejectedError, OutboundUrlRejectedError


class _FakeResponse:
    def __init__(self, payload: bytes, *, content_length: int | None = None, delay_s: float = 0.0) -> None:
        self._buf = io.BytesIO(payload)
        self._delay_s = delay_s
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)

    def read(self, n: int = -1) -> bytes:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        return self._buf.read(n)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        self._buf.close()


class _FakeOpener:
    def __init__(
        self,
        blobs: dict[str, bytes],
        *,
        delay_s: float = 0.0,
        advertise_content_length: bool = True,
    ) -> None:
        self.blobs = blobs
        self.delay_s = delay_s
        self.advertise_content_length = advertise_content_length
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def open(self, req: Any, timeout: float = 30.0) -> _FakeResponse:  # noqa: ARG002
        url = req.full_url if hasattr(req, "full_url") else str(req)
        with self._lock:
            self.calls.append(url)
        if url not in self.blobs:
            raise OSError(f"404 not found: {url}")
        data = self.blobs[url]
        cl = len(data) if self.advertise_content_length else None
        return _FakeResponse(data, content_length=cl, delay_s=self.delay_s)


def test_canonical_key_strips_sas_and_presigned_params() -> None:
    u1 = "https://naipeuwest.blob.core.windows.net/naip/ca_2020.tif?st=2026-01-01&se=2026-01-02&sig=abc123"
    u2 = "https://naipeuwest.blob.core.windows.net/naip/ca_2020.tif?st=2026-05-01&se=2026-05-02&sig=xyz999"
    assert canonical_cog_cache_key(u1) == canonical_cog_cache_key(u2)

    # Non-auth query params (e.g. WCS bbox) remain distinct!
    w1 = "https://edcintl.cr.usgs.gov/geoserver/mtbs/wcs?subset=Lat(37.0,37.3)&sig=a"
    w2 = "https://edcintl.cr.usgs.gov/geoserver/mtbs/wcs?subset=Lat(38.0,38.3)&sig=b"
    assert canonical_cog_cache_key(w1) != canonical_cog_cache_key(w2)


def test_netguard_enforced_before_network_and_cache(tmp_path: Path) -> None:
    opener = _FakeOpener({})
    cache = CogCache(
        tmp_path / "cog_cache",
        max_bytes=1024 * 1024,
        allowed_hosts=("sentinel-cogs.s3.us-west-2.amazonaws.com",),
        resolve_dns=False,
        opener_factory=lambda: opener,
    )

    # Rejects non-allowlisted host
    with pytest.raises(OutboundUrlRejectedError):
        cache.get("https://evil.example.com/tile.tif")

    # Rejects http://
    with pytest.raises(OutboundUrlRejectedError):
        cache.get("http://sentinel-cogs.s3.us-west-2.amazonaws.com/tile.tif")

    # Rejects IMDS IP literal
    with pytest.raises(OutboundUrlRejectedError):
        cache.get("https://169.254.169.254/latest/meta-data/")

    # Rejects /vsicurl/
    with pytest.raises(OutboundUrlRejectedError):
        cache.get("/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/tile.tif")

    assert opener.calls == []


def test_single_flight_deduplication_and_cache_hit(tmp_path: Path) -> None:
    url = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/naip/quad_01.tif"
    payload = b"II*\x00" + b"A" * 4096
    opener = _FakeOpener({url: payload}, delay_s=0.02)

    cache = CogCache(
        tmp_path / "cog_cache",
        max_bytes=64 * 1024,
        max_workers=8,
        allowed_hosts=("sentinel-cogs.s3.us-west-2.amazonaws.com",),
        resolve_dns=False,
        opener_factory=lambda: opener,
    )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(cache.get, url) for _ in range(12)]
        entries = [f.result() for f in futs]

    # Exactly ONE network download across 12 concurrent callers!
    assert len(opener.calls) == 1
    assert sum(1 for e in entries if not e.hit) == 1
    assert sum(1 for e in entries if e.hit) == 11

    expected_sha = hashlib.sha256(payload).hexdigest()
    for e in entries:
        assert e.path.is_file()
        assert e.path.read_bytes() == payload
        assert e.sha256 == expected_sha
        assert e.size_bytes == len(payload)

    # Second call with a re-signed SAS token still hits cache cleanly!
    resigned = f"{url}?sig=newtoken&se=2099-01-01"
    entry2 = cache.get(resigned)
    assert entry2.hit is True
    assert len(opener.calls) == 1


def test_lru_disk_budget_eviction_and_pinning(tmp_path: Path) -> None:
    u1 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/t1.tif"
    u2 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/t2.tif"
    u3 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/t3.tif"
    blobs = {u1: b"1" * 1000, u2: b"2" * 1000, u3: b"3" * 1000}
    opener = _FakeOpener(blobs)

    cache = CogCache(
        tmp_path / "cog_cache",
        max_bytes=2200,  # fits 2 entries, must evict 1 when 3rd arrives
        allowed_hosts=("sentinel-cogs.s3.us-west-2.amazonaws.com",),
        resolve_dns=False,
        opener_factory=lambda: opener,
    )

    e1 = cache.get(u1)
    e2 = cache.get(u2)
    # Touch u1 so u2 becomes LRU
    assert cache.get(u1).hit is True

    e3 = cache.get(u3)
    assert e3.path.is_file()
    assert e1.path.is_file()
    assert not e2.path.exists()

    st = cache.stats()
    assert st.evictions == 1
    assert st.bytes_cached == 2000
    assert st.entry_count == 2

    # Pin u1 and u3 -> fetching u2 must raise CogCacheBudgetExceededError without deleting pinned files!
    with cache.pin(u1), cache.pin(u3):
        with pytest.raises(CogCacheBudgetExceededError):
            cache.get(u2)
    assert e1.path.is_file()
    assert e3.path.is_file()


def test_oversized_cog_rejected_and_part_cleaned(tmp_path: Path) -> None:
    u_big = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/huge.tif"
    opener = _FakeOpener({u_big: b"X" * 5000}, advertise_content_length=False)

    cache = CogCache(
        tmp_path / "cog_cache",
        max_bytes=2048,
        chunk_bytes=512,
        allowed_hosts=("sentinel-cogs.s3.us-west-2.amazonaws.com",),
        resolve_dns=False,
        opener_factory=lambda: opener,
    )

    with pytest.raises(CogCacheBudgetExceededError):
        cache.get(u_big)

    # Zero lingering .part or .tif files
    assert list((tmp_path / "cog_cache").iterdir()) == []
    assert cache.stats().bytes_cached == 0


def test_concurrent_prefetch_and_startup_recovery(tmp_path: Path) -> None:
    urls = [f"https://sentinel-cogs.s3.us-west-2.amazonaws.com/quad_{i}.tif" for i in range(6)]
    blobs = {u: f"tile-{i}".encode() * 100 for i, u in enumerate(urls)}
    opener = _FakeOpener(blobs, delay_s=0.005)
    cache_dir = tmp_path / "nvme_cache"

    cache = CogCache(
        cache_dir,
        max_bytes=1024 * 1024,
        max_workers=4,
        allowed_hosts=("sentinel-cogs.s3.us-west-2.amazonaws.com",),
        resolve_dns=False,
        opener_factory=lambda: opener,
    )
    paths = cache.prefetch_paths(urls + [urls[0]])
    assert len(paths) == 6
    assert len(opener.calls) == 6
    for u, p in paths.items():
        assert p.read_bytes() == blobs[u]

    # Drop an orphaned .part file and restart cache -> should clean .part and reuse all 6 .tif hits!
    orphan = cache_dir / ".orphan.part"
    orphan.write_bytes(b"incomplete")
    opener2 = _FakeOpener(blobs)
    cache2 = CogCache(
        cache_dir,
        max_bytes=1024 * 1024,
        allowed_hosts=("sentinel-cogs.s3.us-west-2.amazonaws.com",),
        resolve_dns=False,
        opener_factory=lambda: opener2,
    )
    assert not orphan.exists()
    entries2 = cache2.prefetch(urls)
    assert all(e.hit for e in entries2.values())
    assert opener2.calls == []


def test_resolve_or_prefetch_local_strict_mode(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    inside = workdir / "local.tif"
    inside.write_bytes(b"ok")
    outside = tmp_path / "outside.tif"
    outside.write_bytes(b"nope")

    cache = CogCache(
        tmp_path / "cache",
        max_bytes=65536,
        allowed_hosts=("sentinel-cogs.s3.us-west-2.amazonaws.com",),
        resolve_dns=False,
    )

    assert cache.resolve_or_prefetch(inside, workdir=workdir, strict=True) == inside
    with pytest.raises(LocalPathRejectedError):
        cache.resolve_or_prefetch(outside, workdir=workdir, strict=True)
    with pytest.raises(OutboundUrlRejectedError):
        cache.resolve_or_prefetch("/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/a.tif", workdir=workdir)


def test_clear_stage_cache_evicts_stage_dirs_env_caches_and_cog_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from packs.common.cog_cache import clear_stage_cache

    url = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/stage_a.tif"
    opener = _FakeOpener({url: b"A" * 2048})
    cog_cache = CogCache(
        tmp_path / "cog_cache",
        max_bytes=64 * 1024,
        allowed_hosts=("sentinel-cogs.s3.us-west-2.amazonaws.com",),
        resolve_dns=False,
        opener_factory=lambda: opener,
    )
    cog_cache.get(url)

    stage_dir = tmp_path / "stage_a_scratch"
    stage_dir.mkdir()
    (stage_dir / "corrdiff.bin").write_bytes(b"B" * 4096)

    hf_dir = tmp_path / "hf_cache"
    (hf_dir / "hub").mkdir(parents=True)
    (hf_dir / "hub" / "model.safetensors").write_bytes(b"C" * 1024)
    monkeypatch.setenv("HF_HOME", str(hf_dir))
    monkeypatch.delenv("EARTH2STUDIO_CACHE", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    reclaimed = clear_stage_cache([stage_dir], cog_cache=cog_cache, include_env_caches=True)
    assert reclaimed["cog_cache"] == 2048
    assert reclaimed[str(stage_dir)] == 4096
    assert reclaimed["HF_HOME"] == 1024
    # Root directories remain intact for Stage B writes
    assert stage_dir.is_dir() and list(stage_dir.iterdir()) == []
    assert hf_dir.is_dir() and list(hf_dir.iterdir()) == []

    # Protected system directories are refused
    with pytest.raises(ValueError, match="protected system directory"):
        clear_stage_cache(["/"])


def test_local_context_stage_checkpoint_protocol(tmp_path: Path) -> None:
    from packs.common.contract import create_local_context

    ctx = create_local_context(params={}, workdir=tmp_path)
    assert ctx.checkpoint is not None
    ckpt_file = tmp_path / "features.npz"
    ckpt_file.write_bytes(b"NPZDATA")

    rec = ctx.checkpoint.save("stage1_gpu", ckpt_file)
    assert rec.stage_name == "stage1_gpu"
    assert rec.artifact_name == "ckpt_stage1_gpu_features.npz"
    assert rec.size_bytes == 7
    assert len(ctx.checkpoint.saved) == 1

    with pytest.raises(FileNotFoundError):
        ctx.checkpoint.save("stage2", tmp_path / "missing.npz")
