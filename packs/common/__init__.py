"""Shared runtime contract, COG caching/tiling, multi-sensor Clay, weights sync, and provenance."""

from .clay_multisensor import (
    CLAY_SENSOR_PROFILES,
    ClayEncodeResult,
    ClayMultiSensorEncoder,
    ClayRuntimeInfo,
    DualRingEmbedding,
    DualRingPoolingConfig,
    SensorKind,
    SensorProfile,
    pool_dual_ring_tokens,
    resolve_sensor_profile,
)
from .cog_cache import (
    CogCache,
    CogCacheBudgetExceededError,
    CogCacheEntry,
    CogCacheStats,
    canonical_cog_cache_key,
)
from .contract import (
    CancellationToken,
    GpContext,
    GpResult,
    GpStatus,
    JobCancelled,
    OutputSink,
    OutputSizeExceeded,
    create_local_context,
)
from .provenance import ProvenanceBuilder
from .tiling import TileWindow, iter_cog_windows, stitch_tile_mosaic

__all__ = [
    "CLAY_SENSOR_PROFILES",
    "CancellationToken",
    "ClayEncodeResult",
    "ClayMultiSensorEncoder",
    "ClayRuntimeInfo",
    "CogCache",
    "CogCacheBudgetExceededError",
    "CogCacheEntry",
    "CogCacheStats",
    "DualRingEmbedding",
    "DualRingPoolingConfig",
    "GpContext",
    "GpResult",
    "GpStatus",
    "JobCancelled",
    "OutputSink",
    "OutputSizeExceeded",
    "ProvenanceBuilder",
    "SensorKind",
    "SensorProfile",
    "TileWindow",
    "canonical_cog_cache_key",
    "create_local_context",
    "iter_cog_windows",
    "pool_dual_ring_tokens",
    "resolve_sensor_profile",
    "stitch_tile_mosaic",
]
