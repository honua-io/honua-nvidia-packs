"""GPU-Accelerated Raster & Surface Geoprocessing pilot pack for Honua Server.

Implements three Apache-2.0 PyTorch CUDA/CPU geoprocessing operations with
bounded-memory tiled GDAL/rasterio I/O and 3-layer drill-down provenance:
  - ``surface.hillshade`` (Horn's 3x3 finite-difference illumination)
  - ``surface.viewshed`` (radial line-of-sight with Earth curvature & refraction)
  - ``raster.zonal-statistics`` (rasterized zone masks + GPU scatter_reduce)
"""

from __future__ import annotations

from .tool import PROCESS_ID, SUPPORTED_OPERATIONS, execute

__all__ = [
    "PROCESS_ID",
    "SUPPORTED_OPERATIONS",
    "execute",
]
