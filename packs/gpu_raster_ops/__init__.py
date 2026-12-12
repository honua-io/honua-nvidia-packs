"""GPU-Accelerated Raster & Surface Geoprocessing pack for Honua Server.

Implements all 11 Apache-2.0 PyTorch CUDA/CPU geoprocessing operations with
bounded-memory tiled GDAL/rasterio I/O, fast uncompressed COG staging, and
3-layer drill-down provenance:
  - ``surface.hillshade`` (Horn's 3x3 finite-difference illumination)
  - ``surface.viewshed`` (radial line-of-sight with Earth curvature & refraction)
  - ``raster.zonal-statistics`` (rasterized zone masks + GPU scatter_reduce)
  - ``surface.slope`` (Horn's 3x3 slope in degrees or percent)
  - ``surface.aspect`` (Horn's 3x3 compass azimuth [0, 360), flat -1.0)
  - ``surface.rugosity-tri`` (Riley Terrain Ruggedness Index)
  - ``surface.rugosity-tpi`` (masked-mean Topographic Position Index)
  - ``surface.roughness`` (3x3 valid neighborhood max - min)
  - ``raster.spectral-index`` (NDVI, NDWI, NDBI, SAVI, EVI, NBR, dNBR, NDMI)
  - ``raster.reclassify`` (vectorized range/exact LUT via torch.bucketize)
  - ``raster.map-algebra`` (safe AST-compiled vectorized tensor algebra)
"""

from __future__ import annotations

from .tool import PROCESS_ID, SUPPORTED_OPERATIONS, execute

__all__ = [
    "PROCESS_ID",
    "SUPPORTED_OPERATIONS",
    "execute",
]
