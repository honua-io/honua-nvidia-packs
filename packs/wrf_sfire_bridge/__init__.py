"""Honua GP Pack: Real WRF-SFIRE ``wrfout`` -> Operational GIS Exposure Bridge.

Parses OpenWFM WRF-SFIRE NetCDF ``wrfout`` outputs (subgrid ``FXLAT``/``FXLONG`` with
``sr_x``/``sr_y`` trimming, ``TIGN_G`` ground ignition arrival time, ``FGRNHFX`` ground
heat flux, ``U10``/``V10`` fire-coupled 10 m winds, ``FMC_G`` fuel moisture, optional
``tr17_1`` smoke tracer), polygonizes arrival-time isochrones into WGS84 GeoParquet,
writes governed heat-flux COGs, and runs automated structure and evacuation-corridor
spatial exposure joins.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

from .exposure_join import build_exposure_products
from .tool import PROCESS_ID, execute
from .wrfout_parser import (
    WrfSfireDataset,
    build_czu_wrfout_benchmark,
    parse_wrfout_netcdf,
)

__all__ = [
    "PROCESS_ID",
    "WrfSfireDataset",
    "build_czu_wrfout_benchmark",
    "build_exposure_products",
    "execute",
    "parse_wrfout_netcdf",
]
