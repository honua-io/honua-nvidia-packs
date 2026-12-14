"""Honua GP Pack: Physics + Satellite Fuel Moisture Fusion (SJSU WIRC DFMC + 10 m S2 + S1 + 3DEP).

Ingests Adam Kochanski & SJSU WIRC's August 2020 2 km RAWS-assimilated Dead Fuel
Moisture Content (``fmrp_2020_08.nc``, CC BY 4.0, DOI ``10.31979/data.fg9p-zqbx``),
evaluates standalone 10 m Sentinel-2 optical curing vs. WIRC DFMC stratified by
closed coastal redwood canopy vs. open chaparral/grass, and performs strict
mean-preserving residual downscaling (``|delta_mean| < 1e-4`` per 2 km WIRC cell)
to produce a 10 m WUI fuel moisture surface.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

from .fusion_downscale import (
    UNDERSTORY_VALIDATION_GAP_DISCLOSURE,
    compute_optical_fuel_indices,
    compute_rothermel_shading_aspect_offset,
    compute_terrain_modifiers,
    evaluate_h2_canopy_stratified,
    mean_preserving_residual_downscale,
    open_clearing_anchored_downscale,
    run_fuel_moisture_fusion,
)
from .tool import PROCESS_ID, execute
from .wirc_dfmc_ingest import (
    WIRC_ATTRIBUTION,
    WircDfmcBundle,
    extract_wirc_hourly_at_points,
    ingest_wirc_dfmc,
)

__all__ = [
    "PROCESS_ID",
    "UNDERSTORY_VALIDATION_GAP_DISCLOSURE",
    "WIRC_ATTRIBUTION",
    "WircDfmcBundle",
    "compute_optical_fuel_indices",
    "compute_rothermel_shading_aspect_offset",
    "compute_terrain_modifiers",
    "evaluate_h2_canopy_stratified",
    "execute",
    "extract_wirc_hourly_at_points",
    "ingest_wirc_dfmc",
    "mean_preserving_residual_downscale",
    "open_clearing_anchored_downscale",
    "run_fuel_moisture_fusion",
]
