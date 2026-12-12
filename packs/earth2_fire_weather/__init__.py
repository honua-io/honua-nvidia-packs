"""NVIDIA Earth-2 Two-Stage Fire-Weather Forecast & Downscaling Pack.

Stage A: `nvidia/fourcastnet3` (Apache-2.0) — global 0.25° 6-hourly probabilistic forecast.
Stage B: `nvidia/corrdiff-era5-hrrr` (OpenMDW-1.1) — 3 km CONUS stochastic downscaling ensemble.

Computes deterministic fire-weather physics (RH, VPD, Fosberg FWI, Simard/Nelson 10-hr
equilibrium fuel moisture & 10-hr time-lag dead fuel drying) and verifies quantitatively
against NOAA HRRR 3 km analysis, Santa Cruz surface stations, and SJSU WIRC 10-hr DFMC.
"""

from __future__ import annotations

__all__ = [
    "fire_weather_indices",
    "verify_hrrr_raws",
    "cascade_runner",
    "tool",
]
