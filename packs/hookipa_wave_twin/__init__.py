"""Hoʻokipa Surf & Coastal-Hazard Virtual Twin GPU Pack (Apache-2.0).

Exports bathymetry, public-domain orthophoto, live metocean (CDIP 187 Pauwela,
PacIOOS Maui SWAN, PacIOOS 3 km Hawaiʻi WRF, NOAA CO-OPS Kahului 1615680), and
NVIDIA Earth-2 15-day synoptic wind outlook helpers.
"""

from __future__ import annotations

from .bathymetry import (
    HOOKIPA_BATHY_ALLOWED_HOSTS,
    HookipaGridSpec,
    build_hookipa_bathymetry,
    export_hookipa_bathy_and_ortho,
    grid_to_utm,
    grid_to_wgs84,
    utm_to_grid,
    wgs84_to_grid,
)
from .earth2_wind import fetch_earth2_wind_outlook
from .metocean import (
    HOOKIPA_METOCEAN_ALLOWED_HOSTS,
    export_hookipa_metocean,
    fetch_hookipa_metocean,
)

try:
    from .tool import execute  # type: ignore[import-not-found]
except ImportError:
    execute = None  # type: ignore[assignment]

__all__ = [
    "HOOKIPA_BATHY_ALLOWED_HOSTS",
    "HOOKIPA_METOCEAN_ALLOWED_HOSTS",
    "HookipaGridSpec",
    "build_hookipa_bathymetry",
    "export_hookipa_bathy_and_ortho",
    "export_hookipa_metocean",
    "fetch_earth2_wind_outlook",
    "fetch_hookipa_metocean",
    "grid_to_utm",
    "grid_to_wgs84",
    "utm_to_grid",
    "wgs84_to_grid",
    "execute",
]
