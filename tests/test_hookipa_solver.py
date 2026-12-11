"""Physics & numerical verification tests for `packs.hookipa_wave_twin.solver`.

Verifies:
  - Linear Airy dispersion solver accuracy across shallow, intermediate & deep water
  - Exact lake-at-rest C-property preservation over steep reef + bluff bathymetry
  - Shoaling & breaking onset (`foam` near zero offshore, strong in surf zone) on a
    canonical planar beach slope with zero NaNs / blowups over 500+ steps
  - Wet/dry shoreline run-up response (larger swell + higher tide -> higher R2%)
  - Multi-component directional wave group synthesis & RGBA8 frame packing roundtrip
  - Seamless periodic loop cross-fade continuity between last and first exported frames
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from packs.hookipa_wave_twin.solver import (
    GRAVITY,
    SolverConfig,
    SwellComponent,
    build_spectral_components,
    make_synthetic_hookipa_bathy,
    pack_rgba8_frame,
    run_wave_simulation,
    solve_linear_dispersion,
    unpack_rgba8_frame,
)


def test_linear_dispersion_relation_accuracy() -> None:
    for period_s, depth_m in [(16.0, 25.0), (14.0, 12.0), (10.0, 3.0), (8.0, 40.0)]:
        omega = 2.0 * math.pi / period_s
        k = solve_linear_dispersion(omega, depth_m)
        lhs = omega * omega
        rhs = GRAVITY * k * math.tanh(k * depth_m)
        assert abs(lhs - rhs) / lhs < 1e-6


def test_spectral_components_target_energy() -> None:
    cfg = SolverConfig(
        primary_swell=SwellComponent(hs_m=2.4, tp_s=15.0, dp_deg=315.0),
        secondary_swell=SwellComponent(hs_m=1.0, tp_s=10.0, dp_deg=25.0),
    )
    comps = build_spectral_components(cfg, h_offshore=25.0)
    assert len(comps) == 20
    hs_reconstructed = 4.0 * math.sqrt(0.5 * sum(c["amp"] ** 2 for c in comps))
    expected_hs = math.hypot(2.4, 1.0)
    assert abs(hs_reconstructed - expected_hs) < 1e-4
    # All components must propagate shoreward (+y)
    assert all(c["ky"] > 0.0 for c in comps)


def test_lake_at_rest_well_balanced_zero_spurious_waves() -> None:
    bathy = make_synthetic_hookipa_bathy(nx=80, ny=64)
    res = run_wave_simulation(
        bathy,
        SolverConfig(
            dx=5.0,
            dy=5.0,
            primary_swell=SwellComponent(hs_m=0.0, tp_s=14.0, dp_deg=325.0),
            spinup_s=12.0,
            record_s=4.0,
            blend_s=0.0,
            frame_stride=1,
            enable_boussinesq=True,
        ),
    )
    assert np.all(np.isfinite(res.hs_grid_m))
    assert np.all(np.isfinite(res.foam_max))
    assert float(res.hs_grid_m.max()) < 1e-3
    assert float(res.vel_max_mag.max()) < 1e-3


def test_planar_slope_shoaling_breaking_and_stability() -> None:
    """Verify shoaling amplification, depth-limited breaking onset, and 500+ step stability."""
    ny, nx = 140, 20
    y = np.linspace(0.0, 1.0, ny, dtype=np.float32)[:, None]
    # Planar slope from -18 m offshore to +3 m dry beach
    slope = np.broadcast_to(-18.0 * (1.0 - y) + 3.0 * np.clip((y - 0.84) / 0.16, 0.0, 1.0), (ny, nx)).copy()

    res = run_wave_simulation(
        slope,
        SolverConfig(
            dx=5.0,
            dy=5.0,
            axis_x_utm=(1.0, 0.0),
            axis_y_utm=(0.0, -1.0),
            primary_swell=SwellComponent(hs_m=1.5, tp_s=14.0, dp_deg=0.0, spread_deg=5.0),
            spinup_s=75.0,
            record_s=24.0,
            blend_s=2.0,
            output_fps=4.0,
            frame_stride=1,
            enable_boussinesq=True,
        ),
    )
    assert res.runtime.num_steps >= 500
    assert np.all(np.isfinite(res.hs_grid_m))
    assert np.all(np.isfinite(res.foam_max))
    assert np.all(np.isfinite(res.vel_max_mag))
    assert np.all(np.isfinite(res.runup_r2_m))

    mid = nx // 2
    hs_prof = res.hs_grid_m[:, mid]
    foam_prof = res.foam_max[:, mid]

    # Deep water near offshore boundary should remain unbroken (foam near zero)
    assert float(foam_prof[12:28].max()) < 0.05
    # Surf zone (shallow water down to shoreline) must ignite breaking whitewater foam
    assert float(foam_prof[85:135].max()) > 0.45
    # Wave energy must reach the surf zone and decay after breaking into shoreline swash
    assert float(hs_prof[70:115].max()) > 0.70
    assert float(np.median(res.runup_r2_m)) > 0.05
    # Dry upper beach cells stay zero wave height
    assert float(hs_prof[-3:].max()) < 1e-3


def test_higher_tide_and_swell_increases_shoreline_runup() -> None:
    bathy = make_synthetic_hookipa_bathy(nx=64, ny=56)
    res_low = run_wave_simulation(
        bathy,
        SolverConfig(
            tide_m=0.0,
            primary_swell=SwellComponent(hs_m=1.1, tp_s=11.0, dp_deg=25.0),
            spinup_s=36.0,
            record_s=12.0,
            blend_s=2.0,
            frame_stride=1,
        ),
    )
    res_king = run_wave_simulation(
        bathy,
        SolverConfig(
            tide_m=0.95,
            primary_swell=SwellComponent(hs_m=3.2, tp_s=16.0, dp_deg=320.0),
            spinup_s=36.0,
            record_s=12.0,
            blend_s=2.0,
            frame_stride=1,
        ),
    )
    assert float(np.percentile(res_king.runup_r2_m, 75)) > float(np.percentile(res_low.runup_r2_m, 75)) + 0.6
    assert float(res_king.hs_grid_m.max()) > float(res_low.hs_grid_m.max())


def test_rgba8_packing_roundtrip_and_loop_continuity() -> None:
    rng = np.random.default_rng(42)
    eta = rng.uniform(-3.5, 3.5, size=(32, 48)).astype(np.float32)
    foam = rng.uniform(0.0, 1.0, size=(32, 48)).astype(np.float32)
    vel = rng.uniform(0.0, 6.0, size=(32, 48)).astype(np.float32)

    packed = pack_rgba8_frame(eta, foam, vel)
    assert packed.dtype == np.uint8
    assert packed.shape == (32, 48, 4)

    eta_rt, foam_rt, vel_rt = unpack_rgba8_frame(packed)
    assert float(np.max(np.abs(eta - eta_rt))) < 2e-4
    assert float(np.max(np.abs(foam - foam_rt))) < 5e-3
    assert float(np.max(np.abs(vel - vel_rt))) < 0.04

    # Check periodic loop export on a quick synthetic run
    bathy = make_synthetic_hookipa_bathy(nx=64, ny=48)
    res = run_wave_simulation(
        bathy,
        SolverConfig(
            primary_swell=SwellComponent(hs_m=1.8, tp_s=13.0, dp_deg=320.0),
            spinup_s=28.0,
            record_s=8.0,
            blend_s=2.0,
            output_fps=4.0,
            frame_stride=2,
        ),
    )
    assert res.frames_rgba.shape == (32, 24, 32, 4)
    # Last frame and first frame should be smooth (no abrupt discontinuity)
    e_first, _, _ = unpack_rgba8_frame(res.frames_rgba[0])
    e_last, _, _ = unpack_rgba8_frame(res.frames_rgba[-1])
    e_second, _, _ = unpack_rgba8_frame(res.frames_rgba[1])
    wrap_diff = float(np.mean(np.abs(e_first - e_last)))
    step_diff = float(np.mean(np.abs(e_second - e_first)))
    assert wrap_diff <= max(step_diff * 2.5, 0.15)


def test_invalid_bathymetry_raises() -> None:
    bad = np.full((16, 16), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="NaN"):
        run_wave_simulation(bad)
