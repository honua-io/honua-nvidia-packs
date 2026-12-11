"""GPU-accelerated Phase-Resolving Wave Solver for Ho'okipa Beach Park, Maui.

Implements a 2nd-order well-balanced Nonlinear Shallow-Water + Madsen-Sorensen
Boussinesq dispersion + Kennedy eddy-viscosity wave breaking + wet/dry shoreline
run-up solver on a shore-normal rotated topobathymetric grid.

Execution backends (auto-selected in order):
  1. PyTorch CUDA (`pytorch-cuda`) when `torch` is installed and a CUDA GPU is present.
  2. PyTorch CPU (`pytorch-cpu`) when `torch` is installed without CUDA.
  3. Vectorized NumPy float32 (`numpy-cpu`) fallback for lightweight local environments.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

GRAVITY = 9.80665
ETA_MIN_M = -4.0
ETA_MAX_M = 4.0
VEL_MAX_MS = 8.0


@dataclass(frozen=True)
class SwellComponent:
    """Single offshore wave partition (meteorological 'coming-from' direction in deg)."""

    hs_m: float
    tp_s: float
    dp_deg: float
    spread_deg: float = 18.0


@dataclass(frozen=True)
class SolverConfig:
    """Configuration for a Ho'okipa phase-resolving wave simulation."""

    dx: float = 5.0
    dy: float = 5.0
    tide_m: float = 0.0
    # Unit vectors of the rotated grid in UTM (East, North) meters.
    # Default: Ho'okipa shore-normal facing ~345 deg NNW -> +x points ~075 deg ENE, +y points ~165 deg SSE.
    axis_x_utm: tuple[float, float] = (0.9659258, 0.2588190)
    axis_y_utm: tuple[float, float] = (0.2588190, -0.9659258)
    primary_swell: SwellComponent = field(
        default_factory=lambda: SwellComponent(hs_m=2.0, tp_s=14.0, dp_deg=325.0)
    )
    secondary_swell: SwellComponent | None = None
    spinup_s: float = 84.0
    record_s: float = 24.0
    blend_s: float = 3.0
    output_fps: float = 4.0
    frame_stride: int = 2
    cfl: float = 0.36
    enable_boussinesq: bool = True
    manning_n: float = 0.024
    sponge_cells: int = 10
    wavemaker_cells: int = 10
    seed: int = 2026
    prefer_backend: str = "auto"  # "auto" | "torch" | "numpy"


@dataclass(frozen=True)
class SolverRuntimeInfo:
    backend: str
    device: str
    model_id: str
    peak_vram_mb: float
    wall_time_s: float
    num_steps: int
    dt_s: float


@dataclass
class WaveSimulationResult:
    """Complete physical output & packed animation frames from one solver run."""

    nx: int
    ny: int
    dx: float
    dy: float
    tide_m: float
    runtime: SolverRuntimeInfo
    # Full-resolution (ny, nx) float32 stationary-window diagnostics
    hs_grid_m: np.ndarray
    hmax_grid_m: np.ndarray
    hb_grid_m: np.ndarray
    foam_mean: np.ndarray
    foam_max: np.ndarray
    vel_mean_x: np.ndarray
    vel_mean_y: np.ndarray
    vel_max_mag: np.ndarray
    energy_flux_x: np.ndarray
    energy_flux_y: np.ndarray
    wet_fraction: np.ndarray
    max_water_elev_m: np.ndarray
    # Shoreline run-up elevation arrays (length nx)
    runup_r2_m: np.ndarray
    runup_max_m: np.ndarray
    runup_shoreline_y: np.ndarray
    # Compact RGBA8 animation frames: shape (num_frames, frame_ny, frame_nx, 4) uint8
    frames_rgba: np.ndarray
    frame_nx: int
    frame_ny: int
    frame_stride: int
    fps: float
    eta_min_m: float = ETA_MIN_M
    eta_max_m: float = ETA_MAX_M
    vel_max_ms: float = VEL_MAX_MS
    spectral_components: list[dict[str, float]] = field(default_factory=list)

    def frame_meta(self, frames_url: str = "wave_frames.bin") -> dict[str, Any]:
        num_frames = int(self.frames_rgba.shape[0])
        return {
            "numFrames": num_frames,
            "nx": int(self.frame_nx),
            "ny": int(self.frame_ny),
            "gridNx": int(self.nx),
            "gridNy": int(self.ny),
            "frameStride": int(self.frame_stride),
            "fps": float(self.fps),
            "loopDurationSec": round(num_frames / max(self.fps, 1e-6), 3),
            "format": "rgba8",
            "bytesPerCell": 4,
            "totalBytes": int(self.frames_rgba.nbytes),
            "etaMinM": float(self.eta_min_m),
            "etaMaxM": float(self.eta_max_m),
            "velMaxMs": float(self.vel_max_ms),
            "tideM": float(self.tide_m),
            "framesUrl": frames_url,
            "channelLayout": {
                "R": "eta high byte (uint16 big-endian normalized to [etaMinM, etaMaxM])",
                "G": "eta low byte (eta = etaMinM + ((R*256 + G)/65535) * (etaMaxM - etaMinM))",
                "B": "breaking_foam in [0..255] -> [0.0, 1.0]",
                "A": "vel_mag in [0..255] -> [0.0, velMaxMs] m/s",
            },
        }

    def write_frames(self, bin_path: Path, meta_path: Path, *, frames_url: str | None = None) -> dict[str, Any]:
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        bin_path.write_bytes(np.ascontiguousarray(self.frames_rgba, dtype=np.uint8).tobytes())
        meta = self.frame_meta(frames_url=frames_url or bin_path.name)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta


def solve_linear_dispersion(omega: float, depth_m: float) -> float:
    """Solve omega^2 = g * k * tanh(k * h) via Newton-Raphson for wavenumber k (rad/m)."""
    h = max(float(depth_m), 0.25)
    w2 = max(float(omega) ** 2, 1e-8)
    # Fenton & McKee initial guess
    k_deep = w2 / GRAVITY
    k = k_deep / math.sqrt(math.tanh(max(k_deep * h, 1e-4) ** 0.75)) ** (4.0 / 3.0)
    k = max(k, omega / math.sqrt(GRAVITY * h) * 0.5)
    for _ in range(10):
        kh = min(k * h, 40.0)
        th = math.tanh(kh)
        sech2 = 1.0 - th * th
        f = GRAVITY * k * th - w2
        df = GRAVITY * (th + kh * sech2)
        if abs(df) < 1e-12:
            break
        k_next = k - f / df
        if k_next <= 0:
            k_next = 0.5 * k
        if abs(k_next - k) < 1e-9 * k:
            k = k_next
            break
        k = k_next
    return float(k)


def _jonswap_weights(freqs: np.ndarray, fp: float, gamma: float = 3.3) -> np.ndarray:
    """Compute normalized JONSWAP spectral energy weights across discrete frequencies."""
    sigma = np.where(freqs <= fp, 0.07, 0.09)
    r = np.exp(-0.5 * ((freqs - fp) / (sigma * fp)) ** 2)
    alpha_shape = (freqs / fp) ** (-5.0) * np.exp(-1.25 * (freqs / fp) ** (-4.0)) * (gamma ** r)
    alpha_shape = np.maximum(alpha_shape, 1e-12)
    return alpha_shape / np.sum(alpha_shape)


def build_spectral_components(
    config: SolverConfig,
    h_offshore: float,
) -> list[dict[str, float]]:
    """Synthesize multi-component directional wave group harmonics for the offshore wavemaker."""
    rng = np.random.default_rng(config.seed)
    ax_e, ax_n = config.axis_x_utm
    ay_e, ay_n = config.axis_y_utm
    ax_norm = math.hypot(ax_e, ax_n) or 1.0
    ay_norm = math.hypot(ay_e, ay_n) or 1.0
    ax_e, ax_n = ax_e / ax_norm, ax_n / ax_norm
    ay_e, ay_n = ay_e / ay_norm, ay_n / ay_norm

    partitions: list[tuple[SwellComponent, int]] = []
    if config.primary_swell.hs_m > 1e-4:
        partitions.append((config.primary_swell, 14))
    if config.secondary_swell is not None and config.secondary_swell.hs_m > 1e-4:
        partitions.append((config.secondary_swell, 6))

    components: list[dict[str, float]] = []
    for part, n_comp in partitions:
        fp = 1.0 / max(part.tp_s, 3.0)
        freqs = np.linspace(0.76 * fp, 1.38 * fp, n_comp)
        weights = _jonswap_weights(freqs, fp, gamma=3.3)
        # Target significant wave height: Hs = 4 * sqrt(sum(0.5 * a_m^2)) -> sum(a_m^2) = Hs^2 / 8
        total_a2 = (part.hs_m ** 2) / 8.0
        amps = np.sqrt(total_a2 * weights)

        # Deterministic directional spread around mean coming-from direction Dp
        dir_offsets = np.linspace(-part.spread_deg, part.spread_deg, n_comp)
        rng.shuffle(dir_offsets)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=n_comp)

        for idx in range(n_comp):
            f_m = float(freqs[idx])
            omega = 2.0 * math.pi * f_m
            k = solve_linear_dispersion(omega, h_offshore)
            dir_from = (part.dp_deg + float(dir_offsets[idx])) % 360.0
            dir_toward_rad = math.radians((dir_from + 180.0) % 360.0)
            # Meteorological/compass vector in UTM (East, North)
            ux_utm = math.sin(dir_toward_rad)
            uy_utm = math.cos(dir_toward_rad)
            # Project onto local grid axes (+x alongshore, +y shoreward)
            cx = ux_utm * ax_e + uy_utm * ax_n
            cy = ux_utm * ay_e + uy_utm * ay_n
            # Clamp shoreward component so offshore boundary waves always propagate inward (+y)
            if cy < 0.25:
                cy = 0.25
                mag = math.hypot(cx, cy)
                cx /= mag
                cy /= mag
            kx = k * cx
            ky = k * cy
            components.append(
                {
                    "amp": float(amps[idx]),
                    "omega": float(omega),
                    "k": float(k),
                    "kx": float(kx),
                    "ky": float(ky),
                    "phase": float(phases[idx]),
                    "dir_from_deg": float(dir_from),
                }
            )
    return components


class _ArrayOps:
    """Minimal unified tensor backend over PyTorch (CUDA/CPU) and NumPy float32."""

    def __init__(self, prefer: str = "auto") -> None:
        self.torch = None
        self.device = None
        self.backend = "numpy-cpu"
        self.device_label = "cpu (numpy)"

        if prefer in ("auto", "torch"):
            try:
                import torch  # type: ignore[import-not-found]

                self.torch = torch
                if torch.cuda.is_available():
                    self.device = torch.device("cuda:0")
                    self.backend = "pytorch-cuda"
                    self.device_label = f"cuda:0 ({torch.cuda.get_device_name(0)})"
                    torch.cuda.reset_peak_memory_stats(self.device)
                else:
                    self.device = torch.device("cpu")
                    self.backend = "pytorch-cpu"
                    self.device_label = "cpu (pytorch)"
            except ImportError:
                pass

    @property
    def is_torch(self) -> bool:
        return self.torch is not None

    def tensor(self, arr: np.ndarray) -> Any:
        a = np.asarray(arr, dtype=np.float32)
        if self.torch is not None:
            return self.torch.as_tensor(a, dtype=self.torch.float32, device=self.device)
        return a.copy()

    def zeros(self, shape: tuple[int, ...]) -> Any:
        if self.torch is not None:
            return self.torch.zeros(shape, dtype=self.torch.float32, device=self.device)
        return np.zeros(shape, dtype=np.float32)

    def ones(self, shape: tuple[int, ...]) -> Any:
        if self.torch is not None:
            return self.torch.ones(shape, dtype=self.torch.float32, device=self.device)
        return np.ones(shape, dtype=np.float32)

    def to_numpy(self, x: Any) -> np.ndarray:
        if self.torch is not None:
            return x.detach().cpu().numpy().astype(np.float32, copy=False)
        return np.asarray(x, dtype=np.float32)

    def maximum(self, a: Any, b: Any) -> Any:
        if self.torch is not None:
            if not isinstance(b, self.torch.Tensor):
                return self.torch.clamp(a, min=float(b))
            return self.torch.maximum(a, b)
        return np.maximum(a, b)

    def minimum(self, a: Any, b: Any) -> Any:
        if self.torch is not None:
            if not isinstance(b, self.torch.Tensor):
                return self.torch.clamp(a, max=float(b))
            return self.torch.minimum(a, b)
        return np.minimum(a, b)

    def clamp(self, x: Any, lo: float, hi: float) -> Any:
        if self.torch is not None:
            return self.torch.clamp(x, min=lo, max=hi)
        return np.clip(x, lo, hi)

    def abs(self, x: Any) -> Any:
        return self.torch.abs(x) if self.torch is not None else np.abs(x)

    def sqrt(self, x: Any) -> Any:
        return self.torch.sqrt(x) if self.torch is not None else np.sqrt(x)

    def where(self, cond: Any, a: Any, b: Any) -> Any:
        return self.torch.where(cond, a, b) if self.torch is not None else np.where(cond, a, b)

    def cos(self, x: Any) -> Any:
        return self.torch.cos(x) if self.torch is not None else np.cos(x)

    def pad_edge(self, x: Any, py: int, px: int) -> Any:
        if self.torch is not None:
            t = x.unsqueeze(0).unsqueeze(0)
            p = self.torch.nn.functional.pad(t, (px, px, py, py), mode="replicate")
            return p[0, 0]
        return np.pad(x, ((py, py), (px, px)), mode="edge")

    def minmod(self, a: Any, b: Any) -> Any:
        if self.torch is not None:
            same = (a * b) > 0.0
            mag = self.torch.minimum(self.torch.abs(a), self.torch.abs(b))
            return self.torch.where(same, self.torch.sign(a) * mag, self.torch.zeros_like(a))
        same = (a * b) > 0.0
        mag = np.minimum(np.abs(a), np.abs(b))
        return np.where(same, np.sign(a) * mag, 0.0).astype(np.float32)

    def peak_vram_mb(self) -> float:
        if self.torch is not None and self.backend == "pytorch-cuda":
            return round(float(self.torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0), 2)
        return 0.0


def _desingularize_vel(ops: _ArrayOps, H: Any, P: Any, Q: Any, eps: float = 0.04) -> tuple[Any, Any]:
    """Smooth Tikhonov velocity desingularization preventing spikes at thin wet/dry tips."""
    inv_h = H / (H * H + (eps * eps))
    u = ops.clamp(P * inv_h, -VEL_MAX_MS, VEL_MAX_MS)
    v = ops.clamp(Q * inv_h, -VEL_MAX_MS, VEL_MAX_MS)
    wet = H > 1e-4
    u = ops.where(wet, u, 0.0)
    v = ops.where(wet, v, 0.0)
    return u, v


def _compute_rhs(
    ops: _ArrayOps,
    H: Any,
    P: Any,
    Q: Any,
    z_eff: Any,
    dx: float,
    dy: float,
    g: float = GRAVITY,
) -> tuple[Any, Any, Any]:
    """2nd-order MUSCL + Audusse well-balanced hydrostatic reconstruction + Rusanov fluxes."""
    u, v = _desingularize_vel(ops, H, P, Q)
    eta = H + z_eff

    # ---------------- X-direction fluxes (between i and i+1) ----------------
    H_px = ops.pad_edge(H, 0, 2)
    eta_px = ops.pad_edge(eta, 0, 2)
    u_px = ops.pad_edge(u, 0, 2)
    v_px = ops.pad_edge(v, 0, 2)

    # Slopes at cells [1:-1] (length nx + 2)
    dH_x = ops.minmod(H_px[:, 1:-1] - H_px[:, :-2], H_px[:, 2:] - H_px[:, 1:-1])
    deta_x = ops.minmod(eta_px[:, 1:-1] - eta_px[:, :-2], eta_px[:, 2:] - eta_px[:, 1:-1])
    du_x = ops.minmod(u_px[:, 1:-1] - u_px[:, :-2], u_px[:, 2:] - u_px[:, 1:-1])
    dv_x = ops.minmod(v_px[:, 1:-1] - v_px[:, :-2], v_px[:, 2:] - v_px[:, 1:-1])

    # Disable slope on dry neighbors to preserve positivity & C-property strictly
    wet_mid = H_px[:, 1:-1] > 0.02
    wet_l = H_px[:, :-2] > 0.02
    wet_r = H_px[:, 2:] > 0.02
    both_wet_x = wet_mid & wet_l & wet_r
    dH_x = ops.where(both_wet_x, dH_x, 0.0)
    deta_x = ops.where(both_wet_x, deta_x, 0.0)
    du_x = ops.where(both_wet_x, du_x, 0.0)
    dv_x = ops.where(both_wet_x, dv_x, 0.0)

    # Left & Right reconstructed states at nx + 1 interfaces
    H_L = ops.maximum(H_px[:, 1:-2] + 0.5 * dH_x[:, :-1], 0.0)
    H_R = ops.maximum(H_px[:, 2:-1] - 0.5 * dH_x[:, 1:], 0.0)
    eta_L = eta_px[:, 1:-2] + 0.5 * deta_x[:, :-1]
    eta_R = eta_px[:, 2:-1] - 0.5 * deta_x[:, 1:]
    z_L = eta_L - H_L
    z_R = eta_R - H_R
    u_L = u_px[:, 1:-2] + 0.5 * du_x[:, :-1]
    u_R = u_px[:, 2:-1] - 0.5 * du_x[:, 1:]
    v_L = v_px[:, 1:-2] + 0.5 * dv_x[:, :-1]
    v_R = v_px[:, 2:-1] - 0.5 * dv_x[:, 1:]

    # Audusse hydrostatic reconstruction
    z_star = ops.maximum(z_L, z_R)
    H_Ls = ops.maximum(H_L + z_L - z_star, 0.0)
    H_Rs = ops.maximum(H_R + z_R - z_star, 0.0)

    c_L = ops.sqrt(g * H_Ls)
    c_R = ops.sqrt(g * H_Rs)
    a_x = ops.maximum(ops.abs(u_L) + c_L, ops.abs(u_R) + c_R)

    FH_x = 0.5 * (H_Ls * u_L + H_Rs * u_R) - 0.5 * a_x * (H_Rs - H_Ls)
    FP_x = (
        0.5 * (H_Ls * u_L * u_L + 0.5 * g * H_Ls * H_Ls + H_Rs * u_R * u_R + 0.5 * g * H_Rs * H_Rs)
        - 0.5 * a_x * (H_Rs * u_R - H_Ls * u_L)
    )
    FQ_x = 0.5 * (H_Ls * u_L * v_L + H_Rs * u_R * v_R) - 0.5 * a_x * (H_Rs * v_R - H_Ls * v_L)

    # Audusse 2nd-order well-balanced bed-slope source in x
    # For cell i: right interface is [:, 1:], left interface is [:, :-1]
    S_x = (0.5 * g / dx) * (
        (H_Ls[:, 1:] * H_Ls[:, 1:] - H_L[:, 1:] * H_L[:, 1:])
        + (H_R[:, :-1] * H_R[:, :-1] - H_Rs[:, :-1] * H_Rs[:, :-1])
        - (H_L[:, 1:] + H_R[:, :-1]) * (z_L[:, 1:] - z_R[:, :-1])
    )

    dH_dt = -(FH_x[:, 1:] - FH_x[:, :-1]) / dx
    dP_dt = -(FP_x[:, 1:] - FP_x[:, :-1]) / dx + S_x
    dQ_dt = -(FQ_x[:, 1:] - FQ_x[:, :-1]) / dx

    # ---------------- Y-direction fluxes (between j and j+1) ----------------
    H_py = ops.pad_edge(H, 2, 0)
    eta_py = ops.pad_edge(eta, 2, 0)
    u_py = ops.pad_edge(u, 2, 0)
    v_py = ops.pad_edge(v, 2, 0)

    dH_y = ops.minmod(H_py[1:-1, :] - H_py[:-2, :], H_py[2:, :] - H_py[1:-1, :])
    deta_y = ops.minmod(eta_py[1:-1, :] - eta_py[:-2, :], eta_py[2:, :] - eta_py[1:-1, :])
    du_y = ops.minmod(u_py[1:-1, :] - u_py[:-2, :], u_py[2:, :] - u_py[1:-1, :])
    dv_y = ops.minmod(v_py[1:-1, :] - v_py[:-2, :], v_py[2:, :] - v_py[1:-1, :])

    both_wet_y = (H_py[1:-1, :] > 0.02) & (H_py[:-2, :] > 0.02) & (H_py[2:, :] > 0.02)
    dH_y = ops.where(both_wet_y, dH_y, 0.0)
    deta_y = ops.where(both_wet_y, deta_y, 0.0)
    du_y = ops.where(both_wet_y, du_y, 0.0)
    dv_y = ops.where(both_wet_y, dv_y, 0.0)

    H_B = ops.maximum(H_py[1:-2, :] + 0.5 * dH_y[:-1, :], 0.0)
    H_T = ops.maximum(H_py[2:-1, :] - 0.5 * dH_y[1:, :], 0.0)
    eta_B = eta_py[1:-2, :] + 0.5 * deta_y[:-1, :]
    eta_T = eta_py[2:-1, :] - 0.5 * deta_y[1:, :]
    z_B = eta_B - H_B
    z_T = eta_T - H_T
    u_B = u_py[1:-2, :] + 0.5 * du_y[:-1, :]
    u_T = u_py[2:-1, :] - 0.5 * du_y[1:, :]
    v_B = v_py[1:-2, :] + 0.5 * dv_y[:-1, :]
    v_T = v_py[2:-1, :] - 0.5 * dv_y[1:, :]

    z_star_y = ops.maximum(z_B, z_T)
    H_Bs = ops.maximum(H_B + z_B - z_star_y, 0.0)
    H_Ts = ops.maximum(H_T + z_T - z_star_y, 0.0)

    c_B = ops.sqrt(g * H_Bs)
    c_T = ops.sqrt(g * H_Ts)
    a_y = ops.maximum(ops.abs(v_B) + c_B, ops.abs(v_T) + c_T)

    GH_y = 0.5 * (H_Bs * v_B + H_Ts * v_T) - 0.5 * a_y * (H_Ts - H_Bs)
    GP_y = 0.5 * (H_Bs * u_B * v_B + H_Ts * u_T * v_T) - 0.5 * a_y * (H_Ts * u_T - H_Bs * u_B)
    GQ_y = (
        0.5 * (H_Bs * v_B * v_B + 0.5 * g * H_Bs * H_Bs + H_Ts * v_T * v_T + 0.5 * g * H_Ts * H_Ts)
        - 0.5 * a_y * (H_Ts * v_T - H_Bs * v_B)
    )

    S_y = (0.5 * g / dy) * (
        (H_Bs[1:, :] * H_Bs[1:, :] - H_B[1:, :] * H_B[1:, :])
        + (H_T[:-1, :] * H_T[:-1, :] - H_Ts[:-1, :] * H_Ts[:-1, :])
        - (H_B[1:, :] + H_T[:-1, :]) * (z_B[1:, :] - z_T[:-1, :])
    )

    dH_dt = dH_dt - (GH_y[1:, :] - GH_y[:-1, :]) / dy
    dP_dt = dP_dt - (GP_y[1:, :] - GP_y[:-1, :]) / dy
    dQ_dt = dQ_dt - (GQ_y[1:, :] - GQ_y[:-1, :]) / dy + S_y

    return dH_dt, dP_dt, dQ_dt


def _apply_boussinesq_dispersion(
    ops: _ArrayOps,
    dP_dt: Any,
    dQ_dt: Any,
    h_disp: Any,
    dx: float,
    dy: float,
    jacobi_iters: int = 4,
) -> tuple[Any, Any]:
    """Peregrine (1967) Boussinesq dispersive momentum operator.

    Solves (I - (1/3) * h_d^2 * Lap) dQ_disp = dQ_nlsw via unconditionally stable,
    strictly contractive diagonally-dominant Jacobi iterations, yielding the
    classical Boussinesq dispersion relation omega^2 = g*h*k^2 / (1 + (kh)^2 / 3).
    """
    alpha = 1.0 / 3.0
    h2 = h_disp * h_disp
    cx = alpha * h2 / (dx * dx)
    cy = alpha * h2 / (dy * dy)
    denom = 1.0 + 2.0 * cx + 2.0 * cy

    sol_P = dP_dt
    sol_Q = dQ_dt
    for _ in range(jacobi_iters):
        pp = ops.pad_edge(sol_P, 1, 1)
        qp = ops.pad_edge(sol_Q, 1, 1)
        sol_P = (dP_dt + cx * (pp[1:-1, 2:] + pp[1:-1, :-2]) + cy * (pp[2:, 1:-1] + pp[:-2, 1:-1])) / denom
        sol_Q = (dQ_dt + cx * (qp[1:-1, 2:] + qp[1:-1, :-2]) + cy * (qp[2:, 1:-1] + qp[:-2, 1:-1])) / denom

    return sol_P, sol_Q


def _downsample_2d(arr: np.ndarray, stride: int) -> np.ndarray:
    """Clean block-average downsampling by integer stride."""
    if stride <= 1:
        return arr
    ny, nx = arr.shape
    ny_out = ny // stride
    nx_out = nx // stride
    trimmed = arr[: ny_out * stride, : nx_out * stride]
    return trimmed.reshape(ny_out, stride, nx_out, stride).mean(axis=(1, 3)).astype(np.float32)


def pack_rgba8_frame(
    eta_m: np.ndarray,
    foam: np.ndarray,
    vel_mag_ms: np.ndarray,
    *,
    eta_min_m: float = ETA_MIN_M,
    eta_max_m: float = ETA_MAX_M,
    vel_max_ms: float = VEL_MAX_MS,
) -> np.ndarray:
    """Pack (eta, foam, vel_mag) into an RGBA8 uint8 image ready for WebGL2 upload.

    Channel layout:
      - R: high 8 bits of uint16 quantized `eta` in [eta_min_m, eta_max_m]
      - G: low 8 bits of uint16 quantized `eta`
      - B: `foam` in [0, 1] -> [0, 255]
      - A: `vel_mag` in [0, vel_max_ms] -> [0, 255]
    """
    eta_norm = np.clip((eta_m - eta_min_m) / (eta_max_m - eta_min_m), 0.0, 1.0)
    eta_q16 = np.round(eta_norm * 65535.0).astype(np.uint16)
    out = np.empty((*eta_m.shape, 4), dtype=np.uint8)
    out[..., 0] = (eta_q16 >> 8).astype(np.uint8)
    out[..., 1] = (eta_q16 & 0xFF).astype(np.uint8)
    out[..., 2] = np.round(np.clip(foam, 0.0, 1.0) * 255.0).astype(np.uint8)
    out[..., 3] = np.round(np.clip(vel_mag_ms / max(vel_max_ms, 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def unpack_rgba8_frame(
    frame_rgba: np.ndarray,
    *,
    eta_min_m: float = ETA_MIN_M,
    eta_max_m: float = ETA_MAX_M,
    vel_max_ms: float = VEL_MAX_MS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of `pack_rgba8_frame` returning `(eta_m, foam, vel_mag_ms)` float32 arrays."""
    q16 = (frame_rgba[..., 0].astype(np.uint16) << 8) | frame_rgba[..., 1].astype(np.uint16)
    eta_m = (eta_min_m + (q16.astype(np.float32) / 65535.0) * (eta_max_m - eta_min_m)).astype(np.float32)
    foam = (frame_rgba[..., 2].astype(np.float32) / 255.0).astype(np.float32)
    vel_mag = (frame_rgba[..., 3].astype(np.float32) / 255.0 * vel_max_ms).astype(np.float32)
    return eta_m, foam, vel_mag


def run_wave_simulation(
    bathy_m: np.ndarray,
    config: SolverConfig | None = None,
    *,
    progress_callback: Any = None,
) -> WaveSimulationResult:
    """Run the Ho'okipa GPU/CPU phase-resolving wave solver over `bathy_m` (ny, nx).

    Args:
        bathy_m: 2D array (ny, nx) of elevations in meters (positive = land, negative = seafloor).
                 `y=0` is offshore (north), `y=ny-1` is onshore (south beach/bluff).
        config: SolverConfig specifying swell forcing, tide, grid spacing, and recording window.
        progress_callback: Optional callable `(fraction_0_to_1, message)`.
    """
    cfg = config or SolverConfig()
    bathy = np.asarray(bathy_m, dtype=np.float32)
    if bathy.ndim != 2:
        raise ValueError(f"bathy_m must be 2D (ny, nx); got shape {bathy.shape}.")
    if not np.all(np.isfinite(bathy)):
        raise ValueError("bathy_m contains NaN or Inf values.")

    ny, nx = bathy.shape
    dx = float(cfg.dx)
    dy = float(cfg.dy)

    ops = _ArrayOps(prefer=cfg.prefer_backend)
    t_wall0 = time.perf_counter()

    # Effective bed elevation relative to still-water tide level
    z_eff_np = (bathy - float(cfg.tide_m)).astype(np.float32)
    h0_np = np.maximum(-z_eff_np, 0.0).astype(np.float32)
    max_depth = float(np.max(h0_np))
    if max_depth <= 0.05:
        raise ValueError("Bathymetry has no wet ocean cells at the requested tide level.")

    # Offshore reference depth along the northern wavemaker strip
    nw_strip = max(2, min(cfg.wavemaker_cells, ny // 4))
    h_offshore_strip = h0_np[:nw_strip, :]
    h_offshore = float(np.median(h_offshore_strip[h_offshore_strip > 0.5])) if np.any(h_offshore_strip > 0.5) else max_depth

    # Stable CFL timestep based on maximum wave celerity + crest allowance
    c_max = math.sqrt(GRAVITY * (max_depth + max(cfg.primary_swell.hs_m, 0.5)))
    dt = float(cfg.cfl * min(dx, dy) / max(c_max, 1.0))
    # Snap dt so recording intervals align cleanly to output_fps
    frame_dt = 1.0 / max(cfg.output_fps, 0.5)
    steps_per_frame = max(1, int(math.ceil(frame_dt / dt)))
    dt = frame_dt / steps_per_frame

    num_record_frames = max(1, int(round(cfg.record_s * cfg.output_fps)))
    num_blend_frames = max(0, int(round(cfg.blend_s * cfg.output_fps))) if cfg.blend_s > 0 else 0
    num_spinup_steps = max(0, int(round(cfg.spinup_s / dt)))
    total_captured_frames = num_record_frames + num_blend_frames
    total_steps = num_spinup_steps + total_captured_frames * steps_per_frame

    # Multi-component directional JONSWAP spectrum
    components = build_spectral_components(cfg, h_offshore)
    hs_total = math.hypot(
        cfg.primary_swell.hs_m,
        cfg.secondary_swell.hs_m if cfg.secondary_swell is not None else 0.0,
    )

    # Coordinate grids (meters)
    z_eff = ops.tensor(z_eff_np)
    h0 = ops.tensor(h0_np)
    # Tapered dispersive depth h_d: smooth transition to pure NLSW bore in shallow surf zone (<1.5 m)
    # and capped at 10 m so Peregrine Boussinesq dispersion is accurate across Ho'okipa's shelf.
    h_disp_np = np.clip(h0_np, 0.0, 10.0) * np.clip((h0_np - 1.2) / 2.2, 0.0, 1.0)
    h_disp = ops.tensor(h_disp_np.astype(np.float32))

    # Build offshore wavemaker mask (y=0..nw-1) and lateral sponge masks (x=0..ns-1, x=nx-ns..nx-1)
    nw = max(2, min(cfg.wavemaker_cells, max(2, ny // 5)))
    ns = max(0, min(cfg.sponge_cells, max(0, nx // 6)))

    y_idx = np.arange(ny, dtype=np.float32)[:, None]
    x_idx = np.arange(nx, dtype=np.float32)[None, :]

    w_north_np = np.where(
        y_idx < nw,
        np.cos(0.5 * np.pi * np.clip(y_idx / float(nw), 0.0, 1.0)) ** 2,
        0.0,
    ).astype(np.float32)
    if ns > 0:
        w_west_np = np.where(
            x_idx < ns,
            np.cos(0.5 * np.pi * np.clip(x_idx / float(ns), 0.0, 1.0)) ** 2,
            0.0,
        ).astype(np.float32)
        w_east_np = np.where(
            x_idx >= nx - ns,
            np.cos(0.5 * np.pi * np.clip((nx - 1 - x_idx) / float(ns), 0.0, 1.0)) ** 2,
            0.0,
        ).astype(np.float32)
    else:
        w_west_np = np.zeros((1, nx), dtype=np.float32)
        w_east_np = np.zeros((1, nx), dtype=np.float32)

    # Offshore north boundary launches the directional wave groups and absorbs outgoing reflections.
    # Lateral West/East edges use a gentle radiation sponge that absorbs transverse reflections (P)
    # and excess energy without draining normal shoreward wave propagation.
    w_lat_np = np.maximum(w_west_np, w_east_np)
    w_wave_np = np.where(h0_np > 0.4, w_north_np, 0.0).astype(np.float32)
    w_sponge_lat_np = np.where((w_north_np < 0.15) & (h0_np > 0.1), w_lat_np, 0.0).astype(np.float32)

    r_wave_np = np.clip(0.45 * w_wave_np, 0.0, 0.88).astype(np.float32)
    r_sponge_p = ops.tensor(np.clip(0.18 * w_sponge_lat_np, 0.0, 0.45))
    wave_mask_bool = r_wave_np > 1e-4

    # Precompute spatial phases ONLY on the active wavemaker/lateral relaxation cells (~10-14% of grid!)
    wave_y_idx, wave_x_idx = np.nonzero(wave_mask_bool)
    n_wave_cells = int(wave_y_idx.size)
    comp_arrays: tuple[Any, Any, Any, Any, Any] | None = None
    if components and n_wave_cells > 0:
        wx_m = wave_x_idx.astype(np.float32) * dx
        wy_m = wave_y_idx.astype(np.float32) * dy
        h0_w_np = h0_np[wave_y_idx, wave_x_idx]
        h_inv_w = ops.tensor((1.0 / np.maximum(h0_w_np, 1.0)).astype(np.float32))
        h0_w = ops.tensor(h0_w_np)
        r_w = ops.tensor(r_wave_np[wave_y_idx, wave_x_idx])
        # Vectorized (n_comp, n_wave_cells) phase & coefficient arrays
        sp_phases = np.stack(
            [(c["kx"] * wx_m + c["ky"] * wy_m + c["phase"]).astype(np.float32) for c in components],
            axis=0,
        )
        amps_c = np.array([c["amp"] for c in components], dtype=np.float32)[:, None]
        omegas_c = np.array([c["omega"] for c in components], dtype=np.float32)[:, None]
        uf_c = np.array([c["omega"] * c["kx"] / max(c["k"] * c["k"], 1e-8) for c in components], dtype=np.float32)[:, None]
        vf_c = np.array([c["omega"] * c["ky"] / max(c["k"] * c["k"], 1e-8) for c in components], dtype=np.float32)[:, None]
        comp_arrays = (
            ops.tensor(sp_phases),
            ops.tensor(amps_c),
            ops.tensor(omegas_c),
            ops.tensor(uf_c),
            ops.tensor(vf_c),
        )
        if ops.is_torch:
            wy_t = ops.torch.as_tensor(wave_y_idx, dtype=ops.torch.long, device=ops.device)
            wx_t = ops.torch.as_tensor(wave_x_idx, dtype=ops.torch.long, device=ops.device)
        else:
            wy_t, wx_t = wave_y_idx, wave_x_idx
    else:
        h_inv_w = None
        h0_w = None
        r_w = None
        wy_t = None
        wx_t = None

    # State variables: H (total water depth), P = H*u, Q = H*v
    H = ops.tensor(h0_np)
    P = ops.zeros((ny, nx))
    Q = ops.zeros((ny, nx))
    eta_prev = ops.zeros((ny, nx))
    deta_dt_ema = ops.zeros((ny, nx))
    breaker_act = ops.zeros((ny, nx))
    foam = ops.zeros((ny, nx))

    # Breaking depth eligibility mask (don't trigger artificial surf breaking in 25m deep water)
    break_depth_cap = max(10.0, 3.0 * max(hs_total, 1.0))
    break_zone_mask = ops.tensor(
        (np.clip((break_depth_cap - h0_np) / 3.0, 0.0, 1.0) * (1.0 - np.clip(w_north_np * 2.0, 0.0, 1.0))).astype(
            np.float32
        )
    )
    h0_safe = ops.maximum(h0, 0.25)

    # Stationary-window accumulators (in float64 NumPy on captured frames for exact stats)
    sum_eta = np.zeros((ny, nx), dtype=np.float64)
    sum_eta2 = np.zeros((ny, nx), dtype=np.float64)
    max_eta = np.full((ny, nx), -1e9, dtype=np.float32)
    min_eta = np.full((ny, nx), 1e9, dtype=np.float32)
    max_hb = np.zeros((ny, nx), dtype=np.float32)
    sum_foam = np.zeros((ny, nx), dtype=np.float64)
    max_foam = np.zeros((ny, nx), dtype=np.float32)
    sum_u = np.zeros((ny, nx), dtype=np.float64)
    sum_v = np.zeros((ny, nx), dtype=np.float64)
    max_vel = np.zeros((ny, nx), dtype=np.float32)
    sum_fx = np.zeros((ny, nx), dtype=np.float64)
    sum_fy = np.zeros((ny, nx), dtype=np.float64)
    wet_count = np.zeros((ny, nx), dtype=np.float64)
    max_water_elev = np.full((ny, nx), float(cfg.tide_m) - 10.0, dtype=np.float32)

    # Capture arrays for seamless loopable animation
    stride = max(1, int(cfg.frame_stride))
    frame_ny = ny // stride
    frame_nx = nx // stride
    captured_eta: list[np.ndarray] = []
    captured_foam: list[np.ndarray] = []
    captured_vel: list[np.ndarray] = []
    runup_samples: list[np.ndarray] = []
    runup_y_samples: list[np.ndarray] = []

    ramp_duration = max(8.0, min(14.0, cfg.spinup_s * 0.35))
    nu_cap = float(0.18 * min(dx, dy) ** 2 / max(dt, 1e-5))
    decay_breaker = float(math.exp(-dt / 1.8))
    decay_foam = float(math.exp(-dt / 5.6))
    friction_coeff = float(GRAVITY * (cfg.manning_n ** 2))

    sim_t = 0.0
    n_stat_samples = 0

    for step in range(total_steps):
        # ---------------- RK2 (Heun) Time Integration ----------------
        dH1, dP1, dQ1 = _compute_rhs(ops, H, P, Q, z_eff, dx, dy)
        if cfg.enable_boussinesq:
            dP1, dQ1 = _apply_boussinesq_dispersion(ops, dP1, dQ1, h_disp, dx, dy, jacobi_iters=4)

        H1 = ops.maximum(H + dt * dH1, 0.0)
        P1 = ops.where(H1 > 1e-4, P + dt * dP1, 0.0)
        Q1 = ops.where(H1 > 1e-4, Q + dt * dQ1, 0.0)

        dH2, dP2, dQ2 = _compute_rhs(ops, H1, P1, Q1, z_eff, dx, dy)
        if cfg.enable_boussinesq:
            dP2, dQ2 = _apply_boussinesq_dispersion(ops, dP2, dQ2, h_disp, dx, dy, jacobi_iters=4)

        H = ops.maximum(H + 0.5 * dt * (dH1 + dH2), 0.0)
        P = ops.where(H > 1e-4, P + 0.5 * dt * (dP1 + dP2), 0.0)
        Q = ops.where(H > 1e-4, Q + 0.5 * dt * (dQ1 + dQ2), 0.0)

        sim_t += dt

        # ---------------- Bottom Friction (Implicit Manning) ----------------
        u, v = _desingularize_vel(ops, H, P, Q)
        speed = ops.sqrt(u * u + v * v)
        h_fric = ops.maximum(H, 0.10)
        drag = 1.0 + dt * friction_coeff * speed / (h_fric * ops.sqrt(ops.sqrt(h_fric)))
        P = P / drag
        Q = Q / drag

        # ---------------- Wave Breaking Onset & Eddy Viscosity ----------------
        eta_now = ops.where(H > 0.02, H + z_eff, 0.0)
        deta_dt = (eta_now - eta_prev) / dt
        deta_dt_ema = 0.55 * deta_dt_ema + 0.45 * deta_dt
        eta_prev = eta_now

        ep = ops.pad_edge(eta_now, 1, 1)
        grad_x = (ep[1:-1, 2:] - ep[1:-1, :-2]) / (2.0 * dx)
        grad_y = (ep[2:, 1:-1] - ep[:-2, 1:-1]) / (2.0 * dy)
        slope_mag = ops.sqrt(grad_x * grad_x + grad_y * grad_y)

        c_loc = ops.sqrt(GRAVITY * ops.maximum(H, 0.18))
        trig_depth = ops.clamp((eta_now / h0_safe - 0.22) / 0.22, 0.0, 1.0)
        trig_rise = ops.clamp((deta_dt_ema / c_loc - 0.14) / 0.22, 0.0, 1.0)
        trig_slope = ops.clamp((slope_mag - 0.12) / 0.16, 0.0, 1.0)

        wet_break = (H > 0.04)
        b_raw = ops.maximum(trig_depth, ops.maximum(0.90 * trig_rise, 0.82 * trig_slope)) * break_zone_mask
        b_raw = ops.where(wet_break, ops.clamp(b_raw, 0.0, 1.0), 0.0)

        # Hysteresis: once breaking starts on a reef/slope, sustain bore energy briefly
        breaker_act = ops.where(
            wet_break & (h0 < 9.5),
            ops.maximum(b_raw, breaker_act * decay_breaker),
            b_raw,
        )

        # Kennedy eddy viscosity momentum dissipation at breaking crests
        nu_b = ops.minimum(1.15 * breaker_act * H * c_loc, nu_cap)
        pp = ops.pad_edge(P, 1, 1)
        qp = ops.pad_edge(Q, 1, 1)
        lap_P = (pp[1:-1, 2:] + pp[1:-1, :-2] + pp[2:, 1:-1] + pp[:-2, 1:-1] - 4.0 * P) / (dx * dx)
        lap_Q = (qp[1:-1, 2:] + qp[1:-1, :-2] + qp[2:, 1:-1] + qp[:-2, 1:-1] - 4.0 * Q) / (dy * dy)
        P = ops.where(H > 0.05, P + dt * nu_b * lap_P, P)
        Q = ops.where(H > 0.05, Q + dt * nu_b * lap_Q, Q)

        # ---------------- Advected & Decaying Whitewater Foam Field ----------------
        u, v = _desingularize_vel(ops, H, P, Q)
        speed = ops.sqrt(u * u + v * v)
        fp = ops.pad_edge(foam, 1, 1)
        df_dx = ops.where(u >= 0.0, (foam - fp[1:-1, :-2]) / dx, (fp[1:-1, 2:] - foam) / dx)
        df_dy = ops.where(v >= 0.0, (foam - fp[:-2, 1:-1]) / dy, (fp[2:, 1:-1] - foam) / dy)
        lap_f = (fp[1:-1, 2:] + fp[1:-1, :-2] + fp[2:, 1:-1] + fp[:-2, 1:-1] - 4.0 * foam) / (dx * dx)
        foam = ops.clamp(foam - dt * (u * df_dx + v * df_dy) + dt * 0.65 * lap_f, 0.0, 1.0)
        # Swash aeration along shallow energetic shoreline bores
        swash_trig = ops.where(
            (H > 0.02) & (H < 0.85) & (h0 < 1.6),
            ops.clamp((speed - 0.35) / 1.15, 0.0, 0.88),
            0.0,
        )
        foam = ops.maximum(foam * decay_foam, ops.maximum(ops.clamp(1.25 * breaker_act, 0.0, 1.0), swash_trig))
        foam = ops.where(H > 0.015, foam, foam * 0.86)

        # ---------------- Offshore Directional Wavemaker + Lateral Sponge ----------------
        if comp_arrays is not None and h_inv_w is not None and h0_w is not None and r_w is not None:
            ramp = min(1.0, sim_t / ramp_duration)
            sp_phases, amps_c, omegas_c, uf_c, vf_c = comp_arrays
            e_mat = (amps_c * ramp) * ops.cos(sp_phases - omegas_c * sim_t)
            if ops.is_torch:
                eta_inc_w = e_mat.sum(dim=0)
                u_inc_w = (uf_c * e_mat).sum(dim=0) * h_inv_w
                v_inc_w = (vf_c * e_mat).sum(dim=0) * h_inv_w
            else:
                eta_inc_w = e_mat.sum(axis=0)
                u_inc_w = (uf_c * e_mat).sum(axis=0) * h_inv_w
                v_inc_w = (vf_c * e_mat).sum(axis=0) * h_inv_w
            H_inc_w = ops.maximum(h0_w + eta_inc_w, 0.0)
            P_inc_w = H_inc_w * u_inc_w
            Q_inc_w = H_inc_w * v_inc_w
            H[wy_t, wx_t] = (1.0 - r_w) * H[wy_t, wx_t] + r_w * H_inc_w
            P[wy_t, wx_t] = (1.0 - r_w) * P[wy_t, wx_t] + r_w * P_inc_w
            Q[wy_t, wx_t] = (1.0 - r_w) * Q[wy_t, wx_t] + r_w * Q_inc_w

        # Lateral absorbing sponge (damps transverse reflections P without draining normal shoreward wave energy)
        if ns > 0:
            P = (1.0 - r_sponge_p) * P

        # ---------------- Stationary Window Recording & Diagnostics ----------------
        if step >= num_spinup_steps and ((step - num_spinup_steps) % steps_per_frame == 0):
            H_np = ops.to_numpy(H)
            u_np = ops.to_numpy(u)
            v_np = ops.to_numpy(v)
            speed_np = ops.to_numpy(speed)
            foam_np = ops.to_numpy(foam)

            wet_np = H_np > 0.015
            # Export eta such that z_water = tide_m + eta_export sits ABOVE bed on wet cells
            # and strictly BELOW bed on dry cells (zero shoreline z-fighting in 3D!)
            eta_export = np.where(wet_np, H_np + z_eff_np, np.minimum(0.0, z_eff_np - 0.08)).astype(np.float32)
            eta_export = np.clip(eta_export, ETA_MIN_M, ETA_MAX_M)
            eta_wet_zero = np.where(wet_np, H_np + z_eff_np, 0.0).astype(np.float32)

            captured_eta.append(_downsample_2d(eta_export, stride))
            captured_foam.append(_downsample_2d(foam_np, stride))
            captured_vel.append(_downsample_2d(speed_np, stride))

            # Accumulate stationary statistics strictly over the primary record window
            if n_stat_samples < num_record_frames:
                n_stat_samples += 1
                sum_eta += eta_wet_zero
                sum_eta2 += eta_wet_zero * eta_wet_zero
                max_eta = np.maximum(max_eta, np.where(wet_np, eta_wet_zero, -1e9))
                min_eta = np.minimum(min_eta, np.where(wet_np, eta_wet_zero, 1e9))
                # Breaking height estimate where foam/breaker is active
                hb_inst = np.where(foam_np > 0.22, np.maximum(0.0, 1.75 * eta_wet_zero), 0.0)
                max_hb = np.maximum(max_hb, hb_inst)
                sum_foam += foam_np
                max_foam = np.maximum(max_foam, foam_np)
                sum_u += u_np
                sum_v += v_np
                max_vel = np.maximum(max_vel, speed_np)
                # Wave energy flux vector ~ g * H * eta * (u, v) for local wave propagation angle
                ef_scale = GRAVITY * np.maximum(H_np, 0.0) * eta_wet_zero
                sum_fx += ef_scale * u_np
                sum_fy += ef_scale * v_np
                wet_count += wet_np.astype(np.float64)

                water_elev_abs = np.where(wet_np, bathy + H_np, float(cfg.tide_m) - 10.0)
                max_water_elev = np.maximum(max_water_elev, water_elev_abs)

                # Per-column wet shoreline run-up elevation (maximum swash/water elevation reached near shore)
                shore_wet = H_np > 0.025
                y_grid_idx = np.broadcast_to(np.arange(ny, dtype=np.int32)[:, None], (ny, nx))
                max_y_wet = np.max(np.where(shore_wet, y_grid_idx, 0), axis=0)
                col_idx = np.arange(nx)
                shore_band = shore_wet & (bathy > (float(cfg.tide_m) - 1.2))
                water_surface = bathy + H_np
                elev_band = np.max(np.where(shore_band, water_surface, -99.0), axis=0)
                fallback_elev = water_surface[max_y_wet, col_idx]
                runup_elev_col = np.where(elev_band > -50.0, elev_band, fallback_elev).astype(np.float32)
                runup_samples.append(runup_elev_col)
                runup_y_samples.append(max_y_wet.astype(np.float32))

        if progress_callback is not None and (step % max(1, total_steps // 20) == 0):
            progress_callback(float(step + 1) / float(total_steps), f"Simulating wave field ({sim_t:.1f}s)")

    # ---------------- Smooth Periodic Loop Cross-Fade ----------------
    n_cap = len(captured_eta)
    n_out = min(num_record_frames, n_cap)
    frames_rgba = np.empty((n_out, frame_ny, frame_nx, 4), dtype=np.uint8)
    n_blend = min(num_blend_frames, max(0, n_cap - n_out), n_out // 2)

    for fi in range(n_out):
        e_f = captured_eta[fi]
        f_f = captured_foam[fi]
        v_f = captured_vel[fi]
        # Cross-fade the opening n_blend frames with the tail overlap frames [n_out .. n_out + n_blend - 1]
        # so frame (n_out - 1) transitions into frame 0 with zero jump!
        if n_blend > 0 and fi < n_blend:
            # w = 0 at fi=0 (100% tail frame at t = T_spin + T_loop), w = 1 at fi=n_blend (100% head)
            w = 0.5 * (1.0 - math.cos(math.pi * (fi + 0.5) / float(n_blend)))
            tail_idx = n_out + fi
            e_f = w * e_f + (1.0 - w) * captured_eta[tail_idx]
            f_f = w * f_f + (1.0 - w) * captured_foam[tail_idx]
            v_f = w * v_f + (1.0 - w) * captured_vel[tail_idx]
        frames_rgba[fi] = pack_rgba8_frame(e_f, f_f, v_f)

    # ---------------- Finalize Stationary-Window Diagnostics ----------------
    denom = float(max(n_stat_samples, 1))
    mean_eta = sum_eta / denom
    var_eta = np.maximum(sum_eta2 / denom - mean_eta * mean_eta, 0.0)
    hs_grid = (4.004 * np.sqrt(var_eta)).astype(np.float32)
    hmax_grid = np.where(max_eta > -1e8, np.maximum(0.0, max_eta - min_eta), 0.0).astype(np.float32)
    wet_frac = (wet_count / denom).astype(np.float32)
    hs_grid = np.where(wet_frac > 0.05, hs_grid, 0.0).astype(np.float32)
    hmax_grid = np.where(wet_frac > 0.05, hmax_grid, 0.0).astype(np.float32)

    if runup_samples:
        runup_mat = np.stack(runup_samples, axis=0)  # (T, nx)
        runup_y_mat = np.stack(runup_y_samples, axis=0)
        runup_r2 = np.percentile(runup_mat, 98.0, axis=0).astype(np.float32)
        runup_max = np.max(runup_mat, axis=0).astype(np.float32)
        runup_shoreline_y = np.percentile(runup_y_mat, 95.0, axis=0).astype(np.float32)
    else:
        runup_r2 = np.full(nx, float(cfg.tide_m), dtype=np.float32)
        runup_max = np.full(nx, float(cfg.tide_m), dtype=np.float32)
        runup_shoreline_y = np.full(nx, float(ny - 1), dtype=np.float32)

    wall_s = time.perf_counter() - t_wall0
    runtime = SolverRuntimeInfo(
        backend=ops.backend,
        device=ops.device_label,
        model_id="honua-boussinesq-nlsw-v1",
        peak_vram_mb=ops.peak_vram_mb(),
        wall_time_s=round(wall_s, 3),
        num_steps=total_steps,
        dt_s=round(dt, 5),
    )

    return WaveSimulationResult(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        tide_m=float(cfg.tide_m),
        runtime=runtime,
        hs_grid_m=hs_grid,
        hmax_grid_m=hmax_grid,
        hb_grid_m=max_hb.astype(np.float32),
        foam_mean=(sum_foam / denom).astype(np.float32),
        foam_max=max_foam.astype(np.float32),
        vel_mean_x=(sum_u / denom).astype(np.float32),
        vel_mean_y=(sum_v / denom).astype(np.float32),
        vel_max_mag=max_vel.astype(np.float32),
        energy_flux_x=(sum_fx / denom).astype(np.float32),
        energy_flux_y=(sum_fy / denom).astype(np.float32),
        wet_fraction=wet_frac,
        max_water_elev_m=max_water_elev.astype(np.float32),
        runup_r2_m=runup_r2,
        runup_max_m=runup_max,
        runup_shoreline_y=runup_shoreline_y,
        frames_rgba=frames_rgba,
        frame_nx=frame_nx,
        frame_ny=frame_ny,
        frame_stride=stride,
        fps=float(cfg.output_fps),
        spectral_components=components,
    )


def make_synthetic_hookipa_bathy(nx: int = 128, ny: int = 96, dx: float = 5.0, dy: float = 5.0) -> np.ndarray:
    """Create a realistic synthetic Ho'okipa-like reef shelf + channels + bluff for offline tests."""
    y = np.linspace(0.0, 1.0, ny, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, nx, dtype=np.float32)[None, :]

    # Base offshore (-26m) -> gentle reef shelf (-3m..-1m) -> beach (0..+3m) -> east bluff (+18m)
    base = -26.0 * ((1.0 - y) ** 1.45) + 2.5 * np.clip((y - 0.78) / 0.22, 0.0, 1.0)
    bluff = 16.0 * np.clip((y - 0.85) / 0.15, 0.0, 1.0) * (0.45 + 0.55 * np.clip((x - 0.35) / 0.65, 0.0, 1.0))

    # 5 Ho'okipa reef fingers (shallower mounds) & Keyhole/Lanes channels (deeper troughs)
    reef_centers = [0.14, 0.32, 0.48, 0.65, 0.82]
    reef_bump = np.zeros((ny, nx), dtype=np.float32)
    for cx in reef_centers:
        reef_bump += 1.9 * np.exp(-(((x - cx) / 0.065) ** 2 + ((y - 0.62) / 0.16) ** 2))

    channels = (
        -2.6 * np.exp(-(((x - 0.74) / 0.032) ** 2 + ((y - 0.66) / 0.22) ** 2))  # Keyhole Channel
        - 2.2 * np.exp(-(((x - 0.39) / 0.035) ** 2 + ((y - 0.65) / 0.22) ** 2))  # Lanes West Channel
    )

    bathy = base + bluff + reef_bump + channels
    return bathy.astype(np.float32)
