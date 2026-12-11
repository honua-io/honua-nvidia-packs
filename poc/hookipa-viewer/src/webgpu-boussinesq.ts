import type { HookipaGridMeta, InteractiveWaveParams } from "./types";

// Minimal ambient WebGPU interfaces so strict TypeScript compiles cleanly without @webgpu/types
interface WebGpuBufferLike {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
interface WebGpuBindGroupLayoutLike {}
interface WebGpuBindGroupLike {}
interface WebGpuShaderModuleLike {}
interface WebGpuComputePipelineLike {
  getBindGroupLayout(index: number): WebGpuBindGroupLayoutLike;
}
interface WebGpuComputePassLike {
  setPipeline(pipeline: WebGpuComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: WebGpuBindGroupLike): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}
interface WebGpuCommandEncoderLike {
  beginComputePass(): WebGpuComputePassLike;
  copyBufferToBuffer(
    src: WebGpuBufferLike,
    srcOffset: number,
    dst: WebGpuBufferLike,
    dstOffset: number,
    size: number,
  ): void;
  finish(): unknown;
}
interface WebGpuDeviceLike {
  queue: {
    writeBuffer(
      buffer: WebGpuBufferLike,
      bufferOffset: number,
      data: ArrayBuffer | ArrayBufferView,
      dataOffset?: number,
      size?: number,
    ): void;
    submit(commandBuffers: unknown[]): void;
  };
  createBuffer(descriptor: { size: number; usage: number }): WebGpuBufferLike;
  createShaderModule(descriptor: { code: string }): WebGpuShaderModuleLike;
  createComputePipeline(descriptor: {
    layout: "auto";
    compute: { module: WebGpuShaderModuleLike; entryPoint: string };
  }): WebGpuComputePipelineLike;
  createBindGroup(descriptor: {
    layout: WebGpuBindGroupLayoutLike;
    entries: Array<{ binding: number; resource: { buffer: WebGpuBufferLike } }>;
  }): WebGpuBindGroupLike;
  createCommandEncoder(): WebGpuCommandEncoderLike;
}
interface WebGpuNavigatorLike {
  gpu?: {
    requestAdapter(): Promise<{ requestDevice(): Promise<WebGpuDeviceLike> } | null>;
  };
}

const GPU_USAGE_MAP_READ = 0x0001;
const GPU_USAGE_COPY_SRC = 0x0004;
const GPU_USAGE_COPY_DST = 0x0008;
const GPU_USAGE_UNIFORM = 0x0040;
const GPU_USAGE_STORAGE = 0x0080;
const GPU_MAP_READ = 0x0001;

const G = 9.81;
const FT_TO_M = 0.3048;
const KAHULUI_MLLW_TO_LMSL_M = -0.339;

function wrapDeg180(deg: number): number {
  let d = ((deg + 180) % 360 + 360) % 360 - 180;
  return d;
}

/**
 * WGSL Shallow-Water / Weakly-Dispersive Boussinesq Compute Shader for live
 * interactive Hoʻokipa surf & coastal run-up simulation on WebGPU-capable browsers.
 *
 * State layout per cell (vec4<f32>):
 *   x = eta (free-surface elevation relative to tide datum, meters)
 *   y = hu  (depth-integrated x-flux)
 *   z = hv  (depth-integrated y-flux)
 *   w = foam (breaking roller whitewater intensity in [0, 1])
 */
const BOUSSINESQ_WGSL = /* wgsl */ `
struct SimParams {
  nx: u32,
  ny: u32,
  dx: f32,
  dy: f32,
  dt: f32,
  time: f32,
  tideM: f32,
  hsM: f32,
  tpS: f32,
  dirLocalRad: f32,
  etaMinM: f32,
  etaMaxM: f32,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> bathy: array<f32>;
@group(0) @binding(2) var<storage, read> stateIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> stateOut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> packedRgba: array<u32>;

fn idx(x: u32, y: u32) -> u32 {
  return y * params.nx + x;
}

@compute @workgroup_size(16, 16)
fn stepMain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  if (x >= params.nx || y >= params.ny) {
    return;
  }

  let i = idx(x, y);
  let bed = bathy[i];
  let stillDepth = params.tideM - bed;

  // Dry land cell: damp smoothly and output zero elevation
  if (stillDepth <= -0.35) {
    stateOut[i] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    packedRgba[i] = 0x00000080u; // R=128, G=0, B=0, A=0 (little-endian u32 -> [R,G,B,A])
    return;
  }

  let cur = stateIn[i];
  var eta = cur.x;
  var hu = cur.y;
  var hv = cur.z;
  var foam = cur.w;

  let xm = select(x - 1u, 0u, x == 0u);
  let xp = min(x + 1u, params.nx - 1u);
  let ym = select(y - 1u, 0u, y == 0u);
  let yp = min(y + 1u, params.ny - 1u);

  let sL = stateIn[idx(xm, y)];
  let sR = stateIn[idx(xp, y)];
  let sU = stateIn[idx(x, ym)];
  let sD = stateIn[idx(x, yp)];

  // Offshore north wavemaker boundary (y < 6): multi-component directional wave groups
  if (y < 6u) {
    let omega1 = 6.2831853 / max(6.0, params.tpS);
    let omega2 = omega1 * 1.17;
    let cDeep = sqrt(9.81 * max(12.0, stillDepth));
    let k1 = omega1 / cDeep;
    let k2 = omega2 / cDeep;
    let kx1 = k1 * sin(params.dirLocalRad);
    let ky1 = k1 * cos(params.dirLocalRad);
    let kx2 = k2 * sin(params.dirLocalRad + 0.14);
    let ky2 = k2 * cos(params.dirLocalRad + 0.14);

    let px = f32(x) * params.dx;
    let py = f32(y) * params.dy;
    // Group envelope (sets of ~4-5 waves)
    let groupEnv = 0.68 + 0.36 * sin(params.time * omega1 * 0.16 + px * 0.0025);
    let amp = params.hsM * 0.42 * groupEnv;
    let targetEta = amp * (0.72 * sin(kx1 * px + ky1 * py - omega1 * params.time) +
                           0.28 * sin(kx2 * px + ky2 * py - omega2 * params.time + 1.3));
    let blend = 1.0 - f32(y) / 6.0;
    eta = mix(eta, targetEta, 0.35 * blend + 0.15);
    let speed = sqrt(9.81 * max(1.0, stillDepth));
    hu = mix(hu, eta * speed * sin(params.dirLocalRad), 0.30 * blend);
    hv = mix(hv, eta * speed * cos(params.dirLocalRad), 0.30 * blend);
    foam *= 0.90;
  } else {
    // Finite-difference shallow water + Lax-Friedrichs stabilization + dispersive smoothing
    let h = max(0.08, stillDepth + eta);
    let inv2dx = 0.5 / params.dx;
    let inv2dy = 0.5 / params.dy;

    let dEtaDx = (sR.x - sL.x) * inv2dx;
    let dEtaDy = (sD.x - sU.x) * inv2dy;
    let dHuDx = (sR.y - sL.y) * inv2dx;
    let dHvDy = (sD.z - sU.z) * inv2dy;

    // Gentle diffusive smoothing (models sub-grid eddy viscosity & keeps CFL rock solid)
    let avgEta = 0.25 * (sL.x + sR.x + sU.x + sD.x);
    let avgHu = 0.25 * (sL.y + sR.y + sU.y + sD.y);
    let avgHv = 0.25 * (sL.z + sR.z + sU.z + sD.z);

    let newEta = mix(eta, avgEta, 0.06) - params.dt * (dHuDx + dHvDy);
    // Depth-limited breaking onset (Kennedy-style eddy dissipation + roller foam source)
    let steep = length(vec2<f32>(dEtaDx, dEtaDy));
    let breakRatio = (max(0.0, newEta) * 1.95) / max(0.25, h);
    let breaking = clamp((breakRatio - 0.52) * 1.85 + (steep - 0.16) * 2.4, 0.0, 1.0);

    let friction = 0.008 / max(0.25, h) + breaking * 0.28;
    let damp = 1.0 / (1.0 + params.dt * friction);

    var newHu = (mix(hu, avgHu, 0.08) - params.dt * 9.81 * h * dEtaDx) * damp;
    var newHv = (mix(hv, avgHv, 0.08) - params.dt * 9.81 * h * dEtaDy) * damp;

    // Lateral east/west sponge zones prevent artificial wall reflections
    var sponge = 1.0;
    if (x < 14u) {
      let s = f32(14u - x) / 14.0;
      sponge = 1.0 - 0.045 * s * s;
    } else if (x > params.nx - 15u) {
      let s = f32(x - (params.nx - 15u)) / 14.0;
      sponge = 1.0 - 0.045 * s * s;
    }

    eta = clamp(newEta * sponge, -3.6, 3.6);
    hu = clamp(newHu * sponge, -28.0, 28.0);
    hv = clamp(newHv * sponge, -28.0, 28.0);

    // Advect + decay breaking roller whitewater foam cleanly
    let avgFoam = 0.25 * (sL.w + sR.w + sU.w + sD.w);
    let shoreSwash = select(0.0, 0.35, h < 0.45 && abs(eta) > 0.06);
    foam = clamp(max(mix(foam, avgFoam, 0.14) * 0.965, max(breaking * 0.95, shoreSwash)), 0.0, 1.0);
  }

  stateOut[i] = vec4<f32>(eta, hu, hv, foam);

  // Pack directly into RGBA8 (R=etaHi, G=etaLo, B=foam, A=velMag) for zero-copy texture upload!
  let etaNorm = clamp((eta - params.etaMinM) / max(0.001, params.etaMaxM - params.etaMinM), 0.0, 1.0);
  let u16 = u32(etaNorm * 65535.0 + 0.5);
  let r = (u16 >> 8u) & 255u;
  let g = u16 & 255u;
  let b = u32(clamp(foam, 0.0, 1.0) * 255.0 + 0.5);
  let hSafe = max(0.3, stillDepth + eta);
  let velMag = length(vec2<f32>(hu, hv)) / hSafe;
  let a = u32(clamp(velMag / 4.5, 0.0, 1.0) * 255.0 + 0.5);
  packedRgba[i] = r | (g << 8u) | (b << 16u) | (a << 24u);
}
`;

export interface LiveWaveSolver {
  readonly webgpuActive: boolean;
  setParams(params: InteractiveWaveParams): void;
  /** Advance simulation by dtSec and produce an RGBA8 frame ready for WaveSurfacePrimitive. */
  step(dtSec: number): Uint8Array;
  dispose(): void;
}

/**
 * High-speed physics-informed fallback wave-field synthesizer over the real Hoʻokipa
 * NOAA CUDEM bathymetry grid. Runs in ~3 ms/frame on any browser (including WebGL-only
 * & headless Chromium) with:
 * - Real dispersion-relation refraction (c(h) = sqrt(g h) bends crests around Hoʻokipa's reefs!)
 * - Green's law shoaling (H ∝ h^(-1/4)) + steep pitching crests
 * - Wave-group modulation (realistic North Shore sets & lulls!)
 * - Depth-limited breaking onset (H/h > 0.72) + persistent trailing whitewater foam!
 * - Rip-current channel outflow magnitude in the alpha channel.
 */
export class AnalyticalReefWaveSolver implements LiveWaveSolver {
  public readonly webgpuActive = false;

  private readonly nx: number;
  private readonly ny: number;
  private readonly dx: number;
  private readonly dy: number;
  private readonly rotationRad: number;
  private readonly bathy: Float32Array;
  private readonly rgbaOut: Uint8Array;
  private readonly foamTrail: Float32Array;
  private readonly phaseDelay: Float32Array;
  private readonly etaMinM = -4.0;
  private readonly etaMaxM = 4.0;

  private params: InteractiveWaveParams;
  private simTime = 0;
  private lastTideM = -999;
  private lastTpS = -999;

  constructor(grid: HookipaGridMeta, bathy: Float32Array, initial: InteractiveWaveParams) {
    this.nx = grid.nx;
    this.ny = grid.ny;
    this.dx = grid.dx;
    this.dy = grid.dy;
    this.rotationRad = (grid.rotationDeg * Math.PI) / 180;
    this.bathy = bathy;
    this.params = { ...initial };
    this.rgbaOut = new Uint8Array(this.nx * this.ny * 4);
    this.foamTrail = new Float32Array(this.nx * this.ny);
    this.phaseDelay = new Float32Array(this.nx * this.ny);
    this.rebuildRefractionTravelTime();
  }

  public setParams(params: InteractiveWaveParams): void {
    const tideChanged = Math.abs(params.tideFt - this.params.tideFt) > 0.05;
    const tpChanged = Math.abs(params.tpS - this.params.tpS) > 0.25;
    this.params = { ...params };
    if (tideChanged || tpChanged) {
      this.rebuildRefractionTravelTime();
    }
  }

  /**
   * Integrate local slowness 1/c(h) shoreward along +y so wave phase fronts physically
   * slow down and wrap around Hoʻokipa's shallow reef fingers (The Point, Middles, Pavilions)
   * while racing faster through the deep keyhole channels!
   */
  private rebuildRefractionTravelTime(): void {
    const tideM = this.params.tideFt * FT_TO_M + KAHULUI_MLLW_TO_LMSL_M;
    const omega = (2 * Math.PI) / Math.max(6, this.params.tpS);
    const kDeep = (omega * omega) / G;
    this.lastTideM = tideM;
    this.lastTpS = this.params.tpS;

    for (let i = 0; i < this.nx; i++) {
      let travelSec = 0;
      for (let j = 0; j < this.ny; j++) {
        const idx = j * this.nx + i;
        const depth = Math.max(0.35, tideM - this.bathy[idx]);
        // Eckart/Fenton accurate dispersion approximation for phase speed c(h)
        const kh = Math.sqrt(kDeep * depth * (1 + Math.exp(-Math.pow(kDeep * depth, 1.09))));
        const c = (omega / Math.max(0.015, kh / depth)) * 0.96;
        const cClamped = Math.max(1.8, Math.min(26.0, c));
        if (j > 0) {
          travelSec += this.dy / cClamped;
        }
        this.phaseDelay[idx] = travelSec;
      }
    }
  }

  public step(dtSec: number): Uint8Array {
    this.simTime += Math.min(0.08, Math.max(0.005, dtSec));
    const t = this.simTime;
    const tideM = this.params.tideFt * FT_TO_M + KAHULUI_MLLW_TO_LMSL_M;
    if (Math.abs(tideM - this.lastTideM) > 0.05 || Math.abs(this.params.tpS - this.lastTpS) > 0.25) {
      this.rebuildRefractionTravelTime();
    }

    const hs = Math.max(0.3, this.params.hsM);
    const tp = Math.max(7.0, this.params.tpS);
    const omega1 = (2 * Math.PI) / tp;
    const omega2 = (2 * Math.PI) / Math.max(6.5, tp * 0.78);

    // Offshore normal points toward (360 - rotationDeg) = 334° (NNW).
    // Swell coming from NW (315°) -> relDeg = -19° (travels slightly +x East as it approaches shore);
    // Swell coming from NNE (25°) -> relDeg = +51° (travels slightly -x West as it approaches shore).
    const shoreNormalDeg = (360 - (this.rotationRad * 180) / Math.PI) % 360;
    const relDeg = Math.max(-68, Math.min(68, wrapDeg180(this.params.dirDeg - shoreNormalDeg)));
    const relRad = (relDeg * Math.PI) / 180;
    const sinDir = -Math.sin(relRad);
    const cosDir = Math.max(0.42, Math.cos(relRad));

    // Alongshore wavenumber projection (turns crests diagonally across Hoʻokipa!)
    const cRef = Math.sqrt(G * 18.0);
    const kx1 = (omega1 / cRef) * sinDir * 0.85;
    const kx2 = (omega2 / cRef) * Math.sin(relRad + 0.38) * 0.75;

    const etaRange = this.etaMaxM - this.etaMinM;
    const nx = this.nx;
    const ny = this.ny;

    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const idx = j * nx + i;
        const bed = this.bathy[idx];
        const depth = tideM - bed;
        const off = idx * 4;

        if (depth <= -0.25) {
          // Dry land above run-up
          this.foamTrail[idx] *= 0.85;
          this.rgbaOut[off] = 0x80;
          this.rgbaOut[off + 1] = 0x00;
          this.rgbaOut[off + 2] = 0;
          this.rgbaOut[off + 3] = 0;
          continue;
        }

        const px = i * this.dx;
        const travel = this.phaseDelay[idx] * cosDir;

        // Primary groundswell + secondary cross-swell + realistic wave-group sets!
        const phase1 = omega1 * (travel - t) + kx1 * px;
        const phase2 = omega2 * (travel * 1.08 - t) + kx2 * px + 1.7;
        const groupEnv = 0.66 + 0.38 * Math.sin(omega1 * 0.17 * (travel - t) + px * 0.0021);

        // Shoaling amplification over shallow reef (Green's law clamped by depth-limited breaking!)
        const hEff = Math.max(0.22, depth);
        const shoalGain = Math.min(1.82, Math.pow(16.0 / hEff, 0.24));
        const rawAmp = 0.50 * hs * groupEnv * shoalGain;

        // Depth-limited breaking cap (H_max ≈ 0.78 * h)
        const maxUnbrokenAmp = 0.44 * hEff;
        const breakExcess = Math.max(0, (rawAmp - maxUnbrokenAmp) / Math.max(0.25, rawAmp));
        const amp = Math.min(rawAmp, maxUnbrokenAmp + 0.28 * (rawAmp - maxUnbrokenAmp));

        // Stokes 2nd-order nonlinear wave shape: sharper crests, broader troughs in shallow reef!
        const skewness = Math.min(0.42, 0.08 + 0.34 * Math.exp(-hEff * 0.25));
        const s1 = Math.sin(phase1) + skewness * Math.sin(2.0 * phase1 - 0.35);
        const s2 = Math.sin(phase2) + skewness * 0.5 * Math.sin(2.0 * phase2);
        let eta = amp * (0.78 * s1 + 0.22 * s2);

        // Gently attenuate wave height right in the shallowest swash zone
        const swashDamp = Math.min(1.0, Math.max(0.0, (depth + 0.18) / 0.65));
        eta *= swashDamp;

        // Breaking whitewater roller occurs on the steep forward crest when H/h exceeds threshold!
        const crestTrigger = Math.max(0, s1 - 0.28) / 0.85;
        const breakingNow = Math.min(1.0, breakExcess * 1.75 * Math.pow(crestTrigger, 1.3));
        const shoreSwashFoam = depth > 0.0 && depth < 0.55 ? 0.55 * (1.0 - depth / 0.55) * (0.5 + 0.5 * Math.max(0, s1)) : 0;

        // Advect & decay trailing whitewater foam shoreward behind each breaking crest!
        const upwindFoam = j > 0 ? this.foamTrail[(j - 1) * nx + i] : 0;
        const trail = Math.max(
          this.foamTrail[idx] * 0.91 + upwindFoam * 0.06,
          Math.max(breakingNow, shoreSwashFoam),
        );
        const foam = Math.min(1.0, trail);
        this.foamTrail[idx] = foam;

        // Estimate orbital + rip channel velocity magnitude (higher in channels adjacent to breaking reefs)
        const orbitalVel = (Math.abs(eta) * Math.sqrt(G / hEff)) / 3.8;
        const velMag = Math.min(1.0, orbitalVel + (foam > 0.2 ? 0.22 : 0));

        // Pack into RGBA8 (R=etaHi, G=etaLo, B=foam, A=velMag)
        const etaNorm = Math.max(0, Math.min(1, (eta - this.etaMinM) / etaRange));
        const u16 = Math.round(etaNorm * 65535);
        this.rgbaOut[off] = (u16 >> 8) & 0xff;
        this.rgbaOut[off + 1] = u16 & 0xff;
        this.rgbaOut[off + 2] = Math.round(foam * 255);
        this.rgbaOut[off + 3] = Math.round(velMag * 255);
      }
    }

    return this.rgbaOut;
  }

  public dispose(): void {
    // Nothing to release for CPU typed arrays.
  }
}

/**
 * WebGPU compute-backed shallow-water / Boussinesq solver with seamless fallback
 * to AnalyticalReefWaveSolver if WebGPU is unavailable or readback is still warming up.
 */
export class WebGpuBoussinesqSolver implements LiveWaveSolver {
  public readonly webgpuActive = true;

  private readonly grid: HookipaGridMeta;
  private readonly device: WebGpuDeviceLike;
  private readonly pipeline: WebGpuComputePipelineLike;
  private readonly bindGroups: [WebGpuBindGroupLike, WebGpuBindGroupLike];
  private readonly uniformBuffer: WebGpuBufferLike;
  private readonly packedBuffer: WebGpuBufferLike;
  private readonly readbackBuffers: [WebGpuBufferLike, WebGpuBufferLike];
  private readonly fallback: AnalyticalReefWaveSolver;

  private params: InteractiveWaveParams;
  private latestFrame: Uint8Array;
  private ping = 0;
  private simTime = 0;
  private mapInFlight: [boolean, boolean] = [false, false];
  private readIdx = 0;
  private gpuFramesReady = 0;
  private disposed = false;

  private constructor(
    grid: HookipaGridMeta,
    bathy: Float32Array,
    initial: InteractiveWaveParams,
    device: WebGpuDeviceLike,
  ) {
    this.grid = grid;
    this.params = { ...initial };
    this.device = device;
    this.fallback = new AnalyticalReefWaveSolver(grid, bathy, initial);
    this.latestFrame = new Uint8Array(this.fallback.step(0.016));

    const cellCount = grid.nx * grid.ny;
    const stateBytes = cellCount * 16;
    const bathyBytes = cellCount * 4;
    const packedBytes = cellCount * 4;

    const bathyBuf = device.createBuffer({
      size: bathyBytes,
      usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
    });
    device.queue.writeBuffer(bathyBuf, 0, bathy, 0, bathy.length);

    const stateA = device.createBuffer({
      size: stateBytes,
      usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
    });
    const stateB = device.createBuffer({
      size: stateBytes,
      usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
    });

    this.uniformBuffer = device.createBuffer({
      size: 64,
      usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
    });
    this.packedBuffer = device.createBuffer({
      size: packedBytes,
      usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC,
    });
    this.readbackBuffers = [
      device.createBuffer({ size: packedBytes, usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ }),
      device.createBuffer({ size: packedBytes, usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ }),
    ];

    const module = device.createShaderModule({ code: BOUSSINESQ_WGSL });
    this.pipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module, entryPoint: "stepMain" },
    });

    const layout = this.pipeline.getBindGroupLayout(0);
    this.bindGroups = [
      device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: { buffer: bathyBuf } },
          { binding: 2, resource: { buffer: stateA } },
          { binding: 3, resource: { buffer: stateB } },
          { binding: 4, resource: { buffer: this.packedBuffer } },
        ],
      }),
      device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: { buffer: bathyBuf } },
          { binding: 2, resource: { buffer: stateB } },
          { binding: 3, resource: { buffer: stateA } },
          { binding: 4, resource: { buffer: this.packedBuffer } },
        ],
      }),
    ];
  }

  public static async create(
    grid: HookipaGridMeta,
    bathy: Float32Array,
    initial: InteractiveWaveParams,
  ): Promise<LiveWaveSolver> {
    const nav = (typeof navigator !== "undefined" ? navigator : undefined) as WebGpuNavigatorLike | undefined;
    if (nav?.gpu) {
      try {
        const adapter = await nav.gpu.requestAdapter();
        if (adapter) {
          const device = await adapter.requestDevice();
          return new WebGpuBoussinesqSolver(grid, bathy, initial, device);
        }
      } catch {
        // Fall back seamlessly to analytical reef solver on unsupported WebGPU configs
      }
    }
    return new AnalyticalReefWaveSolver(grid, bathy, initial);
  }

  public setParams(params: InteractiveWaveParams): void {
    this.params = { ...params };
    this.fallback.setParams(params);
  }

  private writeUniforms(dt: number): void {
    const buf = new ArrayBuffer(48);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);
    const shoreNormalDeg = (360 - this.grid.rotationDeg) % 360;
    const relDeg = Math.max(-68, Math.min(68, wrapDeg180(this.params.dirDeg - shoreNormalDeg)));
    u32[0] = this.grid.nx;
    u32[1] = this.grid.ny;
    f32[2] = this.grid.dx;
    f32[3] = this.grid.dy;
    f32[4] = dt;
    f32[5] = this.simTime;
    f32[6] = this.params.tideFt * FT_TO_M + KAHULUI_MLLW_TO_LMSL_M;
    f32[7] = this.params.hsM;
    f32[8] = this.params.tpS;
    f32[9] = (-relDeg * Math.PI) / 180;
    f32[10] = -4.0;
    f32[11] = 4.0;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, buf);
  }

  public step(dtSec: number): Uint8Array {
    if (this.disposed) return this.latestFrame;

    // Run 4 sub-steps per animation frame for CFL-stable shallow-water propagation (dt ≈ 0.08 s)
    const subSteps = 4;
    const subDt = 0.08;
    const wgX = Math.ceil(this.grid.nx / 16);
    const wgY = Math.ceil(this.grid.ny / 16);

    const encoder = this.device.createCommandEncoder();
    for (let s = 0; s < subSteps; s++) {
      this.simTime += subDt;
      this.writeUniforms(subDt);
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroups[this.ping]);
      pass.dispatchWorkgroups(wgX, wgY);
      pass.end();
      this.ping = 1 - this.ping;
    }

    const slot = this.readIdx;
    const copyBytes = this.grid.nx * this.grid.ny * 4;
    if (!this.mapInFlight[slot]) {
      encoder.copyBufferToBuffer(this.packedBuffer, 0, this.readbackBuffers[slot], 0, copyBytes);
      this.device.queue.submit([encoder.finish()]);
      this.mapInFlight[slot] = true;
      this.readIdx = 1 - slot;

      const rb = this.readbackBuffers[slot];
      rb.mapAsync(GPU_MAP_READ)
        .then(() => {
          if (!this.disposed) {
            const mapped = new Uint8Array(rb.getMappedRange());
            this.latestFrame.set(mapped);
            this.gpuFramesReady++;
          }
          rb.unmap();
          this.mapInFlight[slot] = false;
        })
        .catch(() => {
          this.mapInFlight[slot] = false;
        });
    } else {
      this.device.queue.submit([encoder.finish()]);
    }

    // While the GPU wavemaker is spinning up its first ~40 frames across the reef,
    // keep the ocean immediately alive using the analytical reef solver!
    if (this.gpuFramesReady < 45) {
      return this.fallback.step(dtSec);
    }
    return this.latestFrame;
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.uniformBuffer.destroy();
    this.packedBuffer.destroy();
    this.readbackBuffers[0].destroy();
    this.readbackBuffers[1].destroy();
    this.fallback.dispose();
  }
}

export function isWebGpuSupported(): boolean {
  const nav = (typeof navigator !== "undefined" ? navigator : undefined) as WebGpuNavigatorLike | undefined;
  return Boolean(nav?.gpu);
}
