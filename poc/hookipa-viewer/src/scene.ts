import * as Cesium from "cesium";
import {
  createCesiumStateSyncPort,
  createSceneStateSynchronizer,
  createSceneWorkspace,
  type CesiumStateSyncModule,
  type CesiumStateSyncTarget,
} from "@honua/sdk-js/scene-workspace";
import {
  buildCanonicalPeaks,
  loadScenarioFrames,
  sampleBathyUv,
  uvToLonLat,
} from "./data";
import { buildHookipaEnuFrame, ReefMeshPrimitive, type HookipaEnuFrame } from "./reef-mesh";
import type {
  AppMode,
  CameraGeoView,
  CameraPresetId,
  ForecastStep,
  HookipaBundle,
  HookipaGridMeta,
  HookipaSceneController,
  HookipaSceneState,
  InteractiveWaveParams,
  PeakId,
  PeakSurfMetrics,
  ScenarioDescriptor,
  ScenarioId,
  SunPresetId,
  WaveFrameSequence,
} from "./types";
import { WaveSurfacePrimitive } from "./wave-primitive";
import {
  AnalyticalReefWaveSolver,
  isWebGpuSupported,
  WebGpuBoussinesqSolver,
  type LiveWaveSolver,
} from "./webgpu-boussinesq";
import { WindRibbonsPrimitive } from "./wind-ribbons";

const FT_TO_M = 0.3048;

const CesiumInternal = Cesium as unknown as {
  DrawCommand: new (opts: Record<string, unknown>) => unknown;
  ShaderProgram: { fromCache(opts: Record<string, unknown>): { destroy(): void } };
  ShaderSource: new (opts: { sources: string[] }) => unknown;
  VertexArray: new (opts: Record<string, unknown>) => { destroy(): void };
  Buffer: {
    createVertexBuffer(opts: Record<string, unknown>): unknown;
    createIndexBuffer(opts: Record<string, unknown>): unknown;
  };
  BufferUsage: { STATIC_DRAW: unknown };
  RenderState: { fromCache(opts: Record<string, unknown>): unknown };
  Pass: { OPAQUE: unknown };
  DepthFunction: { LESS_OR_EQUAL: unknown };
};

const SKY_DOME_VS = `
in vec3 a_position;
out vec3 v_dirEnu;

void main() {
  v_dirEnu = normalize(a_position);
  // Keep sky dome centered on camera and pinned to far clip plane (z = w * 0.999999)
  // so it always paints cleanly behind Maui, Sentinel-2 ocean, and our 3D reef/waves!
  vec3 camEnu = (czm_inverseModel * vec4(czm_viewerPositionWC, 1.0)).xyz;
  vec3 skyPos = camEnu + a_position * 500.0;
  vec4 clipPos = czm_modelViewProjection * vec4(skyPos, 1.0);
  gl_Position = vec4(clipPos.xy, clipPos.w * 0.999999, clipPos.w);
}
`;

const SKY_DOME_FS = `
uniform vec3 u_sunDirEnu;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;
uniform float u_time;

in vec3 v_dirEnu;

float hash21(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 34.5);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * vnoise(p);
    p = rot * p * 2.05 + vec2(3.7, 8.2);
    a *= 0.5;
  }
  return v;
}

void main() {
  vec3 d = normalize(v_dirEnu);
  vec3 L = normalize(u_sunDirEnu);
  float elev = clamp(d.z, -0.15, 1.0);

  // Tropical Maui Rayleigh gradient: luminous pearl-aqua mist at horizon -> rich Pacific azure zenith
  float tGrad = pow(clamp(elev, 0.0, 1.0), 0.48);
  vec3 zenithCol = u_skyColor * vec3(0.50, 0.76, 1.06);
  vec3 sky = mix(u_horizonColor, zenithCol, tGrad);

  // Soft misty tropical horizon glow (continuous across elev=0, zero hard line!)
  float horBand = exp(-elev * elev * 220.0);
  vec3 mistCol = mix(u_horizonColor, vec3(0.92, 0.96, 0.99), 0.42);
  sky = mix(sky, mistCol, horBand * 0.55);

  // Mie forward-scattering solar glow & crisp tropical sun disk
  float sunDot = max(dot(d, L), 0.0);
  float mieGlow = pow(sunDot, 7.0) * 0.34 + pow(sunDot, 48.0) * 0.45;
  float sunDisk = smoothstep(0.9988, 0.9996, sunDot) * 1.4;
  sky += u_sunColor * (mieGlow + sunDisk) * smoothstep(-0.02, 0.04, elev);

  // Gentle drifting Hawaiian trade-wind cumulus clouds above the horizon
  if (elev > 0.015) {
    vec2 cloudUv = (d.xy / (elev + 0.14)) * 0.62 + vec2(u_time * 0.004, -u_time * 0.0015);
    float cBase = fbm(cloudUv * 1.45);
    float cDetail = fbm(cloudUv * 3.6 + vec2(cBase * 1.2, 0.0));
    float density = smoothstep(0.45, 0.74, cBase * 0.70 + cDetail * 0.30);
    float cloudMask = density * smoothstep(0.018, 0.13, elev) * (1.0 - smoothstep(0.55, 0.92, elev)) * 0.88;
    vec3 cloudShadow = mix(u_skyColor * 0.68, u_horizonColor * 0.82, 0.45);
    vec3 cloudLit = mix(vec3(0.97, 0.99, 1.0), u_sunColor, 0.28);
    float cloudShade = clamp(0.45 + 0.55 * cDetail + pow(sunDot, 3.0) * 0.35, 0.0, 1.0);
    vec3 cloudCol = mix(cloudShadow, cloudLit, cloudShade);
    sky = mix(sky, cloudCol, cloudMask);
  }

  // Smooth continuous transition below horizon into distant sunlit Pacific Ocean haze (zero step!)
  float belowT = smoothstep(0.01, -0.09, elev);
  vec3 distantOcean = mix(mistCol, vec3(0.028, 0.15, 0.32), smoothstep(0.0, -0.14, elev));
  sky = mix(sky, distantOcean, belowT);

  out_FragColor = vec4(sky, 1.0);
}
`;

const PACIFIC_APRON_VS = `
in vec3 a_position;
in vec2 a_gridUv;

uniform float u_tideM;

out vec3 v_posEnu;
out vec2 v_gridUv;
out float v_distToCam;

void main() {
  // Follow WGS84 Earth curvature (-r^2 / 2R) so the 22 km Pacific ocean curves smoothly down to the optical horizon!
  float r2 = dot(a_position.xy, a_position.xy);
  float earthDrop = r2 / 12756274.0;
  vec3 pos = vec3(a_position.x, a_position.y, u_tideM - 0.14 - earthDrop);
  v_posEnu = pos;
  v_gridUv = a_gridUv;
  vec4 worldPos = czm_model * vec4(pos, 1.0);
  v_distToCam = length(worldPos.xyz - czm_viewerPositionWC);
  gl_Position = czm_modelViewProjection * vec4(pos, 1.0);
}
`;

const PACIFIC_APRON_FS = `
uniform float u_time;
uniform float u_bathyXray;
uniform float u_windKt;
uniform vec2 u_windDirEnu;
uniform vec3 u_sunDirEnu;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;

in vec3 v_posEnu;
in vec2 v_gridUv;
in float v_distToCam;

float hash21(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 34.5);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 3; i++) {
    v += a * vnoise(p);
    p = rot * p * 2.05 + vec2(5.1, 7.3);
    a *= 0.5;
  }
  return v;
}

void main() {
  // Never draw over the interior Hoʻokipa reef/beach mesh; tighten cutout to grid edges in Bathymetry X-Ray mode
  float padX = mix(0.085, 0.002, clamp(u_bathyXray * 2.5, 0.0, 1.0));
  float padN = mix(0.115, 0.002, clamp(u_bathyXray * 2.5, 0.0, 1.0));
  if (v_gridUv.x > padX && v_gridUv.x < (1.0 - padX) && v_gridUv.y > padN) {
    discard;
  }
  // Never protrude south of the Hoʻokipa bluff back edge inside [0..1], but allow full ocean horizon off to the far west/east!
  if (v_gridUv.x >= 0.0 && v_gridUv.x <= 1.0 && v_gridUv.y > 0.62) {
    discard;
  }

  vec3 camEnu = (czm_inverseModel * vec4(czm_viewerPositionWC, 1.0)).xyz;
  vec3 V = normalize(camEnu - v_posEnu);
  vec3 L = normalize(u_sunDirEnu);

  // Subtle offshore Pacific rolling swell + wind ripple normal matching WaveSurfacePrimitive
  float distFade = 1.0 - smoothstep(400.0, 4800.0, v_distToCam);
  vec2 wp = v_posEnu.xy;
  float swellWave = sin(wp.y * 0.065 + wp.x * 0.025 + u_time * 0.72) * 0.10
                  + cos(wp.y * 0.11 - wp.x * 0.04 + u_time * 0.95) * 0.06;
  float r0 = fbm(wp * 0.055 - u_windDirEnu * u_time * 0.45);
  float rx = fbm((wp + vec2(1.2, 0.0)) * 0.055 - u_windDirEnu * u_time * 0.45);
  float ry = fbm((wp + vec2(0.0, 1.2)) * 0.055 - u_windDirEnu * u_time * 0.45);
  vec3 N = normalize(vec3((r0 - rx) * 0.85 * distFade, (r0 - ry) * 0.85 * distFade + swellWave * distFade, 1.0));

  vec3 colDeepPacific = vec3(0.018, 0.095, 0.235);
  float wrapDiffuse = clamp((dot(N, L) + 0.30) / 1.30, 0.0, 1.0);
  vec3 waterBody = colDeepPacific * (0.50 + 0.62 * wrapDiffuse);

  float ndotv = clamp(dot(N, V), 0.0, 1.0);
  float fresnel = 0.03 + 0.94 * pow(1.0 - ndotv, 4.2);
  vec3 R = reflect(-V, N);
  vec3 skyRefl = mix(u_horizonColor, u_skyColor, pow(clamp(R.z, 0.0, 1.0), 0.55));
  skyRefl += u_sunColor * pow(max(dot(normalize(R), L), 0.0), 8.0) * 0.25;

  vec3 H = normalize(L + V);
  float ndoth = max(dot(N, H), 0.0);
  vec3 sunSpec = u_sunColor * (pow(ndoth, 240.0) * 1.8 + pow(ndoth, 34.0) * 0.24) * distFade;

  vec3 col = mix(waterBody, skyRefl, fresnel * 0.74) + sunSpec;

  // Seamless atmospheric mist melting distant ocean into the tropical sky horizon
  float mist = 1.0 - exp(-max(0.0, v_distToCam - 650.0) * 0.00016);
  vec3 mistTarget = mix(u_horizonColor, vec3(0.90, 0.95, 0.99), 0.35);
  col = mix(col, mistTarget, clamp(mist, 0.0, 0.96));
  col = col / (vec3(1.0) + col * 0.16);

  out_FragColor = vec4(col, 1.0);
}
`;

class PacificHorizonOceanPrimitive {
  private readonly grid: HookipaGridMeta;
  private readonly frame: HookipaEnuFrame;
  private drawCommand: unknown = null;
  private vertexArray: { destroy(): void } | null = null;
  private startTimeMs = performance.now();
  private destroyed = false;

  public tideM = 0.0;
  public bathyXray = 0.0;
  public windKt = 16.0;
  public windDirEnu = new Cesium.Cartesian2(-0.92, -0.39);
  public sunDirEnu = new Cesium.Cartesian3(0.58, -0.42, 0.69);
  public sunColor = new Cesium.Cartesian3(1.08, 1.02, 0.92);
  public skyColor = new Cesium.Cartesian3(0.22, 0.58, 0.94);
  public horizonColor = new Cesium.Cartesian3(0.68, 0.86, 0.96);

  constructor(grid: HookipaGridMeta, frame: HookipaEnuFrame) {
    this.grid = grid;
    this.frame = frame;
  }

  private initialize(context: unknown): void {
    // Build a huge 24 km × 20 km outer Pacific plane aligned to our rotated Hoʻokipa grid axes
    const p00 = this.frame.gridHeightToEnu(0, 0, 0);
    const p10 = this.frame.gridHeightToEnu(this.grid.nx - 1, 0, 0);
    const p01 = this.frame.gridHeightToEnu(0, this.grid.ny - 1, 0);
    const vx = Cesium.Cartesian3.subtract(p10, p00, new Cesium.Cartesian3());
    const vy = Cesium.Cartesian3.subtract(p01, p00, new Cesium.Cartesian3());

    // Span u in [-14 .. +14] (~45 km alongshore) and v in [-22 .. +6.0] (~34 km seaward & around headlands!)
    const uMin = -14.0;
    const uMax = 14.0;
    const vMin = -22.0;
    const vMax = 6.0;
    const segs = 28;
    const verts: number[] = [];
    const uvs: number[] = [];
    const idx: number[] = [];

    for (let j = 0; j <= segs; j++) {
      const v = vMin + (vMax - vMin) * (j / segs);
      for (let i = 0; i <= segs; i++) {
        const u = uMin + (uMax - uMin) * (i / segs);
        const x = p00.x + vx.x * u + vy.x * v;
        const y = p00.y + vx.y * u + vy.y * v;
        verts.push(x, y, 0.0);
        uvs.push(u, v);
      }
    }
    for (let j = 0; j < segs; j++) {
      for (let i = 0; i < segs; i++) {
        const a = j * (segs + 1) + i;
        const b = a + 1;
        const c = a + segs + 1;
        const d = c + 1;
        idx.push(a, c, b, b, c, d);
      }
    }

    const posBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: new Float32Array(verts),
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const uvBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: new Float32Array(uvs),
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const idxBuf = CesiumInternal.Buffer.createIndexBuffer({
      context,
      typedArray: new Uint16Array(idx),
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
      indexDatatype: Cesium.IndexDatatype.UNSIGNED_SHORT,
    });

    this.vertexArray = new CesiumInternal.VertexArray({
      context,
      attributes: [
        {
          index: 0,
          vertexBuffer: posBuf,
          componentsPerAttribute: 3,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
        {
          index: 1,
          vertexBuffer: uvBuf,
          componentsPerAttribute: 2,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
      ],
      indexBuffer: idxBuf,
    });

    const shaderProgram = CesiumInternal.ShaderProgram.fromCache({
      context,
      vertexShaderSource: new CesiumInternal.ShaderSource({ sources: [PACIFIC_APRON_VS] }),
      fragmentShaderSource: new CesiumInternal.ShaderSource({ sources: [PACIFIC_APRON_FS] }),
      attributeLocations: { a_position: 0, a_gridUv: 1 },
    });

    const renderState = CesiumInternal.RenderState.fromCache({
      depthTest: { enabled: true },
      depthMask: true,
      cull: { enabled: false },
    });

    const self = this;
    this.drawCommand = new CesiumInternal.DrawCommand({
      vertexArray: this.vertexArray,
      primitiveType: Cesium.PrimitiveType.TRIANGLES,
      renderState,
      shaderProgram,
      uniformMap: {
        u_tideM: () => self.tideM,
        u_bathyXray: () => self.bathyXray,
        u_time: () => (performance.now() - self.startTimeMs) * 0.001,
        u_windKt: () => self.windKt,
        u_windDirEnu: () => self.windDirEnu,
        u_sunDirEnu: () => self.sunDirEnu,
        u_sunColor: () => self.sunColor,
        u_skyColor: () => self.skyColor,
        u_horizonColor: () => self.horizonColor,
      },
      modelMatrix: this.frame.modelMatrix,
      cull: false,
      pass: CesiumInternal.Pass.OPAQUE,
      owner: this,
    });
  }

  public update(frameState: { context: unknown; commandList: unknown[] }): void {
    if (this.destroyed) return;
    if (!this.drawCommand) {
      this.initialize(frameState.context);
    }
    if (this.drawCommand) {
      frameState.commandList.push(this.drawCommand);
    }
  }

  public isDestroyed(): boolean {
    return this.destroyed;
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.vertexArray?.destroy();
    this.vertexArray = null;
    this.drawCommand = null;
  }
}

class HawaiianSkyDomePrimitive {
  private readonly frame: HookipaEnuFrame;
  private drawCommand: unknown = null;
  private vertexArray: { destroy(): void } | null = null;
  private startTimeMs = performance.now();
  private destroyed = false;

  public sunDirEnu = new Cesium.Cartesian3(0.34, -0.32, 0.88);
  public sunColor = new Cesium.Cartesian3(1.08, 1.04, 0.96);
  public skyColor = new Cesium.Cartesian3(0.22, 0.58, 0.94);
  public horizonColor = new Cesium.Cartesian3(0.68, 0.86, 0.96);

  constructor(frame: HookipaEnuFrame) {
    this.frame = frame;
  }

  private initialize(context: unknown): void {
    // Low-poly UV sphere (24×16) rendered in Pass.ENVIRONMENT behind everything
    const stacks = 16;
    const slices = 24;
    const verts: number[] = [];
    const idx: number[] = [];
    for (let st = 0; st <= stacks; st++) {
      const phi = (st / stacks) * Math.PI;
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);
      for (let sl = 0; sl <= slices; sl++) {
        const theta = (sl / slices) * Math.PI * 2;
        verts.push(sinP * Math.cos(theta), sinP * Math.sin(theta), cosP);
      }
    }
    for (let st = 0; st < stacks; st++) {
      for (let sl = 0; sl < slices; sl++) {
        const a = st * (slices + 1) + sl;
        const b = a + slices + 1;
        idx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }

    const posBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: new Float32Array(verts),
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const idxBuf = CesiumInternal.Buffer.createIndexBuffer({
      context,
      typedArray: new Uint16Array(idx),
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
      indexDatatype: Cesium.IndexDatatype.UNSIGNED_SHORT,
    });

    this.vertexArray = new CesiumInternal.VertexArray({
      context,
      attributes: [
        {
          index: 0,
          vertexBuffer: posBuf,
          componentsPerAttribute: 3,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
      ],
      indexBuffer: idxBuf,
    });

    const shaderProgram = CesiumInternal.ShaderProgram.fromCache({
      context,
      vertexShaderSource: new CesiumInternal.ShaderSource({ sources: [SKY_DOME_VS] }),
      fragmentShaderSource: new CesiumInternal.ShaderSource({ sources: [SKY_DOME_FS] }),
      attributeLocations: { a_position: 0 },
    });

    const renderState = CesiumInternal.RenderState.fromCache({
      depthTest: { enabled: true, func: CesiumInternal.DepthFunction.LESS_OR_EQUAL },
      depthMask: false,
      cull: { enabled: false },
    });

    const self = this;
    this.drawCommand = new CesiumInternal.DrawCommand({
      vertexArray: this.vertexArray,
      primitiveType: Cesium.PrimitiveType.TRIANGLES,
      renderState,
      shaderProgram,
      uniformMap: {
        u_sunDirEnu: () => self.sunDirEnu,
        u_sunColor: () => self.sunColor,
        u_skyColor: () => self.skyColor,
        u_horizonColor: () => self.horizonColor,
        u_time: () => (performance.now() - self.startTimeMs) * 0.001,
      },
      modelMatrix: this.frame.modelMatrix,
      cull: false,
      pass: CesiumInternal.Pass.OPAQUE,
      owner: this,
    });
  }

  public update(frameState: { context: unknown; commandList: unknown[] }): void {
    if (this.destroyed) return;
    if (!this.drawCommand) {
      this.initialize(frameState.context);
    }
    if (this.drawCommand) {
      frameState.commandList.push(this.drawCommand);
    }
  }

  public isDestroyed(): boolean {
    return this.destroyed;
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.vertexArray?.destroy();
    this.vertexArray = null;
    this.drawCommand = null;
  }
}

interface SunLightingConfig {
  readonly isoUtc: string;
  readonly sunDirEnu: readonly [number, number, number];
  readonly sunColor: readonly [number, number, number];
  readonly skyColor: readonly [number, number, number];
  readonly horizonColor: readonly [number, number, number];
  readonly atmoBrightness: number;
  readonly atmoSaturation: number;
  readonly atmoHue: number;
}

const SUN_PRESETS: Record<SunPresetId, SunLightingConfig> = {
  morning: {
    // ~07:45 HST (UTC-10 -> 17:45 UTC): crisp warm morning sun from East-Southeast over Haleakalā
    isoUtc: "2026-12-10T17:45:00Z",
    sunDirEnu: [0.80, -0.26, 0.54],
    sunColor: [1.10, 0.96, 0.80],
    skyColor: [0.30, 0.62, 0.94],
    horizonColor: [0.76, 0.87, 0.96],
    atmoBrightness: 0.08,
    atmoSaturation: 0.12,
    atmoHue: 0.0,
  },
  midday: {
    // ~10:15 HST (20:15 UTC): 46° glancing Hawaiian sun lighting up backlit emerald wave faces & crisp sun glints!
    isoUtc: "2026-12-10T20:15:00Z",
    sunDirEnu: [0.58, -0.42, 0.69],
    sunColor: [1.10, 1.03, 0.92],
    skyColor: [0.22, 0.58, 0.94],
    horizonColor: [0.68, 0.87, 0.96],
    atmoBrightness: 0.14,
    atmoSaturation: 0.18,
    atmoHue: -0.02,
  },
  golden: {
    // ~17:05 HST (03:05 UTC): cinematic golden-hour North Shore light glancing across breaking crests
    isoUtc: "2026-12-11T03:05:00Z",
    sunDirEnu: [-0.82, -0.38, 0.42],
    sunColor: [1.22, 0.82, 0.52],
    skyColor: [0.26, 0.44, 0.78],
    horizonColor: [0.95, 0.68, 0.48],
    atmoBrightness: -0.02,
    atmoSaturation: 0.22,
    atmoHue: 0.03,
  },
};

interface CameraPose {
  readonly destination: Cesium.Cartesian3;
  readonly heading: number;
  readonly pitch: number;
  readonly roll: number;
}

/**
 * Compute an exact heading & pitch from an observer (lon, lat, heightM) looking
 * straight at a target (lon, lat, heightM) in WGS84.
 */
function computeLookAtPose(
  fromLon: number,
  fromLat: number,
  fromHeightM: number,
  toLon: number,
  toLat: number,
  toHeightM: number,
): CameraPose {
  const fromPos = Cesium.Cartesian3.fromDegrees(fromLon, fromLat, fromHeightM);
  const toPos = Cesium.Cartesian3.fromDegrees(toLon, toLat, toHeightM);
  const enu = Cesium.Transforms.eastNorthUpToFixedFrame(fromPos);
  const invEnu = Cesium.Matrix4.inverseTransformation(enu, new Cesium.Matrix4());
  const localDir = Cesium.Matrix4.multiplyByPoint(invEnu, toPos, new Cesium.Cartesian3());
  const horiz = Math.hypot(localDir.x, localDir.y) || 1.0;
  // Heading: radians clockwise from North (+y in ENU -> 0, +x East -> PI/2)
  const heading = Math.atan2(localDir.x, localDir.y);
  const pitch = Math.atan2(localDir.z, horiz);
  return {
    destination: fromPos,
    heading,
    pitch,
    roll: 0,
  };
}

function buildPresetPose(
  grid: HookipaGridMeta,
  bathy: Float32Array,
  preset: CameraPresetId,
): CameraPose {
  const getGround = (u: number, v: number): number =>
    Math.max(0, sampleBathyUv(bathy, grid.nx, grid.ny, u, v));

  switch (preset) {
    case "lookout": {
      // Iconic Hoʻokipa Lookout Bluff hero angle: perched directly above the real Hoʻokipa Lookout headland,
      // framing Pavilions right below the bluff, the golden beach crescent + Middles + The Point, and H'Poko/Lanes out west!
      const from = uvToLonLat(grid.cornersWgs84, 0.77, 0.66);
      const to = uvToLonLat(grid.cornersWgs84, 0.40, 0.51);
      const ground = getGround(0.77, 0.66);
      return computeLookAtPose(from.lon, from.lat, Math.max(106, ground + 82), to.lon, to.lat, -2);
    }
    case "pavilions": {
      // Dramatic Pavilions & Middles close-up right over Hoʻokipa Lookout bluff, eastern picnic pavilions & Keyhole channel
      const from = uvToLonLat(grid.cornersWgs84, 0.72, 0.63);
      const to = uvToLonLat(grid.cornersWgs84, 0.54, 0.51);
      const ground = getGround(0.72, 0.63);
      return computeLookAtPose(from.lon, from.lat, Math.max(76, ground + 54), to.lon, to.lat, 0);
    }
    case "point": {
      // Sweeping lineup view across The Point rocky headland, lifeguard launch & Middles bowl
      const from = uvToLonLat(grid.cornersWgs84, 0.52, 0.66);
      const to = uvToLonLat(grid.cornersWgs84, 0.37, 0.50);
      const ground = getGround(0.52, 0.66);
      return computeLookAtPose(from.lon, from.lat, Math.max(74, ground + 56), to.lon, to.lat, 0);
    }
    case "lanes": {
      // West-end angle over H'Poko, West Channel & Lanes outer reef shelf off Wana Beach
      const from = uvToLonLat(grid.cornersWgs84, 0.36, 0.64);
      const to = uvToLonLat(grid.cornersWgs84, 0.19, 0.48);
      const ground = getGround(0.36, 0.64);
      return computeLookAtPose(from.lon, from.lat, Math.max(76, ground + 58), to.lon, to.lat, 0);
    }
    case "bathymetry": {
      // High-angle oceanographer overview framing ALL 5 Hoʻokipa breaks (Lanes..Pavilions) & Lookout bluff cleanly
      const from = uvToLonLat(grid.cornersWgs84, 0.42, 0.90);
      const to = uvToLonLat(grid.cornersWgs84, 0.42, 0.50);
      return computeLookAtPose(from.lon, from.lat, 1020, to.lon, to.lat, -4);
    }
  }
}

/**
 * Draw a crisp translucent dark-coastal-glass floating beacon pill onto an offscreen canvas.
 */
function renderPeakBeaconCanvas(
  peak: PeakSurfMetrics,
  mode: AppMode,
  selected: boolean,
): HTMLCanvasElement {
  const dpr = 2;
  const w = 168;
  const h = 54;
  const canvas = document.createElement("canvas");
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  ctx.scale(dpr, dpr);

  const metricText = mode === "surf"
    ? `${peak.faceHeightFt.toFixed(1)} ft`
    : `R2% ${peak.r2RunupM.toFixed(1)}m`;

  const accent = mode === "hazard"
    ? peak.overtoppingRisk === "warning"
      ? "#ff5247"
      : peak.overtoppingRisk === "advisory"
        ? "#f59e0b"
        : "#2dd4bf"
    : selected
      ? "#5eead4"
      : "#38bdf8";

  // Rounded dark glass capsule
  const r = 10;
  const padX = 4;
  const padY = 4;
  const boxW = w - 8;
  const boxH = 34;

  ctx.save();
  ctx.beginPath();
  ctx.roundRect(padX, padY, boxW, boxH, r);
  ctx.fillStyle = selected ? "rgba(7, 29, 42, 0.92)" : "rgba(8, 22, 34, 0.78)";
  ctx.fill();
  ctx.lineWidth = selected ? 2.0 : 1.1;
  ctx.strokeStyle = selected ? accent : "rgba(148, 210, 226, 0.38)";
  ctx.stroke();

  // Left glowing status dot
  ctx.beginPath();
  ctx.arc(padX + 12, padY + boxH / 2, 4.2, 0, Math.PI * 2);
  ctx.fillStyle = accent;
  ctx.fill();

  // Peak Name
  ctx.font = "600 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif";
  ctx.fillStyle = "#f0f9ff";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(peak.name, padX + 22, padY + boxH / 2 + 0.5);

  // Metric Badge on right
  ctx.font = "700 11.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = accent;
  ctx.textAlign = "right";
  ctx.fillText(metricText, padX + boxW - 10, padY + boxH / 2 + 0.5);

  // Subtle vertical pointer stem + glowing pin dot at bottom center
  ctx.beginPath();
  ctx.moveTo(w / 2, padY + boxH);
  ctx.lineTo(w / 2, h - 6);
  ctx.strokeStyle = accent;
  ctx.lineWidth = 1.6;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(w / 2, h - 5, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = accent;
  ctx.fill();
  ctx.restore();

  return canvas;
}

export async function createHookipaScene(
  container: HTMLElement,
  bundle: HookipaBundle,
): Promise<HookipaSceneController> {
  const { grid, bathy, metocean, scenarios } = bundle;

  // Enforce 100% open token-free operation (zero Ion calls).
  Cesium.Ion.defaultAccessToken = "";

  // Offscreen credit container so Cesium's default credit footer does not overlap HUD
  const creditContainer = document.createElement("div");
  creditContainer.style.display = "none";

  const viewer = new Cesium.Viewer(container, {
    baseLayer: false,
    terrainProvider: new Cesium.EllipsoidTerrainProvider(),
    animation: false,
    timeline: false,
    geocoder: false,
    homeButton: false,
    sceneModePicker: false,
    baseLayerPicker: false,
    navigationHelpButton: false,
    fullscreenButton: false,
    selectionIndicator: false,
    infoBox: false,
    creditContainer,
    requestRenderMode: false,
    msaaSamples: 4,
    contextOptions: {
      webgl: {
        alpha: false,
        antialias: true,
        powerPreference: "high-performance",
      },
    },
  });

  // Render at crisp native HiDPI resolution (up to 2x) to eliminate WebGL canvas pixelation
  viewer.useBrowserRecommendedResolution = false;
  viewer.resolutionScale = Math.min(window.devicePixelRatio || 1, 2);

  // Public-domain USGS National Map imagery backdrop surrounding Maui & Haleakalā
  const usgsImageryProvider = new Cesium.UrlTemplateImageryProvider({
    url: "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}",
    maximumLevel: 15,
    credit: "USGS The National Map (Public Domain)",
  });
  viewer.imageryLayers.addImageryProvider(usgsImageryProvider);

  // Atmospheric & visual craft settings for bright sunlit Maui coastline + custom Hawaiian Sky Dome
  const scene = viewer.scene;
  scene.backgroundColor = Cesium.Color.fromCssColorString("#72b6e6");
  scene.globe.baseColor = Cesium.Color.fromCssColorString("#0a2c4f");
  scene.globe.showGroundAtmosphere = false;
  scene.globe.enableLighting = false;
  scene.globe.depthTestAgainstTerrain = false;
  scene.highDynamicRange = false;
  scene.fog.enabled = true;
  scene.fog.density = 0.00004;
  scene.fog.minimumBrightness = 0.45;
  scene.light = new Cesium.SunLight({ intensity: 2.2 });
  if (scene.skyBox) {
    scene.skyBox.show = false;
  }
  if (scene.skyAtmosphere) {
    scene.skyAtmosphere.show = false;
  }
  if (scene.sun) {
    scene.sun.show = false;
  }
  if (scene.moon) {
    scene.moon.show = false;
  }
  if (scene.postProcessStages?.fxaa) {
    scene.postProcessStages.fxaa.enabled = true;
  }

  // Keep camera above water & prevent clipping under the Hoʻokipa reef
  const camCtrl = scene.screenSpaceCameraController;
  camCtrl.minimumZoomDistance = 24;
  camCtrl.maximumZoomDistance = 12000;
  camCtrl.enableCollisionDetection = true;

  // Cut a clean window in Cesium's ellipsoid along Hoʻokipa's exact rotated grid corners
  // so our real 3D submerged reef bathymetry (-30 m .. +35 m) renders with full hardware depth testing!
  try {
    const inset = 0.004;
    const nw = uvToLonLat(grid.cornersWgs84, inset, inset);
    const ne = uvToLonLat(grid.cornersWgs84, 1 - inset, inset);
    const se = uvToLonLat(grid.cornersWgs84, 1 - inset, 1 - inset);
    const sw = uvToLonLat(grid.cornersWgs84, inset, 1 - inset);
    const positions = Cesium.Cartesian3.fromDegreesArray([
      nw.lon, nw.lat,
      sw.lon, sw.lat,
      se.lon, se.lat,
      ne.lon, ne.lat,
    ]);
    scene.globe.clippingPolygons = new Cesium.ClippingPolygonCollection({
      polygons: [new Cesium.ClippingPolygon({ positions })],
      enabled: true,
    });
  } catch {
    // Graceful degradation if clipping polygons are unsupported on an exotic driver
  }

  // Build shared local ENU frame and add our 5 custom GPU primitives in strict render order:
  // 0. HawaiianSkyDomePrimitive (OPAQUE far-plane: tropical Maui sky gradient + trade cumulus clouds + sun halo)
  // 1. ReefMeshPrimitive (OPAQUE: 3D CUDEM beach, basalt points, lush bluff & submerged reef)
  // 2. PacificHorizonOceanPrimitive (OPAQUE: 22 km seamless outer Pacific ocean apron — ZERO rectangular box edge!)
  // 3. WaveSurfacePrimitive (TRANSLUCENT: 3D breaking ocean swells, turquoise absorption & frothy whitewater)
  // 4. WindRibbonsPrimitive (TRANSLUCENT: sleek animated 3D Maui Venturi wind streamlines)
  const enuFrame = buildHookipaEnuFrame(grid);
  const skyPrimitive = new HawaiianSkyDomePrimitive(enuFrame);
  const reefPrimitive = new ReefMeshPrimitive(grid, bathy, enuFrame, bundle.orthoUrl);
  const pacificApronPrimitive = new PacificHorizonOceanPrimitive(grid, enuFrame);
  const wavePrimitive = new WaveSurfacePrimitive(grid, bathy, enuFrame);
  const windPrimitive = new WindRibbonsPrimitive(grid, bathy, enuFrame);

  scene.primitives.add(skyPrimitive);
  scene.primitives.add(reefPrimitive);
  scene.primitives.add(pacificApronPrimitive);
  scene.primitives.add(wavePrimitive);
  scene.primitives.add(windPrimitive);

  // Wire Honua's shipped @honua/sdk-js scene-workspace + Cesium state synchronizer
  const workspace = createSceneWorkspace({
    sceneId: "hookipa-virtual-twin",
    title: "Hoʻokipa Surf & Coastal-Hazard Virtual Twin",
    layers: {
      "hookipa-reef-cudem": {
        id: "hookipa-reef-cudem",
        title: "NOAA CUDEM 3D Reef & Bluff",
        visible: true,
        kind: "scene",
      },
      "hookipa-wave-surface": {
        id: "hookipa-wave-surface",
        title: "Boussinesq 3D Breaking Ocean",
        visible: true,
        kind: "custom",
      },
      "hookipa-venturi-wind": {
        id: "hookipa-venturi-wind",
        title: "Maui Venturi 3D Wind Ribbons",
        visible: true,
        kind: "custom",
      },
      "hookipa-peak-beacons": {
        id: "hookipa-peak-beacons",
        title: "Hoʻokipa 5-Peak Beacons",
        visible: true,
        kind: "feature",
      },
    },
  });

  const syncIdentity = { planId: "hookipa-virtual-twin", sourceId: "hookipa-peaks" };
  const synchronizer = createSceneStateSynchronizer({
    applicationId: "hookipa-virtual-twin",
  });

  const cesiumSyncPort = createCesiumStateSyncPort(
    viewer as unknown as CesiumStateSyncTarget,
    {
      id: "hookipa-cesium",
      identity: syncIdentity,
      cesium: Cesium as unknown as CesiumStateSyncModule,
    },
  );
  synchronizer.attach(cesiumSyncPort);

  // Initial state & default scenario setup
  const defaultScenarioDesc =
    scenarios.scenarios.find((s) => s.id === scenarios.defaultScenario) ?? scenarios.scenarios[0];

  const interactiveParams: InteractiveWaveParams = {
    hsM: defaultScenarioDesc.hsM,
    tpS: defaultScenarioDesc.tpS,
    dirDeg: defaultScenarioDesc.dpDeg,
    tideFt: defaultScenarioDesc.tideFtMllw,
    windKt: defaultScenarioDesc.windSpeedKt,
    windDirDeg: defaultScenarioDesc.windDirFromDeg,
  };

  let mode: AppMode = "surf";
  let scenarioId: ScenarioId = defaultScenarioDesc.id;
  let activePreset: CameraPresetId | null = "lookout";
  let selectedPeak: PeakId | null = null;
  let sunPreset: SunPresetId = "midday";
  let bathyXray = 0.0;
  let showWindRibbons = true;
  let showPeakBeacons = true;
  let playing = true;
  let playbackSpeed = 1.0;
  let activePeaks: readonly PeakSurfMetrics[] = defaultScenarioDesc.peaks;

  // Cache loaded scenario frame sequences
  const sequenceCache = new Map<string, WaveFrameSequence>();
  if (bundle.initialFrames) {
    sequenceCache.set(defaultScenarioDesc.id, bundle.initialFrames);
  }

  // Initialize live WebGPU (or analytical fallback) solver for Interactive Lab & fallback animation
  const webgpuSupported = isWebGpuSupported();
  let liveSolver: LiveWaveSolver = new AnalyticalReefWaveSolver(grid, bathy, interactiveParams);
  let webgpuActive = false;

  // Attempt async WebGPU upgrade without blocking initial paint
  if (webgpuSupported) {
    WebGpuBoussinesqSolver.create(grid, bathy, interactiveParams)
      .then((solver) => {
        if (!disposed) {
          liveSolver.dispose();
          liveSolver = solver;
          webgpuActive = solver.webgpuActive;
          emitStateChange();
        } else {
          solver.dispose();
        }
      })
      .catch(() => {
        // Keep AnalyticalReefWaveSolver
      });
  }

  // If precomputed frames are available for default scenario, bind them immediately;
  // otherwise run the real-time analytical reef solver so the ocean is IMMEDIATELY breaking & alive!
  let usingPrecomputedSequence = false;
  if (bundle.initialFrames) {
    wavePrimitive.setSequence(bundle.initialFrames);
    usingPrecomputedSequence = true;
  } else {
    wavePrimitive.setSequence(null);
    usingPrecomputedSequence = false;
    // Warm up foam trail over 20 steps so first rendered frame already has lush breaking crests & foam!
    for (let i = 0; i < 20; i++) {
      liveSolver.step(0.18);
    }
    wavePrimitive.pushDynamicFrame(liveSolver.step(0.016));
  }

  // Apply initial wind, tide (converted MLLW -> NOAA CUDEM LMSL datum!), runup, and lighting uniforms
  const mllwToLmslM = metocean.tide.datumOffsetToCudemM ?? -0.339;
  const applyScenarioVisuals = (
    tideFt: number,
    windKt: number,
    windDirDeg: number,
    r2MaxM: number,
  ): void => {
    const tideM = tideFt * FT_TO_M + mllwToLmslM;
    reefPrimitive.uniforms.tideM = tideM;
    reefPrimitive.uniforms.runupM = Math.max(1.2, r2MaxM);
    pacificApronPrimitive.tideM = tideM;
    pacificApronPrimitive.windKt = windKt;
    const towardRad = ((windDirDeg + 180) * Math.PI) / 180;
    pacificApronPrimitive.windDirEnu.x = Math.sin(towardRad);
    pacificApronPrimitive.windDirEnu.y = Math.cos(towardRad);
    wavePrimitive.uniforms.tideM = tideM;
    wavePrimitive.setWind(windKt, windDirDeg);
    windPrimitive.updateWindField(windKt, windDirDeg, metocean.wind.vectors);
  };

  applyScenarioVisuals(
    defaultScenarioDesc.tideFtMllw,
    defaultScenarioDesc.windSpeedKt,
    defaultScenarioDesc.windDirFromDeg,
    defaultScenarioDesc.r2MaxM,
  );

  const applySunPreset = (preset: SunPresetId): void => {
    sunPreset = preset;
    const cfg = SUN_PRESETS[preset];
    viewer.clock.currentTime = Cesium.JulianDate.fromIso8601(cfg.isoUtc);
    viewer.clock.shouldAnimate = false;

    const sunDir = Cesium.Cartesian3.normalize(
      new Cesium.Cartesian3(cfg.sunDirEnu[0], cfg.sunDirEnu[1], cfg.sunDirEnu[2]),
      new Cesium.Cartesian3(),
    );
    const sunCol = new Cesium.Cartesian3(cfg.sunColor[0], cfg.sunColor[1], cfg.sunColor[2]);
    const skyCol = new Cesium.Cartesian3(cfg.skyColor[0], cfg.skyColor[1], cfg.skyColor[2]);
    const horCol = new Cesium.Cartesian3(cfg.horizonColor[0], cfg.horizonColor[1], cfg.horizonColor[2]);

    Cesium.Cartesian3.clone(sunDir, skyPrimitive.sunDirEnu);
    Cesium.Cartesian3.clone(sunCol, skyPrimitive.sunColor);
    Cesium.Cartesian3.clone(skyCol, skyPrimitive.skyColor);
    Cesium.Cartesian3.clone(horCol, skyPrimitive.horizonColor);

    Cesium.Cartesian3.clone(sunDir, pacificApronPrimitive.sunDirEnu);
    Cesium.Cartesian3.clone(sunCol, pacificApronPrimitive.sunColor);
    Cesium.Cartesian3.clone(skyCol, pacificApronPrimitive.skyColor);
    Cesium.Cartesian3.clone(horCol, pacificApronPrimitive.horizonColor);

    Cesium.Cartesian3.clone(sunDir, reefPrimitive.uniforms.sunDirEnu);
    Cesium.Cartesian3.clone(sunCol, reefPrimitive.uniforms.sunColor);
    Cesium.Cartesian3.clone(skyCol, reefPrimitive.uniforms.skyColor);

    Cesium.Cartesian3.clone(sunDir, wavePrimitive.uniforms.sunDirEnu);
    Cesium.Cartesian3.clone(sunCol, wavePrimitive.uniforms.sunColor);
    Cesium.Cartesian3.clone(skyCol, wavePrimitive.uniforms.skyColor);
    Cesium.Cartesian3.clone(horCol, wavePrimitive.uniforms.horizonColor);

    if (scene.skyAtmosphere) {
      scene.skyAtmosphere.brightnessShift = cfg.atmoBrightness;
      scene.skyAtmosphere.saturationShift = cfg.atmoSaturation;
      scene.skyAtmosphere.hueShift = cfg.atmoHue;
    }
  };
  applySunPreset(sunPreset);

  // Floating Glass Beacons for the 5 Hoʻokipa peaks
  const peakEntities = new Map<PeakId, Cesium.Entity>();
  const rebuildPeakBeacons = (): void => {
    for (const peak of activePeaks) {
      const isSelected = selectedPeak === peak.id;
      const canvas = renderPeakBeaconCanvas(peak, mode, isSelected);
      const existing = peakEntities.get(peak.id);
      if (existing && existing.billboard) {
        existing.position = new Cesium.ConstantPositionProperty(
          Cesium.Cartesian3.fromDegrees(peak.lon, peak.lat, 14.0),
        );
        existing.billboard.image = new Cesium.ConstantProperty(canvas);
        existing.show = showPeakBeacons;
      } else {
        const entity = viewer.entities.add({
          id: peak.id,
          name: peak.name,
          show: showPeakBeacons,
          position: Cesium.Cartesian3.fromDegrees(peak.lon, peak.lat, 14.0),
          billboard: {
            image: canvas,
            width: 150,
            height: 48,
            verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
            horizontalOrigin: Cesium.HorizontalOrigin.CENTER,
            scaleByDistance: new Cesium.NearFarScalar(120, 1.08, 1600, 0.72),
            disableDepthTestDistance: Number.POSITIVE_INFINITY,
          },
          properties: {
            peakId: peak.id,
            faceHeightFt: peak.faceHeightFt,
            peelAngleDeg: peak.peelAngleDeg,
          },
        });
        peakEntities.set(peak.id, entity);
      }
    }
  };
  rebuildPeakBeacons();

  // Listeners
  const peakListeners = new Set<(peakId: PeakId | null) => void>();
  const stateListeners = new Set<(state: HookipaSceneState) => void>();
  let fpsEstimate = 60;
  let frameCounter = 0;
  let lastFpsTime = performance.now();
  let lastStepTime = performance.now();
  let disposed = false;

  const getState = (): HookipaSceneState => ({
    mode,
    scenarioId,
    activePreset,
    selectedPeak,
    sunPreset,
    bathyXray,
    showWindRibbons,
    showPeakBeacons,
    playing,
    playbackSpeed,
    interactiveParams: { ...interactiveParams },
    webgpuActive,
    webgpuSupported,
    fpsEstimate,
  });

  const emitStateChange = (): void => {
    const snap = getState();
    for (const cb of stateListeners) cb(snap);
  };

  const emitPeakSelect = (id: PeakId | null): void => {
    for (const cb of peakListeners) cb(id);
  };

  // Click handler on the 3D scene to pick Hoʻokipa peak beacons
  const clickHandler = new Cesium.ScreenSpaceEventHandler(scene.canvas);
  clickHandler.setInputAction((movement: { position: Cesium.Cartesian2 }) => {
    const picked = scene.pick(movement.position);
    if (Cesium.defined(picked) && picked.id && typeof picked.id.id === "string") {
      const pid = picked.id.id as PeakId;
      if (peakEntities.has(pid)) {
        controller.selectPeak(pid);
        controller.flyToPeak(pid, 1.4);
      }
    }
  }, Cesium.ScreenSpaceEventType.LEFT_CLICK);

  // Per-frame animation loop hooked into Cesium's preUpdate event
  const removePreUpdate = scene.preUpdate.addEventListener(() => {
    if (disposed) return;
    const now = performance.now();
    const dt = Math.min(0.06, Math.max(0.004, (now - lastStepTime) * 0.001));
    lastStepTime = now;

    frameCounter++;
    if (now - lastFpsTime >= 1000) {
      fpsEstimate = Math.round((frameCounter * 1000) / (now - lastFpsTime));
      frameCounter = 0;
      lastFpsTime = now;
    }

    if (!usingPrecomputedSequence && playing) {
      const rgba = liveSolver.step(dt * playbackSpeed);
      wavePrimitive.pushDynamicFrame(rgba);
    }
  });

  // Set default hero camera view immediately (Hoʻokipa Lookout Bluff!)
  const heroPose = buildPresetPose(grid, bathy, "lookout");
  viewer.camera.setView({
    destination: heroPose.destination,
    orientation: {
      heading: heroPose.heading,
      pitch: heroPose.pitch,
      roll: heroPose.roll,
    },
  });

  // Publish initial camera into Honua scene workspace & synchronizer
  cesiumSyncPort.readFromRenderer("camera");

  const getScenarioDescriptor = (id: Exclude<ScenarioId, "interactive">): ScenarioDescriptor =>
    scenarios.scenarios.find((s) => s.id === id) ?? scenarios.scenarios[0];

  const controller: HookipaSceneController = {
    viewer,
    workspace,
    synchronizer,
    cesiumSyncPort,
    grid,
    bathy,
    webgpuSupported,

    setMode(nextMode: AppMode): void {
      mode = nextMode;
      const haz = nextMode === "hazard" ? 1.0 : 0.0;
      reefPrimitive.uniforms.hazardMode = haz;
      wavePrimitive.uniforms.hazardMode = haz;
      rebuildPeakBeacons();
      emitStateChange();
    },

    async setScenario(nextScenario: ScenarioId): Promise<void> {
      scenarioId = nextScenario;
      if (nextScenario === "interactive") {
        usingPrecomputedSequence = false;
        wavePrimitive.setSequence(null);
        liveSolver.setParams(interactiveParams);
        activePeaks = buildCanonicalPeaks(
          grid,
          interactiveParams.hsM,
          interactiveParams.tpS,
          interactiveParams.dirDeg,
          interactiveParams.tideFt,
          interactiveParams.windKt,
          interactiveParams.windDirDeg,
        );
        const maxR2 = Math.max(...activePeaks.map((p) => p.r2RunupM));
        applyScenarioVisuals(
          interactiveParams.tideFt,
          interactiveParams.windKt,
          interactiveParams.windDirDeg,
          maxR2,
        );
        rebuildPeakBeacons();
        emitStateChange();
        return;
      }

      const desc = getScenarioDescriptor(nextScenario);
      interactiveParams.hsM = desc.hsM;
      interactiveParams.tpS = desc.tpS;
      interactiveParams.dirDeg = desc.dpDeg;
      interactiveParams.tideFt = desc.tideFtMllw;
      interactiveParams.windKt = desc.windSpeedKt;
      interactiveParams.windDirDeg = desc.windDirFromDeg;
      liveSolver.setParams(interactiveParams);

      activePeaks = desc.peaks;
      applyScenarioVisuals(desc.tideFtMllw, desc.windSpeedKt, desc.windDirFromDeg, desc.r2MaxM);
      rebuildPeakBeacons();

      // Load precomputed PyTorch Boussinesq frames if present; otherwise live analytical solver renders seamlessly
      if (desc.frameLayout) {
        let seq = sequenceCache.get(desc.id);
        if (!seq) {
          try {
            seq = await loadScenarioFrames(desc.frameLayout);
            sequenceCache.set(desc.id, seq);
          } catch {
            seq = undefined;
          }
        }
        if (seq && scenarioId === nextScenario) {
          wavePrimitive.setSequence(seq);
          usingPrecomputedSequence = true;
          emitStateChange();
          return;
        }
      }

      usingPrecomputedSequence = false;
      wavePrimitive.setSequence(null);
      emitStateChange();
    },

    setInteractiveParams(partial: Partial<InteractiveWaveParams>): void {
      Object.assign(interactiveParams, partial);
      scenarioId = "interactive";
      usingPrecomputedSequence = false;
      wavePrimitive.setSequence(null);
      liveSolver.setParams(interactiveParams);

      activePeaks = buildCanonicalPeaks(
        grid,
        interactiveParams.hsM,
        interactiveParams.tpS,
        interactiveParams.dirDeg,
        interactiveParams.tideFt,
        interactiveParams.windKt,
        interactiveParams.windDirDeg,
      );
      const maxR2 = Math.max(...activePeaks.map((p) => p.r2RunupM));
      applyScenarioVisuals(
        interactiveParams.tideFt,
        interactiveParams.windKt,
        interactiveParams.windDirDeg,
        maxR2,
      );
      rebuildPeakBeacons();
      emitStateChange();
    },

    getInteractiveParams(): InteractiveWaveParams {
      return { ...interactiveParams };
    },

    setBathyXray(value: number): void {
      bathyXray = Math.max(0, Math.min(1, value));
      reefPrimitive.uniforms.bathyXray = bathyXray;
      pacificApronPrimitive.bathyXray = bathyXray;
      wavePrimitive.uniforms.bathyXray = bathyXray;
      emitStateChange();
    },

    setShowWindRibbons(show: boolean): void {
      showWindRibbons = show;
      windPrimitive.show = show;
      emitStateChange();
    },

    setShowPeakBeacons(show: boolean): void {
      showPeakBeacons = show;
      for (const ent of peakEntities.values()) {
        ent.show = show;
      }
      emitStateChange();
    },

    setSunPreset(preset: SunPresetId): void {
      applySunPreset(preset);
      emitStateChange();
    },

    setPlaying(nextPlaying: boolean): void {
      playing = nextPlaying;
      wavePrimitive.setPlaying(nextPlaying);
      emitStateChange();
    },

    setPlaybackSpeed(speed: number): void {
      playbackSpeed = Math.max(0.2, Math.min(2.5, speed));
      wavePrimitive.setPlaybackSpeed(playbackSpeed);
      emitStateChange();
    },

    setForecastStep(step: ForecastStep): void {
      this.setInteractiveParams({
        hsM: step.hsM,
        tpS: step.tpS,
        dirDeg: step.dpDeg,
        tideFt: step.tideFtMllw,
        windKt: step.windSpeedKt,
        windDirDeg: step.windDirFromDeg,
      });
    },

    flyToPreset(preset: CameraPresetId, durationSec = 1.6): void {
      activePreset = preset;
      const pose = buildPresetPose(grid, bathy, preset);
      viewer.camera.flyTo({
        destination: pose.destination,
        orientation: {
          heading: pose.heading,
          pitch: pose.pitch,
          roll: pose.roll,
        },
        duration: durationSec,
        easingFunction: Cesium.EasingFunction.CUBIC_IN_OUT,
      });
      emitStateChange();
    },

    flyToPeak(peakId: PeakId, durationSec = 1.4): void {
      const peak = activePeaks.find((p) => p.id === peakId);
      if (!peak) return;
      activePreset = null;
      // Offset observer ~220 m SE/onshore & +58 m up looking right across the breaking peak
      const fromLon = peak.lon + 0.0014;
      const fromLat = peak.lat - 0.0016;
      const pose = computeLookAtPose(fromLon, fromLat, 58, peak.lon, peak.lat, 0);
      viewer.camera.flyTo({
        destination: pose.destination,
        orientation: {
          heading: pose.heading,
          pitch: pose.pitch,
          roll: pose.roll,
        },
        duration: durationSec,
        easingFunction: Cesium.EasingFunction.CUBIC_IN_OUT,
      });
      emitStateChange();
    },

    selectPeak(peakId: PeakId | null): void {
      selectedPeak = peakId;
      rebuildPeakBeacons();
      if (peakId) {
        const entity = peakEntities.get(peakId);
        if (entity) {
          viewer.selectedEntity = entity;
        }
      } else {
        viewer.selectedEntity = undefined;
      }
      emitPeakSelect(peakId);
      emitStateChange();
    },

    getSelectedPeak(): PeakId | null {
      return selectedPeak;
    },

    getCameraGeoView(): CameraGeoView {
      const carto = viewer.camera.positionCartographic;
      return {
        lon: Cesium.Math.toDegrees(carto.longitude),
        lat: Cesium.Math.toDegrees(carto.latitude),
        height: carto.height,
        headingDeg: Cesium.Math.toDegrees(viewer.camera.heading),
        pitchDeg: Cesium.Math.toDegrees(viewer.camera.pitch),
      };
    },

    getActivePeaks(): readonly PeakSurfMetrics[] {
      return activePeaks;
    },

    getState,

    onPeakSelect(listener: (peakId: PeakId | null) => void): () => void {
      peakListeners.add(listener);
      return () => peakListeners.delete(listener);
    },

    onStateChange(listener: (state: HookipaSceneState) => void): () => void {
      stateListeners.add(listener);
      return () => stateListeners.delete(listener);
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      removePreUpdate();
      clickHandler.destroy();
      liveSolver.dispose();
      cesiumSyncPort.dispose();
      synchronizer.dispose();
      viewer.destroy();
      peakListeners.clear();
      stateListeners.clear();
    },
  };

  return controller;
}
