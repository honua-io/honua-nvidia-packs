import * as Cesium from "cesium";
import { gridToLonLat, sampleBathyBicubicUv } from "./data";
import type { HookipaEnuFrame } from "./reef-mesh";
import type { HookipaGridMeta, WaveFrameSequence } from "./types";

const CesiumInternal = Cesium as unknown as {
  DrawCommand: new (opts: Record<string, unknown>) => unknown;
  ShaderProgram: {
    fromCache(opts: Record<string, unknown>): { destroy(): void };
  };
  ShaderSource: new (opts: { sources: string[] }) => unknown;
  VertexArray: new (opts: Record<string, unknown>) => { destroy(): void };
  Buffer: {
    createVertexBuffer(opts: Record<string, unknown>): unknown;
    createIndexBuffer(opts: Record<string, unknown>): unknown;
  };
  BufferUsage: { STATIC_DRAW: unknown };
  Texture: new (opts: Record<string, unknown>) => {
    copyFrom(opts: Record<string, unknown>): void;
    destroy(): void;
  };
  Sampler: new (opts: Record<string, unknown>) => unknown;
  RenderState: { fromCache(opts: Record<string, unknown>): unknown };
  Pass: { TRANSLUCENT: unknown };
  BlendingState: { ALPHA_BLEND: unknown };
  TextureMinificationFilter: { NEAREST: unknown; LINEAR: unknown };
  TextureMagnificationFilter: { NEAREST: unknown; LINEAR: unknown };
  TextureWrap: { CLAMP_TO_EDGE: unknown };
};

const WAVE_VERTEX_SHADER = `
in vec3 a_basePos;
in vec2 a_uv;
in float a_bedElev;

uniform sampler2D u_frameA;
uniform sampler2D u_frameB;
uniform float u_blend;
uniform float u_etaMinM;
uniform float u_etaMaxM;
uniform float u_tideM;
uniform float u_time;
uniform float u_windKt;
uniform vec2 u_windDirEnu;
uniform vec2 u_gridSize;
uniform vec2 u_invGridSize;
uniform vec2 u_domainSizeM;
uniform vec3 u_axisXEnu;
uniform vec3 u_axisYEnu;

out vec3 v_posEnu;
out vec3 v_normalEnu;
out vec2 v_uv;
out float v_eta;
out float v_foam;
out float v_velMag;
out float v_waterDepth;
out float v_steepness;
out float v_distToCam;

vec3 decodeTexel(sampler2D tex, vec2 ij) {
  vec4 raw = texture(tex, (ij + 0.5) * u_invGridSize);
  float u16 = raw.r * 65280.0 + raw.g * 255.0;
  float eta = mix(u_etaMinM, u_etaMaxM, u16 / 65535.0);
  return vec3(eta, raw.b, raw.a);
}

vec3 sampleWaveSmooth(sampler2D tex, vec2 uv) {
  vec2 p = uv * u_gridSize - 0.5;
  vec2 i0 = floor(p);
  vec2 f = clamp(p - i0, 0.0, 1.0);
  // C1-smooth cubic Hermite weights eliminate bilinear diamond creases on 160×120 wave crests!
  vec2 s = f * f * (3.0 - 2.0 * f);
  vec2 maxIdx = u_gridSize - 1.0;
  vec3 a = decodeTexel(tex, clamp(i0, vec2(0.0), maxIdx));
  vec3 b = decodeTexel(tex, clamp(i0 + vec2(1.0, 0.0), vec2(0.0), maxIdx));
  vec3 c = decodeTexel(tex, clamp(i0 + vec2(0.0, 1.0), vec2(0.0), maxIdx));
  vec3 d = decodeTexel(tex, clamp(i0 + vec2(1.0, 1.0), vec2(0.0), maxIdx));
  return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

vec3 sampleBlended(vec2 uv) {
  vec3 wa = sampleWaveSmooth(u_frameA, uv);
  vec3 wb = sampleWaveSmooth(u_frameB, uv);
  return mix(wa, wb, u_blend);
}

void main() {
  vec3 center = sampleBlended(a_uv);
  float eta = center.x;
  float foam = center.y;
  float velMag = center.z;

  // Spatial gradient via tight 1-texel central differences so 160×120 Boussinesq crests stay razor-sharp!
  vec2 du = vec2(u_invGridSize.x, 0.0);
  vec2 dv = vec2(0.0, u_invGridSize.y);
  float etaL = sampleBlended(clamp(a_uv - du, 0.0, 1.0)).x;
  float etaR = sampleBlended(clamp(a_uv + du, 0.0, 1.0)).x;
  float etaU = sampleBlended(clamp(a_uv - dv, 0.0, 1.0)).x;
  float etaD = sampleBlended(clamp(a_uv + dv, 0.0, 1.0)).x;

  float stepXm = 2.0 * (u_domainSizeM.x * u_invGridSize.x);
  float stepYm = 2.0 * (u_domainSizeM.y * u_invGridSize.y);
  float dEtaDx = (etaR - etaL) / max(1.0, stepXm);
  float dEtaDy = (etaD - etaU) / max(1.0, stepYm);

  // Outer edge attenuation so the 1600×1200 surf zone blends smoothly into the 18 km Pacific ocean apron
  float outerFadeX = smoothstep(0.0, 0.07, a_uv.x) * smoothstep(1.0, 0.93, a_uv.x);
  float outerFadeN = smoothstep(0.0, 0.09, a_uv.y);
  float outerFade = outerFadeX * outerFadeN;

  // Subtle multi-directional capillary swell displacement for living surface motion
  vec2 wp = a_basePos.xy;
  float windScale = clamp(u_windKt / 24.0, 0.18, 1.15);
  float cap1 = sin(dot(wp, u_windDirEnu * 0.42 + vec2(0.11, -0.09)) - u_time * 2.4) * 0.045 * windScale;
  float cap2 = cos(dot(wp, vec2(-u_windDirEnu.y, u_windDirEnu.x) * 0.28 + vec2(0.05, 0.14)) - u_time * 1.7) * 0.032 * windScale;

  // Water depth relative to actual CUDEM bed elevation
  float rawSurfaceZ = u_tideM + eta;
  float rawDepth = rawSurfaceZ - a_bedElev;
  float wetMask = smoothstep(-0.18, 0.35, rawDepth);

  // Sculptural 3D wave volume (1.45× relief + forward-pitching trochoidal shoaling crests over shallow reef!)
  float shallowFactor = smoothstep(16.0, 1.2, max(0.2, rawDepth)) * wetMask;
  float etaSculpted = eta * (1.38 + 0.32 * shallowFactor) * mix(0.25, 1.0, outerFade);
  float crestBoost = max(0.0, etaSculpted) * 0.34 * shallowFactor;
  float etaTotal = etaSculpted + crestBoost + (cap1 + cap2) * wetMask;

  // Smooth shoreline clamping: water feathers cleanly over wet sand without z-fighting
  float surfaceZ = u_tideM + etaTotal;
  if (rawDepth < 0.04) {
    surfaceZ = min(surfaceZ, a_bedElev - 0.04);
  } else {
    surfaceZ = max(surfaceZ, a_bedElev + 0.035);
  }

  // Forward trochoidal horizontal pinch toward steepening reef crests
  vec3 trochoidShift = (-u_axisXEnu * dEtaDx - u_axisYEnu * dEtaDy) * (2.4 * shallowFactor * max(0.0, etaSculpted));
  vec3 posEnu = a_basePos + trochoidShift + vec3(0.0, 0.0, surfaceZ);

  // Convert local grid-space gradient into ENU normal with vivid sculptural swell-face contrast
  vec3 gradEnu = (u_axisXEnu * dEtaDx + u_axisYEnu * dEtaDy) * mix(0.35, 1.0, outerFade);
  vec3 normalEnu = normalize(vec3(-gradEnu.x * 2.75, -gradEnu.y * 2.75, 1.0));

  v_posEnu = posEnu;
  v_normalEnu = normalEnu;
  v_uv = a_uv;
  v_eta = etaTotal;
  v_foam = foam;
  v_velMag = velMag;
  v_waterDepth = max(0.0, surfaceZ - a_bedElev);
  v_steepness = clamp(length(gradEnu) * 5.8, 0.0, 1.0);

  vec4 worldPos = czm_model * vec4(posEnu, 1.0);
  v_distToCam = length(worldPos.xyz - czm_viewerPositionWC);
  gl_Position = czm_modelViewProjection * vec4(posEnu, 1.0);
}
`;

const WAVE_FRAGMENT_SHADER = `
uniform float u_time;
uniform float u_bathyXray;
uniform float u_hazardMode;
uniform float u_windKt;
uniform vec2 u_windDirEnu;
uniform vec3 u_sunDirEnu;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;

in vec3 v_posEnu;
in vec3 v_normalEnu;
in vec2 v_uv;
in float v_eta;
in float v_foam;
in float v_velMag;
in float v_waterDepth;
in float v_steepness;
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
  for (int i = 0; i < 4; i++) {
    v += a * vnoise(p);
    p = rot * p * 2.07 + vec2(5.3, 9.1);
    a *= 0.5;
  }
  return v;
}

// Dual-layer animated capillary ripple normal aligned to live Maui Venturi wind
vec3 computeWindRippleNormal(vec2 wp, float t, vec2 windDir, float windKt) {
  float roughness = clamp(0.14 + (windKt / 26.0) * 0.58, 0.14, 0.78);
  vec2 perp = vec2(-windDir.y, windDir.x);
  // Rotate world coords into wind frame
  vec2 wCoord = vec2(dot(wp, windDir), dot(wp, perp));

  float speed1 = 1.6 + windKt * 0.08;
  float speed2 = 1.1 + windKt * 0.05;
  vec2 p1 = wCoord * vec2(0.28, 0.42) - vec2(t * speed1, t * 0.35);
  vec2 p2 = wCoord * vec2(0.75, 1.15) - vec2(t * speed2 * 1.4, -t * 0.55);

  float eps = 0.18;
  float h0 = fbm(p1) * 0.65 + vnoise(p2) * 0.35;
  float hx = fbm(p1 + vec2(eps, 0.0)) * 0.65 + vnoise(p2 + vec2(eps * 2.0, 0.0)) * 0.35;
  float hy = fbm(p1 + vec2(0.0, eps)) * 0.65 + vnoise(p2 + vec2(0.0, eps * 2.0)) * 0.35;

  vec2 dLocal = vec2(h0 - hx, h0 - hy) * (1.25 * roughness);
  // Rotate gradient back to ENU
  vec2 dEnu = windDir * dLocal.x + perp * dLocal.y;
  return normalize(vec3(dEnu.x, dEnu.y, 1.0));
}

void main() {
  // Discard dry land pixels cleanly so Hoʻokipa beach & bluff stay sharp
  if (v_waterDepth <= 0.015) {
    discard;
  }

  vec3 camEnu = (czm_inverseModel * vec4(czm_viewerPositionWC, 1.0)).xyz;
  vec3 V = normalize(camEnu - v_posEnu);
  vec3 L = normalize(u_sunDirEnu);

  // Fade fine wind ripples cleanly with distance to avoid distant aliasing shimmer
  float distFade = 1.0 - smoothstep(220.0, 1450.0, v_distToCam);
  vec3 rippleN = computeWindRippleNormal(v_posEnu.xy, u_time, u_windDirEnu, u_windKt);
  vec3 baseN = normalize(v_normalEnu);
  vec3 N = normalize(mix(baseN, normalize(vec3(baseN.xy + rippleN.xy * 0.55, baseN.z)), distFade));

  // Beer-Lambert optical water depth color ramp (Maui North Shore turquoise -> deep Pacific cobalt!)
  float depth = v_waterDepth;
  float shallowT = exp(-depth * 0.36);      // ultra-clear reef shallows (0..3.5 m)
  float midT = exp(-depth * 0.115);         // mid-reef aquamarine to cerulean (3..12 m)

  vec3 colUltraShallow = vec3(0.14, 0.84, 0.78);  // glowing sunlit Maui aqua over Pavilions/Middles
  vec3 colMidReef      = vec3(0.04, 0.44, 0.60);  // tropical reef teal-cerulean
  vec3 colDeepPacific  = vec3(0.018, 0.095, 0.235); // rich deep North Shore Pacific cobalt

  vec3 waterBody = mix(colDeepPacific, colMidReef, midT);
  waterBody = mix(waterBody, colUltraShallow, shallowT * 0.88);

  // Diffuse shading on rolling wave faces (strong sunlit fronts & rich shadowed troughs!)
  float ndotl = max(dot(N, L), 0.0);
  float wrapDiffuse = clamp((dot(N, L) + 0.30) / 1.30, 0.0, 1.0);
  waterBody *= (0.46 + 0.68 * wrapDiffuse);

  // Backlit Subsurface Scattering (vivid emerald/jade glow through pitching Hawaiian wave faces!)
  float crestThinness = smoothstep(0.05, 1.15, v_eta) * smoothstep(0.08, 0.50, v_steepness);
  float sunBackScatter = pow(clamp(dot(V, -L + N * 0.50), 0.0, 1.0), 2.0);
  float sunUpScatter = clamp(dot(N, L) * 0.5 + 0.5, 0.0, 1.0);
  float sssFactor = crestThinness * (0.58 + 0.62 * sunBackScatter + 0.38 * sunUpScatter);
  vec3 sssGlow = vec3(0.04, 0.90, 0.70) * sssFactor * 1.15;

  // Schlick Fresnel sky & horizon reflection
  float ndotv = clamp(dot(N, V), 0.0, 1.0);
  float fresnel = 0.03 + 0.94 * pow(1.0 - ndotv, 4.2);
  vec3 R = reflect(-V, N);
  float skyElev = clamp(R.z, 0.0, 1.0);
  vec3 skyRefl = mix(u_horizonColor, u_skyColor, pow(skyElev, 0.55));
  float sunAlign = max(dot(normalize(R), L), 0.0);
  skyRefl += u_sunColor * pow(sunAlign, 8.0) * 0.28;

  // Crisp GGX-like Hawaiian sun specular highlights + sparkling sun glitter path
  vec3 H = normalize(L + V);
  float ndoth = max(dot(N, H), 0.0);
  float specTight = pow(ndoth, 280.0) * 2.65;
  float specGlitter = pow(ndoth, 36.0) * (0.30 + 0.18 * clamp(u_windKt / 20.0, 0.0, 1.0));
  vec3 sunSpec = u_sunColor * (specTight + specGlitter);

  vec3 waterColor = mix(waterBody + sssGlow, skyRefl, fresnel * 0.72) + sunSpec;

  // Multi-octave anti-aliased procedural FBM breaking whitewater, plunging reef lips & lacy trailing foam!
  float foamDetailFade = 1.0 - smoothstep(260.0, 1200.0, v_distToCam);
  vec2 foamFlow = v_posEnu.xy * 0.16 + vec2(0.0, -u_time * 0.38);
  float foamNoise1 = fbm(foamFlow);
  float foamNoise2 = fbm(v_posEnu.xy * 0.52 + vec2(foamNoise1 * 1.4, -u_time * 0.72));
  float foamFine = mix(0.5, vnoise(v_posEnu.xy * 1.75 - vec2(0.0, u_time * 0.9)), foamDetailFade);
  float foamField = foamNoise1 * 0.48 + foamNoise2 * 0.37 + foamFine * 0.15;
  float fwFoam = max(0.04, fwidth(foamField) * 1.35);
  float lacyPattern = smoothstep(0.24 - fwFoam, 0.68 + fwFoam, foamField);

  // Combine solver breaking roller B(x,y,t) (sensitive to mid-reef 0.06..0.42!) + physical shoaling crest break + shore swash
  float solverFoam = clamp(v_foam, 0.0, 1.0);
  float crestLipNoise = smoothstep(0.20 - fwFoam, 0.68 + fwFoam, foamField);
  float shoalRatio = max(0.0, v_eta) / max(0.85, depth);
  float shoalBreak = smoothstep(0.20, 0.52, shoalRatio) * smoothstep(0.14, 0.52, v_steepness) * (0.45 + 0.55 * crestLipNoise);
  float plungingCrest = max(
    smoothstep(0.12, 0.46, solverFoam) * (0.75 + 0.25 * crestLipNoise),
    shoalBreak * 0.96
  );
  float trailingLace = smoothstep(0.03, 0.30, solverFoam) * lacyPattern * 0.94;
  float shoreSwash = smoothstep(0.55, 0.04, depth) * (0.48 + 0.52 * foamField) * smoothstep(0.015, 0.10, depth);

  float foamMask = clamp(max(max(plungingCrest, trailingLace), shoreSwash * 0.90), 0.0, 1.0);
  // Crisp sunlit cream-white foam tops with soft cool aqua-grey undersides
  vec3 foamLit = mix(vec3(0.82, 0.91, 0.97), vec3(1.00, 0.99, 0.97), clamp(ndotl * 0.80 + 0.38, 0.0, 1.0));
  foamLit *= mix(vec3(1.0), u_sunColor, 0.22);

  // Coastal Hazard Mode: highlight strong rip currents & high wave-energy impact belts
  if (u_hazardMode > 0.01) {
    float ripEnergy = smoothstep(0.24, 0.78, v_velMag) * smoothstep(0.4, 2.5, depth);
    float ripStreak = smoothstep(0.35, 0.75, fbm(v_posEnu.xy * 0.14 + vec2(0.0, u_time * 1.1)));
    waterColor = mix(waterColor, vec3(1.0, 0.48, 0.14), ripEnergy * ripStreak * 0.55 * u_hazardMode);
  }

  vec3 finalColor = mix(waterColor, foamLit, foamMask);

  // Physical Beer-Lambert optical opacity so submerged Hoʻokipa reef glows right through shallow water!
  float shoreFeather = smoothstep(0.015, 0.22, depth);
  float depthOpacity = mix(0.34, 0.95, 1.0 - exp(-depth * 0.28));
  float xrayOpacity = mix(depthOpacity, mix(0.14, 0.40, 1.0 - exp(-depth * 0.18)), u_bathyXray);
  float alpha = max(xrayOpacity, foamMask * mix(0.97, 0.68, u_bathyXray)) * shoreFeather;

  // Feather outer deep-ocean boundary smoothly to alpha=0 so the 1600×1200 surf patch
  // melts 100% invisibly into the 18 km PacificHorizonOceanPrimitive with ZERO rectangular seam!
  float edgeX = smoothstep(0.0, 0.08, v_uv.x) * smoothstep(1.0, 0.92, v_uv.x);
  float edgeNorth = smoothstep(0.0, 0.11, v_uv.y);
  float deepBorderMask = mix(1.0, edgeX * edgeNorth, smoothstep(1.5, 8.0, depth));
  alpha *= deepBorderMask;

  // Subtle distance haze matching sky horizon mist
  float haze = 1.0 - exp(-max(0.0, v_distToCam - 550.0) * 0.00014);
  finalColor = mix(finalColor, u_horizonColor, clamp(haze * 0.34, 0.0, 0.34));

  // Gentle tone-mapping to keep sparkling highlights & bright whitewater crisp
  finalColor = finalColor / (vec3(1.0) + finalColor * 0.16);

  out_FragColor = vec4(finalColor, clamp(alpha, 0.0, 0.98));
}
`;

export interface WavePrimitiveUniforms {
  bathyXray: number;
  hazardMode: number;
  tideM: number;
  windKt: number;
  windDirEnu: Cesium.Cartesian2;
  sunDirEnu: Cesium.Cartesian3;
  sunColor: Cesium.Cartesian3;
  skyColor: Cesium.Cartesian3;
  horizonColor: Cesium.Cartesian3;
}

export class WaveSurfacePrimitive {
  public show = true;

  private readonly grid: HookipaGridMeta;
  private readonly bathy: Float32Array;
  private readonly frame: HookipaEnuFrame;
  private readonly meshNx: number;
  private readonly meshNy: number;

  private drawCommand: unknown = null;
  private vertexArray: { destroy(): void } | null = null;
  private shaderProgram: { destroy(): void } | null = null;
  private texA: { copyFrom(o: Record<string, unknown>): void; destroy(): void } | null = null;
  private texB: { copyFrom(o: Record<string, unknown>): void; destroy(): void } | null = null;
  private texWidth: number;
  private texHeight: number;
  private pendingTexResize = false;

  private sequence: WaveFrameSequence | null = null;
  private dynamicFrameA: Uint8Array;
  private dynamicFrameB: Uint8Array;
  private dynamicDirtyA = true;
  private dynamicDirtyB = true;
  private isDynamicMode = false;

  private lastUploadedIdxA = -1;
  private lastUploadedIdxB = -1;
  private currentBlend = 0.0;
  private etaMinM = -4.0;
  private etaMaxM = 4.0;
  private animClockSec = 0.0;
  private lastTickMs = performance.now();
  private startTimeMs = performance.now();
  private playing = true;
  private playbackSpeed = 1.0;
  private destroyed = false;

  private readonly axisXEnu: Cesium.Cartesian3;
  private readonly axisYEnu: Cesium.Cartesian3;
  private readonly gridSizeVec: Cesium.Cartesian2;
  private readonly invGridSizeVec: Cesium.Cartesian2;
  private readonly domainSizeVec: Cesium.Cartesian2;

  public uniforms: WavePrimitiveUniforms = {
    bathyXray: 0.0,
    hazardMode: 0.0,
    tideM: 0.35,
    windKt: 15.0,
    windDirEnu: new Cesium.Cartesian2(-0.92, -0.39),
    sunDirEnu: Cesium.Cartesian3.normalize(new Cesium.Cartesian3(0.55, -0.35, 0.76), new Cesium.Cartesian3()),
    sunColor: new Cesium.Cartesian3(1.05, 0.98, 0.88),
    skyColor: new Cesium.Cartesian3(0.32, 0.64, 0.92),
    horizonColor: new Cesium.Cartesian3(0.68, 0.85, 0.95),
  };

  constructor(grid: HookipaGridMeta, bathy: Float32Array, frame: HookipaEnuFrame) {
    this.grid = grid;
    this.bathy = bathy;
    this.frame = frame;
    // High-resolution oversampled mesh (448×336) for silky-smooth curved breaking wave faces & zero stair-stepping
    this.meshNx = Math.min(480, Math.max(grid.nx, 448));
    this.meshNy = Math.min(360, Math.max(grid.ny, 336));
    this.texWidth = grid.nx;
    this.texHeight = grid.ny;

    const cellBytes = grid.nx * grid.ny * 4;
    this.dynamicFrameA = new Uint8Array(cellBytes);
    this.dynamicFrameB = new Uint8Array(cellBytes);
    // Initialize calm zero-elevation sea (0x8000 = 32768 -> eta = 0.0)
    for (let i = 0; i < grid.nx * grid.ny; i++) {
      const o = i * 4;
      this.dynamicFrameA[o] = 0x80;
      this.dynamicFrameA[o + 1] = 0x00;
      this.dynamicFrameB[o] = 0x80;
      this.dynamicFrameB[o + 1] = 0x00;
    }

    // Compute exact ENU basis vectors along +x and +y of the rotated Hoʻokipa grid
    const p00 = frame.gridHeightToEnu(0, 0, 0);
    const p10 = frame.gridHeightToEnu(grid.nx - 1, 0, 0);
    const p01 = frame.gridHeightToEnu(0, grid.ny - 1, 0);
    const dxVec = Cesium.Cartesian3.subtract(p10, p00, new Cesium.Cartesian3());
    const dyVec = Cesium.Cartesian3.subtract(p01, p00, new Cesium.Cartesian3());
    const lenX = Cesium.Cartesian3.magnitude(dxVec) || (grid.nx - 1) * grid.dx;
    const lenY = Cesium.Cartesian3.magnitude(dyVec) || (grid.ny - 1) * grid.dy;

    this.axisXEnu = Cesium.Cartesian3.normalize(dxVec, new Cesium.Cartesian3());
    this.axisYEnu = Cesium.Cartesian3.normalize(dyVec, new Cesium.Cartesian3());
    this.gridSizeVec = new Cesium.Cartesian2(grid.nx, grid.ny);
    this.invGridSizeVec = new Cesium.Cartesian2(1.0 / grid.nx, 1.0 / grid.ny);
    this.domainSizeVec = new Cesium.Cartesian2(lenX, lenY);
  }

  public setPlaying(playing: boolean): void {
    this.playing = playing;
    this.lastTickMs = performance.now();
  }

  public setPlaybackSpeed(speed: number): void {
    this.playbackSpeed = Math.max(0.1, Math.min(3.0, speed));
  }

  public setWind(windKt: number, windDirFromDeg: number): void {
    this.uniforms.windKt = windKt;
    // Direction wind blows TOWARD in ENU (East = +x, North = +y)
    const towardRad = ((windDirFromDeg + 180) * Math.PI) / 180;
    this.uniforms.windDirEnu.x = Math.sin(towardRad);
    this.uniforms.windDirEnu.y = Math.cos(towardRad);
  }

  public setSequence(sequence: WaveFrameSequence | null): void {
    this.sequence = sequence;
    this.isDynamicMode = sequence === null;
    this.lastUploadedIdxA = -1;
    this.lastUploadedIdxB = -1;
    const targetW = sequence ? sequence.nx : this.grid.nx;
    const targetH = sequence ? sequence.ny : this.grid.ny;
    if (targetW !== this.texWidth || targetH !== this.texHeight) {
      this.texWidth = targetW;
      this.texHeight = targetH;
      this.gridSizeVec.x = targetW;
      this.gridSizeVec.y = targetH;
      this.invGridSizeVec.x = 1.0 / targetW;
      this.invGridSizeVec.y = 1.0 / targetH;
      this.pendingTexResize = true;
    }
    if (sequence) {
      this.etaMinM = sequence.etaMinM;
      this.etaMaxM = sequence.etaMaxM;
    } else {
      this.etaMinM = -4.0;
      this.etaMaxM = 4.0;
    }
  }

  /**
   * Push a live-computed RGBA8 wave frame from WebGPU Boussinesq or the real-time fallback solver.
   */
  public pushDynamicFrame(rgba: Uint8Array, etaMinM = -4.0, etaMaxM = 4.0): void {
    if (rgba.byteLength !== this.dynamicFrameA.byteLength) return;
    this.isDynamicMode = true;
    if (this.texWidth !== this.grid.nx || this.texHeight !== this.grid.ny) {
      this.texWidth = this.grid.nx;
      this.texHeight = this.grid.ny;
      this.gridSizeVec.x = this.grid.nx;
      this.gridSizeVec.y = this.grid.ny;
      this.invGridSizeVec.x = 1.0 / this.grid.nx;
      this.invGridSizeVec.y = 1.0 / this.grid.ny;
      this.pendingTexResize = true;
    }
    this.etaMinM = etaMinM;
    this.etaMaxM = etaMaxM;
    this.dynamicFrameA.set(rgba);
    this.dynamicFrameB.set(rgba);
    this.dynamicDirtyA = true;
    this.dynamicDirtyB = true;
    this.currentBlend = 0.0;
  }

  private buildMeshBuffers(): {
    basePositions: Float32Array;
    uvs: Float32Array;
    bedElevs: Float32Array;
    indices: Uint32Array;
  } {
    const mx = this.meshNx;
    const my = this.meshNy;
    const total = mx * my;
    const basePositions = new Float32Array(total * 3);
    const uvs = new Float32Array(total * 2);
    const bedElevs = new Float32Array(total);
    const scratch = new Cesium.Cartesian3();

    for (let j = 0; j < my; j++) {
      const v = j / (my - 1);
      const gy = v * (this.grid.ny - 1);
      for (let i = 0; i < mx; i++) {
        const u = i / (mx - 1);
        const gx = u * (this.grid.nx - 1);
        const idx = j * mx + i;
        const ll = gridToLonLat(this.grid, gx, gy);
        this.frame.lonLatHeightToEnu(ll.lon, ll.lat, 0.0, scratch);

        const p3 = idx * 3;
        basePositions[p3] = scratch.x;
        basePositions[p3 + 1] = scratch.y;
        basePositions[p3 + 2] = scratch.z;

        const uv2 = idx * 2;
        uvs[uv2] = u;
        uvs[uv2 + 1] = v;

        bedElevs[idx] = sampleBathyBicubicUv(this.bathy, this.grid.nx, this.grid.ny, u, v);
      }
    }

    const indices = new Uint32Array((mx - 1) * (my - 1) * 6);
    let ptr = 0;
    for (let j = 0; j < my - 1; j++) {
      for (let i = 0; i < mx - 1; i++) {
        const a = j * mx + i;
        const b = a + 1;
        const c = a + mx;
        const d = c + 1;
        indices[ptr++] = a;
        indices[ptr++] = c;
        indices[ptr++] = b;
        indices[ptr++] = b;
        indices[ptr++] = c;
        indices[ptr++] = d;
      }
    }

    return { basePositions, uvs, bedElevs, indices };
  }

  private createWaveTexture(
    context: unknown,
    width: number,
    height: number,
    initialData?: Uint8Array,
  ): {
    copyFrom(o: Record<string, unknown>): void;
    destroy(): void;
  } {
    let data = initialData;
    if (!data || data.byteLength < width * height * 4) {
      data = new Uint8Array(width * height * 4);
      for (let i = 0; i < width * height; i++) {
        data[i * 4] = 0x80;
      }
    }
    return new CesiumInternal.Texture({
      context,
      width,
      height,
      pixelFormat: Cesium.PixelFormat.RGBA,
      pixelDatatype: Cesium.PixelDatatype.UNSIGNED_BYTE,
      flipY: false,
      source: {
        width,
        height,
        arrayBufferView: data,
      },
      // NEAREST is required so our GLSL shader performs exact 16-bit R+G bilinear interpolation without byte-wrap artifacts!
      sampler: new CesiumInternal.Sampler({
        wrapS: CesiumInternal.TextureWrap.CLAMP_TO_EDGE,
        wrapT: CesiumInternal.TextureWrap.CLAMP_TO_EDGE,
        minificationFilter: CesiumInternal.TextureMinificationFilter.NEAREST,
        magnificationFilter: CesiumInternal.TextureMagnificationFilter.NEAREST,
      }),
    });
  }

  private initialize(context: unknown): void {
    const geom = this.buildMeshBuffers();

    const posBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.basePositions,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const uvBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.uvs,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const bedBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.bedElevs,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const idxBuf = CesiumInternal.Buffer.createIndexBuffer({
      context,
      typedArray: geom.indices,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
      indexDatatype: Cesium.IndexDatatype.UNSIGNED_INT,
    });

    const attributeLocations = {
      a_basePos: 0,
      a_uv: 1,
      a_bedElev: 2,
    };

    this.vertexArray = new CesiumInternal.VertexArray({
      context,
      attributes: [
        {
          index: attributeLocations.a_basePos,
          vertexBuffer: posBuf,
          componentsPerAttribute: 3,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
        {
          index: attributeLocations.a_uv,
          vertexBuffer: uvBuf,
          componentsPerAttribute: 2,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
        {
          index: attributeLocations.a_bedElev,
          vertexBuffer: bedBuf,
          componentsPerAttribute: 1,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
      ],
      indexBuffer: idxBuf,
    });

    this.texA = this.createWaveTexture(context, this.texWidth, this.texHeight, this.isDynamicMode ? this.dynamicFrameA : undefined);
    this.texB = this.createWaveTexture(context, this.texWidth, this.texHeight, this.isDynamicMode ? this.dynamicFrameB : undefined);
    this.pendingTexResize = false;

    this.shaderProgram = CesiumInternal.ShaderProgram.fromCache({
      context,
      vertexShaderSource: new CesiumInternal.ShaderSource({ sources: [WAVE_VERTEX_SHADER] }),
      fragmentShaderSource: new CesiumInternal.ShaderSource({ sources: [WAVE_FRAGMENT_SHADER] }),
      attributeLocations,
    });

    const renderState = CesiumInternal.RenderState.fromCache({
      depthTest: { enabled: true },
      depthMask: true,
      blending: CesiumInternal.BlendingState.ALPHA_BLEND,
      cull: { enabled: false },
    });

    const self = this;
    const uniformMap = {
      u_frameA: () => self.texA,
      u_frameB: () => self.texB,
      u_blend: () => self.currentBlend,
      u_etaMinM: () => self.etaMinM,
      u_etaMaxM: () => self.etaMaxM,
      u_tideM: () => self.uniforms.tideM,
      u_time: () => (performance.now() - self.startTimeMs) * 0.001,
      u_bathyXray: () => self.uniforms.bathyXray,
      u_hazardMode: () => self.uniforms.hazardMode,
      u_windKt: () => self.uniforms.windKt,
      u_windDirEnu: () => self.uniforms.windDirEnu,
      u_gridSize: () => self.gridSizeVec,
      u_invGridSize: () => self.invGridSizeVec,
      u_domainSizeM: () => self.domainSizeVec,
      u_axisXEnu: () => self.axisXEnu,
      u_axisYEnu: () => self.axisYEnu,
      u_sunDirEnu: () => self.uniforms.sunDirEnu,
      u_sunColor: () => self.uniforms.sunColor,
      u_skyColor: () => self.uniforms.skyColor,
      u_horizonColor: () => self.uniforms.horizonColor,
    };

    this.drawCommand = new CesiumInternal.DrawCommand({
      vertexArray: this.vertexArray,
      primitiveType: Cesium.PrimitiveType.TRIANGLES,
      renderState,
      shaderProgram: this.shaderProgram,
      uniformMap,
      modelMatrix: this.frame.modelMatrix,
      boundingVolume: this.frame.boundingSphere,
      pass: CesiumInternal.Pass.TRANSLUCENT,
      owner: this,
    });
  }

  public update(frameState: { context: unknown; commandList: unknown[] }): void {
    if (!this.show || this.destroyed) return;
    if (!this.drawCommand) {
      this.initialize(frameState.context);
    }

    if (this.pendingTexResize) {
      this.texA?.destroy();
      this.texB?.destroy();
      this.texA = this.createWaveTexture(
        frameState.context,
        this.texWidth,
        this.texHeight,
        this.isDynamicMode ? this.dynamicFrameA : undefined,
      );
      this.texB = this.createWaveTexture(
        frameState.context,
        this.texWidth,
        this.texHeight,
        this.isDynamicMode ? this.dynamicFrameB : undefined,
      );
      this.lastUploadedIdxA = -1;
      this.lastUploadedIdxB = -1;
      this.dynamicDirtyA = true;
      this.dynamicDirtyB = true;
      this.pendingTexResize = false;
    }

    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastTickMs) * 0.001);
    this.lastTickMs = now;
    if (this.playing) {
      this.animClockSec += dt * this.playbackSpeed;
    }

    if (this.texA && this.texB) {
      if (!this.isDynamicMode && this.sequence && this.sequence.numFrames > 0) {
        const seq = this.sequence;
        const floatIdx = (this.animClockSec * seq.fps) % seq.numFrames;
        const idxA = Math.floor(floatIdx);
        const idxB = (idxA + 1) % seq.numFrames;
        this.currentBlend = floatIdx - idxA;

        const frameBytes = seq.nx * seq.ny * 4;
        if (idxA !== this.lastUploadedIdxA) {
          const sliceA = seq.framesRgba.subarray(idxA * frameBytes, (idxA + 1) * frameBytes);
          this.texA.copyFrom({
            source: { width: seq.nx, height: seq.ny, arrayBufferView: sliceA },
          });
          this.lastUploadedIdxA = idxA;
        }
        if (idxB !== this.lastUploadedIdxB) {
          const sliceB = seq.framesRgba.subarray(idxB * frameBytes, (idxB + 1) * frameBytes);
          this.texB.copyFrom({
            source: { width: seq.nx, height: seq.ny, arrayBufferView: sliceB },
          });
          this.lastUploadedIdxB = idxB;
        }
      } else {
        if (this.dynamicDirtyA) {
          this.texA.copyFrom({
            source: { width: this.grid.nx, height: this.grid.ny, arrayBufferView: this.dynamicFrameA },
          });
          this.dynamicDirtyA = false;
        }
        if (this.dynamicDirtyB) {
          this.texB.copyFrom({
            source: { width: this.grid.nx, height: this.grid.ny, arrayBufferView: this.dynamicFrameB },
          });
          this.dynamicDirtyB = false;
        }
      }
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
    this.texA?.destroy();
    this.texB?.destroy();
    this.vertexArray = null;
    this.texA = null;
    this.texB = null;
    this.drawCommand = null;
  }
}
