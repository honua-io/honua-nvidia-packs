import * as Cesium from "cesium";
import { gridCenterLonLat, gridToLonLat, sampleBathyBicubicUv, uvToLonLat } from "./data";
import type { HookipaGridMeta } from "./types";

/**
 * Shared local East-North-Up (ENU) coordinate frame anchored at the center of the
 * Hoʻokipa grid. All custom 3D primitives (reef mesh, breaking wave surface,
 * Venturi wind ribbons) render in this frame for sub-millimeter float32 precision.
 */
export interface HookipaEnuFrame {
  readonly originLon: number;
  readonly originLat: number;
  readonly originEcef: Cesium.Cartesian3;
  readonly modelMatrix: Cesium.Matrix4;
  readonly inverseModelMatrix: Cesium.Matrix4;
  readonly boundingSphere: Cesium.BoundingSphere;
  /** Convert (lon, lat, heightM) to local ENU meters. */
  lonLatHeightToEnu(lon: number, lat: number, heightM: number, result?: Cesium.Cartesian3): Cesium.Cartesian3;
  /** Convert grid cell (gx, gy, heightM) to local ENU meters. */
  gridHeightToEnu(gx: number, gy: number, heightM: number, result?: Cesium.Cartesian3): Cesium.Cartesian3;
}

export function buildHookipaEnuFrame(grid: HookipaGridMeta): HookipaEnuFrame {
  const center = gridCenterLonLat(grid);
  const originEcef = Cesium.Cartesian3.fromDegrees(center.lon, center.lat, 0.0);
  const modelMatrix = Cesium.Transforms.eastNorthUpToFixedFrame(originEcef);
  const inverseModelMatrix = Cesium.Matrix4.inverseTransformation(modelMatrix, new Cesium.Matrix4());
  const halfDiag = 0.5 * Math.hypot(grid.nx * grid.dx, grid.ny * grid.dy) + 180.0;
  const boundingSphere = new Cesium.BoundingSphere(originEcef, halfDiag);

  const scratchEcef = new Cesium.Cartesian3();

  const lonLatHeightToEnu = (
    lon: number,
    lat: number,
    heightM: number,
    result = new Cesium.Cartesian3(),
  ): Cesium.Cartesian3 => {
    Cesium.Cartesian3.fromDegrees(lon, lat, heightM, Cesium.Ellipsoid.WGS84, scratchEcef);
    return Cesium.Matrix4.multiplyByPoint(inverseModelMatrix, scratchEcef, result);
  };

  const gridHeightToEnu = (
    gx: number,
    gy: number,
    heightM: number,
    result = new Cesium.Cartesian3(),
  ): Cesium.Cartesian3 => {
    const ll = gridToLonLat(grid, gx, gy);
    return lonLatHeightToEnu(ll.lon, ll.lat, heightM, result);
  };

  return {
    originLon: center.lon,
    originLat: center.lat,
    originEcef,
    modelMatrix,
    inverseModelMatrix,
    boundingSphere,
    lonLatHeightToEnu,
    gridHeightToEnu,
  };
}

// Cesium renderer internals are exported at runtime on Cesium namespace.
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
    generateMipmap(hint?: unknown): void;
    destroy(): void;
  };
  MipmapHint?: { NICEST: unknown; DONT_CARE: unknown };
  Sampler: new (opts: Record<string, unknown>) => unknown;
  RenderState: { fromCache(opts: Record<string, unknown>): unknown };
  Pass: { OPAQUE: unknown; TRANSLUCENT: unknown };
  TextureMinificationFilter: { LINEAR: unknown; LINEAR_MIPMAP_LINEAR: unknown };
  TextureMagnificationFilter: { LINEAR: unknown };
  TextureWrap: { CLAMP_TO_EDGE: unknown };
};

const REEF_VERTEX_SHADER = `
in vec3 a_position;
in vec3 a_normal;
in vec2 a_uv;
in float a_elev;

out vec3 v_posEnu;
out vec3 v_normalEnu;
out vec2 v_uv;
out float v_elev;
out float v_distToCam;

void main() {
  v_posEnu = a_position;
  v_normalEnu = normalize(a_normal);
  v_uv = a_uv;
  v_elev = a_elev;
  vec4 worldPos = czm_model * vec4(a_position, 1.0);
  v_distToCam = length(worldPos.xyz - czm_viewerPositionWC);
  gl_Position = czm_modelViewProjection * vec4(a_position, 1.0);
}
`;

const REEF_FRAGMENT_SHADER = `
uniform sampler2D u_orthoTex;
uniform float u_hasOrtho;
uniform float u_bathyXray;
uniform float u_hazardMode;
uniform float u_tideM;
uniform float u_runupM;
uniform float u_time;
uniform vec3 u_sunDirEnu;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;

in vec3 v_posEnu;
in vec3 v_normalEnu;
in vec2 v_uv;
in float v_elev;
in float v_distToCam;

// Fast value noise & FBM for tactile sand, volcanic basalt, tropical bluff & coral reef micro-detail
float hash21(vec2 p) {
  p = fract(p * vec2(234.34, 435.345));
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * vnoise(p);
    p = rot * p * 2.04 + vec2(11.7, 7.3);
    a *= 0.5;
  }
  return v;
}

vec3 bathyScientificRamp(float depthM) {
  // depthM > 0 means below water surface
  float t = clamp(depthM / 28.0, 0.0, 1.0);
  vec3 cShallow = vec3(0.16, 0.90, 0.86);  // glowing reef shelf (-0.5m)
  vec3 cReef    = vec3(0.06, 0.64, 0.72);  // coral bench (-3.5m)
  vec3 cChannel = vec3(0.04, 0.36, 0.58);  // keyhole channel (-9m)
  vec3 cDeep    = vec3(0.03, 0.13, 0.32);  // outer shelf (-25m)
  if (t < 0.15) {
    return mix(cShallow, cReef, t / 0.15);
  } else if (t < 0.42) {
    return mix(cReef, cChannel, (t - 0.15) / 0.27);
  }
  return mix(cChannel, cDeep, (t - 0.42) / 0.58);
}

void main() {
  vec3 N = normalize(v_normalEnu);
  float slope = clamp(1.0 - N.z, 0.0, 1.0);
  float elevRelWater = v_elev - u_tideM;

  // World-space procedural micro-detail coordinates (in meters)
  vec2 wp = v_posEnu.xy;
  float nCoarse = fbm(wp * 0.045);
  float nMed = fbm(wp * 0.24);
  float nFine = vnoise(wp * 1.85);
  float nUltra = vnoise(wp * 5.20);

  // Distance-attenuated multi-frequency micro-normal perturbation so sand, volcanic basalt & bluff
  // foliage stay tactile close up without aliasing shimmer at oblique distances
  float microFade = 1.0 - smoothstep(140.0, 680.0, v_distToCam);
  float eps = 0.24;
  float h0 = fbm(wp * 0.36) * 0.65 + vnoise(wp * 2.2) * 0.35;
  float hx = fbm((wp + vec2(eps, 0.0)) * 0.36) * 0.65 + vnoise((wp + vec2(eps, 0.0)) * 2.2) * 0.35;
  float hy = fbm((wp + vec2(0.0, eps)) * 0.36) * 0.65 + vnoise((wp + vec2(0.0, eps)) * 2.2) * 0.35;
  float bumpStrength = mix(0.26, 0.72, smoothstep(0.08, 0.44, slope)) * microFade;
  vec3 microN = normalize(N + vec3((h0 - hx) * bumpStrength, (h0 - hy) * bumpStrength, 0.0));

  // Procedural Maui North Shore biome palette (used to enrich ortho & as seamless fallback)
  vec3 drySand = mix(vec3(0.90, 0.79, 0.59), vec3(0.81, 0.68, 0.47), nMed * 0.7 + nUltra * 0.3);
  vec3 wetSand = mix(vec3(0.50, 0.40, 0.28), vec3(0.41, 0.33, 0.23), nFine);
  vec3 basaltRock = mix(vec3(0.11, 0.11, 0.13), vec3(0.24, 0.22, 0.20), nMed * 0.7 + nFine * 0.3);
  vec3 bluffGrass = mix(vec3(0.15, 0.36, 0.14), vec3(0.32, 0.47, 0.17), nCoarse);
  vec3 canopyDark = mix(vec3(0.08, 0.22, 0.10), vec3(0.19, 0.34, 0.14), nMed);
  vec3 coralReefBed = mix(vec3(0.15, 0.25, 0.25), vec3(0.44, 0.43, 0.34), smoothstep(0.32, 0.72, nCoarse));
  vec3 reefSandPocket = mix(vec3(0.66, 0.67, 0.57), vec3(0.50, 0.57, 0.50), nMed);

  // Land biome weights
  float isWetSwash = smoothstep(1.15, -0.05, elevRelWater) * smoothstep(-0.45, 0.05, elevRelWater);
  float isBeachBand = smoothstep(-0.15, 0.35, elevRelWater) * smoothstep(3.8, 1.4, elevRelWater) * (1.0 - smoothstep(0.12, 0.32, slope));
  float isRocky = smoothstep(0.13, 0.38, slope) * smoothstep(-1.2, 0.4, elevRelWater);
  float isBluffVeg = smoothstep(2.6, 6.2, elevRelWater) * (1.0 - smoothstep(0.36, 0.66, slope));

  vec3 procLand = drySand;
  procLand = mix(procLand, wetSand, isWetSwash * (1.0 - isRocky * 0.7));
  procLand = mix(procLand, mix(bluffGrass, canopyDark, smoothstep(0.35, 0.7, nMed)), isBluffVeg);
  procLand = mix(procLand, basaltRock, clamp(isRocky * 0.94 + smoothstep(0.48, 0.76, slope) * 0.85, 0.0, 1.0));
  // Subtle coastal red volcanic earth streak on steep bluff cliffs
  float cliffEarth = smoothstep(4.0, 14.0, elevRelWater) * smoothstep(0.32, 0.65, slope);
  procLand = mix(procLand, vec3(0.36, 0.24, 0.17), cliffEarth * 0.42 * nCoarse);

  // Submerged reef procedural color
  float depthM = max(0.0, -elevRelWater);
  vec3 procReef = mix(coralReefBed, reefSandPocket, smoothstep(0.45, 0.80, nCoarse) * exp(-depthM * 0.18));
  procReef = mix(procReef, vec3(0.10, 0.15, 0.18), smoothstep(0.09, 0.30, slope) * 0.68);
  procReef *= (0.85 + 0.30 * nMed);

  vec3 procColor = mix(procReef, procLand, smoothstep(-0.25, 0.15, elevRelWater));

  // Blend real 4096×3072 (~0.39 m/px) USGS National Map Maui aerial photography when present:
  // Above water: preserve razor-sharp real aerial imagery (roads, pavilions, cars, trees, sand & basalt)
  // with subtle close-range micro-grain so foreground feels photographic rather than noisy or pixelated!
  // Below water: clean procedural coral/volcanic reef bed blended with shallow ortho ledges (suppresses static foam ghosts).
  vec3 albedo = procColor;
  if (u_hasOrtho > 0.5) {
    vec3 ortho = texture(u_orthoTex, v_uv).rgb;
    ortho = pow(max(ortho, vec3(0.001)), vec3(1.04));
    float closeGrain = mix(0.05, 0.16, 1.0 - smoothstep(60.0, 260.0, v_distToCam));
    float detailMod = (1.0 - closeGrain * 0.5) + closeGrain * (nMed * 0.40 + nFine * 0.38 + nUltra * 0.22);
    vec3 landOrtho = ortho * detailMod;
    // Gentle shoreline wet-sand darkening & volcanic crevice richness without obscuring real ortho features
    landOrtho = mix(landOrtho, procLand, clamp(isWetSwash * 0.22 + isRocky * 0.14 + isBeachBand * 0.08, 0.0, 0.26));

    float orthoLuma = dot(ortho, vec3(0.299, 0.587, 0.114));
    float notStaticFoam = 1.0 - smoothstep(0.42, 0.70, orthoLuma);
    float subOrthoWeight = exp(-depthM * 0.75) * 0.52 * notStaticFoam;
    vec3 subReefColor = mix(procReef, ortho * detailMod * vec3(0.84, 0.97, 1.0), subOrthoWeight);

    albedo = mix(subReefColor, landOrtho, smoothstep(-0.18, 0.26, elevRelWater));
  }

  // Bathymetry X-Ray mode: vivid depth-tinted reef ramp + crisp 1m / 5m bathymetric contours
  if (depthM > 0.0 && u_bathyXray > 0.001) {
    vec3 sci = bathyScientificRamp(depthM);
    // Crisp anti-aliased contour lines at 1 m (subtle) and 5 m (strong)
    float c1 = abs(fract(depthM) - 0.5);
    float line1 = 1.0 - smoothstep(0.0, 0.045, c1);
    float c5 = abs(fract(depthM * 0.2) - 0.5);
    float line5 = 1.0 - smoothstep(0.0, 0.032, c5);
    sci = mix(sci, vec3(0.75, 0.98, 1.0), line1 * 0.22 + line5 * 0.65);
    albedo = mix(albedo, sci, u_bathyXray * 0.88);
  }

  // Sun & sky hemisphere lighting
  vec3 L = normalize(u_sunDirEnu);
  float ndotl = max(dot(microN, L), 0.0);
  // Soft terrain self-shadow / ambient occlusion in gullies and steep cliff toes
  float ao = mix(0.68, 1.0, clamp(N.z * 0.75 + 0.25, 0.0, 1.0));
  vec3 ambient = mix(vec3(0.18, 0.25, 0.30), u_skyColor * 0.55, clamp(N.z * 0.5 + 0.5, 0.0, 1.0)) * ao;
  vec3 diffuse = u_sunColor * (ndotl * 1.15);

  // Wet sand / dark wet basalt specular glint near shoreline
  vec3 camEnu = (czm_inverseModel * vec4(czm_viewerPositionWC, 1.0)).xyz;
  vec3 V = normalize(camEnu - v_posEnu);
  vec3 H = normalize(L + V);
  float wetSpec = pow(max(dot(microN, H), 0.0), 48.0) * isWetSwash * 0.42;

  vec3 litColor = albedo * (ambient + diffuse) + u_sunColor * wetSpec;

  // Underwater attenuation on reef mesh itself (extra realism when viewed through transparent water)
  if (depthM > 0.0) {
    float subVis = mix(exp(-depthM * 0.09), 1.0, u_bathyXray * 0.85);
    vec3 deepTint = vec3(0.02, 0.14, 0.26);
    litColor = mix(deepTint, litColor, subVis);
  }

  // Coastal Hazard Mode: R2% wave run-up inundation band on beach & bluff toe!
  if (u_hazardMode > 0.01 && elevRelWater >= -0.05 && elevRelWater <= u_runupM + 0.35) {
    float inBand = smoothstep(-0.05, 0.12, elevRelWater) * (1.0 - smoothstep(u_runupM - 0.15, u_runupM + 0.25, elevRelWater));
    float runupLine = exp(-pow((elevRelWater - u_runupM) / 0.14, 2.0));
    float pulse = 0.75 + 0.25 * sin(u_time * 3.0 - elevRelWater * 4.0);
    // Amber warning across swash/berm, vivid crimson along the R2% inundation contour
    vec3 hazColor = mix(vec3(0.98, 0.55, 0.12), vec3(0.98, 0.20, 0.24), smoothstep(0.4, u_runupM, elevRelWater));
    litColor = mix(litColor, hazColor, inBand * 0.45 * u_hazardMode);
    litColor = mix(litColor, vec3(1.0, 0.28, 0.22) * (1.1 + 0.25 * pulse), runupLine * 0.88 * u_hazardMode);
  }

  // Subtle Hawaiian coastal aerial perspective haze at far distances
  float haze = 1.0 - exp(-max(0.0, v_distToCam - 450.0) * 0.00018);
  vec3 hazeColor = mix(u_skyColor, vec3(0.68, 0.84, 0.94), 0.45);
  litColor = mix(litColor, hazeColor, clamp(haze * 0.32, 0.0, 0.32));

  // Gentle sRGB tone-mapping so sunlit beach highlights stay warm and rich
  litColor = litColor / (vec3(1.0) + litColor * 0.18);

  out_FragColor = vec4(litColor, 1.0);
}
`;

export interface ReefMeshUniforms {
  bathyXray: number;
  hazardMode: number;
  tideM: number;
  runupM: number;
  sunDirEnu: Cesium.Cartesian3;
  sunColor: Cesium.Cartesian3;
  skyColor: Cesium.Cartesian3;
}

export class ReefMeshPrimitive {
  public show = true;

  private readonly grid: HookipaGridMeta;
  private readonly bathy: Float32Array;
  private readonly frame: HookipaEnuFrame;
  private readonly orthoUrl: string;

  private drawCommand: unknown = null;
  private vertexArray: { destroy(): void } | null = null;
  private shaderProgram: { destroy(): void } | null = null;
  private orthoTexture: { copyFrom(o: Record<string, unknown>): void; generateMipmap(hint?: unknown): void; destroy(): void } | null = null;
  private orthoImage: HTMLImageElement | null = null;
  private orthoLoaded = false;
  private orthoUploaded = false;
  private destroyed = false;
  private startTimeMs = performance.now();

  public uniforms: ReefMeshUniforms = {
    bathyXray: 0.0,
    hazardMode: 0.0,
    tideM: 0.35,
    runupM: 2.2,
    sunDirEnu: Cesium.Cartesian3.normalize(new Cesium.Cartesian3(0.55, -0.35, 0.76), new Cesium.Cartesian3()),
    sunColor: new Cesium.Cartesian3(1.05, 0.98, 0.88),
    skyColor: new Cesium.Cartesian3(0.45, 0.72, 0.95),
  };

  constructor(grid: HookipaGridMeta, bathy: Float32Array, frame: HookipaEnuFrame, orthoUrl: string) {
    this.grid = grid;
    this.bathy = bathy;
    this.frame = frame;
    this.orthoUrl = orthoUrl;

    if (orthoUrl) {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        if (!this.destroyed) {
          this.orthoImage = img;
          this.orthoLoaded = true;
        }
      };
      img.onerror = () => {
        this.orthoLoaded = false;
      };
      img.src = orthoUrl;
    }
  }

  public getOrthoTexture(): unknown {
    return this.orthoTexture;
  }

  public hasOrthoLoaded(): boolean {
    return this.orthoUploaded;
  }

  /**
   * Build a high-resolution 480×360 bicubic Catmull-Rom topobathymetry mesh (~3.3 m native
   * CUDEM smoothness) + perimeter cliff skirts so Hoʻokipa's bluff, beach & reef are silky smooth
   * with zero 5 m grid faceting or edge gaps at any camera angle.
   */
  private buildGeometryBuffers(): {
    positions: Float32Array;
    normals: Float32Array;
    uvs: Float32Array;
    elevs: Float32Array;
    indices: Uint32Array;
  } {
    const srcNx = this.grid.nx;
    const srcNy = this.grid.ny;
    const nx = Math.max(srcNx, 480);
    const ny = Math.max(srcNy, 360);
    const gridVerts = nx * ny;
    // Perimeter skirt vertices: top(nx) + bottom(nx) + left(ny) + right(ny)
    const skirtVerts = 2 * nx + 2 * ny;
    const totalVerts = gridVerts + skirtVerts;

    const positions = new Float32Array(totalVerts * 3);
    const normals = new Float32Array(totalVerts * 3);
    const uvs = new Float32Array(totalVerts * 2);
    const elevs = new Float32Array(totalVerts);

    const scratch = new Cesium.Cartesian3();

    // 1. Main topobathymetric surface vertices (bicubic Catmull-Rom upsampled from NOAA CUDEM)
    for (let j = 0; j < ny; j++) {
      const v = j / (ny - 1);
      for (let i = 0; i < nx; i++) {
        const u = i / (nx - 1);
        const idx = j * nx + i;
        const z = sampleBathyBicubicUv(this.bathy, srcNx, srcNy, u, v);
        const ll = uvToLonLat(this.grid.cornersWgs84, u, v);
        this.frame.lonLatHeightToEnu(ll.lon, ll.lat, z, scratch);

        const p3 = idx * 3;
        positions[p3] = scratch.x;
        positions[p3 + 1] = scratch.y;
        positions[p3 + 2] = scratch.z;

        const uv2 = idx * 2;
        uvs[uv2] = u;
        uvs[uv2 + 1] = v;
        elevs[idx] = z;
      }
    }

    // 2. Smooth vertex normals via central differences in local ENU
    for (let j = 0; j < ny; j++) {
      const j0 = Math.max(0, j - 1);
      const j1 = Math.min(ny - 1, j + 1);
      for (let i = 0; i < nx; i++) {
        const i0 = Math.max(0, i - 1);
        const i1 = Math.min(nx - 1, i + 1);

        const idxL = (j * nx + i0) * 3;
        const idxR = (j * nx + i1) * 3;
        const idxU = (j0 * nx + i) * 3;
        const idxD = (j1 * nx + i) * 3;

        // Tangent along +x (West -> East)
        const tx = positions[idxR] - positions[idxL];
        const ty = positions[idxR + 1] - positions[idxL + 1];
        const tz = positions[idxR + 2] - positions[idxL + 2];

        // Tangent along +y (North -> South)
        const bx = positions[idxD] - positions[idxU];
        const by = positions[idxD + 1] - positions[idxU + 1];
        const bz = positions[idxD + 2] - positions[idxU + 2];

        // Upward normal = B × T (since +x is East and +y is South, South × East = Up!)
        let nxv = by * tz - bz * ty;
        let nyv = bz * tx - bx * tz;
        let nzv = bx * ty - by * tx;
        const len = Math.hypot(nxv, nyv, nzv) || 1.0;
        if (nzv < 0) {
          nxv = -nxv;
          nyv = -nyv;
          nzv = -nzv;
        }

        const p3 = (j * nx + i) * 3;
        normals[p3] = nxv / len;
        normals[p3 + 1] = nyv / len;
        normals[p3 + 2] = nzv / len;
      }
    }

    // 3. Perimeter skirt vertices (drop down to min(z - 4, -2.5) so bluff edges look grounded)
    let cursor = gridVerts;
    const copySkirtVert = (srcIdx: number, normalX: number, normalY: number): number => {
      const dst = cursor++;
      const s3 = srcIdx * 3;
      const d3 = dst * 3;
      positions[d3] = positions[s3];
      positions[d3 + 1] = positions[s3 + 1];
      positions[d3 + 2] = Math.min(positions[s3 + 2] - 4.0, -3.5);
      normals[d3] = normalX;
      normals[d3 + 1] = normalY;
      normals[d3 + 2] = 0.25;
      uvs[dst * 2] = uvs[srcIdx * 2];
      uvs[dst * 2 + 1] = uvs[srcIdx * 2 + 1];
      elevs[dst] = Math.min(elevs[srcIdx], -1.0);
      return dst;
    };

    const topSkirtStart = cursor;
    for (let i = 0; i < nx; i++) copySkirtVert(i, 0, 1);
    const botSkirtStart = cursor;
    for (let i = 0; i < nx; i++) copySkirtVert((ny - 1) * nx + i, 0, -1);
    const leftSkirtStart = cursor;
    for (let j = 0; j < ny; j++) copySkirtVert(j * nx, -1, 0);
    const rightSkirtStart = cursor;
    for (let j = 0; j < ny; j++) copySkirtVert(j * nx + (nx - 1), 1, 0);

    // 4. Triangle indices (grid + 4 skirts)
    const gridQuads = (nx - 1) * (ny - 1);
    const skirtQuads = 2 * (nx - 1) + 2 * (ny - 1);
    const indices = new Uint32Array((gridQuads + skirtQuads) * 6);
    let ptr = 0;

    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = j * nx + i;
        const b = a + 1;
        const c = a + nx;
        const d = c + 1;
        // Counter-clockwise upward-facing winding in ENU (+x East, +y South)
        indices[ptr++] = a;
        indices[ptr++] = c;
        indices[ptr++] = b;
        indices[ptr++] = b;
        indices[ptr++] = c;
        indices[ptr++] = d;
      }
    }

    const pushSkirt = (edgeIndices: number[], skirtStart: number, flip: boolean): void => {
      for (let k = 0; k < edgeIndices.length - 1; k++) {
        const a = edgeIndices[k];
        const b = edgeIndices[k + 1];
        const c = skirtStart + k;
        const d = skirtStart + k + 1;
        if (flip) {
          indices[ptr++] = a;
          indices[ptr++] = b;
          indices[ptr++] = c;
          indices[ptr++] = b;
          indices[ptr++] = d;
          indices[ptr++] = c;
        } else {
          indices[ptr++] = a;
          indices[ptr++] = c;
          indices[ptr++] = b;
          indices[ptr++] = b;
          indices[ptr++] = c;
          indices[ptr++] = d;
        }
      }
    };

    const topEdge = Array.from({ length: nx }, (_, i) => i);
    const botEdge = Array.from({ length: nx }, (_, i) => (ny - 1) * nx + i);
    const leftEdge = Array.from({ length: ny }, (_, j) => j * nx);
    const rightEdge = Array.from({ length: ny }, (_, j) => j * nx + (nx - 1));

    pushSkirt(topEdge, topSkirtStart, true);
    pushSkirt(botEdge, botSkirtStart, false);
    pushSkirt(leftEdge, leftSkirtStart, false);
    pushSkirt(rightEdge, rightSkirtStart, true);

    return { positions, normals, uvs, elevs, indices };
  }

  private initialize(context: unknown): void {
    const geom = this.buildGeometryBuffers();

    const posBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.positions,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const normBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.normals,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const uvBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.uvs,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const elevBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.elevs,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const idxBuf = CesiumInternal.Buffer.createIndexBuffer({
      context,
      typedArray: geom.indices,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
      indexDatatype: Cesium.IndexDatatype.UNSIGNED_INT,
    });

    const attributeLocations = {
      a_position: 0,
      a_normal: 1,
      a_uv: 2,
      a_elev: 3,
    };

    this.vertexArray = new CesiumInternal.VertexArray({
      context,
      attributes: [
        {
          index: attributeLocations.a_position,
          vertexBuffer: posBuf,
          componentsPerAttribute: 3,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
        {
          index: attributeLocations.a_normal,
          vertexBuffer: normBuf,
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
          index: attributeLocations.a_elev,
          vertexBuffer: elevBuf,
          componentsPerAttribute: 1,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
      ],
      indexBuffer: idxBuf,
    });

    // Placeholder 2×2 RGBA texture until real USGS aerial ortho finishes loading
    const placeholder = new Uint8Array([
      128, 128, 128, 255, 128, 128, 128, 255,
      128, 128, 128, 255, 128, 128, 128, 255,
    ]);
    this.orthoTexture = new CesiumInternal.Texture({
      context,
      width: 2,
      height: 2,
      pixelFormat: Cesium.PixelFormat.RGBA,
      pixelDatatype: Cesium.PixelDatatype.UNSIGNED_BYTE,
      flipY: false,
      source: { width: 2, height: 2, arrayBufferView: placeholder },
      sampler: new CesiumInternal.Sampler({
        wrapS: CesiumInternal.TextureWrap.CLAMP_TO_EDGE,
        wrapT: CesiumInternal.TextureWrap.CLAMP_TO_EDGE,
        minificationFilter: CesiumInternal.TextureMinificationFilter.LINEAR,
        magnificationFilter: CesiumInternal.TextureMagnificationFilter.LINEAR,
      }),
    });

    this.shaderProgram = CesiumInternal.ShaderProgram.fromCache({
      context,
      vertexShaderSource: new CesiumInternal.ShaderSource({ sources: [REEF_VERTEX_SHADER] }),
      fragmentShaderSource: new CesiumInternal.ShaderSource({ sources: [REEF_FRAGMENT_SHADER] }),
      attributeLocations,
    });

    const renderState = CesiumInternal.RenderState.fromCache({
      depthTest: { enabled: true },
      depthMask: true,
      cull: { enabled: false },
    });

    const self = this;
    const uniformMap = {
      u_orthoTex: () => self.orthoTexture,
      u_hasOrtho: () => (self.orthoUploaded ? 1.0 : 0.0),
      u_bathyXray: () => self.uniforms.bathyXray,
      u_hazardMode: () => self.uniforms.hazardMode,
      u_tideM: () => self.uniforms.tideM,
      u_runupM: () => self.uniforms.runupM,
      u_time: () => (performance.now() - self.startTimeMs) * 0.001,
      u_sunDirEnu: () => self.uniforms.sunDirEnu,
      u_sunColor: () => self.uniforms.sunColor,
      u_skyColor: () => self.uniforms.skyColor,
    };

    this.drawCommand = new CesiumInternal.DrawCommand({
      vertexArray: this.vertexArray,
      primitiveType: Cesium.PrimitiveType.TRIANGLES,
      renderState,
      shaderProgram: this.shaderProgram,
      uniformMap,
      modelMatrix: this.frame.modelMatrix,
      boundingVolume: this.frame.boundingSphere,
      pass: CesiumInternal.Pass.OPAQUE,
      owner: this,
    });
  }

  public update(frameState: { context: unknown; commandList: unknown[] }): void {
    if (!this.show || this.destroyed) return;
    if (!this.drawCommand) {
      this.initialize(frameState.context);
    }

    // Upload real 4096×3072 USGS aerial ortho texture with trilinear mipmaps + 16× anisotropic filtering
    if (this.orthoLoaded && !this.orthoUploaded && this.orthoImage) {
      const oldTex = this.orthoTexture;
      const ctx = frameState.context as {
        webgl2?: boolean;
        maximumTextureFilterAnisotropy?: number;
      };
      const isWebGL2 = Boolean(ctx?.webgl2);
      const imgW = this.orthoImage.naturalWidth || this.orthoImage.width;
      const imgH = this.orthoImage.naturalHeight || this.orthoImage.height;
      const isPot = (n: number): boolean => n > 0 && (n & (n - 1)) === 0;
      const canMipmap = isWebGL2 || (isPot(imgW) && isPot(imgH));
      const maxAniso = Math.min(16.0, Math.max(1.0, ctx?.maximumTextureFilterAnisotropy ?? 16.0));

      const tex = new CesiumInternal.Texture({
        context: frameState.context,
        source: this.orthoImage,
        flipY: false,
        sampler: new CesiumInternal.Sampler({
          wrapS: CesiumInternal.TextureWrap.CLAMP_TO_EDGE,
          wrapT: CesiumInternal.TextureWrap.CLAMP_TO_EDGE,
          minificationFilter: canMipmap
            ? CesiumInternal.TextureMinificationFilter.LINEAR_MIPMAP_LINEAR
            : CesiumInternal.TextureMinificationFilter.LINEAR,
          magnificationFilter: CesiumInternal.TextureMagnificationFilter.LINEAR,
          maximumAnisotropy: maxAniso,
        }),
      });
      if (canMipmap) {
        try {
          tex.generateMipmap(CesiumInternal.MipmapHint?.NICEST);
        } catch {
          // Graceful fallback if driver rejects NPOT mipmap generation
        }
      }
      this.orthoTexture = tex;
      if (oldTex) oldTex.destroy();
      this.orthoUploaded = true;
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
    this.orthoTexture?.destroy();
    this.vertexArray = null;
    this.orthoTexture = null;
    this.drawCommand = null;
  }
}
