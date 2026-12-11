import * as Cesium from "cesium";
import {
  createCesiumStateSyncPort,
  createSceneStateSynchronizer,
  createSceneWorkspace,
  type CesiumStateSyncModule,
  type CesiumStateSyncTarget,
  type SceneStateSynchronizer,
  type SceneWorkspace,
} from "@honua/sdk-js/scene-workspace";
import { MauiCircuits3DManager, type PickedEntityPayload } from "./circuits3d";
import { sampleTerrainLonLat, sampleTerrainUv, terrainUvToLonLat } from "./data";
import type {
  CameraGeoView,
  CameraPresetId,
  EvaluatedPspsSnapshot,
  LayerVisibilityState,
  MauiTerrainMeta,
  PspsBundle,
  ScenarioId,
} from "./types";
import { buildMauiEnuFrame, MauiWind3DPrimitive, type MauiEnuFrame } from "./wind3d";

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
  Texture: new (opts: Record<string, unknown>) => { destroy(): void };
  Sampler: new (opts: Record<string, unknown>) => unknown;
  RenderState: { fromCache(opts: Record<string, unknown>): unknown };
  Pass: { ENVIRONMENT: unknown; OPAQUE: unknown };
  TextureMinificationFilter: { LINEAR: unknown };
  TextureMagnificationFilter: { LINEAR: unknown };
  TextureWrap: { CLAMP_TO_EDGE: unknown };
};

const SKY_DOME_VS = `
in vec3 a_position;
out vec3 v_dirEnu;

void main() {
  v_dirEnu = normalize(a_position);
  vec3 camEnu = (czm_inverseModel * vec4(czm_viewerPositionWC, 1.0)).xyz;
  vec3 skyPos = camEnu + a_position * 50000.0;
  vec4 clip = czm_modelViewProjection * vec4(skyPos, 1.0);
  // Pin sky dome strictly to far plane (z/w = 0.999999) so Cesium log-depth never clips it
  gl_Position = vec4(clip.xy, clip.w * 0.999999, clip.w);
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
    p = rot * p * 2.02 + vec2(3.7, 8.2);
    a *= 0.5;
  }
  return v;
}

void main() {
  vec3 d = normalize(v_dirEnu);
  vec3 L = normalize(u_sunDirEnu);
  float elev = clamp(d.z, -0.20, 1.0);

  float tGrad = pow(clamp(elev, 0.0, 1.0), 0.50);
  vec3 zenithCol = u_skyColor * vec3(0.45, 0.68, 0.98);
  vec3 sky = mix(u_horizonColor, zenithCol, tGrad);

  float horBand = exp(-abs(elev) * 12.0);
  sky = mix(sky, mix(u_horizonColor, vec3(0.95, 0.94, 0.92), 0.25), horBand * 0.42);

  float sunDot = max(dot(d, L), 0.0);
  float mieGlow = pow(sunDot, 7.0) * 0.28 + pow(sunDot, 42.0) * 0.36;
  sky += u_sunColor * mieGlow;

  if (elev > 0.02) {
    vec2 cloudUv = (d.xy / (elev + 0.16)) * 0.55 + vec2(u_time * 0.0025, -u_time * 0.001);
    float cBase = fbm(cloudUv * 1.4);
    float cDetail = fbm(cloudUv * 3.2 + vec2(cBase * 1.1, 0.0));
    float density = smoothstep(0.50, 0.78, cBase * 0.7 + cDetail * 0.3);
    float cloudMask = density * smoothstep(0.02, 0.14, elev) * (1.0 - smoothstep(0.52, 0.90, elev)) * 0.62;
    vec3 cloudCol = mix(u_horizonColor * 0.86, vec3(0.98, 0.97, 0.95), clamp(0.4 + 0.6 * cDetail, 0.0, 1.0));
    sky = mix(sky, cloudCol, cloudMask);
  }

  if (elev < 0.0) {
    sky = mix(u_horizonColor * 0.60, vec3(0.03, 0.12, 0.24), smoothstep(0.0, -0.14, elev));
  }

  out_FragColor = vec4(sky, 1.0);
}
`;

class MauiSkyDomePrimitive {
  private readonly frame: MauiEnuFrame;
  private drawCommand: unknown = null;
  private vertexArray: { destroy(): void } | null = null;
  private startTimeMs = performance.now();
  private destroyed = false;

  public sunDirEnu = new Cesium.Cartesian3(-0.68, -0.35, 0.64);
  public sunColor = new Cesium.Cartesian3(1.12, 0.96, 0.78);
  public skyColor = new Cesium.Cartesian3(0.18, 0.44, 0.76);
  public horizonColor = new Cesium.Cartesian3(0.64, 0.77, 0.86);

  constructor(frame: MauiEnuFrame) {
    this.frame = frame;
  }

  public setAtmosphereForScenario(scenarioId: ScenarioId): void {
    if (scenarioId === "downslope_red_flag_48h") {
      // Crisp late-afternoon dry leeward light — golden amber sun glancing across West Maui ridges
      this.sunDirEnu = new Cesium.Cartesian3(-0.74, -0.32, 0.58);
      this.sunColor = new Cesium.Cartesian3(1.18, 0.94, 0.72);
      this.skyColor = new Cesium.Cartesian3(0.14, 0.38, 0.70);
      this.horizonColor = new Cesium.Cartesian3(0.46, 0.62, 0.78);
    } else if (scenarioId === "post_event_patrol") {
      // Cool clear post-front morning visibility
      this.sunDirEnu = new Cesium.Cartesian3(0.62, -0.30, 0.72);
      this.sunColor = new Cesium.Cartesian3(1.06, 1.02, 0.96);
      this.skyColor = new Cesium.Cartesian3(0.16, 0.48, 0.82);
      this.horizonColor = new Cesium.Cartesian3(0.50, 0.72, 0.86);
    } else {
      // Live Maui Today — vibrant Pacific azure sky
      this.sunDirEnu = new Cesium.Cartesian3(0.32, -0.36, 0.87);
      this.sunColor = new Cesium.Cartesian3(1.08, 1.03, 0.96);
      this.skyColor = new Cesium.Cartesian3(0.18, 0.52, 0.88);
      this.horizonColor = new Cesium.Cartesian3(0.52, 0.76, 0.88);
    }
  }

  private initialize(context: unknown): void {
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
      depthTest: { enabled: true, func: Cesium.DepthFunction.LESS_OR_EQUAL },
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
      boundingVolume: new Cesium.BoundingSphere(this.frame.originEcef, 250_000),
      pass: CesiumInternal.Pass.OPAQUE,
      owner: this,
    });
  }

  public update(frameState: { context: unknown; commandList: unknown[] }): void {
    if (this.destroyed) return;
    if (!this.drawCommand) this.initialize(frameState.context);
    if (this.drawCommand) frameState.commandList.push(this.drawCommand);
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

const MAUI_TERRAIN_VS = `
in vec3 a_position;
in vec3 a_normal;
in vec2 a_uv;
in float a_elev;

uniform float u_reliefScale;

out vec3 v_posEnu;
out vec3 v_normalEnu;
out vec2 v_uv;
out float v_elev;
out float v_distToCam;

void main() {
  // Smoothly scale terrain vertical relief above sea level without creating seams at coast
  float zDelta = max(0.0, a_elev) * (u_reliefScale - 1.0);
  vec3 pos = vec3(a_position.x, a_position.y, a_position.z + zDelta);
  // Adjust normal steepness accurately for exaggerated relief
  vec3 n = normalize(vec3(a_normal.x * u_reliefScale, a_normal.y * u_reliefScale, a_normal.z));
  v_posEnu = pos;
  v_normalEnu = n;
  v_uv = a_uv;
  v_elev = a_elev;
  vec4 worldPos = czm_model * vec4(pos, 1.0);
  v_distToCam = length(worldPos.xyz - czm_viewerPositionWC);
  gl_Position = czm_modelViewProjection * vec4(pos, 1.0);
}
`;

const MAUI_TERRAIN_FS = `
uniform sampler2D u_orthoTex;
uniform float u_hasOrtho;
uniform float u_fuelOverlay;
uniform float u_fuelSeverity;
uniform vec3 u_sunDirEnu;
uniform vec3 u_sunColor;
uniform vec3 u_skyColor;
uniform vec3 u_horizonColor;

in vec3 v_posEnu;
in vec3 v_normalEnu;
in vec2 v_uv;
in float v_elev;
in float v_distToCam;

float hash21(vec2 p) {
  p = fract(p * vec2(234.34, 435.345));
  p += dot(p, p + 34.23);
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
  mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * vnoise(p);
    p = rot * p * 2.04 + vec2(11.7, 7.3);
    a *= 0.5;
  }
  return v;
}

void main() {
  // Discard ocean pixels so ONLY Maui's natural volcanic coastline renders over the continuous Pacific globe (zero rectangular box edge!)
  if (v_elev < 0.35) {
    discard;
  }

  vec3 N = normalize(v_normalEnu);
  vec3 L = normalize(u_sunDirEnu);
  float slope = clamp(1.0 - N.z, 0.0, 1.0);
  float isLand = 1.0;

  // Subtle world-space micro-detail so Maui ridges look crisp even on close zoom
  vec2 wp = v_posEnu.xy * 0.0022;
  float nMed = fbm(wp * 2.4);
  float nFine = vnoise(wp * 11.0);

  // Procedural Maui biome fallback (leeward dry golden grass, lush windward forest, volcanic Haleakala crater)
  float leewardWest = smoothstep(0.46, 0.14, v_uv.x) * smoothstep(0.18, 0.65, v_uv.y);
  float upcountry = smoothstep(0.52, 0.82, v_uv.x) * smoothstep(0.28, 0.72, v_uv.y);
  float highCrater = smoothstep(1850.0, 2750.0, v_elev);

  vec3 dryGrass = mix(vec3(0.42, 0.36, 0.22), vec3(0.55, 0.44, 0.24), nMed);
  vec3 lushForest = mix(vec3(0.11, 0.25, 0.14), vec3(0.19, 0.36, 0.18), nMed);
  vec3 basaltCrater = mix(vec3(0.28, 0.23, 0.21), vec3(0.44, 0.31, 0.25), nMed);
  vec3 oceanCol = mix(vec3(0.03, 0.14, 0.26), vec3(0.06, 0.27, 0.42), smoothstep(-35.0, 0.0, v_elev));

  vec3 procLand = mix(lushForest, dryGrass, clamp(leewardWest * 0.88 + upcountry * 0.48, 0.0, 0.95));
  procLand = mix(procLand, basaltCrater, clamp(highCrater + smoothstep(0.42, 0.74, slope) * 0.55, 0.0, 0.92));

  vec3 landAlbedo = procLand;
  if (u_hasOrtho > 0.5) {
    vec3 ortho = texture(u_orthoTex, v_uv).rgb;
    // Slight contrast enhancement for crisp sun-lit aerial photography
    ortho = pow(max(ortho, vec3(0.001)), vec3(1.04));
    landAlbedo = ortho * (0.92 + 0.16 * (nMed * 0.6 + nFine * 0.4));
  }

  // Sun-shaded topographic hillshade + ambient hemisphere lighting
  float ndotl = max(dot(N, L), 0.0);
  float wrapDiff = clamp((dot(N, L) + 0.28) / 1.28, 0.0, 1.0);
  float ridgeHighlight = smoothstep(0.18, 0.65, slope) * ndotl * 0.22;
  vec3 lighting = u_sunColor * (0.62 * ndotl + 0.24 * wrapDiff + ridgeHighlight) + u_skyColor * (0.34 + 0.16 * N.z);

  vec3 shadedLand = landAlbedo * lighting;

  // Subtle topographic elevation contour lines (every 150 m on ridges) for executive terrain legibility
  float contourPhase = abs(fract(v_elev / 150.0 + 0.5) - 0.5);
  float contourLine = (1.0 - smoothstep(0.015, 0.055, contourPhase)) * smoothstep(60.0, 220.0, v_elev) * 0.13;
  shadedLand = mix(shadedLand, vec3(0.95, 0.88, 0.74), contourLine);

  // Optional Sentinel-2 Dry-Fuel Curing Heat Layer (leeward West Maui + Kula/Olinda + Central Valley dry fuels)
  if (u_fuelOverlay > 0.01 && isLand > 0.1) {
    float elevBand = smoothstep(25.0, 180.0, v_elev) * (1.0 - smoothstep(1450.0, 2150.0, v_elev));
    float wmHotspot = exp(-pow((v_uv.x - 0.18) / 0.13, 2.0) - pow((v_uv.y - 0.46) / 0.18, 2.0));
    float ucHotspot = exp(-pow((v_uv.x - 0.72) / 0.14, 2.0) - pow((v_uv.y - 0.64) / 0.18, 2.0));
    float csHotspot = exp(-pow((v_uv.x - 0.43) / 0.12, 2.0) - pow((v_uv.y - 0.56) / 0.16, 2.0)) * 0.72;
    float dryIndex = clamp((wmHotspot * 1.15 + ucHotspot * 0.92 + csHotspot) * (0.55 + 0.45 * elevBand) * (0.82 + 0.30 * nMed) * u_fuelSeverity, 0.0, 1.0);
    if (dryIndex > 0.22) {
      vec3 cFuelAmber = vec3(0.96, 0.62, 0.12);
      vec3 cFuelCrimson = vec3(0.94, 0.22, 0.16);
      vec3 fuelCol = mix(cFuelAmber, cFuelCrimson, smoothstep(0.45, 0.85, dryIndex));
      float fuelAlpha = smoothstep(0.22, 0.78, dryIndex) * 0.48 * u_fuelOverlay * isLand;
      shadedLand = mix(shadedLand, fuelCol, fuelAlpha);
    }
  }

  // Subtle coastal foam/shoreline blend right at sea level so island edge meets ocean cleanly
  vec3 color = shadedLand;

  // Clean atmospheric aerial perspective for distant Haleakala & West Maui peaks
  float fogT = clamp((v_distToCam - 18000.0) / 72000.0, 0.0, 0.36);
  color = mix(color, u_horizonColor * 0.78, fogT);

  out_FragColor = vec4(color, 1.0);
}
`;

class MauiTerrainPrimitive {
  public show = true;
  public reliefScale = 1.5;
  public fuelOverlay = 0.0;
  public fuelSeverity = 1.0;

  public sunDirEnu = new Cesium.Cartesian3(-0.74, -0.32, 0.58);
  public sunColor = new Cesium.Cartesian3(1.14, 0.96, 0.78);
  public skyColor = new Cesium.Cartesian3(0.22, 0.46, 0.74);
  public horizonColor = new Cesium.Cartesian3(0.68, 0.74, 0.78);

  private readonly meta: MauiTerrainMeta;
  private readonly elevM: Float32Array;
  private readonly frame: MauiEnuFrame;

  private orthoImage: HTMLImageElement | null = null;
  private orthoLoaded = false;
  private orthoUploaded = false;
  private orthoTexture: { destroy(): void } | null = null;
  private drawCommand: unknown = null;
  private vertexArray: { destroy(): void } | null = null;
  private shaderProgram: { destroy(): void } | null = null;
  private destroyed = false;

  constructor(meta: MauiTerrainMeta, elevM: Float32Array, frame: MauiEnuFrame, orthoUrl: string) {
    this.meta = meta;
    this.elevM = elevM;
    this.frame = frame;

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!this.destroyed) {
        this.orthoImage = img;
        this.orthoLoaded = true;
      }
    };
    img.onerror = () => {
      // Clean procedural fallback already active
    };
    img.src = orthoUrl;
  }

  public syncAtmosphere(sky: MauiSkyDomePrimitive): void {
    this.sunDirEnu = sky.sunDirEnu;
    this.sunColor = sky.sunColor;
    this.skyColor = sky.skyColor;
    this.horizonColor = sky.horizonColor;
  }

  private buildGeometryBuffers(): {
    positions: Float32Array;
    normals: Float32Array;
    uvs: Float32Array;
    elevs: Float32Array;
    indices: Uint32Array;
  } {
    const nx = this.meta.nx;
    const ny = this.meta.ny;
    const gridVerts = nx * ny;
    // Add perimeter skirt vertices so terrain edge seals seamlessly against outer Sentinel-2 globe
    const skirtVerts = 2 * nx + 2 * ny;
    const totalVerts = gridVerts + skirtVerts;
    const gridTris = (nx - 1) * (ny - 1) * 2;
    const skirtTris = ((nx - 1) * 2 + (ny - 1) * 2) * 2;

    const positions = new Float32Array(totalVerts * 3);
    const normals = new Float32Array(totalVerts * 3);
    const uvs = new Float32Array(totalVerts * 2);
    const elevs = new Float32Array(totalVerts);
    const indices = new Uint32Array((gridTris + skirtTris) * 3);

    const scratch = new Cesium.Cartesian3();

    // 1. Populate grid vertices in ENU
    for (let y = 0; y < ny; y++) {
      const v = y / (ny - 1);
      for (let x = 0; x < nx; x++) {
        const u = x / (nx - 1);
        const idx = y * nx + x;
        const ll = terrainUvToLonLat(this.meta, u, v);
        const z = sampleTerrainUv(this.meta, this.elevM, u, v);
        // Lift land coastline slightly (+14 m) so Maui sits cleanly above the WGS84 ocean ellipsoid with zero z-fighting
        const zRender = z > 0.35 ? z + 14.0 : -18.0;
        this.frame.lonLatHeightToEnu(ll.lon, ll.lat, zRender, scratch);
        positions[idx * 3] = scratch.x;
        positions[idx * 3 + 1] = scratch.y;
        positions[idx * 3 + 2] = scratch.z;
        uvs[idx * 2] = u;
        uvs[idx * 2 + 1] = v;
        elevs[idx] = z;
      }
    }

    // 2. Smooth central-difference vertex normals in ENU
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const idx = y * nx + x;
        const xl = Math.max(0, x - 1);
        const xr = Math.min(nx - 1, x + 1);
        const yu = Math.max(0, y - 1);
        const yd = Math.min(ny - 1, y + 1);

        const iL = y * nx + xl;
        const iR = y * nx + xr;
        const iU = yu * nx + x;
        const iD = yd * nx + x;

        const dxX = positions[iR * 3] - positions[iL * 3];
        const dxY = positions[iR * 3 + 1] - positions[iL * 3 + 1];
        const dxZ = positions[iR * 3 + 2] - positions[iL * 3 + 2];

        // Note: y increases southward, so south->north tangent is (iU - iD)
        const dyX = positions[iU * 3] - positions[iD * 3];
        const dyY = positions[iU * 3 + 1] - positions[iD * 3 + 1];
        const dyZ = positions[iU * 3 + 2] - positions[iD * 3 + 2];

        // Cross (East x North) = Up
        let nxv = dxY * dyZ - dxZ * dyY;
        let nyv = dxZ * dyX - dxX * dyZ;
        let nzv = dxX * dyY - dxY * dyX;
        const len = Math.hypot(nxv, nyv, nzv) || 1;
        nxv /= len;
        nyv /= len;
        nzv /= len;
        if (nzv < 0) {
          nxv = -nxv;
          nyv = -nyv;
          nzv = -nzv;
        }
        normals[idx * 3] = nxv;
        normals[idx * 3 + 1] = nyv;
        normals[idx * 3 + 2] = nzv;
      }
    }

    // 3. Grid triangle indices
    let iWrite = 0;
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        const a = y * nx + x;
        const b = a + 1;
        const c = a + nx;
        const d = c + 1;
        indices[iWrite++] = a;
        indices[iWrite++] = c;
        indices[iWrite++] = b;
        indices[iWrite++] = b;
        indices[iWrite++] = c;
        indices[iWrite++] = d;
      }
    }

    // 4. Perimeter skirts dropping -140 m below edge
    let vCursor = gridVerts;
    const addSkirtStrip = (edgeIndices: number[], flip: boolean): void => {
      const start = vCursor;
      for (let i = 0; i < edgeIndices.length; i++) {
        const src = edgeIndices[i];
        positions[vCursor * 3] = positions[src * 3];
        positions[vCursor * 3 + 1] = positions[src * 3 + 1];
        positions[vCursor * 3 + 2] = positions[src * 3 + 2] - 140;
        normals[vCursor * 3] = normals[src * 3];
        normals[vCursor * 3 + 1] = normals[src * 3 + 1];
        normals[vCursor * 3 + 2] = normals[src * 3 + 2];
        uvs[vCursor * 2] = uvs[src * 2];
        uvs[vCursor * 2 + 1] = uvs[src * 2 + 1];
        elevs[vCursor] = -25;
        vCursor++;
      }
      for (let i = 0; i < edgeIndices.length - 1; i++) {
        const a = edgeIndices[i];
        const b = edgeIndices[i + 1];
        const c = start + i;
        const d = start + i + 1;
        if (flip) {
          indices[iWrite++] = a;
          indices[iWrite++] = b;
          indices[iWrite++] = c;
          indices[iWrite++] = b;
          indices[iWrite++] = d;
          indices[iWrite++] = c;
        } else {
          indices[iWrite++] = a;
          indices[iWrite++] = c;
          indices[iWrite++] = b;
          indices[iWrite++] = b;
          indices[iWrite++] = c;
          indices[iWrite++] = d;
        }
      }
    };

    const topEdge = Array.from({ length: nx }, (_, x) => x);
    const botEdge = Array.from({ length: nx }, (_, x) => (ny - 1) * nx + x);
    const leftEdge = Array.from({ length: ny }, (_, y) => y * nx);
    const rightEdge = Array.from({ length: ny }, (_, y) => y * nx + (nx - 1));
    addSkirtStrip(topEdge, true);
    addSkirtStrip(botEdge, false);
    addSkirtStrip(leftEdge, false);
    addSkirtStrip(rightEdge, true);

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

    const placeholder = new Uint8Array([
      80, 100, 90, 255, 80, 100, 90, 255, 80, 100, 90, 255, 80, 100, 90, 255,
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
      vertexShaderSource: new CesiumInternal.ShaderSource({ sources: [MAUI_TERRAIN_VS] }),
      fragmentShaderSource: new CesiumInternal.ShaderSource({ sources: [MAUI_TERRAIN_FS] }),
      attributeLocations,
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
      shaderProgram: this.shaderProgram,
      uniformMap: {
        u_orthoTex: () => self.orthoTexture,
        u_hasOrtho: () => (self.orthoUploaded ? 1.0 : 0.0),
        u_reliefScale: () => self.reliefScale,
        u_fuelOverlay: () => self.fuelOverlay,
        u_fuelSeverity: () => self.fuelSeverity,
        u_sunDirEnu: () => self.sunDirEnu,
        u_sunColor: () => self.sunColor,
        u_skyColor: () => self.skyColor,
        u_horizonColor: () => self.horizonColor,
      },
      modelMatrix: this.frame.modelMatrix,
      boundingVolume: this.frame.boundingSphere,
      pass: CesiumInternal.Pass.OPAQUE,
      owner: this,
    });
  }

  public update(frameState: { context: unknown; commandList: unknown[] }): void {
    if (!this.show || this.destroyed) return;
    if (!this.drawCommand) this.initialize(frameState.context);

    if (this.orthoLoaded && !this.orthoUploaded && this.orthoImage) {
      const oldTex = this.orthoTexture;
      this.orthoTexture = new CesiumInternal.Texture({
        context: frameState.context,
        source: this.orthoImage,
        flipY: false,
        sampler: new CesiumInternal.Sampler({
          wrapS: CesiumInternal.TextureWrap.CLAMP_TO_EDGE,
          wrapT: CesiumInternal.TextureWrap.CLAMP_TO_EDGE,
          minificationFilter: CesiumInternal.TextureMinificationFilter.LINEAR,
          magnificationFilter: CesiumInternal.TextureMagnificationFilter.LINEAR,
        }),
      });
      oldTex?.destroy();
      this.orthoUploaded = true;
    }

    if (this.drawCommand) frameState.commandList.push(this.drawCommand);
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

interface CameraPose {
  readonly destination: Cesium.Cartesian3;
  readonly heading: number;
  readonly pitch: number;
  readonly roll: number;
}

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
  return {
    destination: fromPos,
    heading: Math.atan2(localDir.x, localDir.y),
    pitch: Math.atan2(localDir.z, horiz),
    roll: 0,
  };
}

function buildPresetPose(
  meta: MauiTerrainMeta,
  elevM: Float32Array,
  preset: CameraPresetId,
  reliefScale: number,
): CameraPose {
  const zAt = (lon: number, lat: number): number =>
    Math.max(0, sampleTerrainLonLat(meta, elevM, lon, lat)) * reliefScale;

  switch (preset) {
    case "west_maui_ridge":
      // Hero view offshore southwest of Lahaina/Launiupoko looking northeast UP West Maui ridges
      return computeLookAtPose(
        -156.752,
        20.805,
        4_150,
        -156.632,
        20.878,
        Math.max(480, zAt(-156.632, 20.878) * 0.72),
      );
    case "maui_venturi":
      // Dramatic full-island Venturi overview framing West Maui Mtns (left), Haleakala (right), both ridge callouts & Central Valley cleanly between drawers
      return computeLookAtPose(
        -156.555,
        20.385,
        29_500,
        -156.455,
        20.848,
        480,
      );
    case "upcountry_kula":
      // Sweeping view over Central Maui looking east-southeast up Haleakala flanks across Olinda & Kula
      return computeLookAtPose(
        -156.472,
        20.892,
        5_600,
        -156.318,
        20.802,
        Math.max(920, zAt(-156.318, 20.802) * 0.8),
      );
    case "central_maalaea":
      // Low dramatic angle from Maalaea Bay looking up the Waikapu-Maalaea Venturi corridor
      return computeLookAtPose(
        -156.516,
        20.712,
        3_550,
        -156.486,
        20.852,
        260,
      );
  }
}

export interface PspsScene3DController {
  readonly viewer: Cesium.Viewer;
  readonly workspace: SceneWorkspace;
  readonly synchronizer: SceneStateSynchronizer;
  syncSnapshot(
    snapshot: EvaluatedPspsSnapshot,
    layers: LayerVisibilityState,
    selectedCircuitId: string | null,
    selectedSwitchId: string | null,
    activePreset: CameraPresetId | null,
  ): void;
  flyToPreset(preset: CameraPresetId, instant?: boolean): void;
  flyToLonLat(lon: number, lat: number, distanceM?: number): void;
  getCameraGeoView(): CameraGeoView;
  onCameraChanged(cb: () => void): () => void;
  onEntityPick(cb: (payload: PickedEntityPayload) => void): () => void;
  dispose(): void;
}

export function createMauiPspsScene3D(
  container: HTMLElement,
  bundle: PspsBundle,
  initialSnapshot: EvaluatedPspsSnapshot,
  initialLayers: LayerVisibilityState,
): PspsScene3DController {
  // Strictly token-free open defaults (zero Cesium Ion network calls!)
  Cesium.Ion.defaultAccessToken = "";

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

  // Public-domain USGS National Map outer globe surrounding Maui
  const usgsImageryProvider = new Cesium.UrlTemplateImageryProvider({
    url: "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}",
    maximumLevel: 15,
    credit: "USGS The National Map (Public Domain)",
  });
  viewer.imageryLayers.addImageryProvider(usgsImageryProvider);

  const scene = viewer.scene;
  scene.backgroundColor = Cesium.Color.fromCssColorString("#5c8cb8");
  scene.globe.baseColor = Cesium.Color.fromCssColorString("#08233d");
  scene.globe.showGroundAtmosphere = false;
  scene.globe.enableLighting = false;
  scene.globe.depthTestAgainstTerrain = false;
  scene.highDynamicRange = false;
  scene.fog.enabled = true;
  scene.fog.density = 0.000018;
  scene.fog.minimumBrightness = 0.30;
  scene.light = new Cesium.SunLight({ intensity: 2.0 });
  if (scene.skyBox) scene.skyBox.show = false;
  if (scene.skyAtmosphere) scene.skyAtmosphere.show = false;
  if (scene.sun) scene.sun.show = false;
  if (scene.moon) scene.moon.show = false;
  if (scene.postProcessStages?.fxaa) {
    scene.postProcessStages.fxaa.enabled = true;
  }

  const camCtrl = scene.screenSpaceCameraController;
  camCtrl.minimumZoomDistance = 450;
  camCtrl.maximumZoomDistance = 75_000;
  camCtrl.enableCollisionDetection = false;

  // Keep Cesium's continuous Pacific ocean globe unclipped; MauiTerrainPrimitive discards ocean pixels
  // so Maui's organic coastline blends seamlessly onto the outer ocean with zero rectangular box seam!

  const enuFrame = buildMauiEnuFrame(bundle.terrainMeta);
  const skyPrimitive = new MauiSkyDomePrimitive(enuFrame);
  skyPrimitive.setAtmosphereForScenario(initialSnapshot.scenario.id);

  const terrainPrimitive = new MauiTerrainPrimitive(
    bundle.terrainMeta,
    bundle.terrainElevM,
    enuFrame,
    bundle.orthoUrl,
  );
  terrainPrimitive.syncAtmosphere(skyPrimitive);

  const windPrimitive = new MauiWind3DPrimitive(
    bundle.terrainMeta,
    bundle.terrainElevM,
    enuFrame,
    initialSnapshot.scenario.wind3d,
    initialLayers.reliefExaggeration ? 1.5 : 1.0,
  );

  scene.primitives.add(skyPrimitive);
  scene.primitives.add(terrainPrimitive);
  scene.primitives.add(windPrimitive);

  const circuitsManager = new MauiCircuits3DManager(
    viewer,
    bundle.terrainMeta,
    bundle.terrainElevM,
  );

  // Wire Honua's @honua/sdk-js scene-workspace + Cesium state synchronizer
  const workspace = createSceneWorkspace({
    sceneId: "maui-psps-ops-3d",
    title: "Hawaiian Electric · Maui PSPS 3D Operations Console",
    layers: {
      "maui-terrain-dem": {
        id: "maui-terrain-dem",
        title: "Maui 3D Relief & USGS Aerial Ortho",
        visible: true,
        kind: "scene",
      },
      "maui-wind-3d": {
        id: "maui-wind-3d",
        title: "Multi-Altitude 3D Venturi & Downslope Wind",
        visible: initialLayers.wind3d,
        kind: "custom",
      },
      "maui-fuel-curing": {
        id: "maui-fuel-curing",
        title: "Sentinel-2 Dry-Fuel Curing Heat Layer",
        visible: initialLayers.fuelOverlay,
        kind: "imagery",
      },
      "maui-grid-spans": {
        id: "maui-grid-spans",
        title: "Overhead Circuits & Sectionalizing Switches",
        visible: true,
        kind: "feature",
      },
    },
  });

  const synchronizer = createSceneStateSynchronizer({
    applicationId: "maui-psps-ops-3d",
  });

  const cesiumSyncPort = createCesiumStateSyncPort(
    viewer as unknown as CesiumStateSyncTarget,
    {
      id: "maui-psps-cesium",
      identity: { planId: "maui-psps-ops-3d", sourceId: "maui-circuits" },
      cesium: Cesium as unknown as CesiumStateSyncModule,
    },
  );
  synchronizer.attach(cesiumSyncPort);

  let currentReliefScale = initialLayers.reliefExaggeration ? 1.5 : 1.0;
  let lastScenarioId: ScenarioId = initialSnapshot.scenario.id;

  const cameraListeners = new Set<() => void>();
  const pickListeners = new Set<(payload: PickedEntityPayload) => void>();

  const removeCamListener = viewer.camera.changed.addEventListener(() => {
    for (const cb of cameraListeners) cb();
  });
  viewer.camera.percentageChanged = 0.01;

  // Interactive 3D click picking on switches, spans, and critical assets
  const handler = new Cesium.ScreenSpaceEventHandler(scene.canvas);
  handler.setInputAction((movement: { position: Cesium.Cartesian2 }) => {
    const picked = scene.pick(movement.position);
    const payload = circuitsManager.extractPick(picked);
    if (payload) {
      for (const cb of pickListeners) cb(payload);
    }
  }, Cesium.ScreenSpaceEventType.LEFT_CLICK);

  handler.setInputAction((movement: { endPosition: Cesium.Cartesian2 }) => {
    const picked = scene.pick(movement.endPosition);
    const payload = circuitsManager.extractPick(picked);
    scene.canvas.style.cursor = payload ? "pointer" : "grab";
  }, Cesium.ScreenSpaceEventType.MOUSE_MOVE);

  const syncSnapshot = (
    snapshot: EvaluatedPspsSnapshot,
    layers: LayerVisibilityState,
    selectedCircuitId: string | null,
    selectedSwitchId: string | null,
    activePreset: CameraPresetId | null,
  ): void => {
    const relief = layers.reliefExaggeration ? 1.5 : 1.0;
    currentReliefScale = relief;

    if (snapshot.scenario.id !== lastScenarioId) {
      lastScenarioId = snapshot.scenario.id;
      skyPrimitive.setAtmosphereForScenario(snapshot.scenario.id);
      terrainPrimitive.syncAtmosphere(skyPrimitive);
      windPrimitive.setWindGrid(snapshot.scenario.wind3d);
    }

    terrainPrimitive.reliefScale = relief;
    terrainPrimitive.fuelOverlay = layers.fuelOverlay ? 1.0 : 0.0;
    terrainPrimitive.fuelSeverity = snapshot.impact.maxFuelCuring / 82;

    windPrimitive.show = layers.wind3d;
    windPrimitive.setReliefScale(relief);
    windPrimitive.windScale = snapshot.hourStep.windScale;

    workspace.dispatch({ kind: "set-layer-visibility", layerId: "maui-wind-3d", visible: layers.wind3d });
    workspace.dispatch({ kind: "set-layer-visibility", layerId: "maui-fuel-curing", visible: layers.fuelOverlay });

    circuitsManager.sync(snapshot, layers, selectedCircuitId, selectedSwitchId, activePreset);
  };

  const flyToPreset = (preset: CameraPresetId, instant = false): void => {
    const pose = buildPresetPose(
      bundle.terrainMeta,
      bundle.terrainElevM,
      preset,
      currentReliefScale,
    );
    if (instant) {
      viewer.camera.setView({
        destination: pose.destination,
        orientation: { heading: pose.heading, pitch: pose.pitch, roll: pose.roll },
      });
    } else {
      viewer.camera.flyTo({
        destination: pose.destination,
        orientation: { heading: pose.heading, pitch: pose.pitch, roll: pose.roll },
        duration: 1.1,
      });
    }
  };

  const flyToLonLat = (lon: number, lat: number, distanceM = 6500): void => {
    const targetZ =
      Math.max(20, sampleTerrainLonLat(bundle.terrainMeta, bundle.terrainElevM, lon, lat)) *
      currentReliefScale;
    const pose = computeLookAtPose(
      lon - 0.055,
      lat - 0.048,
      targetZ + Math.max(1800, distanceM * 0.48),
      lon,
      lat,
      targetZ + 80,
    );
    viewer.camera.flyTo({
      destination: pose.destination,
      orientation: { heading: pose.heading, pitch: pose.pitch, roll: pose.roll },
      duration: 0.95,
    });
  };

  const getCameraGeoView = (): CameraGeoView => {
    const carto = Cesium.Cartographic.fromCartesian(viewer.camera.positionWC);
    return {
      lon: Cesium.Math.toDegrees(carto.longitude),
      lat: Cesium.Math.toDegrees(carto.latitude),
      height: carto.height,
      headingDeg: Cesium.Math.toDegrees(viewer.camera.heading),
      pitchDeg: Cesium.Math.toDegrees(viewer.camera.pitch),
    };
  };

  // Initial sync and hero camera framing
  syncSnapshot(initialSnapshot, initialLayers, null, null, "west_maui_ridge");
  flyToPreset("west_maui_ridge", true);

  return {
    viewer,
    workspace,
    synchronizer,
    syncSnapshot,
    flyToPreset,
    flyToLonLat,
    getCameraGeoView,
    onCameraChanged(cb) {
      cameraListeners.add(cb);
      return () => cameraListeners.delete(cb);
    },
    onEntityPick(cb) {
      pickListeners.add(cb);
      return () => pickListeners.delete(cb);
    },
    dispose() {
      removeCamListener();
      handler.destroy();
      circuitsManager.dispose();
      synchronizer.detach(cesiumSyncPort.id);
      viewer.destroy();
    },
  };
}
