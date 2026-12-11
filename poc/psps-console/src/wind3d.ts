import * as Cesium from "cesium";
import { sampleTerrainLonLat, sampleWind3D, terrainUvToLonLat } from "./data";
import type { MauiTerrainMeta, Wind3DGrid } from "./types";

/**
 * Shared local East-North-Up (ENU) coordinate frame anchored at central Maui.
 * Ensures sub-millimeter float32 precision for terrain mesh & 3D wind ribbons.
 */
export interface MauiEnuFrame {
  readonly originLon: number;
  readonly originLat: number;
  readonly originEcef: Cesium.Cartesian3;
  readonly modelMatrix: Cesium.Matrix4;
  readonly inverseModelMatrix: Cesium.Matrix4;
  readonly boundingSphere: Cesium.BoundingSphere;
  lonLatHeightToEnu(lon: number, lat: number, heightM: number, result?: Cesium.Cartesian3): Cesium.Cartesian3;
}

export function buildMauiEnuFrame(meta: MauiTerrainMeta): MauiEnuFrame {
  const [west, south, east, north] = meta.bbox;
  const originLon = (west + east) * 0.5;
  const originLat = (south + north) * 0.5;
  const originEcef = Cesium.Cartesian3.fromDegrees(originLon, originLat, 0.0);
  const modelMatrix = Cesium.Transforms.eastNorthUpToFixedFrame(originEcef);
  const inverseModelMatrix = Cesium.Matrix4.inverseTransformation(modelMatrix, new Cesium.Matrix4());
  // Radius covering entire Maui bounding box (~60 km) + Haleakala altitude
  const boundingSphere = new Cesium.BoundingSphere(originEcef, 46_000);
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

  return {
    originLon,
    originLat,
    originEcef,
    modelMatrix,
    inverseModelMatrix,
    boundingSphere,
    lonLatHeightToEnu,
  };
}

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
  RenderState: { fromCache(opts: Record<string, unknown>): unknown };
  Pass: { TRANSLUCENT: unknown };
  BlendingState: { ALPHA_BLEND: unknown };
};

const WIND_RIBBON_VS = `
in vec3 a_position;
in vec2 a_ribbonUv;  // x = along-stream [0..1], y = across-width [-1..1]
in vec3 a_meta;      // x = baseSpeedMph, y = phaseOffset [0..1], z = altitudeTier [0..2]

out vec2 v_uv;
out float v_baseSpeedMph;
out float v_phase;
out float v_tier;
out float v_distToCam;

void main() {
  v_uv = a_ribbonUv;
  v_baseSpeedMph = a_meta.x;
  v_phase = a_meta.y;
  v_tier = a_meta.z;
  vec4 worldPos = czm_model * vec4(a_position, 1.0);
  v_distToCam = length(worldPos.xyz - czm_viewerPositionWC);
  gl_Position = czm_modelViewProjection * vec4(a_position, 1.0);
}
`;

const WIND_RIBBON_FS = `
uniform float u_time;
uniform float u_opacity;
uniform float u_windScale;

in vec2 v_uv;
in float v_baseSpeedMph;
in float v_phase;
in float v_tier;
in float v_distToCam;

vec3 pspsWindColor(float mph) {
  vec3 cOcean   = vec3(0.24, 0.84, 0.98); // < 26 mph cool Pacific cyan
  vec3 cTrade   = vec3(0.98, 0.82, 0.32); // 32-42 mph brisk gold
  vec3 cAmber   = vec3(1.00, 0.52, 0.16); // 45-52 mph PSPS threshold amber-orange
  vec3 cBreach  = vec3(1.00, 0.22, 0.24); // 56+ mph extreme downslope ridge jet crimson
  if (mph < 32.0) {
    return mix(cOcean, cTrade, smoothstep(18.0, 32.0, mph));
  }
  if (mph < 45.0) {
    return mix(cTrade, cAmber, smoothstep(32.0, 45.0, mph));
  }
  return mix(cAmber, cBreach, smoothstep(45.0, 58.0, mph));
}

void main() {
  // Smooth distance fade: keep immediate foreground ocean crystal clear (no ribbons stabbing bottom frame!)
  // while remaining vivid across the full Maui Island Venturi overview (up to 75 km)
  float camFade = smoothstep(3200.0, 6400.0, v_distToCam) * (1.0 - smoothstep(68000.0, 110000.0, v_distToCam));
  if (camFade < 0.02) discard;

  float liveMph = clamp(v_baseSpeedMph * u_windScale, 6.0, 82.0);
  // Silky aerodynamic streamlines with long luminous comet wakes (never dotted rails!)
  float rate = 0.18 + clamp(liveMph / 58.0, 0.12, 1.35) * 0.42;
  float cycle = fract(v_uv.x * 1.15 - u_time * rate + v_phase);

  float head = smoothstep(0.0, 0.12, cycle);
  float tail = 1.0 - smoothstep(0.22, 0.96, cycle);
  float pulse = head * tail;

  float endFade = smoothstep(0.0, 0.18, v_uv.x) * smoothstep(1.0, 0.82, v_uv.x);
  float widthFade = exp(-v_uv.y * v_uv.y * 4.2);

  float tierWeight = v_tier < 0.5 ? 1.0 : (v_tier < 1.5 ? 0.90 : 0.72);
  float speedEmphasis = mix(0.62, 1.18, smoothstep(26.0, 50.0, liveMph));

  float trace = 0.22 * endFade * widthFade;
  float streak = pulse * endFade * widthFade;
  float alpha = clamp((trace + streak * 0.82) * u_opacity * camFade * tierWeight * speedEmphasis, 0.0, 0.92);
  if (alpha < 0.02) discard;

  vec3 col = pspsWindColor(liveMph);
  col = mix(col, vec3(1.0, 0.97, 0.90), smoothstep(0.40, 0.90, streak) * 0.52);

  out_FragColor = vec4(col, alpha);
}
`;

export class MauiWind3DPrimitive {
  public show = true;
  public opacity = 0.84;
  public windScale = 1.0;

  private readonly terrainMeta: MauiTerrainMeta;
  private readonly terrainElevM: Float32Array;
  private readonly frame: MauiEnuFrame;
  private windGrid: Wind3DGrid;
  private reliefScale = 1.5;

  private needsRebuild = true;
  private drawCommand: unknown = null;
  private vertexArray: { destroy(): void } | null = null;
  private shaderProgram: { destroy(): void } | null = null;
  private startTimeMs = performance.now();
  private destroyed = false;

  constructor(
    terrainMeta: MauiTerrainMeta,
    terrainElevM: Float32Array,
    frame: MauiEnuFrame,
    windGrid: Wind3DGrid,
    reliefScale = 1.5,
  ) {
    this.terrainMeta = terrainMeta;
    this.terrainElevM = terrainElevM;
    this.frame = frame;
    this.windGrid = windGrid;
    this.reliefScale = reliefScale;
  }

  public setWindGrid(windGrid: Wind3DGrid): void {
    this.windGrid = windGrid;
    this.needsRebuild = true;
  }

  public setReliefScale(scale: number): void {
    if (Math.abs(this.reliefScale - scale) < 0.01) return;
    this.reliefScale = scale;
    this.needsRebuild = true;
  }

  private buildStreamlineGeometry(): {
    positions: Float32Array;
    ribbonUvs: Float32Array;
    meta: Float32Array;
    indices: Uint32Array;
  } {
    // Carefully curated seed distribution covering:
    // 1) West Maui leeward downslope ridges (Lahaina / Launiupoko / Olowalu / Honokowai)
    // 2) Central Maui Venturi jet funneling Kahului -> Waikapu -> Maalaea -> Kihei
    // 3) Upcountry Haleakala flanks (Olinda / Kula / Pukalani)
    // 4) Island-wide ocean approach ribbons so trade-to-ridge speedup is immediately visible!
    interface SeedSpec {
      u: number;
      v: number;
      tier: number; // 0 = 40m pole elevation, 1 = 150m mid-ridge, 2 = 340m upper Venturi
      phase: number;
      halfWidthM: number;
    }

    const seeds: SeedSpec[] = [];
    let seedIdx = 0;
    const nextPhase = (): number => {
      seedIdx++;
      return ((seedIdx * 0.6180339887) % 1 + 1) % 1;
    };
    // Deterministic Halton-like jitter so streamlines look organic rather than grid-aligned
    const jitter = (n: number, amp: number): number =>
      ((((Math.sin(n * 12.9898 + 78.233) * 43758.5453) % 1) + 1) % 1 - 0.5) * 2.0 * amp;

    // Tier 0 & 1 West Maui leeward ridges & Lahaina coast (skip immediate far-SW ocean so ribbons sweep gracefully over terrain!)
    for (let i = 0; i < 30; i++) {
      const u = 0.10 + ((i * 0.381966) % 1) * 0.28 + jitter(i + 1, 0.016);
      const v = 0.18 + (i / 29) * 0.44 + jitter(i + 101, 0.018);
      seeds.push({
        u: Math.max(0.08, Math.min(0.40, u)),
        v: Math.max(0.14, Math.min(0.66, v)),
        tier: i % 3 === 0 ? 1 : 0,
        phase: nextPhase(),
        halfWidthM: i % 3 === 0 ? 145 : 112,
      });
    }

    // Tier 0, 1, 2 Central Maui Venturi jet funneling Kahului -> Waikapu -> Maalaea -> Kihei (bold & luminous in Venturi overview!)
    for (let i = 0; i < 38; i++) {
      const u = 0.36 + ((i * 0.618034) % 1) * 0.28 + jitter(i + 201, 0.018);
      const v = 0.16 + (i / 37) * 0.62 + jitter(i + 301, 0.018);
      seeds.push({
        u: Math.max(0.34, Math.min(0.66, u)),
        v: Math.max(0.14, Math.min(0.80, v)),
        tier: i % 3 === 0 ? 2 : i % 2 === 0 ? 1 : 0,
        phase: nextPhase(),
        halfWidthM: i % 3 === 0 ? 185 : 148,
      });
    }

    // Tier 0 & 1 Upcountry Haleakala slopes (Olinda / Kula / Pukalani)
    for (let i = 0; i < 26; i++) {
      const u = 0.62 + ((i * 0.414213) % 1) * 0.28 + jitter(i + 401, 0.018);
      const v = 0.26 + (i / 25) * 0.54 + jitter(i + 501, 0.018);
      seeds.push({
        u: Math.max(0.60, Math.min(0.92, u)),
        v: Math.max(0.20, Math.min(0.82, v)),
        tier: i % 3 === 0 ? 1 : 0,
        phase: nextPhase(),
        halfWidthM: i % 3 === 0 ? 158 : 126,
      });
    }

    const segs = 28;
    const vertsPerRibbon = (segs + 1) * 2;
    const totalVerts = seeds.length * vertsPerRibbon;
    const totalIndices = seeds.length * segs * 6;

    const positions = new Float32Array(totalVerts * 3);
    const ribbonUvs = new Float32Array(totalVerts * 2);
    const meta = new Float32Array(totalVerts * 3);
    const indices = new Uint32Array(totalIndices);

    const [west, south, east, north] = this.terrainMeta.bbox;
    const aglTiers = [42, 165, 360];
    const scratchPt = new Cesium.Cartesian3();
    let vWrite = 0;
    let iWrite = 0;

    for (const seed of seeds) {
      const start = terrainUvToLonLat(this.terrainMeta, seed.u, seed.v);
      const levelIdx = Math.min(this.windGrid.levelsAglM.length - 1, seed.tier);
      const aglM = aglTiers[seed.tier] ?? 120;

      // Integrate streamline forward & backward slightly so seeds sit near ribbon centers
      const ptsEnu: Cesium.Cartesian3[] = [];
      const speeds: number[] = [];

      // Walk backward 6 steps to find upstream tail
      let lon = start.lon;
      let lat = start.lat;
      const stepDeg = 0.0046;
      for (let b = 0; b < 6; b++) {
        const w = sampleWind3D(this.windGrid, lon, lat, levelIdx);
        const mag = Math.hypot(w.uMph, w.vMph) || 1;
        lon -= (w.uMph / mag) * stepDeg;
        lat -= (w.vMph / mag) * stepDeg;
        lon = Math.max(west + 0.005, Math.min(east - 0.005, lon));
        lat = Math.max(south + 0.005, Math.min(north - 0.005, lat));
      }

      // Walk forward segs+1 points with terrain-hugging Venturi & ridge-speedup visual contrast
      for (let s = 0; s <= segs; s++) {
        const w = sampleWind3D(this.windGrid, lon, lat, levelIdx);
        const groundM = Math.max(0, sampleTerrainLonLat(this.terrainMeta, this.terrainElevM, lon, lat));
        const elevM = groundM * this.reliefScale + aglM;
        const pEnu = this.frame.lonLatHeightToEnu(lon, lat, elevM, new Cesium.Cartesian3());
        ptsEnu.push(pEnu);

        // Calibrate visual ribbon speed so ocean/coastal trades read cool cyan (22-30 mph),
        // Central Maui Venturi reads luminous gold (36-46 mph), and elevated ridges blaze crimson (52-68 mph)!
        const rawSpd = w.speedMph;
        const isOcean = groundM < 3.0;
        const isVenturi = lon > -156.54 && lon < -156.40 && lat > 20.76 && lat < 20.91;
        let visualMph: number;
        if (isOcean) {
          visualMph = Math.min(31, rawSpd * 0.44);
        } else if (groundM < 110 && !isVenturi) {
          // Sheltered coastal towns (Lahaina / Kihei sea level) stay visibly calmer than ridge crests!
          visualMph = Math.min(36, rawSpd * 0.52);
        } else if (isVenturi) {
          visualMph = Math.min(54, Math.max(34, rawSpd * 0.66));
        } else {
          // Elevated ridge & downslope pole corridors: preserve full 45-68 mph crimson jet intensity
          const elevBoost = Math.min(1.0, (groundM - 100) / 550);
          visualMph = Math.min(72, rawSpd * (0.58 + 0.34 * elevBoost));
        }
        speeds.push(visualMph);

        const mag = Math.hypot(w.uMph, w.vMph) || 1;
        // Smooth orographic curvature around West Maui Mountains & Haleakala flanks (organic Venturi bend!)
        const isCentralVenturi = lon > -156.55 && lon < -156.38;
        const venturiCurve = isCentralVenturi ? 0.22 * Math.sin((lat - 20.76) * 24.0) : 0.0;
        const curl = 0.14 * Math.sin(lon * 38.0 + lat * 36.0) + venturiCurve;
        const ux = (w.uMph / mag) * Math.cos(curl) - (w.vMph / mag) * Math.sin(curl);
        const vy = (w.uMph / mag) * Math.sin(curl) + (w.vMph / mag) * Math.cos(curl);
        lon += ux * stepDeg;
        lat += vy * stepDeg;
        lon = Math.max(west + 0.004, Math.min(east - 0.004, lon));
        lat = Math.max(south + 0.004, Math.min(north - 0.004, lat));
      }

      const baseVert = vWrite;
      for (let s = 0; s <= segs; s++) {
        const curr = ptsEnu[s];
        const prev = ptsEnu[Math.max(0, s - 1)];
        const next = ptsEnu[Math.min(segs, s + 1)];
        const tx = next.x - prev.x;
        const ty = next.y - prev.y;
        const tLen = Math.hypot(tx, ty) || 1;
        // Horizontal perpendicular normal in ENU XY plane + slight vertical tilt so ribbons read well from low & high angles!
        const nx = -ty / tLen;
        const ny = tx / tLen;
        const hw = seed.halfWidthM;
        const uAlong = s / segs;
        const spd = speeds[s];

        // Left vertex (-1)
        scratchPt.x = curr.x - nx * hw;
        scratchPt.y = curr.y - ny * hw;
        scratchPt.z = curr.z - hw * 0.14;
        positions[vWrite * 3] = scratchPt.x;
        positions[vWrite * 3 + 1] = scratchPt.y;
        positions[vWrite * 3 + 2] = scratchPt.z;
        ribbonUvs[vWrite * 2] = uAlong;
        ribbonUvs[vWrite * 2 + 1] = -1.0;
        meta[vWrite * 3] = spd;
        meta[vWrite * 3 + 1] = seed.phase;
        meta[vWrite * 3 + 2] = seed.tier;
        vWrite++;

        // Right vertex (+1)
        scratchPt.x = curr.x + nx * hw;
        scratchPt.y = curr.y + ny * hw;
        scratchPt.z = curr.z + hw * 0.14;
        positions[vWrite * 3] = scratchPt.x;
        positions[vWrite * 3 + 1] = scratchPt.y;
        positions[vWrite * 3 + 2] = scratchPt.z;
        ribbonUvs[vWrite * 2] = uAlong;
        ribbonUvs[vWrite * 2 + 1] = 1.0;
        meta[vWrite * 3] = spd;
        meta[vWrite * 3 + 1] = seed.phase;
        meta[vWrite * 3 + 2] = seed.tier;
        vWrite++;
      }

      for (let s = 0; s < segs; s++) {
        const a = baseVert + s * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        indices[iWrite++] = a;
        indices[iWrite++] = b;
        indices[iWrite++] = c;
        indices[iWrite++] = b;
        indices[iWrite++] = d;
        indices[iWrite++] = c;
      }
    }

    return { positions, ribbonUvs, meta, indices };
  }

  private rebuild(context: unknown): void {
    this.vertexArray?.destroy();
    this.vertexArray = null;

    const geom = this.buildStreamlineGeometry();
    const posBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.positions,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const uvBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.ribbonUvs,
      usage: CesiumInternal.BufferUsage.STATIC_DRAW,
    });
    const metaBuf = CesiumInternal.Buffer.createVertexBuffer({
      context,
      typedArray: geom.meta,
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
      a_ribbonUv: 1,
      a_meta: 2,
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
          index: attributeLocations.a_ribbonUv,
          vertexBuffer: uvBuf,
          componentsPerAttribute: 2,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
        {
          index: attributeLocations.a_meta,
          vertexBuffer: metaBuf,
          componentsPerAttribute: 3,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
      ],
      indexBuffer: idxBuf,
    });

    if (!this.shaderProgram) {
      this.shaderProgram = CesiumInternal.ShaderProgram.fromCache({
        context,
        vertexShaderSource: new CesiumInternal.ShaderSource({ sources: [WIND_RIBBON_VS] }),
        fragmentShaderSource: new CesiumInternal.ShaderSource({ sources: [WIND_RIBBON_FS] }),
        attributeLocations,
      });
    }

    const renderState = CesiumInternal.RenderState.fromCache({
      depthTest: { enabled: true },
      depthMask: false,
      cull: { enabled: false },
      blending: CesiumInternal.BlendingState.ALPHA_BLEND,
    });

    const self = this;
    this.drawCommand = new CesiumInternal.DrawCommand({
      vertexArray: this.vertexArray,
      primitiveType: Cesium.PrimitiveType.TRIANGLES,
      renderState,
      shaderProgram: this.shaderProgram,
      uniformMap: {
        u_time: () => (performance.now() - self.startTimeMs) * 0.001,
        u_opacity: () => self.opacity,
        u_windScale: () => self.windScale,
      },
      modelMatrix: this.frame.modelMatrix,
      boundingVolume: this.frame.boundingSphere,
      pass: CesiumInternal.Pass.TRANSLUCENT,
      owner: this,
    });

    this.needsRebuild = false;
  }

  public update(frameState: { context: unknown; commandList: unknown[] }): void {
    if (!this.show || this.destroyed) return;
    if (this.needsRebuild || !this.drawCommand) {
      this.rebuild(frameState.context);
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
