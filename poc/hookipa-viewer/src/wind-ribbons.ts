import * as Cesium from "cesium";
import { sampleBathyUv } from "./data";
import type { HookipaEnuFrame } from "./reef-mesh";
import type { HookipaGridMeta, WindVectorSample } from "./types";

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

const RIBBON_VERTEX_SHADER = `
in vec3 a_position;
in vec2 a_ribbonUv; // x = along-stream [0..1], y = across-width [-1..1]
in vec2 a_meta;     // x = speedKt, y = phaseOffset [0..1]

out vec2 v_uv;
out float v_speedKt;
out float v_phase;
out float v_distToCam;

void main() {
  v_uv = a_ribbonUv;
  v_speedKt = a_meta.x;
  v_phase = a_meta.y;
  vec4 worldPos = czm_model * vec4(a_position, 1.0);
  v_distToCam = length(worldPos.xyz - czm_viewerPositionWC);
  gl_Position = czm_modelViewProjection * vec4(a_position, 1.0);
}
`;

const RIBBON_FRAGMENT_SHADER = `
uniform float u_time;
uniform float u_opacity;

in vec2 v_uv;
in float v_speedKt;
in float v_phase;
in float v_distToCam;

vec3 windSpeedColor(float kt) {
  vec3 cGlass   = vec3(0.42, 0.94, 0.90); // < 10 kt light glassy aqua
  vec3 cTrade   = vec3(0.96, 0.84, 0.48); // 12-18 kt brisk Maui trade gold
  vec3 cVenturi = vec3(1.00, 0.48, 0.36); // 24+ kt strong Venturi coral
  if (kt < 14.0) {
    return mix(cGlass, cTrade, smoothstep(6.0, 14.0, kt));
  }
  return mix(cTrade, cVenturi, smoothstep(14.0, 26.0, kt));
}

void main() {
  // Never photobomb the camera lens: smoothly fade out ribbons closer than 160 m
  float camFade = smoothstep(155.0, 290.0, v_distToCam) * (1.0 - smoothstep(1350.0, 2200.0, v_distToCam));
  if (camFade < 0.02) discard;

  // Animated traveling airflow pulse along each streamline
  float rate = 0.22 + clamp(v_speedKt / 28.0, 0.05, 1.1) * 0.38;
  float cycle = fract(v_uv.x * 1.4 - u_time * rate + v_phase);

  // Silky comet-like wind streak: crisp leading head, gentle trailing fade
  float head = smoothstep(0.0, 0.14, cycle);
  float tail = 1.0 - smoothstep(0.22, 0.82, cycle);
  float pulse = head * tail;

  // Feather endpoints & narrow Gaussian core across ribbon width
  float endFade = smoothstep(0.0, 0.20, v_uv.x) * smoothstep(1.0, 0.80, v_uv.x);
  float widthFade = exp(-v_uv.y * v_uv.y * 7.5);

  float baseTrace = 0.03 * endFade * widthFade;
  float glow = pulse * endFade * widthFade;
  float alpha = clamp((baseTrace + glow * 0.56) * u_opacity * camFade, 0.0, 0.54);
  if (alpha < 0.015) discard;

  vec3 col = windSpeedColor(v_speedKt);
  col = mix(col, vec3(1.0, 0.99, 0.96), smoothstep(0.45, 0.90, glow) * 0.50);

  out_FragColor = vec4(col, alpha);
}
`;

export class WindRibbonsPrimitive {
  public show = true;
  public opacity = 0.46;

  private readonly grid: HookipaGridMeta;
  private readonly bathy: Float32Array;
  private readonly frame: HookipaEnuFrame;

  private windKt = 16;
  private windDirFromDeg = 68;
  private vectors: readonly WindVectorSample[] = [];
  private needsRebuild = true;

  private drawCommand: unknown = null;
  private vertexArray: { destroy(): void } | null = null;
  private shaderProgram: { destroy(): void } | null = null;
  private startTimeMs = performance.now();
  private destroyed = false;

  constructor(grid: HookipaGridMeta, bathy: Float32Array, frame: HookipaEnuFrame) {
    this.grid = grid;
    this.bathy = bathy;
    this.frame = frame;
  }

  public updateWindField(
    windKt: number,
    windDirFromDeg: number,
    vectors?: readonly WindVectorSample[],
  ): void {
    this.windKt = Math.max(1, windKt);
    this.windDirFromDeg = windDirFromDeg;
    if (vectors && vectors.length > 0) {
      this.vectors = vectors;
    }
    this.needsRebuild = true;
  }

  private sampleLocalWind(u: number, v: number): { vx: number; vy: number; speedKt: number } {
    const towardRad = ((this.windDirFromDeg + 180) * Math.PI) / 180;
    let baseSpeed = this.windKt;
    let dirX = Math.sin(towardRad);
    let dirY = Math.cos(towardRad);

    if (this.vectors.length > 0) {
      let sumW = 0;
      let sumU = 0;
      let sumV = 0;
      const { nw, ne, se, sw } = this.grid.cornersWgs84;
      const topLon = nw.lon + (ne.lon - nw.lon) * u;
      const botLon = sw.lon + (se.lon - sw.lon) * u;
      const lon = topLon + (botLon - topLon) * v;
      const topLat = nw.lat + (ne.lat - nw.lat) * u;
      const botLat = sw.lat + (se.lat - sw.lat) * u;
      const lat = topLat + (botLat - topLat) * v;

      for (const s of this.vectors) {
        const d2 = (s.lon - lon) * (s.lon - lon) + (s.lat - lat) * (s.lat - lat) + 1e-6;
        const w = 1.0 / d2;
        sumW += w;
        sumU += w * s.uMs;
        sumV += w * s.vMs;
      }
      if (sumW > 0) {
        const avgU = sumU / sumW;
        const avgV = sumV / sumW;
        const mag = Math.hypot(avgU, avgV);
        if (mag > 0.2) {
          const wrfDirX = avgU / mag;
          const wrfDirY = avgV / mag;
          dirX = dirX * 0.72 + wrfDirX * 0.28;
          dirY = dirY * 0.72 + wrfDirY * 0.28;
          const norm = Math.hypot(dirX, dirY) || 1;
          dirX /= norm;
          dirY /= norm;
        }
      }
    }

    const venturiBoost = 0.88 + 0.24 * (1.0 - v) + 0.08 * Math.sin(u * Math.PI * 1.5);
    baseSpeed *= venturiBoost;

    // Gentle, silky headland airflow deflection
    const curl = 0.08 * Math.sin(u * 4.2 + v * 2.5);
    const rx = dirX * Math.cos(curl) - dirY * Math.sin(curl);
    const ry = dirX * Math.sin(curl) + dirY * Math.cos(curl);

    return { vx: rx, vy: ry, speedKt: baseSpeed };
  }

  private buildRibbonGeometry(): {
    positions: Float32Array;
    ribbonUvs: Float32Array;
    meta: Float32Array;
    indices: Uint32Array;
  } {
    const numRibbons = 36;
    const segs = 32;
    const vertsPerRibbon = (segs + 1) * 2;
    const totalVerts = numRibbons * vertsPerRibbon;
    const totalIndices = numRibbons * segs * 6;

    const positions = new Float32Array(totalVerts * 3);
    const ribbonUvs = new Float32Array(totalVerts * 2);
    const meta = new Float32Array(totalVerts * 2);
    const indices = new Uint32Array(totalIndices);

    const pNW = this.frame.gridHeightToEnu(0, 0, 0);
    const pNE = this.frame.gridHeightToEnu(this.grid.nx - 1, 0, 0);
    const pSW = this.frame.gridHeightToEnu(0, this.grid.ny - 1, 0);
    const vecX = Cesium.Cartesian3.subtract(pNE, pNW, new Cesium.Cartesian3());
    const vecY = Cesium.Cartesian3.subtract(pSW, pNW, new Cesium.Cartesian3());
    const lenX = Cesium.Cartesian3.magnitude(vecX) || 1600;
    const lenY = Cesium.Cartesian3.magnitude(vecY) || 1200;
    const axX = Cesium.Cartesian3.normalize(vecX, new Cesium.Cartesian3());
    const axY = Cesium.Cartesian3.normalize(vecY, new Cesium.Cartesian3());

    let vCursor = 0;
    let iCursor = 0;

    const cols = 9;
    const rows = 4;

    for (let r = 0; r < numRibbons; r++) {
      const col = r % cols;
      const row = Math.floor(r / cols);
      const jitterU = ((r * 37) % 100) / 100 - 0.5;
      const jitterV = ((r * 61) % 100) / 100 - 0.5;
      // Keep wind streamlines concentrated gracefully over the surf zone & headland bay (v in 0.14..0.72)
      const seedU = Math.max(0.06, Math.min(0.92, (col + 0.5) / cols + jitterU * 0.05));
      const seedV = Math.max(0.12, Math.min(0.72, 0.14 + ((row + 0.5) / rows) * 0.58 + jitterV * 0.05));

      let px = pNW.x + vecX.x * seedU + vecY.x * seedV;
      let py = pNW.y + vecX.y * seedU + vecY.y * seedV;

      // Sleek low-to-mid airflow layers (14..32 m above sea surface)
      const altLayer = 14 + (row % 3) * 7 + ((r * 7) % 6);
      const stepLenM = 12.5;
      const halfWidthM = 0.85 + (r % 2) * 0.25;
      const phase = ((r * 0.1931) % 1.0);

      const initWind = this.sampleLocalWind(seedU, seedV);
      px -= initWind.vx * stepLenM * segs * 0.5;
      py -= initWind.vy * stepLenM * segs * 0.5;

      const ribbonVertStart = vCursor;
      let smoothGroundZ = 0;

      for (let s = 0; s <= segs; s++) {
        const sFrac = s / segs;
        const relX = px - pNW.x;
        const relY = py - pNW.y;
        const u = Math.max(0, Math.min(1, (relX * axX.x + relY * axX.y) / lenX));
        const v = Math.max(0, Math.min(1, (relX * axY.x + relY * axY.y) / lenY));

        const rawGround = Math.max(0, sampleBathyUv(this.bathy, this.grid.nx, this.grid.ny, u, v));
        // Smooth orographic uplift so ribbons arc fluidly over the bluff without sharp kinks
        smoothGroundZ = s === 0 ? rawGround : smoothGroundZ * 0.78 + rawGround * 0.22;
        const pz = smoothGroundZ * 0.65 + altLayer + 2.2 * Math.sin(sFrac * Math.PI);

        const w = this.sampleLocalWind(u, v);
        const perpX = -w.vy * halfWidthM;
        const perpY = w.vx * halfWidthM;

        for (const side of [-1, 1]) {
          const p3 = vCursor * 3;
          positions[p3] = px + perpX * side;
          positions[p3 + 1] = py + perpY * side;
          positions[p3 + 2] = pz;

          const uv2 = vCursor * 2;
          ribbonUvs[uv2] = sFrac;
          ribbonUvs[uv2 + 1] = side;

          meta[uv2] = w.speedKt;
          meta[uv2 + 1] = phase;
          vCursor++;
        }

        px += w.vx * stepLenM;
        py += w.vy * stepLenM;
      }

      for (let s = 0; s < segs; s++) {
        const a = ribbonVertStart + s * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        indices[iCursor++] = a;
        indices[iCursor++] = c;
        indices[iCursor++] = b;
        indices[iCursor++] = b;
        indices[iCursor++] = c;
        indices[iCursor++] = d;
      }
    }

    return { positions, ribbonUvs, meta, indices };
  }

  private rebuild(context: unknown): void {
    const geom = this.buildRibbonGeometry();
    this.vertexArray?.destroy();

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
          componentsPerAttribute: 2,
          componentDatatype: Cesium.ComponentDatatype.FLOAT,
        },
      ],
      indexBuffer: idxBuf,
    });

    if (!this.shaderProgram) {
      this.shaderProgram = CesiumInternal.ShaderProgram.fromCache({
        context,
        vertexShaderSource: new CesiumInternal.ShaderSource({ sources: [RIBBON_VERTEX_SHADER] }),
        fragmentShaderSource: new CesiumInternal.ShaderSource({ sources: [RIBBON_FRAGMENT_SHADER] }),
        attributeLocations,
      });
    }

    const renderState = CesiumInternal.RenderState.fromCache({
      depthTest: { enabled: true },
      depthMask: false,
      blending: CesiumInternal.BlendingState.ALPHA_BLEND,
      cull: { enabled: false },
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
