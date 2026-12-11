import * as Cesium from "cesium";
import { sampleTerrainLonLat } from "./data";
import type {
  CameraPresetId,
  EvaluatedAsset,
  EvaluatedPspsSnapshot,
  EvaluatedSpan,
  LayerVisibilityState,
  MauiTerrainMeta,
  PoleVsGroundCallout,
  SectionalizingSwitch,
  SpanRiskState,
  SwitchState,
} from "./types";

export interface PickedEntityPayload {
  readonly kind: "switch" | "span" | "asset";
  readonly id: string;
  readonly circuitId?: string;
}

const STATE_HEX: Record<SpanRiskState, string> = {
  normal: "#10b981",
  watch: "#f59e0b",
  breach: "#ef4444",
  deenergized: "#94a3b8",
  patrol_cleared: "#22d3ee",
};

function renderSwitchCanvas(
  sw: SectionalizingSwitch,
  state: SwitchState,
  selected: boolean,
): HTMLCanvasElement {
  const dpr = 2;
  const w = 132;
  const h = 48;
  const canvas = document.createElement("canvas");
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  ctx.scale(dpr, dpr);

  const isOpen = state === "open";
  const accent = isOpen ? "#38bdf8" : "#f59e0b";
  const bg = selected ? "rgba(10, 26, 38, 0.96)" : "rgba(8, 16, 24, 0.88)";

  ctx.save();
  // Capsule body
  ctx.beginPath();
  ctx.roundRect(3, 3, w - 6, 30, 8);
  ctx.fillStyle = bg;
  ctx.fill();
  ctx.lineWidth = selected ? 2.1 : 1.3;
  ctx.strokeStyle = isOpen ? "rgba(56, 189, 248, 0.88)" : "rgba(245, 158, 11, 0.72)";
  ctx.stroke();

  // Breaker / Switch schematic icon (left side)
  const cx = 19;
  const cy = 18;
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.0;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(cx - 8, cy);
  ctx.lineTo(cx - 3, cy);
  if (isOpen) {
    // Open switch blade angled up
    ctx.moveTo(cx - 3, cy);
    ctx.lineTo(cx + 4, cy - 6);
  } else {
    // Closed switch bridge
    ctx.moveTo(cx - 3, cy);
    ctx.lineTo(cx + 4, cy);
  }
  ctx.moveTo(cx + 4, cy);
  ctx.lineTo(cx + 9, cy);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(cx - 3, cy, 2, 0, Math.PI * 2);
  ctx.arc(cx + 4, cy, 2, 0, Math.PI * 2);
  ctx.fillStyle = accent;
  ctx.fill();

  // Switch ID text
  ctx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#f1f5f9";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(sw.id, 33, 18);

  // State badge pill on right
  const badgeText = isOpen ? "OPEN" : "CLSD";
  ctx.font = "700 9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = isOpen ? "#7dd3fc" : "#fcd34d";
  ctx.textAlign = "right";
  ctx.fillText(badgeText, w - 10, 18);

  // Pointer stem & anchor node
  ctx.beginPath();
  ctx.moveTo(w / 2, 33);
  ctx.lineTo(w / 2, 43);
  ctx.strokeStyle = accent;
  ctx.lineWidth = 1.6;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(w / 2, 44, 3.2, 0, Math.PI * 2);
  ctx.fillStyle = accent;
  ctx.fill();
  ctx.restore();

  return canvas;
}

function renderAssetCanvas(asset: EvaluatedAsset): HTMLCanvasElement {
  const dpr = 2;
  const w = 154;
  const h = 42;
  const canvas = document.createElement("canvas");
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  ctx.scale(dpr, dpr);

  const online = asset.energized;
  const kindColor =
    asset.kind === "water_pump"
      ? online
        ? "#38bdf8"
        : "#ef4444"
      : asset.kind === "hospital"
        ? online
          ? "#34d399"
          : "#ef4444"
        : asset.kind === "substation"
          ? "#fbbf24"
          : "#a78bfa";

  ctx.save();
  ctx.beginPath();
  ctx.roundRect(2, 2, w - 4, 26, 7);
  ctx.fillStyle = online ? "rgba(8, 16, 26, 0.84)" : "rgba(42, 10, 14, 0.92)";
  ctx.fill();
  ctx.lineWidth = 1.25;
  ctx.strokeStyle = online ? "rgba(148, 197, 220, 0.42)" : "rgba(239, 68, 68, 0.85)";
  ctx.stroke();

  // Crisp vector glyph inside left circle
  const ix = 16;
  const iy = 15;
  ctx.beginPath();
  ctx.arc(ix, iy, 8.5, 0, Math.PI * 2);
  ctx.fillStyle = online ? "rgba(255,255,255,0.08)" : "rgba(239,68,68,0.22)";
  ctx.fill();

  ctx.strokeStyle = kindColor;
  ctx.fillStyle = kindColor;
  ctx.lineWidth = 1.6;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (asset.kind === "water_pump") {
    // Water droplet icon
    ctx.beginPath();
    ctx.moveTo(ix, iy - 5);
    ctx.quadraticCurveTo(ix + 4.5, iy + 0.5, ix, iy + 5);
    ctx.quadraticCurveTo(ix - 4.5, iy + 0.5, ix, iy - 5);
    ctx.fill();
  } else if (asset.kind === "hospital") {
    // Medical cross
    ctx.fillRect(ix - 1.6, iy - 4.5, 3.2, 9);
    ctx.fillRect(ix - 4.5, iy - 1.6, 9, 3.2);
  } else if (asset.kind === "substation") {
    // High-voltage bolt
    ctx.beginPath();
    ctx.moveTo(ix + 1, iy - 5);
    ctx.lineTo(ix - 3.5, iy + 0.5);
    ctx.lineTo(ix + 0.5, iy + 0.5);
    ctx.lineTo(ix - 1.5, iy + 5);
    ctx.lineTo(ix + 3.5, iy - 0.5);
    ctx.lineTo(ix - 0.3, iy - 0.5);
    ctx.closePath();
    ctx.fill();
  } else {
    // Shelter roof
    ctx.beginPath();
    ctx.moveTo(ix - 5, iy + 1);
    ctx.lineTo(ix, iy - 4.5);
    ctx.lineTo(ix + 5, iy + 1);
    ctx.moveTo(ix - 3.2, iy + 0.5);
    ctx.lineTo(ix - 3.2, iy + 4.5);
    ctx.lineTo(ix + 3.2, iy + 4.5);
    ctx.lineTo(ix + 3.2, iy + 0.5);
    ctx.stroke();
  }

  // Short readable label
  const shortLabel = asset.name
    .replace(/^Maui DWS\s+/i, "DWS ")
    .replace(/\s+Water Treatment.*$/i, " WTP")
    .replace(/\s+Medical Center$/i, " Hosp.")
    .replace(/\s+Center Shelter$/i, " Shelter")
    .replace(/\s+Complex Shelter$/i, " Shelter")
    .slice(0, 17);

  ctx.font = "600 10px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = "#f1f5f9";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(shortLabel, 29, 15);

  // Status dot on far right
  ctx.beginPath();
  ctx.arc(w - 11, 15, 3.2, 0, Math.PI * 2);
  ctx.fillStyle = online ? "#10b981" : "#ef4444";
  ctx.fill();

  // Stem down
  ctx.beginPath();
  ctx.moveTo(w / 2, 28);
  ctx.lineTo(w / 2, 38);
  ctx.strokeStyle = kindColor;
  ctx.lineWidth = 1.3;
  ctx.stroke();
  ctx.restore();

  return canvas;
}

function renderPoleCalloutCanvas(callout: PoleVsGroundCallout): HTMLCanvasElement {
  const dpr = 2;
  const w = 278;
  const h = 72;
  const canvas = document.createElement("canvas");
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  ctx.scale(dpr, dpr);

  const isBreach = callout.ridgeGustMph >= 45;
  const isWatch = !isBreach && callout.ridgeGustMph >= 35;
  const accent = isBreach ? "#ff4d4f" : isWatch ? "#f59e0b" : "#34d399";

  ctx.save();
  ctx.beginPath();
  ctx.roundRect(3, 3, w - 6, 52, 9);
  ctx.fillStyle = "rgba(8, 14, 24, 0.94)";
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = isBreach
    ? "rgba(255, 77, 79, 0.78)"
    : isWatch
      ? "rgba(245, 158, 11, 0.68)"
      : "rgba(52, 211, 153, 0.58)";
  ctx.stroke();

  // Top line: Ridge Pole elevation & gust
  ctx.beginPath();
  ctx.arc(16, 19, 4.2, 0, Math.PI * 2);
  ctx.fillStyle = accent;
  ctx.fill();

  ctx.font = "700 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = "#f8fafc";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(
    `${callout.title} (${callout.ridgeElevFt.toLocaleString()} ft)`,
    26,
    19,
  );

  ctx.font = "700 12px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = accent;
  ctx.textAlign = "right";
  ctx.fillText(`${callout.ridgeGustMph} mph`, w - 12, 19);

  // Subtle divider
  ctx.beginPath();
  ctx.moveTo(12, 31);
  ctx.lineTo(w - 12, 31);
  ctx.strokeStyle = "rgba(203, 224, 236, 0.14)";
  ctx.lineWidth = 1;
  ctx.stroke();

  // Bottom line: Coastal ground comparison + terrain speedup delta
  ctx.font = "500 10.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = "#cbd5e1";
  ctx.textAlign = "left";
  ctx.fillText(
    `${callout.coastalName} (${callout.coastalElevFt} ft): ${callout.coastalGustMph} mph`,
    14,
    43,
  );

  ctx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#fcd34d";
  ctx.textAlign = "right";
  ctx.fillText(`+${callout.speedupMph} mph speedup`, w - 12, 43);

  // Pointer stem & ground pin
  ctx.beginPath();
  ctx.moveTo(w / 2, 55);
  ctx.lineTo(w / 2, 67);
  ctx.strokeStyle = accent;
  ctx.lineWidth = 1.8;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(w / 2, 68, 3.6, 0, Math.PI * 2);
  ctx.fillStyle = accent;
  ctx.fill();
  ctx.restore();

  return canvas;
}

export class MauiCircuits3DManager {
  private readonly viewer: Cesium.Viewer;
  private readonly terrainMeta: MauiTerrainMeta;
  private readonly terrainElevM: Float32Array;
  private readonly dataSource: Cesium.CustomDataSource;

  private reliefScale = 1.5;
  private startTimeMs = performance.now();
  private lastSignature = "";
  private renderGen = 0;

  constructor(
    viewer: Cesium.Viewer,
    terrainMeta: MauiTerrainMeta,
    terrainElevM: Float32Array,
  ) {
    this.viewer = viewer;
    this.terrainMeta = terrainMeta;
    this.terrainElevM = terrainElevM;
    this.dataSource = new Cesium.CustomDataSource("maui-psps-circuits");
    void this.viewer.dataSources.add(this.dataSource);
  }

  private sampleHeight(lon: number, lat: number, aglM: number): number {
    const z = Math.max(0, sampleTerrainLonLat(this.terrainMeta, this.terrainElevM, lon, lat));
    return z * this.reliefScale + aglM;
  }

  public sync(
    snapshot: EvaluatedPspsSnapshot,
    layers: LayerVisibilityState,
    selectedCircuitId: string | null,
    selectedSwitchId: string | null,
    activePreset: CameraPresetId | null = null,
  ): void {
    const newRelief = layers.reliefExaggeration ? 1.5 : 1.0;
    this.reliefScale = newRelief;

    // Build cheap signature to avoid redundant entity rebuilds unless state changed
    const sig = [
      snapshot.scenario.id,
      snapshot.hourStep.hourOffset,
      newRelief,
      layers.criticalAssets ? 1 : 0,
      layers.poleCallouts ? 1 : 0,
      selectedCircuitId ?? "",
      selectedSwitchId ?? "",
      activePreset ?? "",
      snapshot.receipt.approvalStatus,
      snapshot.patrol.reenergizeAuthorized ? 1 : 0,
      Object.entries(snapshot.switchStates)
        .map(([k, v]) => `${k}:${v}`)
        .join(","),
      snapshot.patrol.segments.map((s) => s.status).join(","),
    ].join("|");

    if (sig === this.lastSignature) return;
    this.lastSignature = sig;
    this.renderGen += 1;
    const gen = this.renderGen;

    const entities = this.dataSource.entities;
    entities.suspendEvents();
    entities.removeAll();

    // 1. Overhead Circuit Spans + Elevated Ridge Pole Stanchions
    for (const span of snapshot.spans) {
      this.addSpanEntity(entities, span, span.circuitId === selectedCircuitId, gen);
    }

    // 2. Interactive 3D Sectionalizing Switches / Reclosers (focus on ridge sectionalizers to prevent coastal clutter)
    for (const sw of snapshot.scenario.switches) {
      const isHeadBreaker = sw.id.endsWith("-HEAD");
      if (isHeadBreaker) continue;
      const state = snapshot.switchStates[sw.id] ?? sw.defaultState;
      const selected = sw.id === selectedSwitchId || sw.circuitId === selectedCircuitId;
      const canvas = renderSwitchCanvas(sw, state, selected);
      const pos = Cesium.Cartesian3.fromDegrees(
        sw.lon,
        sw.lat,
        this.sampleHeight(sw.lon, sw.lat, 74),
      );

      entities.add({
        id: `switch:${sw.id}:${gen}`,
        position: pos,
        properties: {
          pspsKind: "switch",
          pspsId: sw.id,
          circuitId: sw.circuitId,
        },
        billboard: {
          image: canvas.toDataURL("image/png"),
          width: 118,
          height: 43,
          verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
          disableDepthTestDistance: 12_000,
          scaleByDistance: new Cesium.NearFarScalar(3_500, 0.96, 48_000, 0.56),
          distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 68_000),
        },
      });
    }

    // 3. Critical Assets (spatial de-cluttering: prioritize Water Pumps & Hospitals for labeled pills, render close neighbors as clean beacons!)
    if (layers.criticalAssets) {
      const priorityRank = (k: EvaluatedAsset["kind"]): number =>
        k === "water_pump" ? 0 : k === "hospital" ? 1 : k === "substation" ? 2 : 3;
      const sortedAssets = [...snapshot.assets].sort(
        (a, b) => priorityRank(a.kind) - priorityRank(b.kind),
      );
      const placedLabels: Array<{ lon: number; lat: number }> = [];

      for (const asset of sortedAssets) {
        const tooClose = placedLabels.some(
          (p) => Math.hypot(p.lon - asset.lon, p.lat - asset.lat) < 0.028,
        );
        const pos = Cesium.Cartesian3.fromDegrees(
          asset.lon,
          asset.lat,
          this.sampleHeight(asset.lon, asset.lat, 32),
        );

        if (!tooClose && (asset.kind === "water_pump" || asset.kind === "hospital")) {
          placedLabels.push({ lon: asset.lon, lat: asset.lat });
          const canvas = renderAssetCanvas(asset);
          entities.add({
            id: `asset:${asset.id}:${gen}`,
            position: pos,
            properties: {
              pspsKind: "asset",
              pspsId: asset.id,
              circuitId: asset.circuitId,
            },
            billboard: {
              image: canvas.toDataURL("image/png"),
              width: 132,
              height: 36,
              verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
              disableDepthTestDistance: 6_000,
              scaleByDistance: new Cesium.NearFarScalar(3_000, 0.96, 38_000, 0.50),
              distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 48_000),
            },
          });
        } else {
          // Clean color-coded beacon dot for nearby/secondary assets so zero labels ever stack!
          const dotColor = !asset.energized
            ? "#ef4444"
            : asset.kind === "water_pump"
              ? "#38bdf8"
              : asset.kind === "hospital"
                ? "#34d399"
                : asset.kind === "substation"
                  ? "#fbbf24"
                  : "#a78bfa";
          entities.add({
            id: `asset:${asset.id}:${gen}`,
            position: pos,
            properties: {
              pspsKind: "asset",
              pspsId: asset.id,
              circuitId: asset.circuitId,
            },
            point: {
              pixelSize: 8,
              color: Cesium.Color.fromCssColorString(dotColor),
              outlineColor: Cesium.Color.fromCssColorString("#06101b"),
              outlineWidth: 2,
              disableDepthTestDistance: 6_000,
            },
          });
        }
      }
    }

    // 4. Pole-vs-Ground Elevation Wind Callout Pins (scoped cleanly per preset so off-zone callouts never clip under side drawers!)
    if (layers.poleCallouts) {
      for (const callout of snapshot.callouts) {
        if (activePreset === "west_maui_ridge" && callout.zoneId !== "WM") continue;
        if (activePreset === "upcountry_kula" && callout.zoneId !== "UC") continue;
        const canvas = renderPoleCalloutCanvas(callout);
        const pos = Cesium.Cartesian3.fromDegrees(
          callout.ridgeLon,
          callout.ridgeLat,
          this.sampleHeight(callout.ridgeLon, callout.ridgeLat, 175),
        );

        entities.add({
          id: `callout:${callout.id}:${gen}`,
          position: pos,
          billboard: {
            image: canvas.toDataURL("image/png"),
            width: 264,
            height: 68,
            verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
            disableDepthTestDistance: Number.POSITIVE_INFINITY,
            scaleByDistance: new Cesium.NearFarScalar(4_000, 1.0, 58_000, 0.76),
          },
        });
      }
    }

    entities.resumeEvents();
  }

  private addSpanEntity(
    entities: Cesium.EntityCollection,
    span: EvaluatedSpan,
    isHighlighted: boolean,
    gen: number,
  ): void {
    // Subdivide each span cleanly so lines hug terrain curvature without clipping ridges
    const sampledPositions: Cesium.Cartesian3[] = [];
    const poleHeightM = span.isRidgeSpan ? 36 : 26;

    for (let i = 0; i < span.coords.length - 1; i++) {
      const p0 = span.coords[i];
      const p1 = span.coords[i + 1];
      const subSteps = 4;
      for (let s = 0; s < subSteps; s++) {
        if (i > 0 && s === 0) continue;
        const t = s / subSteps;
        const lon = p0[0] + (p1[0] - p0[0]) * t;
        const lat = p0[1] + (p1[1] - p0[1]) * t;
        sampledPositions.push(
          Cesium.Cartesian3.fromDegrees(lon, lat, this.sampleHeight(lon, lat, poleHeightM)),
        );
      }
    }
    const last = span.coords[span.coords.length - 1];
    sampledPositions.push(
      Cesium.Cartesian3.fromDegrees(last[0], last[1], this.sampleHeight(last[0], last[1], poleHeightM)),
    );

    const baseColor = Cesium.Color.fromCssColorString(STATE_HEX[span.state]);
    let material: Cesium.MaterialProperty;
    let width = isHighlighted ? 6.5 : span.voltageKv >= 69 ? 4.8 : 3.6;

    if (span.state === "breach") {
      // Pulsing Crimson PSPS Breach corridor!
      const startMs = this.startTimeMs;
      const pulsingColor = new Cesium.CallbackProperty(() => {
        const t = (performance.now() - startMs) * 0.0055;
        const pulse = 0.5 + 0.5 * Math.sin(t);
        return Cesium.Color.fromBytes(
          255,
          Math.round(45 + 65 * pulse),
          Math.round(45 + 45 * pulse),
          255,
        );
      }, false);
      material = new Cesium.PolylineGlowMaterialProperty({
        glowPower: 0.22,
        taperPower: 1.0,
        color: pulsingColor,
      });
      width = isHighlighted ? 8.5 : 6.6;
    } else if (span.state === "deenergized") {
      material = new Cesium.PolylineDashMaterialProperty({
        color: Cesium.Color.fromCssColorString("#cbd5e1"),
        gapColor: Cesium.Color.fromCssColorString("#0f172a").withAlpha(0.55),
        dashLength: 18,
      });
      width = isHighlighted ? 5.2 : 4.0;
    } else if (span.state === "patrol_cleared") {
      material = new Cesium.PolylineGlowMaterialProperty({
        glowPower: 0.20,
        color: Cesium.Color.fromCssColorString("#22d3ee"),
      });
      width = isHighlighted ? 7.0 : 5.4;
    } else {
      material = new Cesium.PolylineOutlineMaterialProperty({
        color: baseColor,
        outlineWidth: 1.4,
        outlineColor: Cesium.Color.fromCssColorString("#040b12").withAlpha(0.75),
      });
    }

    entities.add({
      id: `span:${span.id}:${gen}`,
      properties: {
        pspsKind: "span",
        pspsId: span.id,
        circuitId: span.circuitId,
      },
      polyline: {
        positions: sampledPositions,
        width,
        material,
        clampToGround: false,
      },
    });

    // Subtle vertical utility pole stanchions on exposed ridge spans so viewers see poles standing on the slopes!
    if (span.isRidgeSpan && span.coords.length >= 2) {
      const mid = span.coords[Math.floor(span.coords.length / 2)];
      const groundPos = Cesium.Cartesian3.fromDegrees(
        mid[0],
        mid[1],
        this.sampleHeight(mid[0], mid[1], -4),
      );
      const topPos = Cesium.Cartesian3.fromDegrees(
        mid[0],
        mid[1],
        this.sampleHeight(mid[0], mid[1], poleHeightM + 4),
      );
      entities.add({
        polyline: {
          positions: [groundPos, topPos],
          width: 2.2,
          material:
            span.state === "breach"
              ? Cesium.Color.fromCssColorString("#fca5a5").withAlpha(0.85)
              : Cesium.Color.fromCssColorString("#cbd5e1").withAlpha(0.7),
        },
      });
    }
  }

  public extractPick(picked: unknown): PickedEntityPayload | null {
    if (!picked || typeof picked !== "object") return null;
    const p = picked as { id?: Cesium.Entity };
    const entity = p.id;
    if (!entity || !entity.properties) return null;
    const now = Cesium.JulianDate.now();
    const kind = entity.properties.pspsKind?.getValue(now) as PickedEntityPayload["kind"] | undefined;
    const id = entity.properties.pspsId?.getValue(now) as string | undefined;
    const circuitId = entity.properties.circuitId?.getValue(now) as string | undefined;
    if (!kind || !id) return null;
    return { kind, id, circuitId };
  }

  public dispose(): void {
    this.viewer.dataSources.remove(this.dataSource, true);
  }
}
