import * as maplibregl from "maplibre-gl";
import {
  createMapLibreStateSyncPort,
  type SceneStateSyncRendererPort,
} from "@honua/sdk-js/scene-workspace";
import type { PspsScene3DController } from "./scene3d";
import type { CameraGeoView, EvaluatedPspsSnapshot, PspsBundle } from "./types";

export interface MauiMinimapController {
  updateSnapshot(snapshot: EvaluatedPspsSnapshot): void;
  setCollapsed(collapsed: boolean): void;
  isCollapsed(): boolean;
  dispose(): void;
}

function chevronSvg(collapsed: boolean): string {
  const path = collapsed ? "M4 10l4-4 4 4" : "M4 6l4 4 4-4";
  return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`;
}

function destinationPoint(
  lonDeg: number,
  latDeg: number,
  bearingDeg: number,
  distanceM: number,
): [number, number] {
  const rad = (bearingDeg * Math.PI) / 180;
  const latRad = (latDeg * Math.PI) / 180;
  const dLat = (distanceM * Math.cos(rad)) / 111_320;
  const dLon = (distanceM * Math.sin(rad)) / (111_320 * Math.max(0.2, Math.cos(latRad)));
  return [lonDeg + dLon, latDeg + dLat];
}

function buildFrustumGeoJson(view: CameraGeoView): GeoJSON.FeatureCollection {
  const coneLenM = Math.max(4_500, Math.min(22_000, view.height * 1.45));
  const halfFovDeg = 28;
  const leftTip = destinationPoint(view.lon, view.lat, view.headingDeg - halfFovDeg, coneLenM);
  const centerTip = destinationPoint(view.lon, view.lat, view.headingDeg, coneLenM * 1.05);
  const rightTip = destinationPoint(view.lon, view.lat, view.headingDeg + halfFovDeg, coneLenM);

  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: { kind: "cone" },
        geometry: {
          type: "Polygon",
          coordinates: [[[view.lon, view.lat], leftTip, centerTip, rightTip, [view.lon, view.lat]]],
        },
      },
      {
        type: "Feature",
        properties: { kind: "origin" },
        geometry: {
          type: "Point",
          coordinates: [view.lon, view.lat],
        },
      },
    ],
  };
}

function buildSpansGeoJson(snapshot: EvaluatedPspsSnapshot): GeoJSON.FeatureCollection {
  return {
    type: "FeatureCollection",
    features: snapshot.spans.map((span) => ({
      type: "Feature",
      properties: {
        id: span.id,
        circuitId: span.circuitId,
        state: span.state,
      },
      geometry: {
        type: "LineString",
        coordinates: span.coords.map((pt) => [pt[0], pt[1]]),
      },
    })),
  };
}

function buildSwitchesGeoJson(snapshot: EvaluatedPspsSnapshot): GeoJSON.FeatureCollection {
  return {
    type: "FeatureCollection",
    features: snapshot.scenario.switches.map((sw) => ({
      type: "Feature",
      properties: {
        id: sw.id,
        open: snapshot.switchStates[sw.id] === "open" ? 1 : 0,
      },
      geometry: {
        type: "Point",
        coordinates: [sw.lon, sw.lat],
      },
    })),
  };
}

export function mountMauiMinimap(
  container: HTMLElement,
  scene3d: PspsScene3DController,
  bundle: PspsBundle,
  initialSnapshot: EvaluatedPspsSnapshot,
): MauiMinimapController {
  let collapsed = false;
  let styleReady = false;
  let currentSnapshot = initialSnapshot;
  let frustumRaf = 0;

  container.innerHTML = "";

  const shell = document.createElement("section");
  shell.className = "psps-glass psps-minimap-shell";
  shell.setAttribute("aria-label", "2D Synchronized Maui Circuit Minimap");

  const header = document.createElement("div");
  header.className = "psps-minimap-header";

  const title = document.createElement("span");
  title.className = "psps-minimap-title";
  title.innerHTML = `<span class="psps-live-dot" aria-hidden="true"></span><span>2D Sync · Maui Grid</span>`;

  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.className = "psps-icon-btn";
  toggleBtn.title = "Collapse 2D minimap";
  toggleBtn.setAttribute("aria-label", "Collapse 2D minimap");
  toggleBtn.setAttribute("aria-expanded", "true");
  toggleBtn.innerHTML = chevronSvg(false);

  header.append(title, toggleBtn);

  const body = document.createElement("div");
  body.className = "psps-minimap-body";

  const mapDiv = document.createElement("div");
  mapDiv.className = "psps-minimap-canvas";

  const hint = document.createElement("div");
  hint.className = "psps-minimap-hint";
  hint.textContent = "Click Maui to fly 3D";

  body.append(mapDiv, hint);
  shell.append(header, body);
  container.append(shell);

  const [west, south, east, north] = bundle.terrainMeta.bbox;
  const centerLon = (west + east) * 0.5;
  const centerLat = (south + north) * 0.5;

  const map = new maplibregl.Map({
    container: mapDiv,
    center: [centerLon, centerLat],
    zoom: 8.45,
    minZoom: 8.2,
    maxZoom: 8.8,
    maxBounds: [
      [west - 0.03, south - 0.03],
      [east + 0.03, north + 0.03],
    ],
    maxPitch: 0,
    pitchWithRotate: false,
    dragRotate: false,
    dragPan: false,
    scrollZoom: false,
    doubleClickZoom: false,
    attributionControl: false,
    style: {
      version: 8,
      sources: {},
      layers: [
        {
          id: "bg-ocean",
          type: "background",
          paint: { "background-color": "#071b2e" },
        },
      ],
    },
  });

  // Wire Honua's @honua/sdk-js MapLibre <-> Cesium state sync port
  let mapSyncPort: SceneStateSyncRendererPort | null = null;
  try {
    mapSyncPort = createMapLibreStateSyncPort(
      map as unknown as Parameters<typeof createMapLibreStateSyncPort>[0],
      {
        id: "maui-psps-maplibre-minimap",
        identity: { sourceId: "maui-circuits" },
        geometry: { viewportHeightPixels: 140, tileSizePixels: 512 },
      },
    );
    scene3d.synchronizer.attach(mapSyncPort);
  } catch {
    mapSyncPort = null;
  }

  // Keep Maui island overview framed cleanly (never drifting onto blank offshore ocean)
  const pinMauiOverview = (): void => {
    const c = map.getCenter();
    if (
      Math.abs(c.lng - centerLon) > 0.02 ||
      Math.abs(c.lat - centerLat) > 0.02 ||
      Math.abs(map.getZoom() - 8.45) > 0.15
    ) {
      map.jumpTo({ center: [centerLon, centerLat], zoom: 8.45, bearing: 0, pitch: 0 });
    }
  };
  map.on("moveend", pinMauiOverview);

  function refreshData(): void {
    if (!styleReady) return;
    const spanSrc = map.getSource("psps-spans") as maplibregl.GeoJSONSource | undefined;
    spanSrc?.setData(buildSpansGeoJson(currentSnapshot));
    const swSrc = map.getSource("psps-switches") as maplibregl.GeoJSONSource | undefined;
    swSrc?.setData(buildSwitchesGeoJson(currentSnapshot));
  }

  function refreshFrustumNow(): void {
    if (!styleReady) return;
    const src = map.getSource("psps-frustum") as maplibregl.GeoJSONSource | undefined;
    if (!src) return;
    try {
      src.setData(buildFrustumGeoJson(scene3d.getCameraGeoView()));
    } catch {
      // Ignore during teardown
    }
  }

  function scheduleFrustumUpdate(): void {
    if (frustumRaf) return;
    frustumRaf = requestAnimationFrame(() => {
      frustumRaf = 0;
      refreshFrustumNow();
    });
  }

  map.on("load", () => {
    styleReady = true;

    // Local pixel-aligned Maui USGS+EOX aerial image so 2D minimap is always sharp & offline-proof
    map.addSource("maui-ortho-local", {
      type: "image",
      url: bundle.orthoUrl,
      coordinates: [
        [west, north],
        [east, north],
        [east, south],
        [west, south],
      ],
    });
    map.addLayer({
      id: "maui-ortho-local-layer",
      type: "raster",
      source: "maui-ortho-local",
      paint: {
        "raster-opacity": 0.92,
        "raster-contrast": 0.14,
      },
    });

    map.addSource("psps-frustum", {
      type: "geojson",
      data: buildFrustumGeoJson(scene3d.getCameraGeoView()),
    });
    map.addLayer({
      id: "psps-frustum-fill",
      type: "fill",
      source: "psps-frustum",
      filter: ["==", ["get", "kind"], "cone"],
      paint: {
        "fill-color": "#38bdf8",
        "fill-opacity": 0.22,
      },
    });
    map.addLayer({
      id: "psps-frustum-line",
      type: "line",
      source: "psps-frustum",
      filter: ["==", ["get", "kind"], "cone"],
      paint: {
        "line-color": "#38bdf8",
        "line-width": 1.2,
        "line-opacity": 0.72,
      },
    });

    map.addSource("psps-spans", {
      type: "geojson",
      data: buildSpansGeoJson(currentSnapshot),
    });
    map.addLayer({
      id: "psps-spans-line",
      type: "line",
      source: "psps-spans",
      paint: {
        "line-width": 2.4,
        "line-color": [
          "match",
          ["get", "state"],
          "breach",
          "#ef4444",
          "watch",
          "#f59e0b",
          "deenergized",
          "#94a3b8",
          "patrol_cleared",
          "#22d3ee",
          "#10b981",
        ],
      },
    });

    map.addSource("psps-switches", {
      type: "geojson",
      data: buildSwitchesGeoJson(currentSnapshot),
    });
    map.addLayer({
      id: "psps-switches-dot",
      type: "circle",
      source: "psps-switches",
      paint: {
        "circle-radius": 3.5,
        "circle-color": ["case", ["==", ["get", "open"], 1], "#38bdf8", "#f59e0b"],
        "circle-stroke-width": 1.2,
        "circle-stroke-color": "#06111c",
      },
    });

    map.addLayer({
      id: "psps-frustum-origin",
      type: "circle",
      source: "psps-frustum",
      filter: ["==", ["get", "kind"], "origin"],
      paint: {
        "circle-radius": 4,
        "circle-color": "#f8fafc",
        "circle-stroke-width": 1.6,
        "circle-stroke-color": "#38bdf8",
      },
    });
  });

  map.on("click", (ev) => {
    scene3d.flyToLonLat(ev.lngLat.lng, ev.lngLat.lat, 6200);
  });

  const removeCamSub = scene3d.onCameraChanged(() => {
    scheduleFrustumUpdate();
  });

  const setCollapsed = (next: boolean): void => {
    collapsed = next;
    shell.classList.toggle("is-collapsed", collapsed);
    toggleBtn.setAttribute("aria-expanded", String(!collapsed));
    toggleBtn.title = collapsed ? "Expand 2D minimap" : "Collapse 2D minimap";
    toggleBtn.setAttribute("aria-label", toggleBtn.title);
    toggleBtn.innerHTML = chevronSvg(collapsed);
    if (!collapsed) {
      requestAnimationFrame(() => map.resize());
    }
  };

  toggleBtn.addEventListener("click", () => setCollapsed(!collapsed));

  return {
    updateSnapshot(snapshot: EvaluatedPspsSnapshot) {
      currentSnapshot = snapshot;
      refreshData();
      scheduleFrustumUpdate();
    },
    setCollapsed,
    isCollapsed: () => collapsed,
    dispose() {
      if (frustumRaf) cancelAnimationFrame(frustumRaf);
      removeCamSub();
      if (mapSyncPort) {
        try {
          scene3d.synchronizer.detach(mapSyncPort.id);
        } catch {
          // ignore
        }
      }
      map.remove();
    },
  };
}
