import * as Cesium from "cesium";
import * as maplibregl from "maplibre-gl";
import {
  createMapLibreStateSyncPort,
  type SceneStateSyncRendererPort,
} from "@honua/sdk-js/scene-workspace";
import type {
  CameraGeoView,
  HookipaBundle,
  HookipaSceneController,
  PeakId,
  PeakSurfMetrics,
} from "./types.js";

export interface HookipaMinimapController {
  setSelectedPeak(peakId: PeakId | null): void;
  setPeaks(peaks: readonly PeakSurfMetrics[]): void;
  setMode(mode: "surf" | "hazard"): void;
  setCollapsed(collapsed: boolean): void;
  isCollapsed(): boolean;
  dispose(): void;
}

const USGS_IMAGERY_TILES =
  "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}";

const DEFAULT_HOOKIPA_CENTER: [number, number] = [-156.3575, 20.9335];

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
  const coneLengthM = Math.max(140, Math.min(720, view.height * 2.4 + 120));
  const halfFovDeg = 27;
  const leftTip = destinationPoint(view.lon, view.lat, view.headingDeg - halfFovDeg, coneLengthM);
  const centerTip = destinationPoint(view.lon, view.lat, view.headingDeg, coneLengthM * 1.06);
  const rightTip = destinationPoint(view.lon, view.lat, view.headingDeg + halfFovDeg, coneLengthM);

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

function buildPeaksGeoJson(
  peaks: readonly PeakSurfMetrics[],
  selectedPeak: PeakId | null,
): GeoJSON.FeatureCollection {
  return {
    type: "FeatureCollection",
    features: peaks.map((peak) => ({
      type: "Feature",
      id: peak.id,
      properties: {
        id: peak.id,
        name: peak.name,
        shortName: peak.name.replace(/^The\s+/i, ""),
        faceFt: peak.faceHeightFt,
        selected: peak.id === selectedPeak ? 1 : 0,
      },
      geometry: {
        type: "Point",
        coordinates: [peak.lon, peak.lat],
      },
    })),
  };
}

function buildGridGeoJson(bundle: HookipaBundle): GeoJSON.FeatureCollection {
  const { nw, ne, se, sw } = bundle.grid.cornersWgs84;
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: {},
        geometry: {
          type: "Polygon",
          coordinates: [
            [
              [nw.lon, nw.lat],
              [ne.lon, ne.lat],
              [se.lon, se.lat],
              [sw.lon, sw.lat],
              [nw.lon, nw.lat],
            ],
          ],
        },
      },
    ],
  };
}

export function mountHookipaMinimap(
  container: HTMLElement,
  controller: HookipaSceneController,
  bundle: HookipaBundle,
): HookipaMinimapController {
  let collapsed = false;
  let selectedPeak: PeakId | null = controller.getSelectedPeak();
  let currentPeaks: readonly PeakSurfMetrics[] = controller.getActivePeaks();
  let currentMode: "surf" | "hazard" = controller.getState().mode;
  let styleReady = false;
  let frustumRaf = 0;

  container.innerHTML = "";

  const shell = document.createElement("section");
  shell.className = "hk-glass hk-minimap-shell";
  shell.setAttribute("aria-label", "2D Synchronized Hoʻokipa Overview Map");

  const header = document.createElement("div");
  header.className = "hk-minimap-header";

  const title = document.createElement("span");
  title.className = "hk-minimap-title";
  title.innerHTML = `<span class="hk-live-dot" aria-hidden="true"></span><span>2D Sync · Hoʻokipa</span>`;

  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.className = "hk-icon-btn";
  toggleBtn.title = "Collapse 2D minimap";
  toggleBtn.setAttribute("aria-label", "Collapse 2D minimap");
  toggleBtn.setAttribute("aria-expanded", "true");
  toggleBtn.innerHTML = chevronSvg(false);

  header.append(title, toggleBtn);

  const body = document.createElement("div");
  body.className = "hk-minimap-body";

  const mapDiv = document.createElement("div");
  mapDiv.className = "hk-minimap-canvas";

  const hint = document.createElement("div");
  hint.className = "hk-minimap-hint";
  hint.textContent = "Click peak or coast to fly";

  body.append(mapDiv, hint);
  shell.append(header, body);
  container.append(shell);

  const centerLon =
    (bundle.grid.cornersWgs84.nw.lon +
      bundle.grid.cornersWgs84.ne.lon +
      bundle.grid.cornersWgs84.se.lon +
      bundle.grid.cornersWgs84.sw.lon) /
      4 || DEFAULT_HOOKIPA_CENTER[0];
  const centerLat =
    (bundle.grid.cornersWgs84.nw.lat +
      bundle.grid.cornersWgs84.ne.lat +
      bundle.grid.cornersWgs84.se.lat +
      bundle.grid.cornersWgs84.sw.lat) /
      4 || DEFAULT_HOOKIPA_CENTER[1];

  const map = new maplibregl.Map({
    container: mapDiv,
    center: [centerLon, centerLat],
    zoom: 13.4,
    minZoom: 12.0,
    maxZoom: 13.7,
    maxPitch: 0,
    pitchWithRotate: false,
    dragRotate: false,
    attributionControl: { compact: true },
    style: {
      version: 8,
      sources: {
        "usgs-imagery": {
          type: "raster",
          tiles: [USGS_IMAGERY_TILES],
          tileSize: 256,
          maxzoom: 15,
          attribution: "USGS The National Map (Public Domain)",
        },
      },
      layers: [
        {
          id: "bg-ocean",
          type: "background",
          paint: { "background-color": "#071620" },
        },
        {
          id: "usgs-imagery-layer",
          type: "raster",
          source: "usgs-imagery",
          paint: {
            "raster-brightness-max": 0.92,
            "raster-contrast": 0.08,
            "raster-saturation": 0.05,
          },
        },
      ],
    },
  });

  // Swallow intermittent external raster tile network errors cleanly
  map.on("error", (ev) => {
    const msg = ev.error?.message ?? "";
    if (msg.includes("Failed to fetch") || msg.includes("NetworkError") || msg.includes("basemap.nationalmap.gov")) {
      return;
    }
  });

  // Wire Honua's shipped 2D<->3D state sync port directly to scene-3d's synchronizer
  let mapSyncPort: SceneStateSyncRendererPort | null = null;
  try {
    mapSyncPort = createMapLibreStateSyncPort(map as unknown as Parameters<typeof createMapLibreStateSyncPort>[0], {
      id: "hookipa-maplibre-minimap",
      identity: { sourceId: "hookipa-peaks" },
      geometry: { viewportHeightPixels: 122, tileSizePixels: 512 },
    });
    controller.synchronizer.attach(mapSyncPort);
  } catch {
    // Keep minimap functional even if synchronizer port was already attached
    mapSyncPort = null;
  }

  function accentColor(): string {
    return currentMode === "hazard" ? "#f59e0b" : "#2dd4bf";
  }

  function refreshPeaksSource(): void {
    if (!styleReady) return;
    const src = map.getSource("hookipa-peaks") as maplibregl.GeoJSONSource | undefined;
    if (src) {
      src.setData(buildPeaksGeoJson(currentPeaks, selectedPeak));
    }
  }

  function refreshFrustumNow(): void {
    if (!styleReady) return;
    const src = map.getSource("hookipa-frustum") as maplibregl.GeoJSONSource | undefined;
    if (!src) return;
    try {
      const geo = controller.getCameraGeoView();
      src.setData(buildFrustumGeoJson(geo));
    } catch {
      // Ignore during viewer teardown
    }
  }

  function scheduleFrustumUpdate(): void {
    if (frustumRaf) return;
    frustumRaf = requestAnimationFrame(() => {
      frustumRaf = 0;
      refreshFrustumNow();
    });
  }

  function applyModePaint(): void {
    if (!styleReady) return;
    const color = accentColor();
    if (map.getLayer("hookipa-grid-outline")) {
      map.setPaintProperty("hookipa-grid-outline", "line-color", color);
    }
    if (map.getLayer("hookipa-frustum-fill")) {
      map.setPaintProperty("hookipa-frustum-fill", "fill-color", color);
    }
    if (map.getLayer("hookipa-frustum-line")) {
      map.setPaintProperty("hookipa-frustum-line", "line-color", color);
    }
    if (map.getLayer("hookipa-peaks-ring")) {
      map.setPaintProperty("hookipa-peaks-ring", "circle-stroke-color", color);
    }
    if (map.getLayer("hookipa-peaks-dot")) {
      map.setPaintProperty("hookipa-peaks-dot", "circle-color", [
        "case",
        ["==", ["get", "selected"], 1],
        color,
        "#e6f4f7",
      ]);
    }
  }

  map.on("load", () => {
    styleReady = true;

    map.addSource("hookipa-grid", {
      type: "geojson",
      data: buildGridGeoJson(bundle),
    });

    map.addLayer({
      id: "hookipa-grid-outline",
      type: "line",
      source: "hookipa-grid",
      paint: {
        "line-color": accentColor(),
        "line-width": 1.2,
        "line-opacity": 0.65,
        "line-dasharray": [3, 2],
      },
    });

    map.addSource("hookipa-frustum", {
      type: "geojson",
      data: buildFrustumGeoJson(controller.getCameraGeoView()),
    });

    map.addLayer({
      id: "hookipa-frustum-fill",
      type: "fill",
      source: "hookipa-frustum",
      filter: ["==", ["get", "kind"], "cone"],
      paint: {
        "fill-color": accentColor(),
        "fill-opacity": 0.18,
      },
    });

    map.addLayer({
      id: "hookipa-frustum-line",
      type: "line",
      source: "hookipa-frustum",
      filter: ["==", ["get", "kind"], "cone"],
      paint: {
        "line-color": accentColor(),
        "line-width": 1.25,
        "line-opacity": 0.8,
      },
    });

    map.addLayer({
      id: "hookipa-frustum-origin",
      type: "circle",
      source: "hookipa-frustum",
      filter: ["==", ["get", "kind"], "origin"],
      paint: {
        "circle-radius": 3.5,
        "circle-color": "#ffffff",
        "circle-stroke-width": 1.5,
        "circle-stroke-color": "#051017",
      },
    });

    map.addSource("hookipa-peaks", {
      type: "geojson",
      data: buildPeaksGeoJson(currentPeaks, selectedPeak),
    });

    map.addLayer({
      id: "hookipa-peaks-ring",
      type: "circle",
      source: "hookipa-peaks",
      filter: ["==", ["get", "selected"], 1],
      paint: {
        "circle-radius": 9.5,
        "circle-color": "transparent",
        "circle-stroke-width": 1.8,
        "circle-stroke-color": accentColor(),
        "circle-stroke-opacity": 0.9,
      },
    });

    map.addLayer({
      id: "hookipa-peaks-dot",
      type: "circle",
      source: "hookipa-peaks",
      paint: {
        "circle-radius": ["case", ["==", ["get", "selected"], 1], 5.5, 4.2],
        "circle-color": ["case", ["==", ["get", "selected"], 1], accentColor(), "#e6f4f7"],
        "circle-stroke-width": 1.4,
        "circle-stroke-color": "#06121a",
      },
    });

    map.on("mouseenter", "hookipa-peaks-dot", (ev) => {
      map.getCanvas().style.cursor = "pointer";
      const feat = ev.features?.[0];
      const name = feat?.properties?.name;
      const faceFt = feat?.properties?.faceFt;
      if (typeof name === "string") {
        const ftText = typeof faceFt === "number" ? ` · ${faceFt.toFixed(1)}ft` : "";
        hint.textContent = `${name}${ftText} — click to fly`;
      }
    });
    map.on("mouseleave", "hookipa-peaks-dot", () => {
      map.getCanvas().style.cursor = "";
      hint.textContent = "Click peak or coast to fly";
    });

    // Click peak marker -> fly to peak + select
    map.on("click", "hookipa-peaks-dot", (ev) => {
      const feat = ev.features?.[0];
      const peakId = feat?.properties?.id as PeakId | undefined;
      if (peakId) {
        controller.selectPeak(peakId);
        controller.flyToPeak(peakId, 1.1);
        mapSyncPort?.publish("selection", [{ sourceId: "hookipa-peaks", id: peakId }]);
      }
    });

    // Click anywhere else on 2D minimap -> fly 3D Cesium camera to view that point
    map.on("click", (ev) => {
      const hitPeaks = map.queryRenderedFeatures(ev.point, { layers: ["hookipa-peaks-dot"] });
      if (hitPeaks.length > 0) return;

      const { lng, lat } = ev.lngLat;
      // Stand slightly onshore/southeast looking northwest toward the clicked water/reef point
      const eye = destinationPoint(lng, lat, 155, 210);
      controller.viewer.camera.flyTo({
        destination: Cesium.Cartesian3.fromDegrees(eye[0], eye[1], 105),
        orientation: {
          heading: Cesium.Math.toRadians(335),
          pitch: Cesium.Math.toRadians(-25),
          roll: 0,
        },
        duration: 1.15,
      });
    });

    refreshFrustumNow();
  });

  // Subscribe to Cesium camera moves to keep the frustum cone silky smooth
  const removeCameraChanged = controller.viewer.camera.changed.addEventListener(scheduleFrustumUpdate);
  const removeCameraMoveEnd = controller.viewer.camera.moveEnd.addEventListener(scheduleFrustumUpdate);

  const unsubPeak = controller.onPeakSelect((peakId) => {
    selectedPeak = peakId;
    refreshPeaksSource();
  });

  const unsubState = controller.onStateChange((state) => {
    currentPeaks = controller.getActivePeaks();
    refreshPeaksSource();
    if (state.mode !== currentMode) {
      currentMode = state.mode;
      applyModePaint();
    }
  });

  function setCollapsed(next: boolean): void {
    collapsed = next;
    shell.classList.toggle("is-collapsed", collapsed);
    toggleBtn.setAttribute("aria-expanded", String(!collapsed));
    toggleBtn.title = collapsed ? "Expand 2D minimap" : "Collapse 2D minimap";
    toggleBtn.setAttribute("aria-label", collapsed ? "Expand 2D minimap" : "Collapse 2D minimap");
    toggleBtn.innerHTML = chevronSvg(collapsed);
    if (!collapsed) {
      setTimeout(() => map.resize(), 230);
    }
  }

  toggleBtn.addEventListener("click", () => setCollapsed(!collapsed));

  return {
    setSelectedPeak(peakId: PeakId | null): void {
      selectedPeak = peakId;
      refreshPeaksSource();
    },
    setPeaks(peaks: readonly PeakSurfMetrics[]): void {
      currentPeaks = peaks;
      refreshPeaksSource();
    },
    setMode(mode: "surf" | "hazard"): void {
      currentMode = mode;
      applyModePaint();
    },
    setCollapsed,
    isCollapsed(): boolean {
      return collapsed;
    },
    dispose(): void {
      if (frustumRaf) cancelAnimationFrame(frustumRaf);
      removeCameraChanged();
      removeCameraMoveEnd();
      unsubPeak();
      unsubState();
      if (mapSyncPort) {
        try {
          controller.synchronizer.detach(mapSyncPort.id);
          mapSyncPort.dispose();
        } catch {
          // Ignore teardown race
        }
      }
      map.remove();
      container.innerHTML = "";
    },
  };
}
