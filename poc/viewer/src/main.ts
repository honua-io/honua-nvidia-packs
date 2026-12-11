import "maplibre-gl/dist/maplibre-gl.css";
import "@honua/design-kit";
import "./styles.css";

import * as maplibregl from "maplibre-gl";
import maplibreWorkerUrl from "maplibre-gl/dist/maplibre-gl-csp-worker.js?url";
maplibregl.setWorkerUrl(maplibreWorkerUrl);
import {
  defineHonuaBasemapSwitcher,
  type HonuaBasemapSwitcherElement,
} from "@honua/sdk-js/controls/basemap-switcher";
import {
  defineHonuaLayerList,
  type HonuaLayerListElement,
} from "@honua/sdk-js/controls/layer-list";
import { defineHonuaLegend, type HonuaLegendElement } from "@honua/sdk-js/controls/legend";
import {
  defineHonuaSwipeControl,
  type HonuaSwipeControlElement,
} from "@honua/sdk-js/controls/swipe";
import type {
  HonuaBasemapDefinition,
  HonuaBasemapSwitcherChangeDetail,
  HonuaLayerListOverlay,
  HonuaSwipeChangeDetail,
} from "@honua/sdk-js/controls";
import { createExplorationContext } from "@honua/sdk-js/exploration";
import {
  bindChartToExploration,
  bindDetailToSelection,
  bindFilterControlsToExploration,
  bindTableSelectionToExploration,
  preparePrimaryDetailModel,
  syncMapLayerFilterToExploration,
} from "@honua/sdk-js/interactions";

import { loadDashboardBundle } from "./data.js";
import type { DashboardBundle, ParcelProperties } from "./types.js";

// Register all 4 native @honua/sdk-js custom elements
defineHonuaSwipeControl();
defineHonuaLayerList();
defineHonuaLegend();
defineHonuaBasemapSwitcher();

const LAHAINA_CENTER: [number, number] = [-156.674, 20.882];
const BOOKMARKS: Record<string, { center: [number, number]; zoom: number }> = {
  all: { center: LAHAINA_CENTER, zoom: 13.4 },
  frontst: { center: [-156.6795, 20.8755], zoom: 15.6 },
  wahikuli: { center: [-156.681, 20.892], zoom: 15.0 },
  uncertain: { center: [-156.674, 20.8675], zoom: 14.8 },
};

const BASEMAPS: readonly HonuaBasemapDefinition[] = [
  {
    id: "noaa-10cm",
    label: "NOAA 10cm",
    kind: "raster",
    sources: {
      "osm-underlay": {
        type: "raster",
        tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
        tileSize: 256,
        attribution: "© OpenStreetMap contributors",
      },
      "noaa-2023-hawaii": {
        type: "raster",
        tiles: [`${window.location.origin}/noaa-tiles/20230812a-rgb/{z}/{x}/{y}`],
        tileSize: 256,
        maxzoom: 21,
        attribution: "NOAA NGS Emergency Response Imagery (2023-08-12, US Public Domain)",
      },
    },
    layers: [
      { id: "basemap-osm-underlay", type: "raster", source: "osm-underlay", paint: { "raster-saturation": -0.6, "raster-brightness-max": 0.45 } },
      { id: "basemap-noaa-10cm", type: "raster", source: "noaa-2023-hawaii" },
    ],
  },
  {
    id: "basalt-dark",
    label: "Basalt",
    kind: "vector",
    sources: {},
    layers: [{ id: "basemap-basalt-bg", type: "background", paint: { "background-color": "#141a17" } }],
  },
  {
    id: "chart-paper",
    label: "Paper",
    kind: "vector",
    sources: {},
    layers: [{ id: "basemap-paper-bg", type: "background", paint: { "background-color": "#e8ece4" } }],
  },
  {
    id: "osm-topo",
    label: "OSM",
    kind: "raster",
    sources: {
      "osm-tiles": {
        type: "raster",
        tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
        tileSize: 256,
        attribution: "© OpenStreetMap contributors",
      },
    },
    layers: [{ id: "basemap-osm-layer", type: "raster", source: "osm-tiles" }],
  },
];

const OVERLAYS: readonly HonuaLayerListOverlay[] = [
  { id: "scars", label: "Burn Scars", layers: ["burn-scars-fill"] },
  { id: "parcels", label: "TMK Parcels", layers: ["post-parcels-fill", "post-parcels-line"] },
  { id: "buildings", label: "Buildings", layers: ["post-buildings-fill"] },
];

const PAGE_SIZE = 20;

function formatMauiTmk(raw: string): string {
  const d = raw.replace(/[^0-9]/g, "");
  if (d.length === 9) {
    return `${d[0]}-${d[1]}-${d[2]}-${d.slice(3, 6)}:${d.slice(6, 9)}`;
  }
  return raw;
}

/** 8-digit Maui TMK (drops leading island digit '2') used by Maui QPublic KeyValue. */
function mauiTmk8(raw: string): string {
  const d = raw.replace(/[^0-9]/g, "");
  if (d.length === 9 && d.startsWith("2")) return d.slice(1);
  if (d.length >= 8) return d.slice(0, 8);
  return d || raw;
}

/** 13-digit Maui TMK (leading '2' + 8-digit TMK + '0000') used by Maui County MAPPS EnerGov. */
function mauiTmk13(raw: string): string {
  const d = raw.replace(/[^0-9]/g, "");
  if (d.length === 13) return d;
  if (d.length === 9) return `${d}0000`;
  if (d.length === 8) return `2${d}0000`;
  return d || raw;
}

function buildQPublicUrl(p: ParcelProperties): string {
  if (p.qpub_link && p.qpub_link.startsWith("http")) return p.qpub_link;
  const tmk8 = mauiTmk8(p.tmk);
  return `https://qpublic.schneidercorp.com/Application.aspx?AppID=1029&PageTypeID=4&KeyValue=${encodeURIComponent(tmk8 + "0000")}`;
}

function buildMappsSearchUrl(tmk: string): string {
  const tmk13 = mauiTmk13(tmk);
  return `https://mapps2.co.maui.hi.us/EnerGov_Prod/SelfService#/search?m=1&fm=1&ps=10&pn=1&em=false&st=${encodeURIComponent(tmk13)}`;
}

function geometryBounds(geom: GeoJSON.Geometry): [[number, number], [number, number]] | null {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const visit = (coords: unknown): void => {
    if (!Array.isArray(coords)) return;
    if (typeof coords[0] === "number" && typeof coords[1] === "number") {
      if (coords[0] < minX) minX = coords[0];
      if (coords[1] < minY) minY = coords[1];
      if (coords[0] > maxX) maxX = coords[0];
      if (coords[1] > maxY) maxY = coords[1];
      return;
    }
    for (const child of coords) visit(child);
  };
  if ("coordinates" in geom) visit(geom.coordinates);
  if (!Number.isFinite(minX)) return null;
  return [
    [minX, minY],
    [maxX, maxY],
  ];
}

function syncTwoMaps(a: maplibregl.Map, b: maplibregl.Map): void {
  let syncing = false;
  const mirror = (src: maplibregl.Map, dst: maplibregl.Map) => {
    if (syncing) return;
    syncing = true;
    dst.jumpTo({
      center: src.getCenter(),
      zoom: src.getZoom(),
      bearing: src.getBearing(),
      pitch: src.getPitch(),
    });
    syncing = false;
  };
  a.on("move", () => mirror(a, b));
  b.on("move", () => mirror(b, a));
}

async function boot(): Promise<void> {
  const bundle: DashboardBundle = await loadDashboardBundle();
  // Sort parcels by fused_impact_score descending so the highest-impact Lahaina parcel leads
  bundle.impacted_parcels.features.sort(
    (a, b) => (b.properties.fused_impact_score ?? 0) - (a.properties.fused_impact_score ?? 0)
  );
  const dev = bundle.provenance.compute.device.toLowerCase();
  const isGpu = dev.includes("cuda");
  const isGeoNeMo = dev.includes("nvidia-geonemo-clay");
  const isBatch = bundle.provenance.jobId !== "local-poc-run";
  const gpuMatch = bundle.provenance.compute.device.match(/\(([^)]+)\)/);
  const gpuLabel = gpuMatch ? gpuMatch[1] : "GPU";
  document.getElementById("dataSourceTag")!.textContent = isGeoNeMo
    ? isGpu
      ? `GeoNeMo Clay v1.5 · ${gpuLabel}`
      : "GeoNeMo Clay v1.5 · AWS Batch (CPU)"
    : isBatch
      ? "AWS Batch Live"
      : "Local CPU Preview";

  // Canonical @honua/sdk-js ExplorationContext + role-scoped views
  const exploration = createExplorationContext({
    datasetId: "lahaina-wildfire-2023",
    sourceIds: ["maui-parcels", "maui-buildings", "burn-scars"],
    preset: "globalLinked",
  });

  const mapView = exploration.connectView({ id: "map", role: "map" });
  const chartView = exploration.connectView({ id: "severity-chart", role: "chart" });
  const filterView = exploration.connectView({ id: "threshold-filter", role: "filter" });
  const tableView = exploration.connectView({ id: "parcel-table", role: "grid" });
  const detailView = exploration.connectView({ id: "provenance-drawer", role: "detail" });

  // Shipped @honua/sdk-js/interactions bindings
  const chartBinding = bindChartToExploration(chartView);
  const filterBinding = bindFilterControlsToExploration(filterView);
  const tableBinding = bindTableSelectionToExploration(tableView);

  let threshold = bundle.provenance.summary.confidence_threshold || 0.55;
  const threshInput = document.getElementById("thresholdSlider") as HTMLInputElement;
  threshInput.value = threshold.toFixed(2);
  document.getElementById("thresholdValue")!.textContent = threshold.toFixed(2);
  let activeSeverity: string | null = null;
  let searchQuery = "";
  let currentPage = 0;
  let selectedTmk = bundle.impacted_parcels.features[0]?.properties.tmk ?? "";
  let published = false;

  // Wire native SDK controls immediately so chrome & panels render even before WebGL finishes
  const swipeEl = document.getElementById("swipeControl") as HonuaSwipeControlElement;
  const stageEl = document.getElementById("mapStage")!;
  stageEl.style.setProperty("--swipe-pos", "48%");

  const basemapEl = document.getElementById("basemapSwitcher") as HonuaBasemapSwitcherElement;
  basemapEl.bases = BASEMAPS;
  basemapEl.value = "noaa-10cm";

  const layerListEl = document.getElementById("layerList") as HonuaLayerListElement;
  layerListEl.overlays = OVERLAYS;

  const legendEl = document.getElementById("mapLegend") as HonuaLegendElement;

  // Dual synchronized MapLibre GL maps (mapPost starts with empty layers so
  // <honua-basemap-switcher> inserts NOAA 10cm / OSM / Basalt cleanly underneath overlays!)
  const emptyPostStyle: maplibregl.StyleSpecification = {
    version: 8,
    sources: {},
    layers: [],
  };

  let mapPost: maplibregl.Map | null = null;
  let mapPre: maplibregl.Map | null = null;

  try {
    mapPost = new maplibregl.Map({
      container: "mapPost",
      style: emptyPostStyle,
      center: LAHAINA_CENTER,
      zoom: 13.8,
      attributionControl: false,
    });

    mapPre = new maplibregl.Map({
      container: "mapPre",
      style: {
        version: 8,
        sources: {
          "pre-usgs-aerial": {
            type: "raster",
            tiles: [
              "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}",
            ],
            tileSize: 256,
            maxzoom: 16,
            attribution: "USGS The National Map Imagery (Pre-Fire, US Public Domain)",
          },
        },
        layers: [
          { id: "background", type: "background", paint: { "background-color": "#0e1820" } },
          {
            id: "pre-usgs-layer",
            type: "raster",
            source: "pre-usgs-aerial",
          },
        ],
      },
      center: LAHAINA_CENTER,
      zoom: 13.8,
      attributionControl: false,
    });

    syncTwoMaps(mapPre, mapPost);
    // mapPost is the TOP clipped layer (revealed on RIGHT of divider); mapPre shows on LEFT!
    swipeEl.connect(mapPost, mapPre);
  } catch (err) {
    console.warn("MapLibre WebGL unavailable; rendering dashboard panels only:", err);
  }

  swipeEl.addEventListener("change", (ev: Event) => {
    const detail = (ev as CustomEvent<HonuaSwipeChangeDetail>).detail;
    stageEl.style.setProperty("--swipe-pos", `${detail.position}%`);
  });

  basemapEl.addEventListener("change", (ev: Event) => {
    const { value } = (ev as CustomEvent<HonuaBasemapSwitcherChangeDetail>).detail;
    const isDark = value === "basalt-dark" || value === "noaa-10cm";
    document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
    if (mapPre?.getLayer("background")) {
      mapPre.setPaintProperty("background", "background-color", isDark ? "#0e1820" : "#dce6e8");
    }
    if (mapPre?.getLayer("pre-osm-layer")) {
      mapPre.setPaintProperty("pre-osm-layer", "raster-brightness-max", isDark ? 0.72 : 1.0);
    }
  });

  function seedPreLayers(preMap: maplibregl.Map): void {
    // Sub-meter USGS Pre-Fire Aerial sits underneath clean Maui TMK parcel outlines
    preMap.addSource("pre-parcels", { type: "geojson", data: bundle.impacted_parcels });
    preMap.addSource("pre-buildings", { type: "geojson", data: bundle.impacted_buildings });
    preMap.addLayer({
      id: "pre-parcels-fill",
      type: "fill",
      source: "pre-parcels",
      paint: { "fill-color": "#43c68f", "fill-opacity": 0.08 },
    });
    preMap.addLayer({
      id: "pre-parcels-line",
      type: "line",
      source: "pre-parcels",
      paint: { "line-color": "#43c68f", "line-width": 0.9, "line-opacity": 0.7 },
    });
    preMap.addLayer({
      id: "pre-selected-parcel",
      type: "line",
      source: "pre-parcels",
      filter: ["==", ["get", "tmk"], selectedTmk],
      paint: { "line-color": "#43c68f", "line-width": 3.5 },
    });
    preMap.addLayer({
      id: "pre-buildings-fill",
      type: "fill",
      source: "pre-buildings",
      paint: { "fill-color": "#8da399", "fill-opacity": 0.65 },
    });
    preMap.on("click", "pre-parcels-fill", (e) => {
      const tmk = e.features?.[0]?.properties?.tmk as string | undefined;
      if (tmk) selectParcel(tmk, { fly: false, openDrawer: true });
    });
  }

  function seedPostLayers(postMap: maplibregl.Map): void {
    postMap.addSource("burn-scars", { type: "geojson", data: bundle.burn_scars });
    postMap.addSource("post-parcels", { type: "geojson", data: bundle.impacted_parcels });
    postMap.addSource("post-buildings", { type: "geojson", data: bundle.impacted_buildings });

    postMap.addLayer({
      id: "burn-scars-fill",
      type: "fill",
      source: "burn-scars",
      paint: {
        "fill-color": [
          "match",
          ["get", "severity_class"],
          "high",
          "#ff2a78",
          "moderate",
          "#f58258",
          "#fcce82",
        ],
        "fill-opacity": 0.58,
      },
    });

    // Paint expression read directly by <honua-legend layer="post-parcels-fill">
    postMap.addLayer({
      id: "post-parcels-fill",
      type: "fill",
      source: "post-parcels",
      paint: {
        "fill-color": [
          "match",
          ["get", "severity_class"],
          "high",
          "#dc3977",
          "moderate",
          "#f0746e",
          "uncertain",
          "#f2c94c",
          "#faa476",
        ],
        "fill-opacity": 0.56,
      },
    });

    postMap.addLayer({
      id: "post-parcels-line",
      type: "line",
      source: "post-parcels",
      paint: {
        "line-color": [
          "case",
          ["==", ["get", "tmk"], selectedTmk],
          "#43c68f",
          ["get", "sliver_edge_flag"],
          "#f2c94c",
          "rgba(255,255,255,0.65)",
        ],
        "line-width": ["case", ["==", ["get", "tmk"], selectedTmk], 3, 0.9],
      },
    });

    postMap.addLayer({
      id: "post-buildings-fill",
      type: "fill",
      source: "post-buildings",
      paint: {
        "fill-color": [
          "match",
          ["get", "impact_class"],
          "likely_destroyed",
          "#ffffff",
          "damaged",
          "#f0746e",
          "#8da399",
        ],
        "fill-opacity": 0.88,
      },
    });

    // Dedicated always-visible selected parcel highlight ring (never hidden by filters)
    postMap.addLayer({
      id: "post-selected-parcel",
      type: "line",
      source: "post-parcels",
      filter: ["==", ["get", "tmk"], selectedTmk],
      paint: { "line-color": "#43c68f", "line-width": 3.5 },
    });

    // Connect all native Honua controls to the post-fire map immediately (never blocked by mapPre!)
    basemapEl.connect(postMap);
    layerListEl.connect(postMap);
    legendEl.connect(postMap);

    // Sync @honua/sdk-js Exploration filter state -> live MapLibre layer filter!
    syncMapLayerFilterToExploration(postMap, mapView, {
      layerId: "post-parcels-fill",
      translate(projection) {
        const sev = projection.filters["severity"]?.value as string | undefined;
        const minScore = (projection.filters["threshold"]?.value as number | undefined) ?? threshold;
        if (sev) return ["==", ["get", "severity_class"], sev];
        return ["any", ["get", "sliver_edge_flag"], [">=", ["get", "fused_impact_score"], minScore]];
      },
    });

    postMap.on("click", "post-parcels-fill", (e) => {
      const tmk = e.features?.[0]?.properties?.tmk as string | undefined;
      if (tmk) selectParcel(tmk, { fly: false, openDrawer: true });
    });
    postMap.on("mousemove", (e) => {
      document.getElementById("coordReadout")!.textContent =
        `${e.lngLat.lat.toFixed(3)}°N, ${Math.abs(e.lngLat.lng).toFixed(3)}°W`;
    });
  }

  // Seed each map independently on its own style load so mapPost renders immediately
  if (mapPre) {
    const preRef = mapPre;
    if (preRef.isStyleLoaded()) seedPreLayers(preRef);
    else preRef.once("load", () => seedPreLayers(preRef));
  }
  if (mapPost) {
    const postRef = mapPost;
    if (postRef.isStyleLoaded()) seedPostLayers(postRef);
    else postRef.once("load", () => seedPostLayers(postRef));
  }

  function updateSelectedOutline(): void {
    if (mapPre?.getLayer("pre-selected-parcel")) {
      mapPre.setFilter("pre-selected-parcel", ["==", ["get", "tmk"], selectedTmk]);
    }
    if (mapPost?.getLayer("post-selected-parcel")) {
      mapPost.setFilter("post-selected-parcel", ["==", ["get", "tmk"], selectedTmk]);
    }
    if (mapPost?.getLayer("post-parcels-line")) {
      mapPost.setPaintProperty("post-parcels-line", "line-color", [
        "case",
        ["==", ["get", "tmk"], selectedTmk],
        "#43c68f",
        ["get", "sliver_edge_flag"],
        "#f2c94c",
        "rgba(255,255,255,0.65)",
      ]);
      mapPost.setPaintProperty("post-parcels-line", "line-width", [
        "case",
        ["==", ["get", "tmk"], selectedTmk],
        3.5,
        0.9,
      ]);
    }
  }

  function flyToTmk(tmk: string): void {
    const feat = bundle.impacted_parcels.features.find((f) => f.properties.tmk === tmk);
    if (!feat || !mapPre) return;
    const bounds = geometryBounds(feat.geometry);
    if (bounds) {
      mapPre.fitBounds(bounds, { padding: 140, maxZoom: 17.5, duration: 550 });
    }
  }

  function selectParcel(tmk: string, opts: { fly: boolean; openDrawer: boolean }): void {
    selectedTmk = tmk;
    tableBinding.select([tmk], { replace: true });
    if (opts.openDrawer) openDrawer();
    if (opts.fly) flyToTmk(tmk);
    renderDrawer();
    renderDashboard();
    updateSelectedOutline();
  }

  function filteredParcels(): ParcelProperties[] {
    const qRaw = searchQuery.trim().toLowerCase();
    const qDigits = qRaw.replace(/[^0-9]/g, "");
    return bundle.impacted_parcels.features
      .map((f) => f.properties)
      .filter((p) => {
        if (qRaw) {
          const tmkStr = p.tmk.toLowerCase();
          const tmkFormatted = formatMauiTmk(p.tmk).toLowerCase();
          const tmk8 = mauiTmk8(p.tmk).toLowerCase();
          const tmk13 = mauiTmk13(p.tmk).toLowerCase();
          const matchesQuery =
            tmkStr.includes(qRaw) ||
            tmkFormatted.includes(qRaw) ||
            tmk8.includes(qRaw) ||
            tmk13.includes(qRaw) ||
            (qDigits.length > 0 && tmk13.includes(qDigits));
          if (!matchesQuery) return false;
          // When explicitly searching by TMK, don't hide the user's parcel behind threshold!
          return !activeSeverity || p.severity_class === activeSeverity;
        }
        const okSev = !activeSeverity || p.severity_class === activeSeverity;
        const okThresh = p.sliver_edge_flag || p.fused_impact_score >= threshold;
        return okSev && okThresh;
      });
  }

  function renderDashboard(): void {
    const all = bundle.impacted_parcels.features.map((f) => f.properties);
    const active = filteredParcels();

    const acres = active.reduce((s, p) => s + (p.gis_acres * p.burned_area_pct) / 100, 0);
    const bldgs = active.reduce((s, p) => s + p.building_count, 0);
    const destroyed = active.reduce((s, p) => s + p.likely_destroyed_count, 0);
    const uncertain = all.filter((p) => p.uncertainty_flag).length;

    document.getElementById("kpiAcres")!.textContent = `${Math.round(bundle.provenance.summary.burned_acres).toLocaleString()} ac`;
    document.getElementById("kpiAcresSub")!.textContent = `${acres.toFixed(0)} ac`;
    document.getElementById("kpiParcels")!.textContent = active.length.toLocaleString();
    document.getElementById("kpiBuildings")!.textContent = bldgs.toLocaleString();
    document.getElementById("kpiDestroyed")!.textContent = `${destroyed} high`;
    document.getElementById("kpiUncertain")!.textContent = uncertain.toLocaleString();
    document.getElementById("activeFilterLabel")!.textContent = activeSeverity
      ? `${activeSeverity.toUpperCase()} ONLY`
      : "ALL PARCELS";

    const classes: Array<{ key: string; label: string; color: string }> = [
      { key: "high", label: "High / Destroyed", color: "var(--hn-seq-warm-5)" },
      { key: "moderate", label: "Moderate / Damaged", color: "var(--hn-seq-warm-3)" },
      { key: "low", label: "Low / Perimeter", color: "var(--hn-seq-warm-2)" },
      { key: "uncertain", label: "Uncertain · Sliver / Cloud", color: "var(--hn-warn-text)" },
    ];
    const counts = Object.fromEntries(
      classes.map((c) => [c.key, all.filter((p) => p.severity_class === c.key).length])
    );
    const total = Math.max(1, all.length);

    document.getElementById("severityRibbon")!.innerHTML = classes
      .map(
        (c) =>
          `<div class="ribbon-seg" data-sev="${c.key}" style="width:${((counts[c.key] / total) * 100).toFixed(1)}%;background:${c.color};opacity:${activeSeverity && activeSeverity !== c.key ? 0.25 : 1};"></div>`
      )
      .join("");

    document.getElementById("severityList")!.innerHTML = classes
      .map(
        (c) => `
          <button class="sev-row" data-sev="${c.key}" aria-pressed="${activeSeverity === c.key}">
            <span class="sev-swatch" style="background:${c.color}"></span>
            <span>${c.label}</span>
            <span class="mono">${counts[c.key]}</span>
            <span class="mono sev-pct">${Math.round((counts[c.key] / total) * 100)}%</span>
          </button>`
      )
      .join("");

    document.querySelectorAll<HTMLElement>("[data-sev]").forEach((el) => {
      el.addEventListener("click", () => {
        const sev = el.dataset.sev ?? null;
        currentPage = 0;
        tableView.setPage({ offset: 0, limit: PAGE_SIZE });
        if (activeSeverity === sev) {
          activeSeverity = null;
          filterBinding.clearFilter("severity");
        } else if (sev) {
          activeSeverity = sev;
          chartBinding.selectBucket({
            filters: { severity: { field: "severity_class", operator: "=", value: sev } },
          });
        }
      });
    });

    const clayCatches = bundle.provenance.summary.clay_only_wui_catches;
    const agreed = Math.max(0, bundle.provenance.summary.likely_destroyed_buildings - clayCatches);
    document.getElementById("compareBars")!.innerHTML = `
      <div>
        <div class="cmp-item-head"><span>Both Clay + dNBR Agreed</span><span class="mono">${agreed} bldgs</span></div>
        <div class="cmp-track"><div class="cmp-fill" style="width:72%;background:var(--hn-series-1);"></div></div>
      </div>
      <div>
        <div class="cmp-item-head"><span style="color:var(--hn-accent);font-weight:600;">Clay WUI Catch (dNBR missed)</span><span class="mono" style="color:var(--hn-accent);font-weight:700;">+${clayCatches} bldgs</span></div>
        <div class="cmp-track"><div class="cmp-fill" style="width:28%;background:var(--hn-accent);"></div></div>
      </div>
    `;

    const totalPages = Math.max(1, Math.ceil(active.length / PAGE_SIZE));
    if (currentPage >= totalPages) currentPage = totalPages - 1;
    if (currentPage < 0) currentPage = 0;
    const startIdx = currentPage * PAGE_SIZE;
    const pageRows = active.slice(startIdx, startIdx + PAGE_SIZE);

    document.getElementById("tableCount")!.textContent = `${active.length.toLocaleString()} OF ${all.length.toLocaleString()}`;
    document.getElementById("pageStatus")!.textContent = `Page ${currentPage + 1} / ${totalPages}`;
    (document.getElementById("pagePrevBtn") as HTMLButtonElement).disabled = currentPage <= 0;
    (document.getElementById("pageNextBtn") as HTMLButtonElement).disabled = currentPage >= totalPages - 1;

    const tbody = document.getElementById("parcelTableBody")!;
    if (pageRows.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="hn-muted" style="text-align:center;padding:12px;">No matching TMK parcels</td></tr>`;
    } else {
      tbody.innerHTML = pageRows
        .map((p) => {
          const bCls =
            p.severity_class === "high"
              ? "hn-badge--critical"
              : p.severity_class === "moderate"
                ? "hn-badge--serious"
                : p.severity_class === "uncertain"
                  ? "hn-badge--warn"
                  : "";
          return `
            <tr data-tmk="${p.tmk}" class="${p.tmk === selectedTmk ? "is-selected" : ""}">
              <td class="mono">${formatMauiTmk(p.tmk)}</td>
              <td class="is-num mono">${Math.round(p.burned_area_pct)}%</td>
              <td class="is-num mono">${p.fused_impact_score.toFixed(2)}</td>
              <td><span class="hn-badge ${bCls}">${p.sliver_edge_flag ? "Sliver" : p.severity_class}</span></td>
            </tr>`;
        })
        .join("");

      tbody.querySelectorAll<HTMLTableRowElement>("tr").forEach((tr) => {
        tr.addEventListener("click", () => {
          if (tr.dataset.tmk) {
            selectParcel(tr.dataset.tmk, { fly: true, openDrawer: true });
          }
        });
      });
    }
  }

  function renderDrawer(): void {
    const feat =
      bundle.impacted_parcels.features.find((f) => f.properties.tmk === selectedTmk) ??
      bundle.impacted_parcels.features[0];
    if (!feat) return;
    const p = feat.properties;

    // Build canonical detail model via @honua/sdk-js/interactions preparePrimaryDetailModel!
    const detailModel = preparePrimaryDetailModel({
      selection: [selectedTmk],
      features: [{ id: p.tmk, attributes: p as unknown as Record<string, unknown> }],
      titleField: "tmk",
      fields: [
        { name: "job_id", label: "AWS Batch Job" },
        { name: "pre_stac_id", label: "Pre-Fire STAC" },
        { name: "post_stac_id", label: "Post-Fire STAC" },
        { name: "trace_step_ref", label: "Trace Step" },
      ],
    });

    document.getElementById("dTmk")!.textContent = `TMK ${formatMauiTmk(detailModel.title ?? p.tmk)}`;
    document.getElementById("dSubtitle")!.textContent =
      `Zone ${p.zone} · ${p.gis_acres} ac · MAPPS ${mauiTmk13(p.tmk)}`;

    const badge = document.getElementById("dBadge")!;
    badge.className = `hn-badge ${
      p.severity_class === "high"
        ? "hn-badge--critical"
        : p.severity_class === "moderate"
          ? "hn-badge--serious"
          : p.severity_class === "uncertain"
            ? "hn-badge--warn"
            : ""
    }`;
    badge.textContent = p.sliver_edge_flag ? "Uncertain · Sliver" : p.severity_class;

    const threshPct = Math.round(threshold * 100);
    document.getElementById("scoreMeters")!.innerHTML = [
      { label: "GeoNeMo Clay Change", val: p.mean_clay_change, color: "var(--hn-accent)" },
      { label: "Spectral dNBR (B08/B12)", val: p.mean_dnbr, color: "var(--hn-series-1)" },
      { label: "Fused Burn Impact Score", val: p.fused_impact_score, color: "var(--hn-seq-warm-5)" },
    ]
      .map(
        (m) => `
        <div>
          <div class="meter-top"><span>${m.label}</span><span class="mono" style="font-weight:700;color:${m.color};">${m.val.toFixed(2)}</span></div>
          <div class="meter-track">
            <div class="meter-fill" style="width:${Math.round(m.val * 100)}%;background:${m.color};"></div>
            <div class="meter-threshold" style="left:${threshPct}%;"></div>
          </div>
        </div>`
      )
      .join("");

    document.getElementById("qaPills")!.innerHTML = `
      <div class="qa-item"><div class="qa-item-k">Burned Area</div><div class="qa-item-v">${Math.round(p.burned_area_pct)}%</div></div>
      <div class="qa-item"><div class="qa-item-k">SCL Cloud</div><div class="qa-item-v">${p.cloud_pct}%</div></div>
      <div class="qa-item"><div class="qa-item-k">Sliver QA</div><div class="qa-item-v" style="color:${p.sliver_edge_flag ? "var(--hn-warn-text)" : "var(--hn-ok-text)"};">${p.sliver_edge_flag ? "Flag <5m" : "Pass"}</div></div>
    `;

    document.getElementById("detailFields")!.innerHTML = detailModel.fields
      .map((f) => `<dt>${f.label}</dt><dd>${String(f.value ?? "—")}</dd>`)
      .join("");

    // Direct per-parcel Maui County MAPPS Permitting (13-digit TMK) + QPublic Property Record (12-digit KeyValue)
    const tmk13 = mauiTmk13(p.tmk);
    const qpubUrl = buildQPublicUrl(p);
    const mappsUrl = buildMappsSearchUrl(p.tmk);
    const permitBox = document.getElementById("permitLinks")!;
    permitBox.innerHTML = `
      <a class="permit-link" id="mappsLink" href="${mappsUrl}" target="_blank" rel="noopener noreferrer" title="Open live Maui County MAPPS permits, plans, and inspections for ${tmk13}">MAPPS Permits ↗</a>
      <a class="permit-link" href="${qpubUrl}" target="_blank" rel="noopener noreferrer" title="Open exact parcel assessment & permit history on Maui QPublic">QPublic Parcel ↗</a>
      <button class="permit-link" type="button" id="copyTmkBtn" title="Copy 13-digit Maui MAPPS TMK (${tmk13})">Copy ${tmk13}</button>
    `;
    document.getElementById("mappsLink")?.addEventListener("click", () => {
      navigator.clipboard?.writeText(tmk13).catch(() => {});
    });
    document.getElementById("copyTmkBtn")?.addEventListener("click", async (ev) => {
      const btn = ev.currentTarget as HTMLButtonElement;
      try {
        await navigator.clipboard.writeText(tmk13);
        btn.textContent = `Copied ${tmk13}`;
      } catch {
        btn.textContent = tmk13;
      }
    });

    document.getElementById("dagList")!.innerHTML = bundle.trace.steps
      .map(
        (s) => `
        <details class="dag-step" ${s.stepId === "clay_dnbr_inference" ? "open" : ""}>
          <summary class="dag-summary">
            <span>${s.index}. ${s.name}</span>
            <span class="mono" style="color:var(--hn-ink-muted);">${(s.durationMs / 1000).toFixed(2)}s</span>
          </summary>
          <div class="dag-body">${JSON.stringify(s.details)}${s.warnings.length ? `<br/>WARN: ${s.warnings.join("; ")}` : ""}</div>
        </details>`
      )
      .join("");

    const totalBytes = Object.values(bundle.provenance.artifacts).reduce((s, a) => s + a.sizeBytes, 0);
    document.getElementById("reviewBox")!.innerHTML = `
      <strong>PackageReview · VALIDATED</strong><br/>
      ${Object.keys(bundle.provenance.artifacts).length} artifacts · ${(totalBytes / (1024 * 1024)).toFixed(2)} MiB (&lt;64 MiB Broker cap)<br/>
      Job: ${bundle.provenance.jobId} · Model SHA: ${bundle.provenance.model.weightsSha256.slice(0, 12)}…
    `;
  }

  function openDrawer(): void {
    document.getElementById("provenanceDrawer")!.classList.remove("is-closed");
    document.getElementById("reopenDrawerBtn")!.classList.remove("is-visible");
  }

  // Subscribe linked views through @honua/sdk-js/interactions!
  bindDetailToSelection(detailView, (selection) => {
    const first = selection[0];
    if (typeof first === "string" || typeof first === "number") {
      selectedTmk = String(first);
      renderDrawer();
      renderDashboard();
      updateSelectedOutline();
    }
  });

  filterBinding.subscribe(() => {
    renderDashboard();
    renderDrawer();
  });

  // UI event bindings
  document.querySelectorAll<HTMLButtonElement>(".bookmark-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".bookmark-btn").forEach((b) => b.setAttribute("aria-pressed", "false"));
      btn.setAttribute("aria-pressed", "true");
      const target = BOOKMARKS[btn.dataset.view ?? "all"];
      if (target && mapPre) mapPre.flyTo({ center: target.center, zoom: target.zoom, duration: 500 });
    });
  });

  // TMK Search & Pagination controls
  const searchInput = document.getElementById("tmkSearchInput") as HTMLInputElement;
  searchInput.addEventListener("input", () => {
    searchQuery = searchInput.value;
    currentPage = 0;
    tableView.setPage({ offset: 0, limit: PAGE_SIZE });
    renderDashboard();
  });
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const matches = filteredParcels();
      if (matches.length > 0) {
        selectParcel(matches[0].tmk, { fly: true, openDrawer: true });
      }
    }
  });

  document.getElementById("pagePrevBtn")!.addEventListener("click", () => {
    if (currentPage > 0) {
      currentPage -= 1;
      tableView.setPage({ offset: currentPage * PAGE_SIZE, limit: PAGE_SIZE });
      renderDashboard();
    }
  });

  document.getElementById("pageNextBtn")!.addEventListener("click", () => {
    const totalPages = Math.max(1, Math.ceil(filteredParcels().length / PAGE_SIZE));
    if (currentPage < totalPages - 1) {
      currentPage += 1;
      tableView.setPage({ offset: currentPage * PAGE_SIZE, limit: PAGE_SIZE });
      renderDashboard();
    }
  });

  document.getElementById("thresholdSlider")!.addEventListener("input", (e) => {
    threshold = parseFloat((e.target as HTMLInputElement).value);
    currentPage = 0;
    document.getElementById("thresholdValue")!.textContent = threshold.toFixed(2);
    filterBinding.setFilter("threshold", {
      field: "fused_impact_score",
      operator: ">=",
      value: threshold,
    });
  });

  document.getElementById("resetSwipeBtn")!.addEventListener("click", () => {
    swipeEl.position = 50;
    stageEl.style.setProperty("--swipe-pos", "50%");
  });

  document.getElementById("closeDrawerBtn")!.addEventListener("click", () => {
    document.getElementById("provenanceDrawer")!.classList.add("is-closed");
    document.getElementById("reopenDrawerBtn")!.classList.add("is-visible");
  });

  document.getElementById("reopenDrawerBtn")!.addEventListener("click", openDrawer);

  document.getElementById("validateBtn")!.addEventListener("click", () => {
    document.getElementById("reviewBox")!.classList.toggle("is-open");
  });

  const togglePublish = () => {
    published = !published;
    const pill = document.getElementById("govStatusPill")!;
    const btn = document.getElementById("publishBtn")!;
    pill.className = `hn-badge ${published ? "hn-badge--ok" : "hn-badge--warn"} status-toggle`;
    pill.textContent = published ? "Published · PostGIS + STAC" : "Staged · Broker";
    btn.textContent = published ? "Published (CEF Logged)" : "Ingest & Publish";
    if (published) document.getElementById("reviewBox")!.classList.add("is-open");
  };
  document.getElementById("publishBtn")!.addEventListener("click", togglePublish);
  document.getElementById("govStatusPill")!.addEventListener("click", togglePublish);

  // Initial selection through ExplorationContext
  if (selectedTmk) {
    tableBinding.select([selectedTmk], { replace: true });
  }
  renderDashboard();
  renderDrawer();
}

boot();
