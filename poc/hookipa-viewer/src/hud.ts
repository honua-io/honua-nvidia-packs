import type {
  AppMode,
  CameraPresetId,
  ForecastStep,
  HookipaBundle,
  HookipaSceneController,
  HookipaSceneState,
  PeakId,
  PeakSurfMetrics,
  ProvenanceFeed,
  ScenarioId,
  SunPresetId,
} from "./types.js";

export interface HookipaHudController {
  setDrawerCollapsed(collapsed: boolean): void;
  setProvenanceOpen(open: boolean): void;
  dispose(): void;
}

const PEAK_ORDER: readonly PeakId[] = ["pavilions", "middles", "the_point", "hpoko", "lanes"];

const CAMERA_PRESETS: readonly { readonly id: CameraPresetId; readonly label: string }[] = [
  { id: "lookout", label: "Lookout" },
  { id: "pavilions", label: "Pavilions" },
  { id: "point", label: "Point" },
  { id: "lanes", label: "Lanes" },
  { id: "bathymetry", label: "Bathymetry" },
];

const SUN_PRESETS: readonly { readonly id: SunPresetId; readonly label: string; readonly title: string }[] = [
  { id: "morning", label: "Morning", title: "Morning Glass (low golden east sun)" },
  { id: "midday", label: "Midday", title: "Midday Turquoise (high reef illumination)" },
  { id: "golden", label: "Golden", title: "Golden Hour (late afternoon warm light)" },
];

const SCENARIO_CARDS: readonly {
  readonly id: ScenarioId;
  readonly name: string;
  readonly fallbackSub: string;
}[] = [
  { id: "live_now", name: "Live Now", fallbackSub: "CDIP 187" },
  { id: "winter_nw_xl", name: "Winter NW XL", fallbackSub: "9ft@16s NW" },
  { id: "trade_nne", name: "NNE Trade", fallbackSub: "5.5ft@12s" },
  { id: "king_tide_hazard", name: "King Tide", fallbackSub: "+3.1ft · 12ft" },
];

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function compassFromDeg(deg: number): string {
  const dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
  const norm = ((deg % 360) + 360) % 360;
  return dirs[Math.round(norm / 22.5) % 16];
}

function normalizeDeg(deg: number): number {
  return ((deg % 360) + 360) % 360;
}

/** Map [270..360, 0..70] to continuous slider [-90..+70] relative to North. */
function dirToSlider(deg: number): number {
  const n = normalizeDeg(deg);
  const rel = n > 180 ? n - 360 : n;
  return Math.max(-90, Math.min(70, Math.round(rel)));
}

function sliderToDir(rel: number): number {
  return normalizeDeg(rel);
}

function formatTideFt(ft: number): string {
  const sign = ft >= 0 ? "+" : "";
  return `${sign}${ft.toFixed(1)}ft`;
}

function formatIsoShort(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 16);
  // Display in HST (UTC-10) for Maui authenticity
  const hst = new Date(d.getTime() - 10 * 3600 * 1000);
  const days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const wd = days[hst.getUTCDay()];
  const hh = String(hst.getUTCHours()).padStart(2, "0");
  const mm = String(hst.getUTCMinutes()).padStart(2, "0");
  return `${wd} ${hh}:${mm} HST`;
}

function safeHostname(rawUrl: string): string {
  try {
    return new URL(rawUrl).hostname;
  } catch {
    return rawUrl || "local";
  }
}

function formatIsoFull(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

function groomingBadge(peak: PeakSurfMetrics): { label: string; tone: string } {
  const q = Math.round(peak.breakQualityScore);
  switch (peak.windGrooming) {
    case "glassy":
      return { label: `${q} · Glassy`, tone: "ok" };
    case "clean-offshore":
      return { label: `${q} · Clean`, tone: "info" };
    case "cross-trade":
      return { label: `${q} · Trade`, tone: "warn" };
    case "choppy-onshore":
      return { label: `${q} · Choppy`, tone: "critical" };
  }
}

function hazardBadge(risk: PeakSurfMetrics["overtoppingRisk"]): { label: string; tone: string } {
  switch (risk) {
    case "none":
      return { label: "Safe", tone: "ok" };
    case "watch":
      return { label: "Watch", tone: "warn" };
    case "advisory":
      return { label: "Advisory", tone: "serious" };
    case "warning":
      return { label: "Warning", tone: "critical" };
  }
}

function sourceLabel(src: ForecastStep["source"]): { text: string; tone: string } {
  switch (src) {
    case "cdip-live":
      return { text: "LIVE CDIP", tone: "ok" };
    case "pacioos-swan":
      return { text: "SWAN 5D", tone: "info" };
    case "earth2-synoptic":
      return { text: "EARTH-2 15D", tone: "warn" };
  }
}

function svgBrandMark(): string {
  return `<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1.5 10.5c2-3.4 4.2-5 6.4-5 1.8 0 2.7 1.1 2.2 2.2-.4.9-1.6 1.1-2.3.5"/><path d="M2 13c2.4-1.3 4.8-1.3 7.2 0 1.8 1 3.6.7 5.3-.5"/></svg>`;
}

function svgWaveIcon(): string {
  return `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1.5 9.5c1.8-2.6 3.7-3.8 5.5-3.8 1.5 0 2.3.9 1.9 1.9-.3.7-1.2.9-1.8.4"/><path d="M1.5 12.5c2.2-1 4.4-1 6.6 0 2.1 1 4.2.9 6.4-.4"/></svg>`;
}

function svgHazardIcon(): string {
  return `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2.2 14 13H2L8 2.2Z"/><path d="M8 6.4v3.2"/><circle cx="8" cy="11.3" r="0.6" fill="currentColor" stroke="none"/></svg>`;
}

function svgWindArrow(): string {
  return `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 13V3"/><path d="m4.5 6.5 3.5-3.5 3.5 3.5"/></svg>`;
}

function svgTideTrend(trend: "rising" | "falling" | "high" | "low"): string {
  if (trend === "rising") {
    return `<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12 12 4"/><path d="M6.5 4H12v5.5"/></svg>`;
  }
  if (trend === "falling") {
    return `<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 4l8 8"/><path d="M12 6.5V12H6.5"/></svg>`;
  }
  return `<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 8h10"/></svg>`;
}

function svgPlay(playing: boolean): string {
  if (playing) {
    return `<svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><rect x="3.5" y="2.5" width="3.2" height="11" rx="0.8"/><rect x="9.3" y="2.5" width="3.2" height="11" rx="0.8"/></svg>`;
  }
  return `<svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M4 2.8 13.2 8 4 13.2V2.8Z"/></svg>`;
}

function svgSliders(): string {
  return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" aria-hidden="true"><path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11"/><circle cx="5.5" cy="4.5" r="1.4" fill="currentColor"/><circle cx="10.5" cy="8" r="1.4" fill="currentColor"/><circle cx="7" cy="11.5" r="1.4" fill="currentColor"/></svg>`;
}

function svgWindSmall(): string {
  return `<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M2 5.5h8.2a1.8 1.8 0 1 0-1.5-2.8"/><path d="M2 8.5h10.5a1.7 1.7 0 1 1-1.4 2.7"/><path d="M2 11.5h5.8"/></svg>`;
}

function svgBeaconSmall(): string {
  return `<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 14s4.2-4 4.2-7.4a4.2 4.2 0 1 0-8.4 0C3.8 10 8 14 8 14Z"/><circle cx="8" cy="6.6" r="1.4"/></svg>`;
}

function svgClose(): string {
  return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="m4 4 8 8M12 4l-8 8"/></svg>`;
}

function svgChevronLeft(): string {
  return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 3.5 5.5 8l4.5 4.5"/></svg>`;
}

function svgChevronRight(): string {
  return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 3.5 10.5 8 6 12.5"/></svg>`;
}

function buildSparklineSvg(steps: readonly ForecastStep[], activeIndex: number): string {
  if (steps.length < 2) {
    return "";
  }
  const w = 540;
  const h = 24;
  const padY = 3;
  const maxHs = Math.max(8, ...steps.map((s) => s.hsFt));
  const maxWind = Math.max(25, ...steps.map((s) => s.windSpeedKt));
  const n = steps.length - 1;

  const hsPoints: string[] = [];
  const windPoints: string[] = [];
  let earth2StartIdx = -1;

  for (let i = 0; i < steps.length; i++) {
    const s = steps[i];
    if (earth2StartIdx < 0 && s.source === "earth2-synoptic") {
      earth2StartIdx = i;
    }
    const x = (i / n) * w;
    const yHs = h - padY - (Math.min(s.hsFt, maxHs) / maxHs) * (h - padY * 2);
    const yW = h - padY - (Math.min(s.windSpeedKt, maxWind) / maxWind) * (h - padY * 2);
    hsPoints.push(`${x.toFixed(1)},${yHs.toFixed(1)}`);
    windPoints.push(`${x.toFixed(1)},${yW.toFixed(1)}`);
  }

  const areaPath = `M 0,${h} L ${hsPoints.join(" L ")} L ${w},${h} Z`;
  const hsPath = `M ${hsPoints.join(" L ")}`;
  const windPath = `M ${windPoints.join(" L ")}`;
  const cursorX = ((Math.max(0, Math.min(n, activeIndex)) / n) * w).toFixed(1);
  const dividerX = earth2StartIdx > 0 ? ((earth2StartIdx / n) * w).toFixed(1) : null;

  return `<svg class="hk-spark-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">
    ${dividerX ? `<line x1="${dividerX}" y1="0" x2="${dividerX}" y2="${h}" stroke="rgba(210,234,242,0.28)" stroke-width="1" stroke-dasharray="2 2"/>` : ""}
    <path d="${areaPath}" fill="var(--hk-accent-wash)"/>
    <path d="${windPath}" fill="none" stroke="var(--hk-wind-gold)" stroke-width="1.2" stroke-dasharray="3 2" opacity="0.82"/>
    <path d="${hsPath}" fill="none" stroke="var(--hk-accent)" stroke-width="1.6"/>
    <line x1="${cursorX}" y1="0" x2="${cursorX}" y2="${h}" stroke="var(--hk-ink)" stroke-width="1.2" opacity="0.7"/>
  </svg>`;
}

/** Ensure all 7 canonical Ho'okipa feeds appear clearly in the Provenance Popover. */
function collectProvenanceFeeds(bundle: HookipaBundle): readonly ProvenanceFeed[] {
  const existing = [...bundle.metocean.provenance];
  const hasId = (needle: string): boolean =>
    existing.some(
      (f) =>
        f.id.toLowerCase().includes(needle) ||
        f.name.toLowerCase().includes(needle) ||
        f.sourceUrl.toLowerCase().includes(needle),
    );

  const canonicalExtras: ProvenanceFeed[] = [];
  if (!hasId("cudem")) {
    canonicalExtras.push({
      id: "noaa-cudem-3m",
      name: "NOAA NCEI CUDEM 3 m Topobathy",
      sourceUrl:
        bundle.grid.cudemUrl ??
        "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n21x00_w156x50_2021v1.tif",
      fetchedAtIso: bundle.metocean.fetchedAtIso,
      status: bundle.dataOrigin === "live-real" ? "live" : "cached",
      detail: `${bundle.grid.nx}×${bundle.grid.ny} shore-normal grid @ ${bundle.grid.dx}m (${bundle.grid.minElevM.toFixed(1)}m to +${bundle.grid.maxElevM.toFixed(1)}m)`,
      digest: bundle.grid.cudemSha256,
    });
  }
  if (!hasId("naip") && !hasId("ortho") && !hasId("usgs")) {
    canonicalExtras.push({
      id: "usgs-naip-ortho",
      name: "USGS National Map / NAIP Orthophoto",
      sourceUrl:
        bundle.grid.orthoUrl ??
        "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/export",
      fetchedAtIso: bundle.metocean.fetchedAtIso,
      status: bundle.dataOrigin === "live-real" ? "live" : "cached",
      detail: `${bundle.grid.orthoWidth ?? 1600}×${bundle.grid.orthoHeight ?? 1200} px Maui North Shore aerial drape`,
    });
  }
  if (!hasId("cdip") && !hasId("187")) {
    canonicalExtras.push({
      id: "cdip-187-pauwela",
      name: "CDIP 187 Pauwela Buoy",
      sourceUrl: "https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/realtime/187p1_rt.nc",
      fetchedAtIso: bundle.metocean.buoy.timestampIso,
      status: bundle.dataOrigin === "live-real" ? "live" : "fallback",
      detail: `Hs ${bundle.metocean.buoy.hsFt.toFixed(1)} ft @ ${bundle.metocean.buoy.tpS.toFixed(0)} s (${Math.round(bundle.metocean.buoy.dpDeg)}°)`,
    });
  }
  if (!hasId("swan")) {
    canonicalExtras.push({
      id: "pacioos-maui-swan",
      name: "PacIOOS Maui SWAN 5-Day Wave Model",
      sourceUrl:
        "https://pae-paha.pacioos.hawaii.edu/thredds/dodsC/swan_maui/SWAN_Maui_Regional_Wave_Model_best.ncd",
      fetchedAtIso: bundle.metocean.fetchedAtIso,
      status: bundle.dataOrigin === "live-real" ? "live" : "fallback",
      detail: "500 m Maui regional wave forecast (3-hr steps)",
    });
  }
  if (!hasId("wrf")) {
    canonicalExtras.push({
      id: "pacioos-wrf-3km",
      name: "PacIOOS 3 km Hawaiʻi WRF Wind",
      sourceUrl:
        "https://pae-paha.pacioos.hawaii.edu/thredds/dodsC/wrf_hi/WRF_Hawaii_Regional_Atmospheric_Model_best.ncd",
      fetchedAtIso: bundle.metocean.wind.timestampIso,
      status: bundle.dataOrigin === "live-real" ? "live" : "fallback",
      detail: `${bundle.metocean.wind.hookipaSpeedKt.toFixed(0)} kt ${compassFromDeg(bundle.metocean.wind.hookipaDirFromDeg)} · ${bundle.metocean.wind.venturiNote}`,
    });
  }
  if (!hasId("1615680") && !hasId("kahului") && !hasId("tide")) {
    canonicalExtras.push({
      id: "noaa-kahului-1615680",
      name: "NOAA CO-OPS Kahului 1615680",
      sourceUrl:
        "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?station=1615680&product=water_level&datum=MLLW",
      fetchedAtIso: bundle.metocean.fetchedAtIso,
      status: bundle.dataOrigin === "live-real" ? "live" : "fallback",
      detail: `${formatTideFt(bundle.metocean.tide.currentFtMllw)} MLLW (${bundle.metocean.tide.trend})`,
    });
  }
  if (!hasId("earth2") && !hasId("fourcast")) {
    canonicalExtras.push({
      id: "nvidia-earth2-fcn",
      name: "NVIDIA Earth-2 FourCastNet",
      sourceUrl: "https://github.com/NVIDIA/earth2studio",
      fetchedAtIso: bundle.metocean.earth2Outlook.initIso,
      status: bundle.dataOrigin === "live-real" ? "cached" : "fallback",
      detail: `${bundle.metocean.earth2Outlook.model} · ${bundle.metocean.earth2Outlook.horizonDays}-day synoptic outlook`,
    });
  }

  return [...existing, ...canonicalExtras];
}

export function mountHookipaHud(
  container: HTMLElement,
  controller: HookipaSceneController,
  bundle: HookipaBundle,
): HookipaHudController {
  const appEl = document.getElementById("app");
  let drawerCollapsed = false;
  let provenanceOpen = false;
  let activeForecastIdx = 0;
  let activeForecastStep: ForecastStep | null = null;

  const forecastSteps = bundle.metocean.forecast;
  const scenarioById = new Map(bundle.scenarios.scenarios.map((s) => [s.id, s]));

  container.innerHTML = "";

  // ── 1. Top Floating Instrument Pill ─────────────────────────────
  const topbar = document.createElement("header");
  topbar.className = "hk-glass hk-topbar";
  topbar.setAttribute("aria-label", "Hoʻokipa Virtual Twin Instrument Bar");

  const brand = document.createElement("div");
  brand.className = "hk-brand";
  brand.innerHTML = `
    <span class="hk-brand-mark">${svgBrandMark()}</span>
    <h1 class="hk-brand-title">HOʻOKIPA VIRTUAL TWIN · MAUI</h1>
  `;

  // Surf <-> Coastal Hazard segmented switch
  const modeGroup = document.createElement("div");
  modeGroup.className = "hk-segmented";
  modeGroup.setAttribute("role", "group");
  modeGroup.setAttribute("aria-label", "Twin operating mode");

  const surfBtn = document.createElement("button");
  surfBtn.type = "button";
  surfBtn.className = "hk-seg-btn";
  surfBtn.dataset.mode = "surf";
  surfBtn.innerHTML = `${svgWaveIcon()}<span>Surf</span>`;

  const hazardBtn = document.createElement("button");
  hazardBtn.type = "button";
  hazardBtn.className = "hk-seg-btn";
  hazardBtn.dataset.mode = "hazard";
  hazardBtn.innerHTML = `${svgHazardIcon()}<span>Hazard</span>`;

  modeGroup.append(surfBtn, hazardBtn);

  // Telemetry chips
  const telemetry = document.createElement("div");
  telemetry.className = "hk-telemetry";
  telemetry.setAttribute("aria-label", "Live Hoʻokipa metocean telemetry");

  const buoyChip = document.createElement("div");
  buoyChip.className = "hk-tele-chip";
  buoyChip.title = "CDIP 187 Pauwela offshore swell buoy";
  buoyChip.innerHTML = `<span class="hk-tele-key">CDIP 187</span><span class="hk-tele-val" data-role="buoy-val">--</span>`;

  const tideChip = document.createElement("div");
  tideChip.className = "hk-tele-chip";
  tideChip.title = "NOAA CO-OPS Kahului 1615680 water level (MLLW)";
  tideChip.innerHTML = `<span class="hk-tele-key">Tide</span><span class="hk-tele-val" data-role="tide-val">--</span><span class="hk-tide-trend" data-role="tide-trend"></span>`;

  const windChip = document.createElement("div");
  windChip.className = "hk-tele-chip";
  windChip.title = "PacIOOS 3 km Hawaiʻi WRF Maui Venturi wind";
  windChip.innerHTML = `<span class="hk-tele-key">Wind</span><span class="hk-tele-val" data-role="wind-val">--</span><span class="hk-wind-arrow" data-role="wind-arrow">${svgWindArrow()}</span>`;

  telemetry.append(buoyChip, tideChip, windChip);

  // Camera Preset Pills
  const presetBar = document.createElement("nav");
  presetBar.className = "hk-presets";
  presetBar.setAttribute("aria-label", "Camera presets");
  const presetButtons = new Map<CameraPresetId, HTMLButtonElement>();
  for (const preset of CAMERA_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "hk-preset-btn";
    btn.textContent = preset.label;
    btn.setAttribute("aria-pressed", "false");
    btn.addEventListener("click", () => controller.flyToPreset(preset.id));
    presetBar.append(btn);
    presetButtons.set(preset.id, btn);
  }

  // Right actions: Provenance + Drawer toggle
  const topActions = document.createElement("div");
  topActions.className = "hk-topbar-actions";

  const provBtn = document.createElement("button");
  provBtn.type = "button";
  provBtn.className = "hk-pill-btn";
  provBtn.setAttribute("aria-expanded", "false");
  provBtn.setAttribute("aria-controls", "hk-provenance-popover");
  provBtn.innerHTML = `<span class="hk-live-dot ${bundle.dataOrigin === "live-real" ? "" : "is-fallback"}" aria-hidden="true"></span><span>Feeds</span>`;

  const drawerToggleBtn = document.createElement("button");
  drawerToggleBtn.type = "button";
  drawerToggleBtn.className = "hk-pill-btn";
  drawerToggleBtn.setAttribute("aria-expanded", "true");
  drawerToggleBtn.setAttribute("aria-label", "Toggle control drawer");
  drawerToggleBtn.innerHTML = `${svgSliders()}<span>Controls</span>`;

  topActions.append(provBtn, drawerToggleBtn);

  const sep1 = document.createElement("span");
  sep1.className = "hk-sep";
  const sep2 = document.createElement("span");
  sep2.className = "hk-sep";

  topbar.append(brand, sep1, modeGroup, telemetry, sep2, presetBar, topActions);

  // ── 2. Compact Collapsible Left Control Drawer ──────────────────
  const drawer = document.createElement("aside");
  drawer.className = "hk-glass hk-drawer";
  drawer.setAttribute("aria-label", "Hoʻokipa Scenarios, Layers, and Peak Scorecard");

  const drawerReopen = document.createElement("button");
  drawerReopen.type = "button";
  drawerReopen.className = "hk-glass hk-drawer-reopen";
  drawerReopen.innerHTML = `${svgSliders()}<span>Controls &amp; Peaks</span>`;

  const drawerScroll = document.createElement("div");
  drawerScroll.className = "hk-drawer-scroll";

  // 2A. Scenario Selector + Interactive Lab
  const scenarioSection = document.createElement("section");
  scenarioSection.className = "hk-section";
  scenarioSection.innerHTML = `
    <div class="hk-section-head">
      <h2 class="hk-section-title">Scenario</h2>
      <button type="button" class="hk-icon-btn" data-role="collapse-drawer" title="Collapse controls" aria-label="Collapse controls">${svgChevronLeft()}</button>
    </div>
  `;

  const scenarioGrid = document.createElement("div");
  scenarioGrid.className = "hk-scenario-grid";
  const scenarioButtons = new Map<ScenarioId, HTMLButtonElement>();

  for (const card of SCENARIO_CARDS) {
    const desc = scenarioById.get(card.id as Exclude<ScenarioId, "interactive">);
    const sub =
      card.id === "live_now"
        ? `${bundle.metocean.buoy.hsFt.toFixed(1)}ft@${bundle.metocean.buoy.tpS.toFixed(0)}s ${compassFromDeg(bundle.metocean.buoy.dpDeg)}`
        : desc
          ? card.id === "king_tide_hazard"
            ? `${formatTideFt(desc.tideFtMllw)} · ${desc.hsFt.toFixed(0)}ft`
            : `${desc.hsFt.toFixed(1)}ft@${desc.tpS.toFixed(0)}s ${compassFromDeg(desc.dpDeg)}`
          : card.fallbackSub;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "hk-scenario-btn";
    btn.setAttribute("aria-pressed", "false");
    btn.innerHTML = `<span class="hk-scenario-name">${escapeHtml(card.name)}</span><span class="hk-scenario-sub">${escapeHtml(sub)}</span>`;
    btn.addEventListener("click", () => {
      activeForecastStep = null;
      btn.setAttribute("aria-busy", "true");
      void controller
        .setScenario(card.id)
        .catch(() => {
          // Scene controller already falls back gracefully if frame binary is absent
        })
        .finally(() => {
          btn.removeAttribute("aria-busy");
        });
      if (card.id === "king_tide_hazard" && controller.getState().mode !== "hazard") {
        controller.setMode("hazard");
      }
    });
    scenarioGrid.append(btn);
    scenarioButtons.set(card.id, btn);
  }

  const labBtn = document.createElement("button");
  labBtn.type = "button";
  labBtn.className = "hk-scenario-btn hk-scenario-btn--full";
  labBtn.setAttribute("aria-pressed", "false");
  labBtn.innerHTML = `
    <span class="hk-scenario-name">Interactive Lab</span>
    <span class="hk-scenario-sub" data-role="lab-engine">${controller.webgpuSupported ? "WebGPU 60 FPS" : "Live Sliders"}</span>
  `;
  labBtn.addEventListener("click", () => {
    activeForecastStep = null;
    void controller.setScenario("interactive");
  });
  scenarioGrid.append(labBtn);
  scenarioButtons.set("interactive", labBtn);

  // Interactive Lab sliders (expanded when scenarioId === "interactive")
  const labPanel = document.createElement("div");
  labPanel.className = "hk-lab-panel";
  labPanel.innerHTML = `
    <div class="hk-slider-row">
      <div class="hk-slider-label"><span>Swell Height</span><span class="hk-slider-val" data-role="lab-hs-val">--</span></div>
      <input type="range" class="hk-range" data-role="lab-hs" min="1.5" max="16.0" step="0.5" aria-label="Swell height in feet" />
    </div>
    <div class="hk-slider-row">
      <div class="hk-slider-label"><span>Swell Period</span><span class="hk-slider-val" data-role="lab-tp-val">--</span></div>
      <input type="range" class="hk-range" data-role="lab-tp" min="8" max="22" step="0.5" aria-label="Swell period in seconds" />
    </div>
    <div class="hk-slider-row">
      <div class="hk-slider-label"><span>Swell Direction</span><span class="hk-slider-val" data-role="lab-dir-val">--</span></div>
      <input type="range" class="hk-range" data-role="lab-dir" min="-90" max="70" step="2" aria-label="Swell direction in degrees" />
    </div>
    <div class="hk-slider-row">
      <div class="hk-slider-label"><span>Tide (MLLW)</span><span class="hk-slider-val" data-role="lab-tide-val">--</span></div>
      <input type="range" class="hk-range" data-role="lab-tide" min="-0.8" max="3.5" step="0.1" aria-label="Tide height in feet MLLW" />
    </div>
  `;

  scenarioSection.append(scenarioGrid, labPanel);

  // 2B. Visual Layer Toggles & Sun Angle
  const layersSection = document.createElement("section");
  layersSection.className = "hk-section";
  layersSection.innerHTML = `
    <div class="hk-section-head">
      <h2 class="hk-section-title">Visual Layers</h2>
      <span class="hk-section-meta" data-role="fps-meta">3D Reef</span>
    </div>
  `;

  const layerRow = document.createElement("div");
  layerRow.className = "hk-layer-row";

  const windToggle = document.createElement("button");
  windToggle.type = "button";
  windToggle.className = "hk-toggle-chip";
  windToggle.innerHTML = `${svgWindSmall()}<span>Wind</span>`;
  windToggle.addEventListener("click", () => {
    controller.setShowWindRibbons(!controller.getState().showWindRibbons);
  });

  const beaconsToggle = document.createElement("button");
  beaconsToggle.type = "button";
  beaconsToggle.className = "hk-toggle-chip";
  beaconsToggle.innerHTML = `${svgBeaconSmall()}<span>Beacons</span>`;
  beaconsToggle.addEventListener("click", () => {
    controller.setShowPeakBeacons(!controller.getState().showPeakBeacons);
  });

  const playToggle = document.createElement("button");
  playToggle.type = "button";
  playToggle.className = "hk-toggle-chip";
  playToggle.addEventListener("click", () => {
    controller.setPlaying(!controller.getState().playing);
  });

  layerRow.append(windToggle, beaconsToggle, playToggle);

  const xrayRow = document.createElement("div");
  xrayRow.className = "hk-slider-row";
  xrayRow.innerHTML = `
    <div class="hk-slider-label">
      <span>Bathymetry X-Ray</span>
      <span class="hk-slider-val" data-role="xray-val">0%</span>
    </div>
    <input type="range" class="hk-range" data-role="xray-slider" min="0" max="100" step="1" value="0" aria-label="Bathymetry X-Ray percentage" />
  `;

  const sunRow = document.createElement("div");
  sunRow.className = "hk-sun-row";
  sunRow.innerHTML = `<span class="hk-sun-label">Sun</span>`;
  const sunSeg = document.createElement("div");
  sunSeg.className = "hk-sun-seg";
  sunSeg.setAttribute("role", "group");
  sunSeg.setAttribute("aria-label", "Sun angle preset");
  const sunButtons = new Map<SunPresetId, HTMLButtonElement>();
  for (const sp of SUN_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "hk-sun-btn";
    btn.textContent = sp.label;
    btn.title = sp.title;
    btn.setAttribute("aria-pressed", "false");
    btn.addEventListener("click", () => controller.setSunPreset(sp.id));
    sunSeg.append(btn);
    sunButtons.set(sp.id, btn);
  }
  sunRow.append(sunSeg);

  layersSection.append(layerRow, xrayRow, sunRow);

  // 2C. 5-Peak Hoʻokipa Scorecard
  const peaksSection = document.createElement("section");
  peaksSection.className = "hk-section";
  peaksSection.innerHTML = `
    <div class="hk-section-head">
      <h2 class="hk-section-title" data-role="peaks-heading">5-Peak Scorecard</h2>
      <span class="hk-section-meta" data-role="peaks-sub">Click to fly</span>
    </div>
  `;

  const peakList = document.createElement("div");
  peakList.className = "hk-peak-list";
  peakList.setAttribute("role", "listbox");
  peakList.setAttribute("aria-label", "Hoʻokipa surf peaks");
  peaksSection.append(peakList);

  drawerScroll.append(scenarioSection, layersSection, peaksSection);
  drawer.append(drawerScroll);

  // ── 3. Bottom Forecast Timeline Scrubber ────────────────────────
  const timeline = document.createElement("section");
  timeline.className = "hk-glass hk-timeline";
  timeline.setAttribute("aria-label", "Forecast timeline scrubber");

  const tlHead = document.createElement("div");
  tlHead.className = "hk-timeline-head";
  tlHead.innerHTML = `
    <div class="hk-timeline-left">
      <span class="hk-badge hk-badge--ok" data-role="tl-source">LIVE CDIP</span>
      <span class="hk-timeline-time" data-role="tl-time">Live Now</span>
      <span class="hk-timeline-readout" data-role="tl-readout">--</span>
    </div>
    <div class="hk-timeline-controls">
      <button type="button" class="hk-icon-btn" data-role="tl-prev" title="Previous forecast step" aria-label="Previous forecast step">${svgChevronLeft()}</button>
      <button type="button" class="hk-icon-btn" data-role="tl-next" title="Next forecast step" aria-label="Next forecast step">${svgChevronRight()}</button>
    </div>
  `;

  const sparkWrap = document.createElement("div");
  sparkWrap.className = "hk-spark-wrap";

  const sparkHolder = document.createElement("div");
  sparkHolder.style.position = "absolute";
  sparkHolder.style.inset = "0";
  sparkHolder.style.pointerEvents = "none";

  const tlSlider = document.createElement("input");
  tlSlider.type = "range";
  tlSlider.className = "hk-timeline-range";
  tlSlider.min = "0";
  tlSlider.max = String(Math.max(0, forecastSteps.length - 1));
  tlSlider.step = "1";
  tlSlider.value = "0";
  tlSlider.setAttribute("aria-label", "Scrub 15-day swell and wind forecast");

  sparkWrap.append(sparkHolder, tlSlider);

  const tlAxis = document.createElement("div");
  tlAxis.className = "hk-timeline-axis";
  tlAxis.innerHTML = `
    <span>LIVE NOW</span>
    <span>5-DAY PACIOOS SWAN (3-HR)</span>
    <span>D6–15 EARTH-2 WIND</span>
    <span class="hk-legend-inline">
      <span class="hk-legend-dot"><span class="hk-legend-swatch" style="background:var(--hk-accent);"></span>Hs</span>
      <span class="hk-legend-dot"><span class="hk-legend-swatch" style="background:var(--hk-wind-gold);"></span>Wind</span>
    </span>
  `;

  timeline.append(tlHead, sparkWrap, tlAxis);

  // ── 4. Provenance Popover ───────────────────────────────────────
  const provBackdrop = document.createElement("div");
  provBackdrop.className = "hk-popover-backdrop";

  const provPopover = document.createElement("section");
  provPopover.id = "hk-provenance-popover";
  provPopover.className = "hk-glass hk-provenance";
  provPopover.setAttribute("role", "dialog");
  provPopover.setAttribute("aria-label", "Data Feed Provenance and Digests");

  const provFeeds = collectProvenanceFeeds(bundle);
  const feedItemsHtml = provFeeds
    .map((feed) => {
      const tone = feed.status === "live" ? "ok" : feed.status === "cached" ? "info" : "warn";
      const digestShort = feed.digest ? `SHA ${feed.digest.slice(0, 14)}…` : safeHostname(feed.sourceUrl);
      return `
        <article class="hk-feed-item">
          <div class="hk-feed-top">
            <span class="hk-feed-name">${escapeHtml(feed.name)}</span>
            <span class="hk-badge hk-badge--${tone}">${escapeHtml(feed.status)}</span>
          </div>
          <div class="hk-feed-detail">${escapeHtml(feed.detail)}</div>
          <div class="hk-feed-meta">
            <span>${escapeHtml(formatIsoFull(feed.fetchedAtIso))}</span>
            <span class="hk-feed-digest" title="${escapeHtml(feed.digest ?? feed.sourceUrl)}">${escapeHtml(digestShort)}</span>
          </div>
        </article>
      `;
    })
    .join("");

  provPopover.innerHTML = `
    <div class="hk-prov-head">
      <h2 class="hk-prov-title">Live Feed Provenance &amp; Digests</h2>
      <button type="button" class="hk-icon-btn" data-role="close-prov" aria-label="Close provenance popover">${svgClose()}</button>
    </div>
    <div class="hk-prov-body">
      <div class="hk-prov-summary">
        <span>Topobathy Grid (UTM 4N)</span>
        <strong>${bundle.grid.nx} × ${bundle.grid.ny} @ ${bundle.grid.dx}m</strong>
        <span>Elevation Span</span>
        <strong>${bundle.grid.minElevM.toFixed(1)}m .. +${bundle.grid.maxElevM.toFixed(1)}m</strong>
        <span>Bundle Origin</span>
        <strong>${bundle.dataOrigin === "live-real" ? "LIVE PUBLIC DATA" : "PREVIEW SYNTHESIS"}</strong>
      </div>
      <div class="hk-feed-list">${feedItemsHtml}</div>
    </div>
  `;

  container.append(topbar, drawer, drawerReopen, timeline, provBackdrop, provPopover);

  // ── DOM Element Queries ─────────────────────────────────────────
  const buoyValEl = topbar.querySelector<HTMLElement>('[data-role="buoy-val"]')!;
  const tideValEl = topbar.querySelector<HTMLElement>('[data-role="tide-val"]')!;
  const tideTrendEl = topbar.querySelector<HTMLElement>('[data-role="tide-trend"]')!;
  const windValEl = topbar.querySelector<HTMLElement>('[data-role="wind-val"]')!;
  const windArrowEl = topbar.querySelector<HTMLElement>('[data-role="wind-arrow"]')!;

  const labHsSlider = labPanel.querySelector<HTMLInputElement>('[data-role="lab-hs"]')!;
  const labTpSlider = labPanel.querySelector<HTMLInputElement>('[data-role="lab-tp"]')!;
  const labDirSlider = labPanel.querySelector<HTMLInputElement>('[data-role="lab-dir"]')!;
  const labTideSlider = labPanel.querySelector<HTMLInputElement>('[data-role="lab-tide"]')!;
  const labHsVal = labPanel.querySelector<HTMLElement>('[data-role="lab-hs-val"]')!;
  const labTpVal = labPanel.querySelector<HTMLElement>('[data-role="lab-tp-val"]')!;
  const labDirVal = labPanel.querySelector<HTMLElement>('[data-role="lab-dir-val"]')!;
  const labTideVal = labPanel.querySelector<HTMLElement>('[data-role="lab-tide-val"]')!;
  const labEngineEl = labBtn.querySelector<HTMLElement>('[data-role="lab-engine"]')!;

  const xraySlider = layersSection.querySelector<HTMLInputElement>('[data-role="xray-slider"]')!;
  const xrayValEl = layersSection.querySelector<HTMLElement>('[data-role="xray-val"]')!;
  const fpsMetaEl = layersSection.querySelector<HTMLElement>('[data-role="fps-meta"]')!;

  const peaksHeadingEl = peaksSection.querySelector<HTMLElement>('[data-role="peaks-heading"]')!;
  const peaksSubEl = peaksSection.querySelector<HTMLElement>('[data-role="peaks-sub"]')!;

  const tlSourceEl = tlHead.querySelector<HTMLElement>('[data-role="tl-source"]')!;
  const tlTimeEl = tlHead.querySelector<HTMLElement>('[data-role="tl-time"]')!;
  const tlReadoutEl = tlHead.querySelector<HTMLElement>('[data-role="tl-readout"]')!;
  const tlPrevBtn = tlHead.querySelector<HTMLButtonElement>('[data-role="tl-prev"]')!;
  const tlNextBtn = tlHead.querySelector<HTMLButtonElement>('[data-role="tl-next"]')!;

  const collapseBtn = scenarioSection.querySelector<HTMLButtonElement>('[data-role="collapse-drawer"]')!;
  const closeProvBtn = provPopover.querySelector<HTMLButtonElement>('[data-role="close-prov"]')!;

  // ── Renderers ───────────────────────────────────────────────────
  function renderTelemetry(state: HookipaSceneState): void {
    let hsFt = bundle.metocean.buoy.hsFt;
    let tpS = bundle.metocean.buoy.tpS;
    let dpDeg = bundle.metocean.buoy.dpDeg;
    let tideFt = bundle.metocean.tide.currentFtMllw;
    let windKt = bundle.metocean.wind.hookipaSpeedKt;
    let windDirDeg = bundle.metocean.wind.hookipaDirFromDeg;

    if (activeForecastStep) {
      hsFt = activeForecastStep.hsFt;
      tpS = activeForecastStep.tpS;
      dpDeg = activeForecastStep.dpDeg;
      tideFt = activeForecastStep.tideFtMllw;
      windKt = activeForecastStep.windSpeedKt;
      windDirDeg = activeForecastStep.windDirFromDeg;
    } else if (state.scenarioId === "interactive") {
      hsFt = state.interactiveParams.hsM / 0.3048;
      tpS = state.interactiveParams.tpS;
      dpDeg = state.interactiveParams.dirDeg;
      tideFt = state.interactiveParams.tideFt;
      windKt = state.interactiveParams.windKt;
      windDirDeg = state.interactiveParams.windDirDeg;
    } else if (state.scenarioId !== "live_now") {
      const desc = scenarioById.get(state.scenarioId);
      if (desc) {
        hsFt = desc.hsFt;
        tpS = desc.tpS;
        dpDeg = desc.dpDeg;
        tideFt = desc.tideFtMllw;
        windKt = desc.windSpeedKt;
        windDirDeg = desc.windDirFromDeg;
      }
    }

    buoyValEl.textContent = `${hsFt.toFixed(1)}ft@${tpS.toFixed(0)}s ${compassFromDeg(dpDeg)} ${Math.round(normalizeDeg(dpDeg))}°`;
    tideValEl.textContent = `${formatTideFt(tideFt)} MLLW`;
    tideTrendEl.innerHTML = svgTideTrend(bundle.metocean.tide.trend);
    windValEl.textContent = `${Math.round(windKt)}kt ${compassFromDeg(windDirDeg)}`;
    // Point arrow in the direction the wind is blowing toward
    const blowToDeg = normalizeDeg(windDirDeg + 180);
    windArrowEl.style.transform = `rotate(${blowToDeg}deg)`;
    windChip.title = `Maui Venturi Wind: ${Math.round(windKt)} kt from ${Math.round(normalizeDeg(windDirDeg))}° (${compassFromDeg(windDirDeg)})`;
  }

  function renderPeaks(state: HookipaSceneState): void {
    const activePeaks = controller.getActivePeaks();
    const byId = new Map(activePeaks.map((p) => [p.id, p]));
    const ordered = PEAK_ORDER.map((id) => byId.get(id)).filter((p): p is PeakSurfMetrics => Boolean(p));
    const listToRender = ordered.length > 0 ? ordered : activePeaks;

    peaksHeadingEl.textContent = state.mode === "hazard" ? "Coastal Run-Up" : "5-Peak Scorecard";
    peaksSubEl.textContent = state.mode === "hazard" ? "R2% · Risk" : "Face · Peel";

    peakList.innerHTML = "";
    for (const peak of listToRender) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "hk-peak-row";
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", String(state.selectedPeak === peak.id));
      btn.dataset.peakId = peak.id;

      if (state.mode === "hazard") {
        const hb = hazardBadge(peak.overtoppingRisk);
        const r2Ft = peak.r2RunupM / 0.3048;
        btn.innerHTML = `
          <div class="hk-peak-main">
            <div class="hk-peak-name-line">
              <span class="hk-peak-name">${escapeHtml(peak.name)}</span>
            </div>
            <span class="hk-peak-sub">reef ${peak.reefDepthM.toFixed(1)}m · rip ${peak.ripSpeedKt.toFixed(1)}kt</span>
          </div>
          <div class="hk-peak-right">
            <span class="hk-peak-metric">R2% ${peak.r2RunupM.toFixed(1)}m (${r2Ft.toFixed(0)}ft)</span>
            <span class="hk-badge hk-badge--${hb.tone}">${hb.label}</span>
          </div>
        `;
      } else {
        const gb = groomingBadge(peak);
        btn.innerHTML = `
          <div class="hk-peak-main">
            <div class="hk-peak-name-line">
              <span class="hk-peak-name">${escapeHtml(peak.name)}</span>
            </div>
            <span class="hk-peak-sub">peel ${Math.round(peak.peelAngleDeg)}° · rip ${peak.ripSpeedKt.toFixed(1)}kt</span>
          </div>
          <div class="hk-peak-right">
            <span class="hk-peak-metric">${peak.faceHeightFt.toFixed(1)}ft</span>
            <span class="hk-badge hk-badge--${gb.tone}">${gb.label}</span>
          </div>
        `;
      }

      btn.addEventListener("click", () => {
        controller.selectPeak(peak.id);
        controller.flyToPeak(peak.id);
      });
      peakList.append(btn);
    }
  }

  function renderTimeline(): void {
    if (forecastSteps.length === 0) {
      timeline.style.display = "none";
      return;
    }
    const idx = Math.max(0, Math.min(forecastSteps.length - 1, activeForecastIdx));
    const step = forecastSteps[idx];
    const badge = sourceLabel(step.source);

    tlSourceEl.textContent = badge.text;
    tlSourceEl.className = `hk-badge hk-badge--${badge.tone}`;

    if (step.hoursFromNow <= 0) {
      tlTimeEl.textContent = "Live Now";
    } else if (step.hoursFromNow < 120) {
      tlTimeEl.textContent = `+${Math.round(step.hoursFromNow)}h · ${formatIsoShort(step.isoTime)}`;
    } else {
      const dayNum = Math.round(step.hoursFromNow / 24);
      tlTimeEl.textContent = `Day ${dayNum} · ${formatIsoShort(step.isoTime)}`;
    }

    tlReadoutEl.textContent = `${step.hsFt.toFixed(1)}ft @ ${step.tpS.toFixed(0)}s ${compassFromDeg(step.dpDeg)} · ${Math.round(step.windSpeedKt)}kt ${compassFromDeg(step.windDirFromDeg)}`;
    tlSlider.value = String(idx);
    sparkHolder.innerHTML = buildSparklineSvg(forecastSteps, idx);
    tlPrevBtn.disabled = idx <= 0;
    tlNextBtn.disabled = idx >= forecastSteps.length - 1;
  }

  function syncFromState(state: HookipaSceneState): void {
    if (appEl) {
      appEl.dataset.mode = state.mode;
    }

    surfBtn.setAttribute("aria-pressed", String(state.mode === "surf"));
    hazardBtn.setAttribute("aria-pressed", String(state.mode === "hazard"));

    for (const [id, btn] of presetButtons) {
      btn.setAttribute("aria-pressed", String(state.activePreset === id));
    }

    for (const [id, btn] of scenarioButtons) {
      btn.setAttribute("aria-pressed", String(state.scenarioId === id));
    }

    labPanel.classList.toggle("is-open", state.scenarioId === "interactive");
    labEngineEl.textContent = state.webgpuActive
      ? "WebGPU 60 FPS"
      : state.webgpuSupported
        ? "WebGPU Ready"
        : "Live Synthesis";

    const hsFt = state.interactiveParams.hsM / 0.3048;
    const dirNorm = Math.round(normalizeDeg(state.interactiveParams.dirDeg));
    labHsSlider.value = hsFt.toFixed(1);
    labHsVal.textContent = `${hsFt.toFixed(1)}ft (${state.interactiveParams.hsM.toFixed(1)}m)`;
    labTpSlider.value = state.interactiveParams.tpS.toFixed(1);
    labTpVal.textContent = `${state.interactiveParams.tpS.toFixed(1)}s`;
    labDirSlider.value = String(dirToSlider(state.interactiveParams.dirDeg));
    labDirVal.textContent = `${dirNorm}° ${compassFromDeg(dirNorm)}`;
    labTideSlider.value = state.interactiveParams.tideFt.toFixed(1);
    labTideVal.textContent = formatTideFt(state.interactiveParams.tideFt);

    windToggle.setAttribute("aria-pressed", String(state.showWindRibbons));
    beaconsToggle.setAttribute("aria-pressed", String(state.showPeakBeacons));
    playToggle.setAttribute("aria-pressed", String(state.playing));
    playToggle.innerHTML = `${svgPlay(state.playing)}<span>${state.playing ? "Pause" : "Play"}</span>`;

    const xrayPct = Math.round(state.bathyXray * 100);
    xraySlider.value = String(xrayPct);
    xrayValEl.textContent = `${xrayPct}%`;

    for (const [id, btn] of sunButtons) {
      btn.setAttribute("aria-pressed", String(state.sunPreset === id));
    }

    fpsMetaEl.textContent = state.fpsEstimate > 0 ? `${Math.round(state.fpsEstimate)} FPS` : "3D Reef";

    renderTelemetry(state);
    renderPeaks(state);
  }

  // ── Event Wiring ────────────────────────────────────────────────
  function setModeFromUi(mode: AppMode): void {
    controller.setMode(mode);
  }

  surfBtn.addEventListener("click", () => setModeFromUi("surf"));
  hazardBtn.addEventListener("click", () => setModeFromUi("hazard"));

  function setDrawerCollapsed(next: boolean): void {
    drawerCollapsed = next;
    drawer.classList.toggle("is-collapsed", drawerCollapsed);
    drawerReopen.classList.toggle("is-visible", drawerCollapsed);
    drawerToggleBtn.setAttribute("aria-expanded", String(!drawerCollapsed));
  }

  drawerToggleBtn.addEventListener("click", () => setDrawerCollapsed(!drawerCollapsed));
  collapseBtn.addEventListener("click", () => setDrawerCollapsed(true));
  drawerReopen.addEventListener("click", () => setDrawerCollapsed(false));

  function setProvenanceOpen(open: boolean): void {
    provenanceOpen = open;
    provPopover.classList.toggle("is-open", open);
    provBackdrop.classList.toggle("is-open", open);
    provBtn.setAttribute("aria-expanded", String(open));
  }

  provBtn.addEventListener("click", () => setProvenanceOpen(!provenanceOpen));
  closeProvBtn.addEventListener("click", () => setProvenanceOpen(false));
  provBackdrop.addEventListener("click", () => setProvenanceOpen(false));

  const onKeyDown = (ev: KeyboardEvent): void => {
    if (ev.key === "Escape" && provenanceOpen) {
      setProvenanceOpen(false);
    }
  };
  window.addEventListener("keydown", onKeyDown);

  // Interactive Lab sliders
  const applyLabChange = (): void => {
    activeForecastStep = null;
    const hsFt = Number(labHsSlider.value);
    const tpS = Number(labTpSlider.value);
    const dirDeg = sliderToDir(Number(labDirSlider.value));
    const tideFt = Number(labTideSlider.value);
    controller.setInteractiveParams({
      hsM: hsFt * 0.3048,
      tpS,
      dirDeg,
      tideFt,
    });
  };

  labHsSlider.addEventListener("input", applyLabChange);
  labTpSlider.addEventListener("input", applyLabChange);
  labDirSlider.addEventListener("input", applyLabChange);
  labTideSlider.addEventListener("input", applyLabChange);

  // Bathymetry X-Ray slider
  xraySlider.addEventListener("input", () => {
    controller.setBathyXray(Number(xraySlider.value) / 100);
  });

  // Forecast timeline scrubber
  function selectForecastStep(idx: number): void {
    if (forecastSteps.length === 0) return;
    const clamped = Math.max(0, Math.min(forecastSteps.length - 1, idx));
    activeForecastIdx = clamped;
    activeForecastStep = forecastSteps[clamped];
    renderTimeline();
    controller.setForecastStep(activeForecastStep);
    renderTelemetry(controller.getState());
  }

  tlSlider.addEventListener("input", () => selectForecastStep(Number(tlSlider.value)));
  tlPrevBtn.addEventListener("click", () => selectForecastStep(activeForecastIdx - 1));
  tlNextBtn.addEventListener("click", () => selectForecastStep(activeForecastIdx + 1));

  // Subscribe to scene controller updates
  const unsubState = controller.onStateChange(syncFromState);
  const unsubPeak = controller.onPeakSelect(() => {
    renderPeaks(controller.getState());
  });

  // Initial render
  renderTimeline();
  syncFromState(controller.getState());

  return {
    setDrawerCollapsed,
    setProvenanceOpen,
    dispose(): void {
      window.removeEventListener("keydown", onKeyDown);
      unsubState();
      unsubPeak();
      container.innerHTML = "";
    },
  };
}
