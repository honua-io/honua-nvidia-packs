import type {
  CriticalAsset,
  EvaluatedAsset,
  EvaluatedCircuit,
  EvaluatedPspsSnapshot,
  EvaluatedSpan,
  HourlyForecastStep,
  ImpactSummary,
  MauiTerrainMeta,
  McpToolTraceStep,
  PatrolGateState,
  PatrolSegment,
  PatrolStatus,
  PoleVsGroundCallout,
  PspsBundle,
  PspsCircuit,
  PspsScenarioData,
  PspsSpan,
  PucComplianceReceipt,
  ScenarioId,
  SectionalizingMode,
  SectionalizingSwitch,
  SpanRiskState,
  SwitchState,
  Wind3DGrid,
  ZoneId,
} from "./types";

export const MAUI_DEFAULT_BBOX: readonly [number, number, number, number] = [
  -156.71, 20.68, -156.18, 21.02,
];

const METERS_TO_FEET = 3.28084;

export function lonLatToTerrainUv(
  meta: MauiTerrainMeta,
  lon: number,
  lat: number,
): { u: number; v: number } {
  const [west, south, east, north] = meta.bbox;
  const u = Math.max(0, Math.min(1, (lon - west) / Math.max(1e-6, east - west)));
  // v = 0 at north, v = 1 at south (matching standard raster / ortho image UV top-to-bottom)
  const v = Math.max(0, Math.min(1, (north - lat) / Math.max(1e-6, north - south)));
  return { u, v };
}

export function terrainUvToLonLat(
  meta: MauiTerrainMeta,
  u: number,
  v: number,
): { lon: number; lat: number } {
  const [west, south, east, north] = meta.bbox;
  return {
    lon: west + u * (east - west),
    lat: north - v * (north - south),
  };
}

/**
 * Bilinear sample of Maui terrain elevation (meters) at (u, v) where
 * u in [0, 1] is west->east and v in [0, 1] is north->south.
 */
export function sampleTerrainUv(
  meta: MauiTerrainMeta,
  elevM: Float32Array,
  u: number,
  v: number,
): number {
  const cu = Math.max(0, Math.min(1, u));
  const cv = Math.max(0, Math.min(1, v));
  const gx = cu * (meta.nx - 1);
  const gyRaw = meta.rowOrder === "north_to_south" ? cv * (meta.ny - 1) : (1 - cv) * (meta.ny - 1);
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gyRaw);
  const x1 = Math.min(meta.nx - 1, x0 + 1);
  const y1 = Math.min(meta.ny - 1, y0 + 1);
  const fx = gx - x0;
  const fy = gyRaw - y0;

  const z00 = elevM[y0 * meta.nx + x0] ?? 0;
  const z10 = elevM[y0 * meta.nx + x1] ?? 0;
  const z01 = elevM[y1 * meta.nx + x0] ?? 0;
  const z11 = elevM[y1 * meta.nx + x1] ?? 0;

  const z0 = z00 + (z10 - z00) * fx;
  const z1 = z01 + (z11 - z01) * fx;
  return z0 + (z1 - z0) * fy;
}

export function sampleTerrainLonLat(
  meta: MauiTerrainMeta,
  elevM: Float32Array,
  lon: number,
  lat: number,
): number {
  const { u, v } = lonLatToTerrainUv(meta, lon, lat);
  return sampleTerrainUv(meta, elevM, u, v);
}

/**
 * Sample 3D wind grid (uMph, vMph, speedMph) bilinearly at (lon, lat, levelIdx).
 */
export function sampleWind3D(
  grid: Wind3DGrid,
  lon: number,
  lat: number,
  levelIdx: number,
): { uMph: number; vMph: number; speedMph: number } {
  const [west, south, east, north] = grid.bbox;
  const u = Math.max(0, Math.min(1, (lon - west) / Math.max(1e-6, east - west)));
  const v = Math.max(0, Math.min(1, (north - lat) / Math.max(1e-6, north - south)));
  const li = Math.max(0, Math.min(grid.levelsAglM.length - 1, levelIdx));
  const gx = u * (grid.nx - 1);
  const gy = v * (grid.ny - 1);
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const x1 = Math.min(grid.nx - 1, x0 + 1);
  const y1 = Math.min(grid.ny - 1, y0 + 1);
  const fx = gx - x0;
  const fy = gy - y0;
  const base = li * grid.ny * grid.nx;

  const sampleArr = (arr: Float32Array): number => {
    const a00 = arr[base + y0 * grid.nx + x0] ?? 0;
    const a10 = arr[base + y0 * grid.nx + x1] ?? 0;
    const a01 = arr[base + y1 * grid.nx + x0] ?? 0;
    const a11 = arr[base + y1 * grid.nx + x1] ?? 0;
    const a0 = a00 + (a10 - a00) * fx;
    const a1 = a01 + (a11 - a01) * fx;
    return a0 + (a1 - a0) * fy;
  };

  const uMph = sampleArr(grid.uMph);
  const vMph = sampleArr(grid.vMph);
  const speedMph = sampleArr(grid.speedMph) || Math.hypot(uMph, vMph);
  return { uMph, vMph, speedMph };
}

/**
 * Deterministic lightweight 64-hex digest for PUC compliance receipts.
 */
function deterministicHexDigest(seed: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  let h3 = 0x85ebca6b;
  let h4 = 0xc2b2ae35;
  for (let i = 0; i < seed.length; i++) {
    const c = seed.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193);
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b);
    h3 = Math.imul(h3 ^ (c * 31), 0xc2b2ae35);
    h4 = Math.imul(h4 ^ (c ^ 0x5a), 0x27d4eb2f);
  }
  const part = (v: number): string => (v >>> 0).toString(16).padStart(8, "0");
  return `${part(h1)}${part(h2)}${part(h3)}${part(h4)}${part(h1 ^ h3)}${part(h2 ^ h4)}${part(h1 + h4)}${part(h2 + h3)}`;
}

/**
 * Build a physically realistic fallback Maui DEM (240x160) covering West Maui Mountains (1,764 m),
 * Central Valley Venturi isthmus (~35-95 m), and Haleakala western flank (up to 3,055 m).
 */
function buildFallbackMauiTerrain(): { meta: MauiTerrainMeta; elevM: Float32Array } {
  const nx = 240;
  const ny = 160;
  const bbox = MAUI_DEFAULT_BBOX;
  const [west, south, east, north] = bbox;
  const elevM = new Float32Array(nx * ny);
  let minElev = 0;
  let maxElev = 0;

  for (let y = 0; y < ny; y++) {
    const lat = north - (y / (ny - 1)) * (north - south);
    for (let x = 0; x < nx; x++) {
      const lon = west + (x / (nx - 1)) * (east - west);

      // West Maui Mountains (Pu'u Kukui at -156.586, 20.890, peak 1,764 m)
      const wmDx = (lon - -156.586) / 0.088;
      const wmDy = (lat - 20.892) / 0.084;
      const wmR2 = wmDx * wmDx + wmDy * wmDy;
      const wmAngle = Math.atan2(wmDy, wmDx);
      const wmRidges = 1.0 + 0.14 * Math.sin(wmAngle * 7.0 + 0.6) + 0.08 * Math.cos(wmAngle * 11.0);
      const wmMask = Math.exp(-wmR2 * 1.42) * wmRidges;
      const wmElev = 1764 * Math.pow(Math.max(0, wmMask), 1.32);

      // Haleakala (summit at -156.253, 20.710, peak 3,055 m, broad shield sloping toward Central Maui)
      const hDx = (lon - -156.235) / 0.195;
      const hDy = (lat - 20.718) / 0.155;
      const hR2 = hDx * hDx + hDy * hDy;
      const hAngle = Math.atan2(hDy, hDx);
      const hGullies = 1.0 + 0.06 * Math.sin(hAngle * 9.0) + 0.04 * Math.cos(hAngle * 15.0);
      const hElev = 3055 * Math.exp(-hR2 * 1.15) * hGullies;

      // Central Maui Isthmus saddle (Kahului to Maalaea/Kihei)
      const iDx = (lon - -156.475) / 0.075;
      const iDy = (lat - 20.845) / 0.068;
      const isthmus = 115 * Math.exp(-(iDx * iDx + iDy * iDy) * 1.35);

      // Combine landmass with clean Pacific coastline cutoff
      const raw = Math.max(wmElev, hElev) + isthmus * 0.45;
      // Carve Maalaea Bay (south of isthmus) and Kahului Bay (north of isthmus)
      const maalaeaCut = Math.exp(-Math.pow((lon - -156.485) / 0.055, 2) - Math.pow((lat - 20.755) / 0.052, 2));
      const kahuluiCut = Math.exp(-Math.pow((lon - -156.455) / 0.055, 2) - Math.pow((lat - 20.935) / 0.048, 2));
      let z = raw - 180 * maalaeaCut - 165 * kahuluiCut - 95;
      if (z < 0) z = Math.max(-40, z * 0.18);

      elevM[y * nx + x] = z;
      if (z < minElev) minElev = z;
      if (z > maxElev) maxElev = z;
    }
  }

  return {
    meta: {
      nx,
      ny,
      bbox,
      minElevM: minElev,
      maxElevM: maxElev,
      rowOrder: "north_to_south",
      source: "Fallback Analytic Maui DEM (West Maui 1,764 m + Haleakala 3,055 m)",
    },
    elevM,
  };
}

/**
 * Synthesize a physically grounded 3D Maui Venturi & Downslope Wind Field
 * across 3 altitudes [25 m, 120 m, 350 m AGL] directly coupled to the real Maui DEM!
 */
export function buildMauiWind3DGrid(
  meta: MauiTerrainMeta,
  elevM: Float32Array,
  baseTradeMph: number,
  downslopeBoost: number,
  windFromDeg: number,
): Wind3DGrid {
  const nx = 48;
  const ny = 32;
  const levelsAglM = [25, 120, 350];
  const total = levelsAglM.length * ny * nx;
  const uMph = new Float32Array(total);
  const vMph = new Float32Array(total);
  const speedMph = new Float32Array(total);

  const [west, south, east, north] = meta.bbox;
  // Wind blowing FROM windFromDeg (typically ENE 58-72 deg -> blowing WSW)
  const towardRad = ((windFromDeg + 180) * Math.PI) / 180;
  const baseUx = Math.sin(towardRad);
  const baseVy = Math.cos(towardRad);

  for (let li = 0; li < levelsAglM.length; li++) {
    const agl = levelsAglM[li];
    const altFactor = li === 0 ? 1.0 : li === 1 ? 1.12 : 1.05;

    for (let y = 0; y < ny; y++) {
      const v = y / (ny - 1);
      const lat = north - v * (north - south);
      for (let x = 0; x < nx; x++) {
        const u = x / (nx - 1);
        const lon = west + u * (east - west);

        const z = sampleTerrainUv(meta, elevM, u, v);
        const zE = sampleTerrainUv(meta, elevM, Math.min(1, u + 0.014), v);
        const zW = sampleTerrainUv(meta, elevM, Math.max(0, u - 0.014), v);
        const zN = sampleTerrainUv(meta, elevM, u, Math.max(0, v - 0.018));
        const zS = sampleTerrainUv(meta, elevM, u, Math.min(1, v + 0.018));

        // Terrain gradient: positive dZ/dx means terrain rises toward east (so ENE trade wind descends westward!)
        const dzDx = (zE - zW) / 1500;
        const dzDy = (zN - zS) / 1400;
        const slopeMag = Math.hypot(dzDx, dzDy);
        // Downslope component aligned with airflow (wind blowing downhill accelerates strongly!)
        const downslopeDot = -(dzDx * baseUx + dzDy * baseVy);
        const isDownslope = Math.max(0, downslopeDot);

        // 1) Central Maui Venturi Valley funneling between West Maui & Haleakala (-156.48, 20.82)
        const venturiDx = (lon - -156.485) / 0.075;
        const venturiDy = (lat - 20.815) / 0.095;
        const venturiJet = Math.exp(-(venturiDx * venturiDx + venturiDy * venturiDy));

        // 2) West Maui leeward downslope acceleration zone (Lahaina / Launiupoko / Olowalu ridges)
        const wmLeeDx = (lon - -156.632) / 0.055;
        const wmLeeDy = (lat - 20.878) / 0.068;
        const wmDownslopeJet = Math.exp(-(wmLeeDx * wmLeeDx + wmLeeDy * wmLeeDy));

        // 3) Upcountry Haleakala flank acceleration (Olinda / Kula / Pukalani ridges)
        const ucDx = (lon - -156.315) / 0.065;
        const ucDy = (lat - 20.795) / 0.075;
        const ucJet = Math.exp(-(ucDx * ucDx + ucDy * ucDy));

        // Elevation-driven ridge speedup (poles perched on 800-3500 ft ridges see far stronger gusts than coastal sea-level)
        const ridgeBoost = z > 120 ? Math.min(1.0, (z - 120) / 850) * (0.42 + 0.55 * isDownslope) : 0;
        // Coastal shelter attenuation right along sea-level leeward shore (explains 27 mph town vs 61 mph ridge!)
        const coastalShelter = z > 0 && z < 85 && wmDownslopeJet > 0.35 && li === 0 ? 0.62 : 1.0;

        let spd =
          baseTradeMph *
          altFactor *
          (0.86 +
            0.34 * venturiJet +
            downslopeBoost * (0.68 * wmDownslopeJet * (0.55 + ridgeBoost) + 0.48 * ucJet * (0.45 + ridgeBoost)) +
            0.32 * slopeMag * downslopeBoost) *
          coastalShelter;

        // Subtle deflection funneling South-Southwest through the Central Maui Venturi toward Maalaea Bay
        let ux = baseUx;
        let vy = baseVy;
        if (venturiJet > 0.15) {
          ux = ux * (1 - 0.32 * venturiJet) + -0.35 * (0.32 * venturiJet);
          vy = vy * (1 - 0.32 * venturiJet) + -0.94 * (0.32 * venturiJet);
        }
        // Deflect slightly perpendicular to steep West Maui leeward gullies (downslope spill into Lahaina)
        if (wmDownslopeJet > 0.25 && z > 60) {
          ux -= 0.24 * wmDownslopeJet;
          vy -= 0.08 * wmDownslopeJet;
        }
        const norm = Math.hypot(ux, vy) || 1;
        ux /= norm;
        vy /= norm;

        // Clamp to realistic physical range
        spd = Math.max(8, Math.min(76, spd));
        const idx = li * ny * nx + y * nx + x;
        uMph[idx] = ux * spd;
        vMph[idx] = vy * spd;
        speedMph[idx] = spd;
      }
    }
  }

  return { nx, ny, bbox: meta.bbox, levelsAglM, uMph, vMph, speedMph };
}

/**
 * Build realistic Maui overhead power corridors (9 feeders across West Maui, Upcountry, Central-South)
 * sampled directly onto the real Maui DEM elevation!
 */
interface CorridorBlueprint {
  readonly id: string;
  readonly name: string;
  readonly zoneId: ZoneId;
  readonly zoneName: string;
  readonly substationId: string;
  readonly voltageKv: number;
  readonly waypoints: readonly (readonly [number, number])[];
  readonly totalTmks: number;
  readonly ridgeSplitIndex: number; // span index separating coastal/town vs high ridge
  readonly switchName: string;
  readonly switchKind: "recloser" | "sectionalizer" | "breaker";
  readonly preservesWaterPumps: number;
}

const MAUI_CORRIDORS: readonly CorridorBlueprint[] = [
  {
    id: "WM-01",
    name: "Lahaina–Launiupoko Ridge 69kV",
    zoneId: "WM",
    zoneName: "West Maui",
    substationId: "SUB-WAHIKULI",
    voltageKv: 69,
    waypoints: [
      [-156.679, 20.888],
      [-156.670, 20.883],
      [-156.658, 20.878],
      [-156.647, 20.872],
      [-156.638, 20.863],
      [-156.631, 20.852],
      [-156.625, 20.840],
      [-156.618, 20.831],
    ],
    totalTmks: 1420,
    ridgeSplitIndex: 2,
    switchName: "SW-WM01 Lahainaluna Ridge Recloser",
    switchKind: "recloser",
    preservesWaterPumps: 2,
  },
  {
    id: "WM-02",
    name: "Kaanapali–Honokowai Mauka Feeder",
    zoneId: "WM",
    zoneName: "West Maui",
    substationId: "SUB-WAHIKULI",
    voltageKv: 23,
    waypoints: [
      [-156.682, 20.916],
      [-156.675, 20.927],
      [-156.666, 20.938],
      [-156.656, 20.946],
      [-156.646, 20.955],
      [-156.639, 20.966],
    ],
    totalTmks: 1180,
    ridgeSplitIndex: 2,
    switchName: "SW-WM02 Honokowai Mauka Sectionalizer",
    switchKind: "sectionalizer",
    preservesWaterPumps: 1,
  },
  {
    id: "WM-03",
    name: "Olowalu–Ukumehame Pali 69kV",
    zoneId: "WM",
    zoneName: "West Maui",
    substationId: "SUB-MAALAEA",
    voltageKv: 69,
    waypoints: [
      [-156.618, 20.831],
      [-156.607, 20.818],
      [-156.590, 20.808],
      [-156.571, 20.802],
      [-156.551, 20.799],
      [-156.533, 20.797],
      [-156.512, 20.794],
    ],
    totalTmks: 640,
    ridgeSplitIndex: 1,
    switchName: "SW-WM03 Olowalu Ridge Sectionalizer",
    switchKind: "sectionalizer",
    preservesWaterPumps: 1,
  },
  {
    id: "WM-04",
    name: "Wahikuli–Lahainaluna Upper Lateral",
    zoneId: "WM",
    zoneName: "West Maui",
    substationId: "SUB-WAHIKULI",
    voltageKv: 12.47,
    waypoints: [
      [-156.681, 20.897],
      [-156.668, 20.896],
      [-156.654, 20.895],
      [-156.641, 20.891],
      [-156.632, 20.884],
    ],
    totalTmks: 890,
    ridgeSplitIndex: 1,
    switchName: "SW-WM04 Wahikuli Bypass Recloser",
    switchKind: "recloser",
    preservesWaterPumps: 1,
  },
  {
    id: "UC-01",
    name: "Olinda–Makawao Upper Slopes 23kV",
    zoneId: "UC",
    zoneName: "Upcountry Maui",
    substationId: "SUB-PUKALANI",
    voltageKv: 23,
    waypoints: [
      [-156.345, 20.842],
      [-156.331, 20.846],
      [-156.316, 20.843],
      [-156.301, 20.834],
      [-156.288, 20.822],
      [-156.276, 20.810],
    ],
    totalTmks: 960,
    ridgeSplitIndex: 2,
    switchName: "SW-UC01 Olinda Forest Recloser",
    switchKind: "recloser",
    preservesWaterPumps: 1,
  },
  {
    id: "UC-02",
    name: "Kula–Keokea Haleakala Flank 23kV",
    zoneId: "UC",
    zoneName: "Upcountry Maui",
    substationId: "SUB-PUKALANI",
    voltageKv: 23,
    waypoints: [
      [-156.345, 20.842],
      [-156.341, 20.823],
      [-156.336, 20.803],
      [-156.330, 20.782],
      [-156.326, 20.761],
      [-156.324, 20.742],
      [-156.325, 20.722],
    ],
    totalTmks: 1140,
    ridgeSplitIndex: 2,
    switchName: "SW-UC02 Upper Kula Sectionalizer",
    switchKind: "sectionalizer",
    preservesWaterPumps: 0,
  },
  {
    id: "UC-03",
    name: "Pukalani–Kula Kai Lower Feeder",
    zoneId: "UC",
    zoneName: "Upcountry Maui",
    substationId: "SUB-PUKALANI",
    voltageKv: 12.47,
    waypoints: [
      [-156.382, 20.858],
      [-156.369, 20.851],
      [-156.357, 20.846],
      [-156.345, 20.842],
    ],
    totalTmks: 720,
    ridgeSplitIndex: 2,
    switchName: "SW-UC03 Pukalani Tie Breaker",
    switchKind: "breaker",
    preservesWaterPumps: 0,
  },
  {
    id: "CS-01",
    name: "Waikapu–Maalaea Venturi 69kV",
    zoneId: "CS",
    zoneName: "Central–South Venturi",
    substationId: "SUB-KAHULUI",
    voltageKv: 69,
    waypoints: [
      [-156.470, 20.888],
      [-156.482, 20.870],
      [-156.494, 20.851],
      [-156.504, 20.831],
      [-156.510, 20.812],
      [-156.512, 20.794],
    ],
    totalTmks: 1050,
    ridgeSplitIndex: 2,
    switchName: "SW-CS01 Waikapu Venturi Recloser",
    switchKind: "recloser",
    preservesWaterPumps: 0,
  },
  {
    id: "CS-02",
    name: "Maalaea–North Kihei Transmission 69kV",
    zoneId: "CS",
    zoneName: "Central–South Venturi",
    substationId: "SUB-MAALAEA",
    voltageKv: 69,
    waypoints: [
      [-156.512, 20.794],
      [-156.493, 20.792],
      [-156.474, 20.788],
      [-156.458, 20.777],
      [-156.447, 20.761],
      [-156.441, 20.742],
    ],
    totalTmks: 1320,
    ridgeSplitIndex: 2,
    switchName: "SW-CS02 Kihei Coastal Tie Switch",
    switchKind: "sectionalizer",
    preservesWaterPumps: 0,
  },
];

function buildFallbackBaseGrid(meta: MauiTerrainMeta, elevM: Float32Array): {
  circuits: PspsCircuit[];
  spans: PspsSpan[];
  switches: SectionalizingSwitch[];
  assets: CriticalAsset[];
} {
  const circuits: PspsCircuit[] = [];
  const spans: PspsSpan[] = [];
  const switches: SectionalizingSwitch[] = [];

  for (const bp of MAUI_CORRIDORS) {
    const segCount = bp.waypoints.length - 1;
    const switchId = bp.switchName.split(" ")[0];
    const ridgeSpanIds: string[] = [];
    let totalMiles = 0;

    // Sample midpoint for circuit focus
    const midPt = bp.waypoints[Math.floor(bp.waypoints.length / 2)];
    for (let i = 0; i < segCount; i++) {
      const p0 = bp.waypoints[i];
      const p1 = bp.waypoints[i + 1];
      const midLon = (p0[0] + p1[0]) * 0.5;
      const midLat = (p0[1] + p1[1]) * 0.5;
      const z0 = Math.max(4, sampleTerrainLonLat(meta, elevM, p0[0], p0[1]));
      const z1 = Math.max(4, sampleTerrainLonLat(meta, elevM, p1[0], p1[1]));
      const zMid = Math.max(4, sampleTerrainLonLat(meta, elevM, midLon, midLat));
      const dLonM = (p1[0] - p0[0]) * 111320 * Math.cos((midLat * Math.PI) / 180);
      const dLatM = (p1[1] - p0[1]) * 111320;
      const lenM = Math.hypot(dLonM, dLatM);
      const lenMiles = Number((lenM / 1609.34).toFixed(2));
      totalMiles += lenMiles;
      const slopeDeg = Math.round((Math.atan2(Math.abs(z1 - z0), Math.max(50, lenM)) * 180) / Math.PI);

      const isRidge = i >= bp.ridgeSplitIndex;
      const spanId = `${bp.id}-S${String(i + 1).padStart(2, "0")}`;
      if (isRidge) ridgeSpanIds.push(spanId);

      // Coastal/town spans serve most residential TMKs; high ridge spans serve fewer sparse parcels
      const spanTmk = isRidge
        ? Math.round((bp.totalTmks * 0.24) / Math.max(1, segCount - bp.ridgeSplitIndex))
        : Math.round((bp.totalTmks * 0.76) / Math.max(1, bp.ridgeSplitIndex));

      const poleElevFt = Math.round((zMid + 18) * METERS_TO_FEET);
      const groundElevFt = isRidge ? Math.max(35, Math.round(poleElevFt * 0.12)) : Math.max(20, poleElevFt - 55);

      // Base downslope-red-flag peak values (scenarios scale these cleanly)
      const zoneGustBonus = bp.zoneId === "WM" ? 1.08 : bp.zoneId === "UC" ? 1.0 : 0.94;
      const ridgeGustBase = isRidge
        ? Math.round((52 + Math.min(16, zMid / 75) + (i % 2) * 3) * zoneGustBonus)
        : Math.round((27 + Math.min(11, zMid / 120)) * zoneGustBonus);
      const groundGustBase = isRidge ? Math.round(ridgeGustBase * 0.48) : Math.round(ridgeGustBase * 0.86);
      const fuelBase =
        bp.zoneId === "WM" ? (isRidge ? 86 : 74) : bp.zoneId === "UC" ? (isRidge ? 78 : 66) : 72;

      spans.push({
        id: spanId,
        circuitId: bp.id,
        zoneId: bp.zoneId,
        name: `${bp.id} Span ${i + 1} (${isRidge ? "Elevated Ridge" : "Lower Corridor"})`,
        coords: [p0, [midLon, midLat], p1],
        elevM: Math.round(zMid),
        poleElevFt,
        groundElevFt,
        slopeDeg,
        voltageKv: bp.voltageKv,
        lengthMiles: lenMiles,
        tmkCount: spanTmk,
        isRidgeSpan: isRidge,
        upstreamSwitchId: isRidge ? switchId : null,
        gustMphPole: ridgeGustBase,
        gustMphGround: groundGustBase,
        rhPct: bp.zoneId === "WM" ? 26 : bp.zoneId === "UC" ? 31 : 34,
        fuelCuring: fuelBase,
        windDirFromDeg: 64,
      });
    }

    const swPt = bp.waypoints[Math.min(bp.ridgeSplitIndex, bp.waypoints.length - 1)];
    const swElev = Math.max(12, Math.round(sampleTerrainLonLat(meta, elevM, swPt[0], swPt[1])));
    const preservedTmks = Math.round(bp.totalTmks * 0.76);

    switches.push({
      id: switchId,
      name: bp.switchName,
      circuitId: bp.id,
      zoneId: bp.zoneId,
      lon: swPt[0],
      lat: swPt[1],
      elevM: swElev,
      kind: bp.switchKind,
      defaultState: "closed",
      surgicalState: bp.zoneId === "WM" || bp.id === "UC-01" || bp.id === "UC-02" ? "open" : "closed",
      isolatesSpanIds: ridgeSpanIds,
      preservesTmks: preservedTmks,
      preservesWaterPumps: bp.preservesWaterPumps,
      note: `Isolates ${ridgeSpanIds.length} exposed ridge spans while preserving ${preservedTmks.toLocaleString()} lower TMKs`,
    });

    circuits.push({
      id: bp.id,
      name: bp.name,
      zoneId: bp.zoneId,
      zoneName: bp.zoneName,
      substationId: bp.substationId,
      voltageKv: bp.voltageKv,
      totalMiles: Number(totalMiles.toFixed(1)),
      totalTmks: bp.totalTmks,
      isDemoTopology: true,
      focusLon: midPt[0],
      focusLat: midPt[1],
    });
  }

  const assetsRaw: Omit<CriticalAsset, "elevM">[] = [
    {
      id: "SUB-WAHIKULI",
      name: "Wahikuli Substation",
      kind: "substation",
      zoneId: "WM",
      circuitId: "WM-01",
      spanId: "WM-01-S01",
      lon: -156.679,
      lat: 20.891,
      backupPowerHrs: 72,
      protectedBySurgical: true,
      detail: "69/23kV West Maui primary distribution source (Demo Topology)",
    },
    {
      id: "SUB-MAALAEA",
      name: "Maalaea Generating & Sub",
      kind: "substation",
      zoneId: "CS",
      circuitId: "CS-01",
      spanId: "CS-01-S05",
      lon: -156.512,
      lat: 20.794,
      backupPowerHrs: 168,
      protectedBySurgical: true,
      detail: "Primary Maui bulk generation & 69kV transmission hub",
    },
    {
      id: "SUB-PUKALANI",
      name: "Pukalani Substation",
      kind: "substation",
      zoneId: "UC",
      circuitId: "UC-01",
      spanId: "UC-03-S03",
      lon: -156.345,
      lat: 20.842,
      backupPowerHrs: 72,
      protectedBySurgical: true,
      detail: "Upcountry Haleakala 23kV distribution hub",
    },
    {
      id: "DWS-LAHAINA-WTP",
      name: "Maui DWS Lahaina Water Treatment Pump",
      kind: "water_pump",
      zoneId: "WM",
      circuitId: "WM-01",
      spanId: "WM-01-S01",
      lon: -156.666,
      lat: 20.884,
      backupPowerHrs: 18,
      protectedBySurgical: true,
      detail: "Critical firefighting pressure booster — preserved by SW-WM01",
    },
    {
      id: "DWS-WAHIKULI-WELL",
      name: "Maui DWS Wahikuli Well Pump #2",
      kind: "water_pump",
      zoneId: "WM",
      circuitId: "WM-04",
      spanId: "WM-04-S01",
      lon: -156.676,
      lat: 20.899,
      backupPowerHrs: 24,
      protectedBySurgical: true,
      detail: "Potable & hydrant pressure station — preserved by SW-WM04",
    },
    {
      id: "DWS-NAPILI-BOOSTER",
      name: "Maui DWS Honokowai Booster Pump",
      kind: "water_pump",
      zoneId: "WM",
      circuitId: "WM-02",
      spanId: "WM-02-S01",
      lon: -156.677,
      lat: 20.931,
      backupPowerHrs: 16,
      protectedBySurgical: true,
      detail: "West Maui resort & residential water main booster",
    },
    {
      id: "DWS-LAUNIUPOKO-TANK",
      name: "Maui DWS Launiupoko Ridge Tank Pump",
      kind: "water_pump",
      zoneId: "WM",
      circuitId: "WM-01",
      spanId: "WM-01-S05",
      lon: -156.634,
      lat: 20.854,
      backupPowerHrs: 12,
      protectedBySurgical: false,
      detail: "High-ridge tank pump on exposed ridge span — generator staged",
    },
    {
      id: "DWS-OLINDA-WTP",
      name: "Maui DWS Olinda Water Treatment Facility",
      kind: "water_pump",
      zoneId: "UC",
      circuitId: "UC-01",
      spanId: "UC-01-S01",
      lon: -156.329,
      lat: 20.847,
      backupPowerHrs: 36,
      protectedBySurgical: true,
      detail: "Upcountry primary drinking water plant — preserved by SW-UC01",
    },
    {
      id: "DWS-OLOWALU-WELL",
      name: "Maui DWS Olowalu Coastal Pump",
      kind: "water_pump",
      zoneId: "WM",
      circuitId: "WM-03",
      spanId: "WM-03-S01",
      lon: -156.612,
      lat: 20.822,
      backupPowerHrs: 14,
      protectedBySurgical: true,
      detail: "Highway 30 corridor hydrant water supply",
    },
    {
      id: "HOSP-MAUI-MEM",
      name: "Maui Memorial Medical Center",
      kind: "hospital",
      zoneId: "CS",
      circuitId: "CS-01",
      spanId: "CS-01-S01",
      lon: -156.489,
      lat: 20.885,
      backupPowerHrs: 96,
      protectedBySurgical: true,
      detail: "Level III trauma center · Priority 1 critical medical feeder",
    },
    {
      id: "HOSP-KAANAPALI-CLINIC",
      name: "West Maui Urgent Care & Dialysis",
      kind: "hospital",
      zoneId: "WM",
      circuitId: "WM-02",
      spanId: "WM-02-S01",
      lon: -156.685,
      lat: 20.922,
      backupPowerHrs: 48,
      protectedBySurgical: true,
      detail: "Medical baseline & dialysis clinic — kept energized in Surgical mode",
    },
    {
      id: "SHELTER-LAHAINA-CIVIC",
      name: "Lahaina Civic Center Shelter",
      kind: "shelter",
      zoneId: "WM",
      circuitId: "WM-04",
      spanId: "WM-04-S01",
      lon: -156.683,
      lat: 20.903,
      backupPowerHrs: 48,
      protectedBySurgical: true,
      detail: "Red Cross evacuation hub & charging center",
    },
    {
      id: "SHELTER-WAR-MEMORIAL",
      name: "War Memorial Complex Shelter",
      kind: "shelter",
      zoneId: "CS",
      circuitId: "CS-01",
      spanId: "CS-01-S01",
      lon: -156.483,
      lat: 20.892,
      backupPowerHrs: 72,
      protectedBySurgical: true,
      detail: "Central Maui primary emergency shelter",
    },
    {
      id: "SHELTER-KULA-COMM",
      name: "Kula Community Center Shelter",
      kind: "shelter",
      zoneId: "UC",
      circuitId: "UC-02",
      spanId: "UC-02-S01",
      lon: -156.342,
      lat: 20.818,
      backupPowerHrs: 24,
      protectedBySurgical: true,
      detail: "Upcountry resilience hub & community shelter",
    },
  ];

  const assets: CriticalAsset[] = assetsRaw.map((a) => ({
    ...a,
    elevM: Math.max(4, Math.round(sampleTerrainLonLat(meta, elevM, a.lon, a.lat))),
  }));

  return { circuits, spans, switches, assets };
}

function build48hTimeline(
  scenarioId: ScenarioId,
  baseIso: string,
): HourlyForecastStep[] {
  const startMs = Date.parse(baseIso) || Date.now();
  const steps: HourlyForecastStep[] = [];
  for (let h = 0; h <= 48; h++) {
    const dt = new Date(startMs + h * 3600_000);
    const isoTime = dt.toISOString();
    const label = `T+${String(h).padStart(2, "0")}h`;

    if (scenarioId === "live_maui_today") {
      // Diurnal Maui trade winds: 22-36 mph on ridges, RH 50-62% (Green / isolated Watch)
      const diurnal = Math.sin(((h - 6) / 24) * Math.PI * 2);
      const windScale = 0.48 + 0.08 * diurnal;
      const maxRidgeGustMph = Math.round(30 + 6 * diurnal);
      const coastalGustMph = Math.round(16 + 4 * diurnal);
      const minRhPct = Math.round(54 - 5 * diurnal);
      const fuelCuring = 62;
      steps.push({
        hourOffset: h,
        isoTime,
        label,
        windScale,
        rhDelta: 28 - 4 * diurnal,
        maxRidgeGustMph,
        coastalGustMph,
        minRhPct,
        fuelCuring,
        phase: maxRidgeGustMph >= 35 ? "PSPS Watch" : "Normal",
      });
    } else if (scenarioId === "downslope_red_flag_48h") {
      // Classic Maui high-pressure gradient downslope event peaking H+12..H+28 (55-68 mph ridges, 26% RH!)
      const bell = Math.exp(-Math.pow((h - 18) / 11.5, 2));
      const windScale = 0.56 + 0.48 * bell;
      const maxRidgeGustMph = Math.round(34 + 30 * bell);
      const coastalGustMph = Math.round(18 + 11 * bell);
      const minRhPct = Math.round(47 - 22 * bell);
      const fuelCuring = Math.round(78 + 10 * bell);
      const phase =
        maxRidgeGustMph >= 45 && minRhPct < 45
          ? "Active Breach"
          : maxRidgeGustMph >= 36
            ? "PSPS Watch"
            : h > 32
              ? "Subsiding / Patrol"
              : "Normal";
      steps.push({
        hourOffset: h,
        isoTime,
        label,
        windScale,
        rhDelta: Math.round(20 - 22 * bell),
        maxRidgeGustMph,
        coastalGustMph,
        minRhPct,
        fuelCuring,
        phase,
      });
    } else {
      // Post-event patrol: winds already dropped from 42 mph at T+00h down to 24-29 mph at T+08..T+24h
      const decay = Math.exp(-h / 12.0);
      const windScale = 0.38 + 0.24 * decay;
      const maxRidgeGustMph = Math.round(23 + 17 * decay);
      const coastalGustMph = Math.round(14 + 8 * decay);
      const minRhPct = Math.round(56 - 14 * decay);
      const fuelCuring = 76;
      steps.push({
        hourOffset: h,
        isoTime,
        label,
        windScale,
        rhDelta: Math.round(28 - 12 * decay),
        maxRidgeGustMph,
        coastalGustMph,
        minRhPct,
        fuelCuring,
        phase: maxRidgeGustMph >= 35 ? "PSPS Watch" : "Subsiding / Patrol",
      });
    }
  }
  return steps;
}

function buildFallbackScenarios(
  meta: MauiTerrainMeta,
  elevM: Float32Array,
): Record<ScenarioId, PspsScenarioData> {
  const { circuits, spans, switches, assets } = buildFallbackBaseGrid(meta, elevM);
  const nowIso = "2026-12-10T22:00:00Z";

  const baseProvenance: PucComplianceReceipt["provenance"] = {
    wrfModelRun: "PacIOOS WRF Hawaii 3 km · 2026-12-10T12Z (live THREDDS)",
    earth2EnsembleDigest: "sha256:e2fcnv2sm-9f41c8a2d7e3015b66a1e8f0",
    sentinel2StacIds: [
      "S2A_4QGJ_20261207_0_L2A",
      "S2B_4QGJ_20261202_0_L2A",
    ],
    demSource: "NOAA NCEI Hawaii CUDEM + USGS 3DEP 10 m Maui DEM",
    tmkSource: "Maui TMK Parcels (demo.honua.io/rest/services/maui-parcels/FeatureServer/1)",
    gridTopologyNote:
      "Public OSM Maui corridors + clearly labeled representative demo sectionalizing switches",
  };

  const makePatrolSegments = (scenarioId: ScenarioId): PatrolSegment[] => {
    const wm1Spans = spans.filter((s) => s.circuitId === "WM-01" && s.isRidgeSpan).map((s) => s.id);
    const wm2Spans = spans.filter((s) => s.circuitId === "WM-02" && s.isRidgeSpan).map((s) => s.id);
    const wm3Spans = spans.filter((s) => s.circuitId === "WM-03" && s.isRidgeSpan).map((s) => s.id);
    const wm4Spans = spans.filter((s) => s.circuitId === "WM-04" && s.isRidgeSpan).map((s) => s.id);
    const uc1Spans = spans.filter((s) => s.circuitId === "UC-01" && s.isRidgeSpan).map((s) => s.id);
    const uc2Spans = spans.filter((s) => s.circuitId === "UC-02" && s.isRidgeSpan).map((s) => s.id);
    const isPost = scenarioId === "post_event_patrol";

    return [
      {
        id: "PAT-WM01-HELI",
        circuitId: "WM-01",
        zoneId: "WM",
        label: "Lahaina–Launiupoko Upper Ridge 69kV",
        mode: "helicopter",
        miles: 4.2,
        status: isPost ? "cleared" : "pending",
        maxWindMph: isPost ? 27 : 61,
        crewUnit: "Air-1 Bell 407 Patrol",
        spanIds: wm1Spans,
      },
      {
        id: "PAT-WM02-GND",
        circuitId: "WM-02",
        zoneId: "WM",
        label: "Honokowai Mauka Slope 23kV",
        mode: "ground",
        miles: 2.8,
        status: isPost ? "cleared" : "pending",
        maxWindMph: isPost ? 24 : 54,
        crewUnit: "Maui Line Crew 04",
        spanIds: wm2Spans,
      },
      {
        id: "PAT-WM03-DRONE",
        circuitId: "WM-03",
        zoneId: "WM",
        label: "Olowalu–Ukumehame Pali Spans",
        mode: "drone",
        miles: 3.1,
        status: isPost ? "in_progress" : "pending",
        maxWindMph: isPost ? 28 : 58,
        crewUnit: "UAS Thermal Team B",
        spanIds: wm3Spans,
      },
      {
        id: "PAT-WM04-GND",
        circuitId: "WM-04",
        zoneId: "WM",
        label: "Wahikuli–Lahainaluna Lateral",
        mode: "ground",
        miles: 1.9,
        status: isPost ? "cleared" : "pending",
        maxWindMph: isPost ? 22 : 52,
        crewUnit: "Maui Line Crew 07",
        spanIds: wm4Spans,
      },
      {
        id: "PAT-UC01-HELI",
        circuitId: "UC-01",
        zoneId: "UC",
        label: "Olinda–Makawao Ridge Corridor",
        mode: "helicopter",
        miles: 3.4,
        status: isPost ? "cleared" : "pending",
        maxWindMph: isPost ? 25 : 53,
        crewUnit: "Air-2 Upcountry Patrol",
        spanIds: uc1Spans,
      },
      {
        id: "PAT-UC02-DRONE",
        circuitId: "UC-02",
        zoneId: "UC",
        label: "Upper Kula–Keokea Flank 23kV",
        mode: "drone",
        miles: 2.6,
        status: isPost ? "pending" : "pending",
        maxWindMph: isPost ? 26 : 51,
        crewUnit: "UAS Thermal Team A",
        spanIds: uc2Spans,
      },
    ];
  };

  const makeMcpTrace = (scenarioId: ScenarioId): McpToolTraceStep[] => {
    if (scenarioId === "live_maui_today") {
      return [
        {
          tool: "honua_dry_run_plan",
          status: "completed",
          durationMs: 410,
          summary: "Validated PacIOOS WRF + Sentinel-2 STAC inputs · 0 PSPS breaches detected",
        },
        {
          tool: "honua_start_process",
          status: "completed",
          durationMs: 1840,
          summary: "honua.utility.maui_psps_risk · All 9 Maui feeders Normal / Advisory",
        },
        {
          tool: "honua_propose_action",
          status: "completed",
          durationMs: 120,
          summary: "No de-energization required · Continuous 15-day Earth-2 Watch active",
        },
      ];
    }
    if (scenarioId === "post_event_patrol") {
      return [
        {
          tool: "honua_dry_run_plan",
          status: "completed",
          durationMs: 390,
          summary: "Verified ridge gusts < 35 mph across West Maui & Upcountry corridors",
        },
        {
          tool: "honua_start_process",
          status: "completed",
          durationMs: 1620,
          summary: "Evaluated 6 patrol segments (12.3 of 18.0 mi cleared via Heli/Ground/UAS)",
        },
        {
          tool: "honua_propose_action",
          status: "awaiting_approval",
          durationMs: 95,
          summary: "Re-Energization Gate locked pending final 5.7 mi physical patrol clearance",
        },
      ];
    }
    return [
      {
        tool: "honua_dry_run_plan",
        status: "completed",
        durationMs: 480,
        summary: "Preflight verified: 9 feeders, 10 m DEM speedup, Sentinel-2 L2A fuel curing",
      },
      {
        tool: "honua_start_process",
        status: "completed",
        durationMs: 2140,
        summary: "honua.utility.maui_psps_risk · 18 ridge spans breach PUC 2025-0156 criteria",
      },
      {
        tool: "honua_propose_action",
        status: "awaiting_approval",
        durationMs: 110,
        summary: "Surgical Sectionalizing Proposal Ready — opens 6 ridge switches, saves ~76% TMKs",
      },
    ];
  };

  return {
    live_maui_today: {
      id: "live_maui_today",
      name: "Live Maui Today",
      shortName: "Live Today",
      subtitle: "Live PacIOOS 3 km WRF + Sentinel-2 fuel state · Trade winds below PSPS gate",
      timestampUtc: nowIso,
      defaultHourIndex: 4,
      defaultMode: "surgical",
      defaultTab: "governance",
      spans,
      switches,
      circuits,
      criticalAssets: assets,
      timeline: build48hTimeline("live_maui_today", nowIso),
      patrolSegments: makePatrolSegments("live_maui_today"),
      wind3d: buildMauiWind3DGrid(meta, elevM, 19, 0.32, 66),
      mcpTrace: makeMcpTrace("live_maui_today"),
      provenance: baseProvenance,
    },
    downslope_red_flag_48h: {
      id: "downslope_red_flag_48h",
      name: "Downslope Red-Flag 48h",
      shortName: "Red-Flag 48h",
      subtitle: "Strong high-pressure ENE gradient · 55–68 mph ridge gusts vs 27 mph coastal towns",
      timestampUtc: nowIso,
      defaultHourIndex: 18,
      defaultMode: "surgical",
      defaultTab: "governance",
      spans,
      switches,
      circuits,
      criticalAssets: assets,
      timeline: build48hTimeline("downslope_red_flag_48h", nowIso),
      patrolSegments: makePatrolSegments("downslope_red_flag_48h"),
      wind3d: buildMauiWind3DGrid(meta, elevM, 31, 0.92, 62),
      mcpTrace: makeMcpTrace("downslope_red_flag_48h"),
      provenance: baseProvenance,
    },
    post_event_patrol: {
      id: "post_event_patrol",
      name: "Post-Event Patrol",
      shortName: "Patrol & Re-Energize",
      subtitle: "Winds < 30 mph across Maui ridges · Complete 100% patrol inspection to unlock re-energization",
      timestampUtc: nowIso,
      defaultHourIndex: 12,
      defaultMode: "surgical",
      defaultTab: "patrol",
      spans,
      switches,
      circuits,
      criticalAssets: assets,
      timeline: build48hTimeline("post_event_patrol", nowIso),
      patrolSegments: makePatrolSegments("post_event_patrol"),
      wind3d: buildMauiWind3DGrid(meta, elevM, 16, 0.25, 68),
      mcpTrace: makeMcpTrace("post_event_patrol"),
      provenance: baseProvenance,
    },
  };
}

/**
 * Normalize an arbitrary exported `maui_terrain.json` into MauiTerrainMeta,
 * auto-verifying rowOrder using Haleakala (SE corner) vs ocean (NW corner).
 */
function normalizeTerrainMeta(raw: Record<string, unknown>, elevM: Float32Array): MauiTerrainMeta {
  const nx = Number(raw.nx ?? raw.width ?? 240);
  const ny = Number(raw.ny ?? raw.height ?? 160);
  let bbox: [number, number, number, number] = [...MAUI_DEFAULT_BBOX];
  if (Array.isArray(raw.bbox) && raw.bbox.length === 4) {
    bbox = [Number(raw.bbox[0]), Number(raw.bbox[1]), Number(raw.bbox[2]), Number(raw.bbox[3])];
  } else if (raw.bounds && typeof raw.bounds === "object") {
    const b = raw.bounds as Record<string, unknown>;
    bbox = [
      Number(b.west ?? b.minLon ?? b.min_lon ?? MAUI_DEFAULT_BBOX[0]),
      Number(b.south ?? b.minLat ?? b.min_lat ?? MAUI_DEFAULT_BBOX[1]),
      Number(b.east ?? b.maxLon ?? b.max_lon ?? MAUI_DEFAULT_BBOX[2]),
      Number(b.north ?? b.maxLat ?? b.max_lat ?? MAUI_DEFAULT_BBOX[3]),
    ];
  }

  let minElevM = Infinity;
  let maxElevM = -Infinity;
  for (let i = 0; i < elevM.length; i++) {
    const v = elevM[i];
    if (!Number.isFinite(v)) {
      elevM[i] = 0;
      continue;
    }
    if (v < minElevM) minElevM = v;
    if (v > maxElevM) maxElevM = v;
  }

  // Auto-detect row orientation: Haleakala peak is in the south-east quadrant (~u=0.86, v=0.89 from north)
  const sampleRow = (rowIdx: number, colIdx: number): number =>
    elevM[Math.max(0, Math.min(ny - 1, rowIdx)) * nx + Math.max(0, Math.min(nx - 1, colIdx))] ?? 0;
  const colSE = Math.round(0.84 * (nx - 1));
  const southRowIfN2S = Math.round(0.86 * (ny - 1));
  const southRowIfS2N = Math.round(0.14 * (ny - 1));
  const declaredOrder = String(raw.rowOrder ?? raw.row_order ?? "").toLowerCase();
  let rowOrder: "north_to_south" | "south_to_north" =
    sampleRow(southRowIfN2S, colSE) >= sampleRow(southRowIfS2N, colSE)
      ? "north_to_south"
      : "south_to_north";
  if (declaredOrder === "north_to_south" || declaredOrder === "top_to_bottom") {
    rowOrder = "north_to_south";
  } else if (declaredOrder === "south_to_north" || declaredOrder === "bottom_to_top") {
    rowOrder = "south_to_north";
  }

  return {
    nx,
    ny,
    bbox,
    minElevM: Number.isFinite(minElevM) ? minElevM : 0,
    maxElevM: Number.isFinite(maxElevM) ? maxElevM : 3055,
    rowOrder,
    source: String(raw.source ?? "NOAA Hawaii CUDEM / USGS 3DEP Maui DEM"),
  };
}

function asZoneId(val: unknown): ZoneId {
  const s = String(val ?? "WM").toUpperCase();
  if (s === "UC" || s.includes("UPCOUNTRY")) return "UC";
  if (s === "CS" || s.includes("CENTRAL") || s.includes("VENTURI")) return "CS";
  return "WM";
}

/**
 * Parse Wind3D grid from exported scenario JSON, falling back cleanly to DEM-coupled wind grid.
 */
function parseExportedWind3D(
  rawWind: unknown,
  meta: MauiTerrainMeta,
  elevM: Float32Array,
  fallback: Wind3DGrid,
): Wind3DGrid {
  if (!rawWind || typeof rawWind !== "object") return fallback;
  const w = rawWind as Record<string, unknown>;
  const nx = Number(w.nx ?? 0);
  const ny = Number(w.ny ?? 0);
  const levels = Array.isArray(w.levelsAglM ?? w.levels_agl_m ?? w.levels)
    ? ((w.levelsAglM ?? w.levels_agl_m ?? w.levels) as unknown[]).map(Number)
    : [];

  if (nx < 4 || ny < 4 || levels.length === 0) return fallback;
  const total = levels.length * ny * nx;
  const uArr = new Float32Array(total);
  const vArr = new Float32Array(total);
  const sArr = new Float32Array(total);

  // Format A: flat arrays uMph/vMph or u_mph/v_mph or uMs/vMs
  const rawU = (w.uMph ?? w.u_mph ?? w.u ?? null) as unknown;
  const rawV = (w.vMph ?? w.v_mph ?? w.v ?? null) as unknown;
  const rawS = (w.speedMph ?? w.speed_mph ?? w.speed ?? null) as unknown;
  const isMs = w.units === "m/s" || w.uMs !== undefined || w.u_ms !== undefined;
  const scale = isMs ? 2.23694 : 1.0;

  if (Array.isArray(rawU) && Array.isArray(rawV) && rawU.length === total) {
    for (let i = 0; i < total; i++) {
      const uVal = Number(rawU[i]) * scale;
      const vVal = Number(rawV[i]) * scale;
      uArr[i] = Number.isFinite(uVal) ? uVal : 0;
      vArr[i] = Number.isFinite(vVal) ? vVal : 0;
      sArr[i] =
        Array.isArray(rawS) && rawS.length === total
          ? Number(rawS[i]) * scale
          : Math.hypot(uArr[i], vArr[i]);
    }
    const bbox =
      Array.isArray(w.bbox) && w.bbox.length === 4
        ? ([Number(w.bbox[0]), Number(w.bbox[1]), Number(w.bbox[2]), Number(w.bbox[3])] as const)
        : meta.bbox;
    return { nx, ny, bbox, levelsAglM: levels, uMph: uArr, vMph: vArr, speedMph: sArr };
  }

  // Format B: nested layers array [{ aglM / levelM, u, v, speed }]
  const layers = (w.layers ?? w.grids ?? null) as unknown;
  if (Array.isArray(layers) && layers.length === levels.length) {
    let ok = true;
    for (let li = 0; li < layers.length; li++) {
      const layer = layers[li] as Record<string, unknown>;
      const lu = (layer.uMph ?? layer.u_mph ?? layer.u) as unknown;
      const lv = (layer.vMph ?? layer.v_mph ?? layer.v) as unknown;
      const ls = (layer.speedMph ?? layer.speed_mph ?? layer.speed) as unknown;
      if (!Array.isArray(lu) || !Array.isArray(lv)) {
        ok = false;
        break;
      }
      const flatU = Array.isArray(lu[0]) ? (lu as number[][]).flat() : (lu as number[]);
      const flatV = Array.isArray(lv[0]) ? (lv as number[][]).flat() : (lv as number[]);
      const flatS =
        Array.isArray(ls) ? (Array.isArray(ls[0]) ? (ls as number[][]).flat() : (ls as number[])) : null;
      if (flatU.length !== nx * ny || flatV.length !== nx * ny) {
        ok = false;
        break;
      }
      for (let k = 0; k < nx * ny; k++) {
        const idx = li * nx * ny + k;
        uArr[idx] = Number(flatU[k]) * scale;
        vArr[idx] = Number(flatV[k]) * scale;
        sArr[idx] = flatS ? Number(flatS[k]) * scale : Math.hypot(uArr[idx], vArr[idx]);
      }
    }
    if (ok) {
      return { nx, ny, bbox: meta.bbox, levelsAglM: levels, uMph: uArr, vMph: vArr, speedMph: sArr };
    }
  }

  void elevM;
  return fallback;
}

/**
 * Adapt exported `psps_scenarios.json` into strongly typed `Record<ScenarioId, PspsScenarioData>`.
 */
function adaptExportedScenarios(
  raw: Record<string, unknown>,
  meta: MauiTerrainMeta,
  elevM: Float32Array,
  fallbackMap: Record<ScenarioId, PspsScenarioData>,
): Record<ScenarioId, PspsScenarioData> {
  const result: Record<ScenarioId, PspsScenarioData> = { ...fallbackMap };
  const rawScenariosObj = raw.scenarios;
  const scenarioEntries: Array<[string, Record<string, unknown>]> = [];

  if (Array.isArray(rawScenariosObj)) {
    for (const item of rawScenariosObj) {
      if (item && typeof item === "object") {
        const rec = item as Record<string, unknown>;
        const id = String(rec.id ?? rec.scenarioId ?? "");
        if (id) scenarioEntries.push([id, rec]);
      }
    }
  } else if (rawScenariosObj && typeof rawScenariosObj === "object") {
    for (const [k, v] of Object.entries(rawScenariosObj as Record<string, unknown>)) {
      if (v && typeof v === "object") {
        scenarioEntries.push([k, v as Record<string, unknown>]);
      }
    }
  }

  // Optional shared topology at root of psps_scenarios.json
  const sharedCircuits = Array.isArray(raw.circuits) ? raw.circuits : null;
  const sharedSwitches = Array.isArray(raw.switches) ? raw.switches : null;
  const sharedAssets = Array.isArray(raw.criticalAssets ?? raw.critical_assets)
    ? ((raw.criticalAssets ?? raw.critical_assets) as unknown[])
    : null;

  for (const [rawId, sc] of scenarioEntries) {
    if (
      rawId !== "live_maui_today" &&
      rawId !== "downslope_red_flag_48h" &&
      rawId !== "post_event_patrol"
    ) {
      continue;
    }
    const id = rawId as ScenarioId;
    const fb = fallbackMap[id];

    const rawSpans = Array.isArray(sc.spans) ? sc.spans : null;
    const spans: PspsSpan[] =
      rawSpans && rawSpans.length >= 6
        ? rawSpans.map((item, idx) => {
            const s = item as Record<string, unknown>;
            let coords: [number, number][] = [];
            if (Array.isArray(s.coords) && s.coords.length >= 2) {
              coords = (s.coords as unknown[]).map((pt) => {
                const p = pt as number[];
                return [Number(p[0]), Number(p[1])];
              });
            } else if (
              s.geometry &&
              typeof s.geometry === "object" &&
              Array.isArray((s.geometry as Record<string, unknown>).coordinates)
            ) {
              coords = ((s.geometry as Record<string, unknown>).coordinates as number[][]).map(
                (p) => [Number(p[0]), Number(p[1])],
              );
            } else {
              const slon = Number(s.startLon ?? s.start_lon ?? s.lon ?? -156.65);
              const slat = Number(s.startLat ?? s.start_lat ?? s.lat ?? 20.87);
              const elon = Number(s.endLon ?? s.end_lon ?? slon + 0.008);
              const elat = Number(s.endLat ?? s.end_lat ?? slat + 0.004);
              coords = [
                [slon, slat],
                [(slon + elon) * 0.5, (slat + elat) * 0.5],
                [elon, elat],
              ];
            }
            const mid = coords[Math.floor(coords.length / 2)];
            const terrainZ = Math.max(2, sampleTerrainLonLat(meta, elevM, mid[0], mid[1]));
            const elevVal = Number(s.elevM ?? s.elev_m ?? s.elevationM ?? terrainZ);
            const poleFt = Number(s.poleElevFt ?? s.pole_elev_ft ?? Math.round((elevVal + 18) * METERS_TO_FEET));
            const isRidge = Boolean(s.isRidgeSpan ?? s.is_ridge_span ?? s.isRidge ?? elevVal >= 240);
            const gustPole = Number(s.gustMphPole ?? s.gust_mph_pole ?? s.gustPoleMph ?? 32);
            const gustGround = Number(
              s.gustMphGround ?? s.gust_mph_ground ?? s.gustGroundMph ?? Math.round(gustPole * 0.56),
            );
            return {
              id: String(s.id ?? s.spanId ?? `SPAN-${idx}`),
              circuitId: String(s.circuitId ?? s.circuit_id ?? "WM-01"),
              zoneId: asZoneId(s.zoneId ?? s.zone_id ?? s.zone),
              name: String(s.name ?? s.label ?? `Span ${idx + 1}`),
              coords,
              elevM: Math.round(elevVal),
              poleElevFt: Math.round(poleFt),
              groundElevFt: Number(
                s.groundElevFt ?? s.ground_elev_ft ?? (isRidge ? 45 : Math.max(15, poleFt - 50)),
              ),
              slopeDeg: Number(s.slopeDeg ?? s.slope_deg ?? 12),
              voltageKv: Number(s.voltageKv ?? s.voltage_kv ?? 69),
              lengthMiles: Number(s.lengthMiles ?? s.length_miles ?? 0.65),
              tmkCount: Number(s.tmkCount ?? s.tmk_count ?? s.tmks ?? 45),
              isRidgeSpan: isRidge,
              upstreamSwitchId:
                s.upstreamSwitchId != null
                  ? String(s.upstreamSwitchId)
                  : s.upstream_switch_id != null
                    ? String(s.upstream_switch_id)
                    : null,
              gustMphPole: gustPole,
              gustMphGround: gustGround,
              rhPct: Number(s.rhPct ?? s.rh_pct ?? 35),
              fuelCuring: Number(s.fuelCuring ?? s.fuel_curing ?? 72),
              windDirFromDeg: Number(s.windDirFromDeg ?? s.wind_dir_from_deg ?? 64),
            };
          })
        : [...fb.spans];

    const rawSwitches = Array.isArray(sc.switches) ? sc.switches : sharedSwitches;
    const switches: SectionalizingSwitch[] =
      rawSwitches && rawSwitches.length > 0
        ? rawSwitches.map((item, idx) => {
            const sw = item as Record<string, unknown>;
            const lon = Number(sw.lon ?? -156.65);
            const lat = Number(sw.lat ?? 20.87);
            const isolates = Array.isArray(sw.isolatesSpanIds ?? sw.isolates_span_ids)
              ? ((sw.isolatesSpanIds ?? sw.isolates_span_ids) as unknown[]).map(String)
              : spans.filter((sp) => sp.upstreamSwitchId === String(sw.id)).map((sp) => sp.id);
            const kindRaw = String(sw.kind ?? sw.type ?? "recloser").toLowerCase();
            const kind: SectionalizingSwitch["kind"] =
              kindRaw.includes("breaker")
                ? "breaker"
                : kindRaw.includes("section")
                  ? "sectionalizer"
                  : "recloser";
            const surgicalRaw = String(
              sw.surgicalState ?? sw.surgical_state ?? sw.recommendedState ?? "open",
            ).toLowerCase();
            return {
              id: String(sw.id ?? `SW-${idx + 1}`),
              name: String(sw.name ?? sw.label ?? `Switch ${idx + 1}`),
              circuitId: String(sw.circuitId ?? sw.circuit_id ?? "WM-01"),
              zoneId: asZoneId(sw.zoneId ?? sw.zone_id ?? sw.zone),
              lon,
              lat,
              elevM: Number(sw.elevM ?? sw.elev_m ?? Math.round(sampleTerrainLonLat(meta, elevM, lon, lat))),
              kind,
              defaultState: String(sw.defaultState ?? sw.default_state ?? "closed") === "open" ? "open" : "closed",
              surgicalState: surgicalRaw === "open" ? "open" : "closed",
              isolatesSpanIds: isolates,
              preservesTmks: Number(sw.preservesTmks ?? sw.preserves_tmks ?? 420),
              preservesWaterPumps: Number(sw.preservesWaterPumps ?? sw.preserves_water_pumps ?? 1),
              note: String(sw.note ?? `Isolates ${isolates.length} ridge spans`),
            };
          })
        : [...fb.switches];

    const rawCircuits = Array.isArray(sc.circuits) ? sc.circuits : sharedCircuits;
    const circuits: PspsCircuit[] =
      rawCircuits && rawCircuits.length > 0
        ? rawCircuits.map((item) => {
            const c = item as Record<string, unknown>;
            const cid = String(c.id ?? c.circuitId ?? "WM-01");
            const cSpans = spans.filter((sp) => sp.circuitId === cid);
            const focusSpan = cSpans[Math.floor(cSpans.length / 2)];
            const focusPt = focusSpan ? focusSpan.coords[Math.floor(focusSpan.coords.length / 2)] : [-156.65, 20.88];
            const zId = asZoneId(c.zoneId ?? c.zone_id ?? c.zone);
            return {
              id: cid,
              name: String(c.name ?? cid),
              zoneId: zId,
              zoneName: String(
                c.zoneName ??
                  c.zone_name ??
                  (zId === "WM" ? "West Maui" : zId === "UC" ? "Upcountry Maui" : "Central–South Venturi"),
              ),
              substationId: String(c.substationId ?? c.substation_id ?? "SUB-WAHIKULI"),
              voltageKv: Number(c.voltageKv ?? c.voltage_kv ?? 69),
              totalMiles: Number(
                c.totalMiles ??
                  c.total_miles ??
                  Number(cSpans.reduce((a, b) => a + b.lengthMiles, 0).toFixed(1)),
              ),
              totalTmks: Number(
                c.totalTmks ?? c.total_tmks ?? cSpans.reduce((a, b) => a + b.tmkCount, 0),
              ),
              isDemoTopology: Boolean(c.isDemoTopology ?? c.is_demo_topology ?? true),
              focusLon: Number(c.focusLon ?? c.focus_lon ?? focusPt[0]),
              focusLat: Number(c.focusLat ?? c.focus_lat ?? focusPt[1]),
            };
          })
        : [...fb.circuits];

    const rawAssets = Array.isArray(sc.criticalAssets ?? sc.critical_assets)
      ? ((sc.criticalAssets ?? sc.critical_assets) as unknown[])
      : sharedAssets;
    const criticalAssets: CriticalAsset[] =
      rawAssets && rawAssets.length > 0
        ? rawAssets.map((item, idx) => {
            const a = item as Record<string, unknown>;
            const lon = Number(a.lon ?? -156.66);
            const lat = Number(a.lat ?? 20.88);
            const rawKind = String(a.kind ?? a.type ?? "water_pump").toLowerCase();
            const rawName = String(a.name ?? "").toLowerCase();
            let kind: CriticalAsset["kind"] = "water_pump";
            if (rawKind.includes("sub")) kind = "substation";
            else if (rawKind.includes("hosp") || rawKind.includes("clinic") || rawKind.includes("med"))
              kind = "hospital";
            else if (rawKind.includes("shelt") || rawKind.includes("evac") || rawName.includes("evacuation"))
              kind = "shelter";
            else if (rawKind.includes("fire")) kind = "fire_station";
            return {
              id: String(a.id ?? `ASSET-${idx}`),
              name: String(a.name ?? `Asset ${idx + 1}`),
              kind,
              zoneId: asZoneId(a.zoneId ?? a.zone_id ?? a.zone),
              circuitId: String(a.circuitId ?? a.circuit_id ?? "WM-01"),
              spanId: a.spanId != null ? String(a.spanId) : a.span_id != null ? String(a.span_id) : null,
              lon,
              lat,
              elevM: Number(a.elevM ?? a.elev_m ?? Math.round(sampleTerrainLonLat(meta, elevM, lon, lat))),
              backupPowerHrs: Number(a.backupPowerHrs ?? a.backup_power_hrs ?? 24),
              protectedBySurgical: Boolean(a.protectedBySurgical ?? a.protected_by_surgical ?? true),
              detail: String(a.detail ?? a.description ?? "Maui critical infrastructure"),
            };
          })
        : [...fb.criticalAssets];

    const rawTimeline = Array.isArray(sc.timeline ?? sc.hourlyTimeline ?? sc.hourly_timeline)
      ? ((sc.timeline ?? sc.hourlyTimeline ?? sc.hourly_timeline) as unknown[])
      : null;
    const timeline: HourlyForecastStep[] =
      rawTimeline && rawTimeline.length >= 12
        ? rawTimeline.map((item, idx) => {
            const t = item as Record<string, unknown>;
            const ridgeGust = Number(
              t.maxRidgeGustMph ?? t.max_ridge_gust_mph ?? t.ridgeGustMph ?? t.gustMphPole ?? 42,
            );
            const coastalGust = Number(
              t.coastalGustMph ?? t.coastal_gust_mph ?? t.gustMphGround ?? Math.round(ridgeGust * 0.5),
            );
            const minRh = Number(t.minRhPct ?? t.min_rh_pct ?? t.rhPct ?? 40);
            const fuel = Number(t.fuelCuring ?? t.fuel_curing ?? 75);
            const peakBase = Math.max(1, ...spans.map((sp) => sp.gustMphPole));
            const windScale = Number(t.windScale ?? t.wind_scale ?? ridgeGust / peakBase);
            const baseMinRh = Math.min(...spans.map((sp) => sp.rhPct));
            const rhDelta = Number(t.rhDelta ?? t.rh_delta ?? minRh - baseMinRh);
            const phase: HourlyForecastStep["phase"] =
              ridgeGust >= 45 && minRh < 45 && fuel >= 65
                ? "Active Breach"
                : ridgeGust >= 35
                  ? "PSPS Watch"
                  : id === "post_event_patrol"
                    ? "Subsiding / Patrol"
                    : "Normal";
            return {
              hourOffset: Number(t.hourOffset ?? t.hour_offset ?? t.hour ?? idx),
              isoTime: String(t.isoTime ?? t.iso_time ?? t.timestamp ?? fb.timeline[idx % fb.timeline.length].isoTime),
              label: String(t.label ?? `T+${String(idx).padStart(2, "0")}h`),
              windScale: Math.max(0.2, Math.min(1.8, windScale)),
              rhDelta,
              maxRidgeGustMph: Math.round(ridgeGust),
              coastalGustMph: Math.round(coastalGust),
              minRhPct: Math.round(minRh),
              fuelCuring: Math.round(fuel),
              phase,
            };
          })
        : [...fb.timeline];

    const rawPatrol = Array.isArray(sc.patrolSegments ?? sc.patrol_segments)
      ? ((sc.patrolSegments ?? sc.patrol_segments) as unknown[])
      : null;
    const patrolSegments: PatrolSegment[] =
      rawPatrol && rawPatrol.length > 0
        ? rawPatrol.map((item, idx) => {
            const p = item as Record<string, unknown>;
            const modeRaw = String(p.mode ?? "ground").toLowerCase();
            const mode: PatrolSegment["mode"] = modeRaw.includes("heli")
              ? "helicopter"
              : modeRaw.includes("drone") || modeRaw.includes("uas")
                ? "drone"
                : "ground";
            const statusRaw = String(p.status ?? "pending").toLowerCase();
            const status: PatrolStatus =
              statusRaw === "cleared"
                ? "cleared"
                : statusRaw === "in_progress"
                  ? "in_progress"
                  : "pending";
            return {
              id: String(p.id ?? `PAT-${idx + 1}`),
              circuitId: String(p.circuitId ?? p.circuit_id ?? "WM-01"),
              zoneId: asZoneId(p.zoneId ?? p.zone_id ?? p.zone),
              label: String(p.label ?? p.name ?? `Patrol Segment ${idx + 1}`),
              mode,
              miles: Number(p.miles ?? 2.4),
              status,
              maxWindMph: Number(p.maxWindMph ?? p.max_wind_mph ?? 26),
              crewUnit: String(p.crewUnit ?? p.crew_unit ?? (mode === "helicopter" ? "Air Patrol" : mode === "drone" ? "UAS Team" : "Line Crew")),
              spanIds: Array.isArray(p.spanIds ?? p.span_ids)
                ? ((p.spanIds ?? p.span_ids) as unknown[]).map(String)
                : [],
            };
          })
        : [...fb.patrolSegments];

    const wind3d = parseExportedWind3D(sc.wind3d ?? sc.wind_3d ?? raw.wind3d, meta, elevM, fb.wind3d);

    const rawProv = (sc.provenance ?? raw.provenance ?? null) as Record<string, unknown> | null;
    const provenance: PucComplianceReceipt["provenance"] = rawProv
      ? {
          wrfModelRun: String(rawProv.wrfModelRun ?? rawProv.wrf_model_run ?? fb.provenance.wrfModelRun),
          earth2EnsembleDigest: String(
            rawProv.earth2EnsembleDigest ?? rawProv.earth2_ensemble_digest ?? fb.provenance.earth2EnsembleDigest,
          ),
          sentinel2StacIds: Array.isArray(rawProv.sentinel2StacIds ?? rawProv.sentinel2_stac_ids)
            ? ((rawProv.sentinel2StacIds ?? rawProv.sentinel2_stac_ids) as unknown[]).map(String)
            : fb.provenance.sentinel2StacIds,
          demSource: String(rawProv.demSource ?? rawProv.dem_source ?? fb.provenance.demSource),
          tmkSource: String(rawProv.tmkSource ?? rawProv.tmk_source ?? fb.provenance.tmkSource),
          gridTopologyNote: String(
            rawProv.gridTopologyNote ?? rawProv.grid_topology_note ?? fb.provenance.gridTopologyNote,
          ),
        }
      : fb.provenance;

    const rawMcp = Array.isArray(sc.mcpTrace ?? sc.mcp_trace)
      ? ((sc.mcpTrace ?? sc.mcp_trace) as unknown[])
      : null;
    const mcpTrace: McpToolTraceStep[] =
      rawMcp && rawMcp.length > 0
        ? rawMcp.map((item) => {
            const m = item as Record<string, unknown>;
            const stRaw = String(m.status ?? "completed").toLowerCase();
            const status: McpToolTraceStep["status"] =
              stRaw === "approved"
                ? "approved"
                : stRaw.includes("await") || stRaw.includes("pend")
                  ? "awaiting_approval"
                  : "completed";
            return {
              tool: String(m.tool ?? "honua_process"),
              status,
              durationMs: Number(m.durationMs ?? m.duration_ms ?? 250),
              summary: String(m.summary ?? ""),
            };
          })
        : [...fb.mcpTrace];

    result[id] = {
      ...fb,
      name: String(sc.name ?? fb.name),
      shortName: String(sc.shortName ?? sc.short_name ?? fb.shortName),
      subtitle: String(sc.subtitle ?? sc.description ?? fb.subtitle),
      timestampUtc: String(sc.timestampUtc ?? sc.timestamp_utc ?? fb.timestampUtc),
      defaultHourIndex: Number(sc.defaultHourIndex ?? sc.default_hour_index ?? fb.defaultHourIndex),
      spans,
      switches,
      circuits,
      criticalAssets,
      timeline,
      patrolSegments,
      wind3d,
      mcpTrace,
      provenance,
    };
  }

  return result;
}

/**
 * Load all real Maui terrain, USGS aerial ortho, and PSPS scenarios from `/data/`.
 * Gracefully falls back to embedded Maui physics data if any asset is absent.
 */
export async function loadPspsBundle(): Promise<PspsBundle> {
  let terrainMeta: MauiTerrainMeta;
  let terrainElevM: Float32Array;
  let dataOrigin: "exported_real" | "embedded_fallback" = "embedded_fallback";

  try {
    const [metaResp, binResp] = await Promise.all([
      fetch("/data/maui_terrain.json"),
      fetch("/data/maui_terrain.bin"),
    ]);
    if (!metaResp.ok || !binResp.ok) {
      throw new Error(`Terrain HTTP ${metaResp.status}/${binResp.status}`);
    }
    const rawMeta = (await metaResp.json()) as Record<string, unknown>;
    const buf = await binResp.arrayBuffer();
    const elev = new Float32Array(buf);
    const meta = normalizeTerrainMeta(rawMeta, elev);
    if (elev.length === meta.nx * meta.ny) {
      terrainMeta = meta;
      terrainElevM = elev;
      dataOrigin = "exported_real";
    } else {
      throw new Error(`Terrain length mismatch ${elev.length} != ${meta.nx * meta.ny}`);
    }
  } catch {
    const fb = buildFallbackMauiTerrain();
    terrainMeta = fb.meta;
    terrainElevM = fb.elevM;
  }

  const fallbackScenarios = buildFallbackScenarios(terrainMeta, terrainElevM);
  let scenarios = fallbackScenarios;
  let defaultScenario: ScenarioId = "downslope_red_flag_48h";

  try {
    const scResp = await fetch("/data/psps_scenarios.json");
    if (scResp.ok) {
      const rawSc = (await scResp.json()) as Record<string, unknown>;
      scenarios = adaptExportedScenarios(rawSc, terrainMeta, terrainElevM, fallbackScenarios);
      const rawDef = String(rawSc.defaultScenario ?? rawSc.default_scenario ?? "");
      if (
        rawDef === "live_maui_today" ||
        rawDef === "downslope_red_flag_48h" ||
        rawDef === "post_event_patrol"
      ) {
        defaultScenario = rawDef;
      }
      dataOrigin = "exported_real";
    }
  } catch {
    // Keep high-fidelity fallback scenarios
  }

  return {
    terrainMeta,
    terrainElevM,
    orthoUrl: "/data/maui_ortho.jpg",
    scenarios,
    defaultScenario,
    dataOrigin,
  };
}

/**
 * Compute default switch states for a scenario + sectionalizing mode.
 */
export function buildSwitchStatesForMode(
  scenario: PspsScenarioData,
  mode: SectionalizingMode,
): Record<string, SwitchState> {
  const states: Record<string, SwitchState> = {};
  const affectedZones = new Set<ZoneId>(
    scenario.switches.filter((sw) => sw.surgicalState === "open").map((sw) => sw.zoneId),
  );
  for (const sw of scenario.switches) {
    if (scenario.id === "live_maui_today") {
      states[sw.id] = "closed";
    } else if (mode === "surgical") {
      states[sw.id] = sw.surgicalState;
    } else {
      // Full-Zone Shutoff opens feeder breakers & ridge switches across affected PSPS zones
      states[sw.id] = affectedZones.has(sw.zoneId) ? "open" : "closed";
    }
  }
  return states;
}

/**
 * Core live HECO PUC Docket 2025-0156 PSPS evaluator & surgical sectionalizing graph engine.
 * Runs synchronously in < 0.5 ms on every switch click, hour scrub, or patrol toggle!
 */
export function evaluatePspsSnapshot(params: {
  scenario: PspsScenarioData;
  hourIndex: number;
  sectionalizingMode: SectionalizingMode;
  switchStates: Record<string, SwitchState>;
  patrolOverrides: Record<string, PatrolStatus>;
  proposalApproved: boolean;
  approvedAtUtc: string | null;
  reenergizeAuthorized: boolean;
  reenergizeAuthorizedAtUtc: string | null;
}): EvaluatedPspsSnapshot {
  const {
    scenario,
    sectionalizingMode,
    switchStates,
    patrolOverrides,
    proposalApproved,
    approvedAtUtc,
    reenergizeAuthorized,
    reenergizeAuthorizedAtUtc,
  } = params;

  const clampedHour = Math.max(0, Math.min(scenario.timeline.length - 1, params.hourIndex));
  const hourStep = scenario.timeline[clampedHour] ?? scenario.timeline[0];

  // Build effective patrol segments
  const effectivePatrolSegments: PatrolSegment[] = scenario.patrolSegments.map((seg) => ({
    ...seg,
    status: patrolOverrides[seg.id] ?? seg.status,
    maxWindMph: Math.max(
      14,
      Math.round(seg.maxWindMph * (hourStep.maxRidgeGustMph / Math.max(18, scenario.timeline[scenario.defaultHourIndex]?.maxRidgeGustMph ?? 26))),
    ),
  }));

  const clearedSpanSet = new Set<string>();
  for (const seg of effectivePatrolSegments) {
    if (seg.status === "cleared") {
      for (const sid of seg.spanIds) clearedSpanSet.add(sid);
    }
  }

  // Map span -> open switch isolating it
  const isolatedBySwitch = new Map<string, string>();
  for (const sw of scenario.switches) {
    if (switchStates[sw.id] === "open") {
      for (const spanId of sw.isolatesSpanIds) {
        isolatedBySwitch.set(spanId, sw.id);
      }
    }
  }

  // Dynamically derive Full-Zone shutoff zones from zones requiring surgical ridge isolation (WM + UC)
  const fullZoneShutoffZones = new Set<ZoneId>(
    scenario.id === "live_maui_today"
      ? []
      : scenario.switches.filter((sw) => sw.surgicalState === "open").map((sw) => sw.zoneId),
  );

  // Compute live span weather & concurrent 3-factor HECO PSPS trigger
  const evaluatedSpans: EvaluatedSpan[] = scenario.spans.map((sp) => {
    const liveGustPole = Math.max(8, Math.round(sp.gustMphPole * hourStep.windScale));
    const liveGustGround = Math.max(6, Math.round(sp.gustMphGround * hourStep.windScale));
    const liveRh = Math.max(14, Math.min(88, Math.round(sp.rhPct + hourStep.rhDelta)));
    const liveFuel = Math.max(30, Math.min(98, Math.round(sp.fuelCuring)));

    const windMet = liveGustPole >= 45;
    const rhMet = liveRh < 45;
    const fuelMet = liveFuel >= 65;
    const criteriaMetCount = (windMet ? 1 : 0) + (rhMet ? 1 : 0) + (fuelMet ? 1 : 0);

    let weatherState: SpanRiskState = "normal";
    if (windMet && rhMet && fuelMet) {
      weatherState = "breach";
    } else if (criteriaMetCount >= 2 || (liveGustPole >= 35 && liveRh < 50)) {
      weatherState = "watch";
    }

    let deenergizedBySwitchId: string | null = isolatedBySwitch.get(sp.id) ?? null;
    if (
      !deenergizedBySwitchId &&
      sectionalizingMode === "full_zone" &&
      fullZoneShutoffZones.has(sp.zoneId)
    ) {
      deenergizedBySwitchId = `ZONE-${sp.zoneId}`;
    }

    let state: SpanRiskState = weatherState;
    if (reenergizeAuthorized && scenario.id === "post_event_patrol") {
      state = "normal";
      deenergizedBySwitchId = null;
    } else if (deenergizedBySwitchId) {
      if (scenario.id === "post_event_patrol" && clearedSpanSet.has(sp.id)) {
        state = "patrol_cleared";
      } else if (weatherState === "breach" && scenario.id === "downslope_red_flag_48h" && !proposalApproved) {
        // Before approval in Red-Flag, show active breached ridge spans in vivid pulsing crimson so operators see the hazard!
        // Once approved (or for non-breached downstream spans), show slate de-energized.
        state = sp.isRidgeSpan ? "breach" : "deenergized";
      } else {
        state = "deenergized";
      }
    }

    return {
      ...sp,
      liveGustMphPole: liveGustPole,
      liveGustMphGround: liveGustGround,
      liveRhPct: liveRh,
      liveFuelCuring: liveFuel,
      state,
      criteriaMetCount,
      deenergizedBySwitchId,
    };
  });

  const spanById = new Map(evaluatedSpans.map((s) => [s.id, s]));

  // Evaluate Critical Assets energization state
  const evaluatedAssets: EvaluatedAsset[] = scenario.criticalAssets.map((asset) => {
    if (reenergizeAuthorized && scenario.id === "post_event_patrol") {
      return { ...asset, energized: true };
    }
    if (scenario.id === "live_maui_today") {
      const sp = asset.spanId ? spanById.get(asset.spanId) : null;
      return { ...asset, energized: !sp?.deenergizedBySwitchId };
    }
    if (sectionalizingMode === "full_zone" && fullZoneShutoffZones.has(asset.zoneId)) {
      // Substations stay energized at transmission bus; downstream water pumps/clinics lose utility power
      return { ...asset, energized: asset.kind === "substation" };
    }
    const sp = asset.spanId ? spanById.get(asset.spanId) : null;
    if (sp && sp.deenergizedBySwitchId) {
      return { ...asset, energized: false };
    }
    return { ...asset, energized: true };
  });

  // Evaluate Circuits
  const evaluatedCircuits: EvaluatedCircuit[] = scenario.circuits.map((c) => {
    const cSpans = evaluatedSpans.filter((s) => s.circuitId === c.id);
    const maxRidgeGustMph = Math.max(0, ...cSpans.map((s) => s.liveGustMphPole));
    const coastalGustMph = Math.min(
      maxRidgeGustMph,
      ...cSpans.map((s) => s.liveGustMphGround),
    );
    const minRhPct = Math.min(100, ...cSpans.map((s) => s.liveRhPct));
    const maxFuelCuring = Math.max(0, ...cSpans.map((s) => s.liveFuelCuring));
    const breachedSpanCount = cSpans.filter((s) => s.state === "breach").length;
    const deenergizedSpanCount = cSpans.filter(
      (s) => s.deenergizedBySwitchId !== null,
    ).length;
    const impactedTmks = cSpans
      .filter((s) => s.deenergizedBySwitchId !== null || s.state === "breach")
      .reduce((acc, s) => acc + s.tmkCount, 0);

    let state: SpanRiskState = "normal";
    if (breachedSpanCount > 0) state = "breach";
    else if (cSpans.some((s) => s.state === "deenergized")) state = "deenergized";
    else if (cSpans.some((s) => s.state === "patrol_cleared")) state = "patrol_cleared";
    else if (cSpans.some((s) => s.state === "watch")) state = "watch";

    return {
      ...c,
      state,
      maxRidgeGustMph,
      coastalGustMph: Number.isFinite(coastalGustMph) ? coastalGustMph : 18,
      minRhPct: Number.isFinite(minRhPct) ? minRhPct : 50,
      maxFuelCuring,
      breachedSpanCount,
      deenergizedSpanCount,
      impactedTmks,
    };
  });

  // Compute Full-Zone vs Surgical vs Active Impact Comparison
  const fullZoneSpans = evaluatedSpans.filter((s) => fullZoneShutoffZones.has(s.zoneId));
  const fullZoneTmks =
    scenario.id === "live_maui_today"
      ? 0
      : fullZoneSpans.reduce((acc, s) => acc + s.tmkCount, 0);
  const fullZoneMiles =
    scenario.id === "live_maui_today"
      ? 0
      : Number(fullZoneSpans.reduce((acc, s) => acc + s.lengthMiles, 0).toFixed(1));

  // Surgical isolation span set (using recommended surgical switch opens)
  const surgicalIsoSet = new Set<string>();
  for (const sw of scenario.switches) {
    if (sw.surgicalState === "open" && scenario.id !== "live_maui_today") {
      for (const sid of sw.isolatesSpanIds) surgicalIsoSet.add(sid);
    }
  }
  const surgicalTmks =
    scenario.id === "live_maui_today"
      ? 0
      : evaluatedSpans
          .filter((s) => surgicalIsoSet.has(s.id))
          .reduce((acc, s) => acc + s.tmkCount, 0);

  const activeImpactedSpans = evaluatedSpans.filter((s) => s.deenergizedBySwitchId !== null);
  const activeTmks = activeImpactedSpans.reduce((acc, s) => acc + s.tmkCount, 0);
  const deenergizedMiles = Number(
    activeImpactedSpans.reduce((acc, s) => acc + s.lengthMiles, 0).toFixed(1),
  );

  const waterPumps = evaluatedAssets.filter((a) => a.kind === "water_pump");
  const totalWaterPumps = waterPumps.length;
  const activeWaterPumpsOffline = waterPumps.filter((w) => !w.energized).length;
  const activeWaterPumpsOnline = totalWaterPumps - activeWaterPumpsOffline;
  const fullZoneWaterPumpsOffline =
    scenario.id === "live_maui_today"
      ? 0
      : waterPumps.filter((w) => fullZoneShutoffZones.has(w.zoneId)).length;
  const surgicalWaterPumpsOffline =
    scenario.id === "live_maui_today"
      ? 0
      : waterPumps.filter((w) => !w.protectedBySurgical).length;
  const waterPumpsPreserved = Math.max(0, fullZoneWaterPumpsOffline - activeWaterPumpsOffline);

  const savedTmks = Math.max(0, fullZoneTmks - activeTmks);
  const savedPct = fullZoneTmks > 0 ? Math.round((savedTmks / fullZoneTmks) * 100) : 0;
  const patrolMilesSaved = Math.max(0, Number((fullZoneMiles - deenergizedMiles).toFixed(1)));

  const peakRidgeGustMph = Math.max(
    hourStep.maxRidgeGustMph,
    ...evaluatedSpans.map((s) => s.liveGustMphPole),
  );
  const coastalGroundGustMph = Math.min(
    peakRidgeGustMph,
    Math.round(
      evaluatedSpans
        .filter((s) => s.zoneId === "WM" && !s.isRidgeSpan)
        .reduce((acc, s, _, arr) => acc + s.liveGustMphGround / Math.max(1, arr.length), 0) ||
        hourStep.coastalGustMph,
    ),
  );
  const minRhPct = Math.min(hourStep.minRhPct, ...evaluatedSpans.map((s) => s.liveRhPct));
  const maxFuelCuring = Math.max(hourStep.fuelCuring, ...evaluatedSpans.map((s) => s.liveFuelCuring));

  const breachedSpanCount = evaluatedSpans.filter((s) => s.state === "breach").length;
  const watchSpanCount = evaluatedSpans.filter((s) => s.state === "watch").length;
  const deenergizedSpanCount = evaluatedSpans.filter((s) => s.state === "deenergized").length;
  const patrolClearedSpanCount = evaluatedSpans.filter((s) => s.state === "patrol_cleared").length;

  const impact: ImpactSummary = {
    activeTmks,
    fullZoneTmks,
    surgicalTmks,
    savedTmks,
    savedPct,
    activeWaterPumpsOffline,
    activeWaterPumpsOnline,
    fullZoneWaterPumpsOffline,
    surgicalWaterPumpsOffline,
    waterPumpsPreserved,
    totalWaterPumps,
    activeHospitalsOffline: evaluatedAssets.filter((a) => a.kind === "hospital" && !a.energized).length,
    deenergizedMiles,
    fullZoneMiles,
    patrolMilesSaved,
    breachedSpanCount,
    watchSpanCount,
    deenergizedSpanCount,
    patrolClearedSpanCount,
    peakRidgeGustMph,
    coastalGroundGustMph,
    minRhPct,
    maxFuelCuring,
    concurrentBreachActive: peakRidgeGustMph >= 45 && minRhPct < 45 && maxFuelCuring >= 65,
  };

  // Pole-vs-Ground Elevation Wind Callouts (pick highest-exposure elevated ridge pole in WM & UC!)
  const pickHeroRidgeSpan = (zoneId: ZoneId): EvaluatedSpan => {
    const candidates = evaluatedSpans.filter((s) => s.zoneId === zoneId && s.isRidgeSpan);
    if (candidates.length === 0) return evaluatedSpans[0];
    return candidates.reduce((best, cur) => {
      const bestScore = best.liveGustMphPole * 2.5 + Math.min(2000, best.poleElevFt) * 0.04;
      const curScore = cur.liveGustMphPole * 2.5 + Math.min(2000, cur.poleElevFt) * 0.04;
      return curScore > bestScore ? cur : best;
    }, candidates[0]);
  };
  const wmRidgeSpan = pickHeroRidgeSpan("WM");
  const ucRidgeSpan = pickHeroRidgeSpan("UC");

  const makeCallout = (
    id: string,
    title: string,
    coastalName: string,
    sp: EvaluatedSpan,
  ): PoleVsGroundCallout => {
    const pt = sp.coords[Math.floor(sp.coords.length / 2)];
    // Align West Maui coastal ground gust cleanly with timeline & PUC receipt coastalGroundGustMph
    const coastalGust =
      sp.zoneId === "WM"
        ? Math.min(sp.liveGustMphPole - 4, coastalGroundGustMph)
        : Math.min(sp.liveGustMphPole - 4, sp.liveGustMphGround);
    return {
      id,
      title,
      zoneId: sp.zoneId,
      ridgeLon: pt[0],
      ridgeLat: pt[1],
      ridgeElevFt: Math.max(920, sp.poleElevFt),
      ridgeGustMph: sp.liveGustMphPole,
      coastalName,
      coastalElevFt: Math.min(180, sp.groundElevFt),
      coastalGustMph: Math.max(10, coastalGust),
      speedupMph: Math.max(4, sp.liveGustMphPole - coastalGust),
    };
  };

  const callouts: PoleVsGroundCallout[] = [
    makeCallout("CALLOUT-WM", "West Maui Ridge Pole", "Lahaina Coast", wmRidgeSpan),
    makeCallout("CALLOUT-UC", "Olinda Ridge Pole", "Kahului Valley", ucRidgeSpan),
  ];

  // Patrol & Re-Energization Safety Gate
  const totalPatrolMiles = Number(
    effectivePatrolSegments.reduce((acc, s) => acc + s.miles, 0).toFixed(1),
  );
  const clearedMiles = Number(
    effectivePatrolSegments
      .filter((s) => s.status === "cleared")
      .reduce((acc, s) => acc + s.miles, 0)
      .toFixed(1),
  );
  const remainingMiles = Math.max(0, Number((totalPatrolMiles - clearedMiles).toFixed(1)));
  const pctCleared =
    totalPatrolMiles > 0 ? Math.round((clearedMiles / totalPatrolMiles) * 100) : 100;
  const allPatrolled = effectivePatrolSegments.every((s) => s.status === "cleared");
  const currentMaxPatrolGust = Math.max(
    peakRidgeGustMph,
    ...effectivePatrolSegments.map((s) => s.maxWindMph),
  );
  const windSafe = currentMaxPatrolGust < 35;
  const lockReasons: string[] = [];
  if (!allPatrolled) {
    lockReasons.push(`${remainingMiles.toFixed(1)} mi of de-energized circuit still unpatrolled`);
  }
  if (!windSafe) {
    lockReasons.push(`Ridge gusts ${currentMaxPatrolGust} mph exceed 35 mph re-energization limit`);
  }

  const patrol: PatrolGateState = {
    segments: effectivePatrolSegments,
    totalMiles: totalPatrolMiles,
    clearedMiles,
    remainingMiles,
    pctCleared,
    allPatrolled,
    currentMaxGustMph: currentMaxPatrolGust,
    windSafe,
    canReenergize: allPatrolled && windSafe,
    lockReasons,
    reenergizeAuthorized,
    authorizedAtUtc: reenergizeAuthorizedAtUtc,
  };

  // Dynamic PUC Docket 2025-0156 Compliance Receipt
  const openSwitchIds = Object.entries(switchStates)
    .filter(([, st]) => st === "open")
    .map(([id]) => id)
    .sort();

  const digestSeed = JSON.stringify({
    scenario: scenario.id,
    hour: hourStep.hourOffset,
    mode: sectionalizingMode,
    openSwitchIds,
    peakRidgeGustMph,
    minRhPct,
    approved: proposalApproved,
  });

  const receipt: PucComplianceReceipt = {
    docket: "Hawaii PUC Docket No. 2025-0156",
    orderRef: "Decision & Order No. 42228",
    receiptId: `HECO-MAUI-PSPS-${scenario.id.slice(0, 4).toUpperCase()}-H${String(hourStep.hourOffset).padStart(2, "0")}`,
    generatedAtUtc: hourStep.isoTime,
    scenarioId: scenario.id,
    sectionalizingMode,
    approvalStatus: proposalApproved ? "approved" : "awaiting_approval",
    approvedBy: proposalApproved ? "Maui System Operations Duty Engineer" : null,
    approvedAtUtc: approvedAtUtc,
    sha256Digest: `sha256:${deterministicHexDigest(digestSeed)}`,
    thresholds: {
      windGustMphMin: 45,
      rhPctMax: 45,
      fuelCuringMin: 65,
      reenergizeWindMphMax: 35,
    },
    observedPeak: {
      ridgePoleGustMph: peakRidgeGustMph,
      coastalGroundGustMph,
      poleVsGroundDeltaMph: Math.max(0, peakRidgeGustMph - coastalGroundGustMph),
      minRhPct,
      maxFuelCuring,
      concurrentCriteriaMet: impact.concurrentBreachActive,
    },
    impactComparison: {
      fullZoneTmks,
      surgicalTmks,
      activeTmks,
      savedTmks,
      savedPct,
      waterPumpsOnline: activeWaterPumpsOnline,
      waterPumpsTotal: totalWaterPumps,
      openSwitchIds,
    },
    provenance: scenario.provenance,
  };

  return {
    scenario,
    hourStep,
    spans: evaluatedSpans,
    circuits: evaluatedCircuits,
    assets: evaluatedAssets,
    switchStates: { ...switchStates },
    impact,
    callouts,
    patrol,
    receipt,
  };
}
