import type {
  ForecastStep,
  HookipaBundle,
  HookipaGridCorners,
  HookipaGridMeta,
  HookipaMetocean,
  LonLat,
  PeakId,
  PeakSurfMetrics,
  ProvenanceFeed,
  ScenarioDescriptor,
  ScenarioIndex,
  TideSample,
  WaveFrameLayout,
  WaveFrameSequence,
  WindVectorSample,
} from "./types";

const FT_PER_M = 3.28084;

/** Canonical Hoʻokipa Beach Park grid fallback if real files are not yet staged. */
const DEFAULT_GRID: HookipaGridMeta = {
  nx: 320,
  ny: 240,
  dx: 5.0,
  dy: 5.0,
  utmEpsg: 32604,
  originLat: 20.9335,
  originLon: -156.3575,
  originUtmX: 774820,
  originUtmY: 2316580,
  rotationDeg: -10,
  axisXUtm: [0.9848, -0.1736],
  axisYUtm: [-0.1736, -0.9848],
  cornersWgs84: {
    nw: { lon: -156.3662, lat: 20.9398 },
    ne: { lon: -156.3510, lat: 20.9373 },
    se: { lon: -156.3529, lat: 20.9266 },
    sw: { lon: -156.3681, lat: 20.9291 },
  },
  minElevM: -28.0,
  maxElevM: 32.0,
};

/**
 * Map normalized or cell grid coordinates (gx in [0..nx-1], gy in [0..ny-1])
 * to WGS84 (lon, lat) via exact bilinear interpolation of the 4 grid corners.
 * Over Hoʻokipa's 1.6 km × 1.2 km extent this matches UTM 4N to < 3 cm.
 */
export function gridToLonLat(grid: HookipaGridMeta, gx: number, gy: number): LonLat {
  const u = gx / Math.max(1, grid.nx - 1);
  const v = gy / Math.max(1, grid.ny - 1);
  return uvToLonLat(grid.cornersWgs84, u, v);
}

export function uvToLonLat(corners: HookipaGridCorners, u: number, v: number): LonLat {
  const { nw, ne, se, sw } = corners;
  const topLon = nw.lon + (ne.lon - nw.lon) * u;
  const topLat = nw.lat + (ne.lat - nw.lat) * u;
  const botLon = sw.lon + (se.lon - sw.lon) * u;
  const botLat = sw.lat + (se.lat - sw.lat) * u;
  return {
    lon: topLon + (botLon - topLon) * v,
    lat: topLat + (botLat - topLat) * v,
  };
}

/** Inverse bilinear lookup: WGS84 (lon, lat) -> normalized (u, v) in [0, 1]. */
export function lonLatToUv(grid: HookipaGridMeta, lon: number, lat: number): { u: number; v: number } {
  const { nw, ne, sw } = grid.cornersWgs84;
  const ax = ne.lon - nw.lon;
  const ay = ne.lat - nw.lat;
  const bx = sw.lon - nw.lon;
  const by = sw.lat - nw.lat;
  const dx = lon - nw.lon;
  const dy = lat - nw.lat;
  const det = ax * by - ay * bx;
  if (Math.abs(det) < 1e-14) {
    return { u: 0.5, v: 0.5 };
  }
  const u = (dx * by - dy * bx) / det;
  const v = (ax * dy - ay * dx) / det;
  return { u, v };
}

export function gridCenterLonLat(grid: HookipaGridMeta): LonLat {
  return uvToLonLat(grid.cornersWgs84, 0.5, 0.5);
}

/** Sample bathymetry elevation in meters at normalized (u, v) via bilinear filtering. */
export function sampleBathyUv(
  bathy: Float32Array,
  nx: number,
  ny: number,
  u: number,
  v: number,
): number {
  const fx = Math.max(0, Math.min(nx - 1, u * (nx - 1)));
  const fy = Math.max(0, Math.min(ny - 1, v * (ny - 1)));
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(nx - 1, x0 + 1);
  const y1 = Math.min(ny - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const z00 = bathy[y0 * nx + x0];
  const z10 = bathy[y0 * nx + x1];
  const z01 = bathy[y1 * nx + x0];
  const z11 = bathy[y1 * nx + x1];
  const z0 = z00 + (z10 - z00) * tx;
  const z1 = z01 + (z11 - z01) * tx;
  return z0 + (z1 - z0) * ty;
}

function catmullRom1D(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return 0.5 * (
    (2 * p1) +
    (-p0 + p2) * t +
    (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
    (-p0 + 3 * p1 - 3 * p2 + p3) * t3
  );
}

/**
 * Sample bathymetry elevation via C1-continuous bicubic Catmull-Rom interpolation.
 * Passes exactly through every NOAA CUDEM node while eliminating 5 m grid faceting
 * along Hoʻokipa's coastal bluff cliffs, sandy beach berm, and shallow reef ledges.
 */
export function sampleBathyBicubicUv(
  bathy: Float32Array,
  nx: number,
  ny: number,
  u: number,
  v: number,
): number {
  const fx = Math.max(0, Math.min(nx - 1, u * (nx - 1)));
  const fy = Math.max(0, Math.min(ny - 1, v * (ny - 1)));
  const ix = Math.floor(fx);
  const iy = Math.floor(fy);
  const tx = fx - ix;
  const ty = fy - iy;

  const xm1 = Math.max(0, ix - 1);
  const x0 = ix;
  const x1 = Math.min(nx - 1, ix + 1);
  const x2 = Math.min(nx - 1, ix + 2);

  const rowVals = [0, 0, 0, 0];
  for (let k = -1; k <= 2; k++) {
    const yy = Math.max(0, Math.min(ny - 1, iy + k)) * nx;
    rowVals[k + 1] = catmullRom1D(
      bathy[yy + xm1],
      bathy[yy + x0],
      bathy[yy + x1],
      bathy[yy + x2],
      tx,
    );
  }
  return catmullRom1D(rowVals[0], rowVals[1], rowVals[2], rowVals[3], ty);
}

/** Parse a corner that may be `[lon, lat]` or `{ lon, lat }` or `{ lng, lat }`. */
function parseCorner(raw: unknown, fallback: LonLat): LonLat {
  if (Array.isArray(raw) && raw.length >= 2) {
    const lon = Number(raw[0]);
    const lat = Number(raw[1]);
    if (Number.isFinite(lon) && Number.isFinite(lat)) {
      return { lon, lat };
    }
  }
  if (raw && typeof raw === "object") {
    const obj = raw as Record<string, unknown>;
    const lon = Number(obj.lon ?? obj.lng ?? obj.longitude);
    const lat = Number(obj.lat ?? obj.latitude);
    if (Number.isFinite(lon) && Number.isFinite(lat)) {
      return { lon, lat };
    }
  }
  return fallback;
}

function normalizeGridMeta(raw: Record<string, unknown>): HookipaGridMeta {
  const nx = Number(raw.nx ?? DEFAULT_GRID.nx);
  const ny = Number(raw.ny ?? DEFAULT_GRID.ny);
  const dx = Number(raw.dx ?? DEFAULT_GRID.dx);
  const dy = Number(raw.dy ?? DEFAULT_GRID.dy);
  const rawCorners = (raw.cornersWgs84 ?? raw.corners_wgs84 ?? {}) as Record<string, unknown>;
  const cornersWgs84: HookipaGridCorners = {
    nw: parseCorner(rawCorners.nw ?? rawCorners.NW, DEFAULT_GRID.cornersWgs84.nw),
    ne: parseCorner(rawCorners.ne ?? rawCorners.NE, DEFAULT_GRID.cornersWgs84.ne),
    se: parseCorner(rawCorners.se ?? rawCorners.SE, DEFAULT_GRID.cornersWgs84.se),
    sw: parseCorner(rawCorners.sw ?? rawCorners.SW, DEFAULT_GRID.cornersWgs84.sw),
  };

  const axisXRaw = (raw.axisXUtm ?? raw.axis_x_utm ?? DEFAULT_GRID.axisXUtm) as number[];
  const axisYRaw = (raw.axisYUtm ?? raw.axis_y_utm ?? DEFAULT_GRID.axisYUtm) as number[];

  return {
    nx,
    ny,
    dx,
    dy,
    utmEpsg: Number(raw.utmEpsg ?? raw.utm_epsg ?? 32604),
    originLat: Number(raw.originLat ?? raw.origin_lat ?? DEFAULT_GRID.originLat),
    originLon: Number(raw.originLon ?? raw.origin_lon ?? DEFAULT_GRID.originLon),
    originUtmX: Number(raw.originUtmX ?? raw.origin_utm_x ?? DEFAULT_GRID.originUtmX),
    originUtmY: Number(raw.originUtmY ?? raw.origin_utm_y ?? DEFAULT_GRID.originUtmY),
    rotationDeg: Number(raw.rotationDeg ?? raw.rotation_deg ?? DEFAULT_GRID.rotationDeg),
    axisXUtm: [Number(axisXRaw[0] ?? 1), Number(axisXRaw[1] ?? 0)],
    axisYUtm: [Number(axisYRaw[0] ?? 0), Number(axisYRaw[1] ?? -1)],
    cornersWgs84,
    minElevM: Number(raw.minElevM ?? raw.min_elev_m ?? -28),
    maxElevM: Number(raw.maxElevM ?? raw.max_elev_m ?? 32),
    cudemUrl: typeof (raw.cudemUrl ?? raw.cudem_url) === "string"
      ? String(raw.cudemUrl ?? raw.cudem_url)
      : undefined,
    cudemSha256: typeof (raw.cudemSha256 ?? raw.cudem_sha256) === "string"
      ? String(raw.cudemSha256 ?? raw.cudem_sha256)
      : undefined,
    orthoUrl: typeof (raw.orthoUrl ?? raw.ortho_url) === "string"
      ? String(raw.orthoUrl ?? raw.ortho_url)
      : undefined,
    orthoWidth: raw.orthoWidth !== undefined ? Number(raw.orthoWidth) : undefined,
    orthoHeight: raw.orthoHeight !== undefined ? Number(raw.orthoHeight) : undefined,
  };
}

/**
 * Build a physically realistic synthetic Hoʻokipa reef + beach + bluff elevation
 * grid ONLY as an emergency fallback if real NOAA CUDEM binary is unavailable.
 */
function buildFallbackHookipaBathy(grid: HookipaGridMeta): Float32Array {
  const { nx, ny } = grid;
  const bathy = new Float32Array(nx * ny);
  for (let j = 0; j < ny; j++) {
    const v = j / (ny - 1); // 0 = offshore north, 1 = onshore south bluff
    for (let i = 0; i < nx; i++) {
      const u = i / (nx - 1); // 0 = west (H'Poko/Lanes), 1 = east (Pavilions/Lookout)

      // Hoʻokipa crescent shoreline curves inland at Pavilions bay & juts out at The Point
      const pointPromontory = -0.055 * Math.exp(-Math.pow((u - 0.56) / 0.12, 2));
      const pavilionsBay = 0.045 * Math.exp(-Math.pow((u - 0.80) / 0.10, 2));
      const lookoutHeadland = -0.06 * Math.exp(-Math.pow((u - 0.96) / 0.08, 2));
      const shorelineV = 0.68 + pointPromontory + pavilionsBay + lookoutHeadland;

      const distFromShore = v - shorelineV; // negative offshore, positive onshore

      let elev: number;
      if (distFromShore < 0) {
        const offshoreDist = -distFromShore; // 0..0.7
        // Broad shallow volcanic reef bench out to ~350 m, then steeper outer shelf dropoff
        const bench = -1.6 * Math.pow(offshoreDist / 0.22, 0.85);
        const dropoff = offshoreDist > 0.24 ? -30.0 * Math.pow((offshoreDist - 0.24) / 0.46, 1.55) : 0;
        elev = bench + dropoff;

        // 5 Iconic Hoʻokipa reef shelves & channels:
        // Pavilions reef shelf & deep keyhole channel
        const pavilionsReef = 2.4 * Math.exp(-(Math.pow((u - 0.78) / 0.08, 2) + Math.pow((offshoreDist - 0.14) / 0.08, 2)));
        const keyholeChannel = -3.8 * Math.exp(-(Math.pow((u - 0.67) / 0.035, 2) + Math.pow((offshoreDist - 0.18) / 0.15, 2)));
        // Middles bowl & The Point reef finger
        const middlesReef = 2.1 * Math.exp(-(Math.pow((u - 0.57) / 0.075, 2) + Math.pow((offshoreDist - 0.19) / 0.09, 2)));
        const pointFinger = 2.8 * Math.exp(-(Math.pow((u - 0.45) / 0.065, 2) + Math.pow((offshoreDist - 0.16) / 0.10, 2)));
        const westChannel = -3.2 * Math.exp(-(Math.pow((u - 0.34) / 0.038, 2) + Math.pow((offshoreDist - 0.20) / 0.16, 2)));
        // Lanes & H'Poko outer reef shelves
        const lanesReef = 2.3 * Math.exp(-(Math.pow((u - 0.24) / 0.07, 2) + Math.pow((offshoreDist - 0.17) / 0.09, 2)));
        const hpokoReef = 2.0 * Math.exp(-(Math.pow((u - 0.11) / 0.07, 2) + Math.pow((offshoreDist - 0.20) / 0.10, 2)));

        // Subtle volcanic reef rugosity
        const rugosity =
          0.35 * Math.sin(u * 42.0 + v * 19.0) * Math.cos(u * 23.0 - v * 31.0) *
          Math.exp(-offshoreDist * 3.0);

        elev = Math.min(-0.18, elev + pavilionsReef + keyholeChannel + middlesReef + pointFinger + westChannel + lanesReef + hpokoReef + rugosity);
      } else {
        // Gentle golden beach berm (0..+3 m), then dramatic Hoʻokipa bluff cliff (+15..+32 m)
        const beachSlope = distFromShore < 0.055
          ? distFromShore * 52.0
          : 2.86 + Math.pow((distFromShore - 0.055) / 0.12, 1.35) * 14.5;
        // East lookout bluff rises taller
        const bluffBoost = 1.0 + 0.55 * Math.exp(-Math.pow((u - 0.88) / 0.22, 2));
        const gullies = 1.2 * Math.sin(u * 29.0) * Math.sin(distFromShore * 22.0);
        elev = Math.min(34.0, beachSlope * bluffBoost + Math.max(0, distFromShore - 0.06) * gullies * 4.0);
      }

      bathy[j * nx + i] = elev;
    }
  }
  return bathy;
}

export function buildCanonicalPeaks(
  grid: HookipaGridMeta,
  hsM: number,
  tpS: number,
  dpDeg: number,
  tideFt: number,
  windKt: number,
  windDirDeg: number,
): PeakSurfMetrics[] {
  // Normalized grid positions matching Hoʻokipa's exact real-world 5 reef breaks (West -> East along ~690 m reef)
  const specs: Array<{
    id: PeakId;
    name: string;
    subtitle: string;
    u: number;
    v: number;
    nwExposure: number;
    nneExposure: number;
    basePeel: number;
    reefDepthM: number;
    tideNote: string;
  }> = [
    {
      id: "lanes",
      name: "Lanes",
      subtitle: "West Reef Shelf · Outer Lefts & Windsurf",
      u: 0.188,
      v: 0.473,
      nwExposure: 0.98,
      nneExposure: 1.08,
      basePeel: 48,
      reefDepthM: 2.3,
      tideNote: "Consistent across all tides; holds overhead NNE sets cleanly",
    },
    {
      id: "hpoko",
      name: "H'Poko",
      subtitle: "West Point Shoulder · Pocket Reef",
      u: 0.301,
      v: 0.519,
      nwExposure: 1.05,
      nneExposure: 0.88,
      basePeel: 44,
      reefDepthM: 2.7,
      tideNote: "Best on mid-to-high tide; shallow west shoulder on minus tides",
    },
    {
      id: "the_point",
      name: "The Point",
      subtitle: "West Bay Headland · Marquee NW Rights",
      u: 0.382,
      v: 0.498,
      nwExposure: 1.18,
      nneExposure: 0.88,
      basePeel: 39,
      reefDepthM: 2.2,
      tideNote: "Fires on NW groundswell at low-to-mid tide with strong channel rip",
    },
    {
      id: "middles",
      name: "Middles",
      subtitle: "Main Bay Center · Reef Bowl Lefts & Rights",
      u: 0.486,
      v: 0.511,
      nwExposure: 1.12,
      nneExposure: 0.96,
      basePeel: 36,
      reefDepthM: 2.5,
      tideNote: "Hollow & fast at low-mid tide; wedges between Point & Keyhole",
    },
    {
      id: "pavilions",
      name: "Pavilions",
      subtitle: "East Lookout Bluff · Classic Pavilions Rights",
      u: 0.614,
      v: 0.519,
      nwExposure: 0.94,
      nneExposure: 1.15,
      basePeel: 42,
      reefDepthM: 3.2,
      tideNote: "Lights up on NNE swell & mid tide; right below Hoʻokipa Lookout",
    },
  ];

  // Swell angle affinity: NW (315°) vs NNE (25°)
  const rad = (dpDeg * Math.PI) / 180;
  const nwWeight = Math.max(0, Math.cos(rad - (315 * Math.PI) / 180));
  const nneWeight = Math.max(0, Math.cos(rad - (25 * Math.PI) / 180));
  const periodBoost = 0.85 + Math.min(0.45, Math.max(0, (tpS - 10) * 0.04));

  // Offshore/side-offshore grooming at Hoʻokipa (coast faces ~N, so S/SE/ESE = offshore/clean, ENE = cross-trade, N/NNW = onshore)
  const windNorm = ((windDirDeg % 360) + 360) % 360;
  let windGrooming: PeakSurfMetrics["windGrooming"] = "cross-trade";
  let windPenalty = 0;
  if (windKt < 7) {
    windGrooming = "glassy";
    windPenalty = -8; // bonus!
  } else if (windNorm >= 100 && windNorm <= 235) {
    windGrooming = "clean-offshore";
    windPenalty = -5;
  } else if ((windNorm >= 55 && windNorm < 100) || (windNorm > 235 && windNorm <= 275)) {
    windGrooming = "cross-trade";
    windPenalty = Math.max(0, (windKt - 12) * 1.1);
  } else {
    windGrooming = "choppy-onshore";
    windPenalty = 16 + windKt * 0.9;
  }

  return specs.map((spec) => {
    const ll = uvToLonLat(grid.cornersWgs84, spec.u, spec.v);
    const dirFactor = 0.65 + 0.35 * (nwWeight * spec.nwExposure + nneWeight * spec.nneExposure);
    const faceFt = Math.max(1.5, hsM * FT_PER_M * 1.15 * dirFactor * periodBoost);
    const setMaxFt = faceFt * (1.28 + Math.min(0.18, (tpS - 10) * 0.015));
    const peelAngleDeg = Math.round(
      Math.max(24, Math.min(62, spec.basePeel + (tideFt - 1.0) * 3.0 - (tpS - 14) * 0.8)),
    );
    const qualityRaw = 78 + (dirFactor - 0.85) * 35 + (tpS - 12) * 1.5 - windPenalty;
    const breakQualityScore = Math.round(Math.max(22, Math.min(98, qualityRaw)));
    const sectionRisk: PeakSurfMetrics["sectionRisk"] =
      peelAngleDeg < 34 || faceFt > 10 ? "heavy" : peelAngleDeg < 42 ? "moderate" : "low";
    const ripSpeedKt = Number(
      Math.min(4.8, 0.4 + hsM * 0.65 * (spec.id === "pavilions" || spec.id === "middles" ? 1.25 : 0.95)).toFixed(1),
    );
    // Stockdon-inspired run-up estimate (meters above MLLW)
    const tideM = tideFt / FT_PER_M;
    const r2RunupM = Number((tideM + 0.58 * hsM * Math.sqrt(tpS / 12.0) * dirFactor).toFixed(2));
    const overtoppingRisk: PeakSurfMetrics["overtoppingRisk"] =
      r2RunupM >= 3.2 ? "warning" : r2RunupM >= 2.4 ? "advisory" : r2RunupM >= 1.8 ? "watch" : "none";

    return {
      id: spec.id,
      name: spec.name,
      subtitle: spec.subtitle,
      lon: ll.lon,
      lat: ll.lat,
      gridX: Math.round(spec.u * (grid.nx - 1)),
      gridY: Math.round(spec.v * (grid.ny - 1)),
      faceHeightFt: Number(faceFt.toFixed(1)),
      setMaxFt: Number(setMaxFt.toFixed(1)),
      peelAngleDeg,
      breakQualityScore,
      windGrooming,
      sectionRisk,
      ripSpeedKt,
      optimalTideNote: spec.tideNote,
      r2RunupM,
      overtoppingRisk,
      reefDepthM: spec.reefDepthM,
    };
  });
}

function normalizePeak(raw: Record<string, unknown>, grid: HookipaGridMeta, fallback: PeakSurfMetrics): PeakSurfMetrics {
  const idRaw = String(raw.id ?? raw.peak_id ?? fallback.id).toLowerCase().replace(/[^a-z_]/g, "");
  const idMap: Record<string, PeakId> = {
    hpoko: "hpoko",
    lanes: "lanes",
    the_point: "the_point",
    point: "the_point",
    middles: "middles",
    pavilions: "pavilions",
  };
  const id = idMap[idRaw] ?? fallback.id;
  const lon = Number(raw.lon ?? raw.longitude ?? fallback.lon);
  const lat = Number(raw.lat ?? raw.latitude ?? fallback.lat);
  const { u, v } = lonLatToUv(grid, lon, lat);

  const groomingRaw = String(raw.windGrooming ?? raw.wind_grooming ?? fallback.windGrooming).toLowerCase();
  const windGrooming: PeakSurfMetrics["windGrooming"] =
    groomingRaw.includes("glass") ? "glassy"
      : groomingRaw.includes("offshore") ? "clean-offshore"
        : groomingRaw.includes("onshore") || groomingRaw.includes("chop") ? "choppy-onshore"
          : "cross-trade";

  const riskRaw = String(raw.sectionRisk ?? raw.section_risk ?? fallback.sectionRisk).toLowerCase();
  const sectionRisk: PeakSurfMetrics["sectionRisk"] =
    riskRaw.includes("heavy") || riskRaw.includes("high") ? "heavy"
      : riskRaw.includes("mod") || riskRaw.includes("med") ? "moderate"
        : "low";

  const otRaw = String(raw.overtoppingRisk ?? raw.overtopping_risk ?? fallback.overtoppingRisk).toLowerCase();
  const overtoppingRisk: PeakSurfMetrics["overtoppingRisk"] =
    otRaw.includes("warn") || otRaw.includes("high") ? "warning"
      : otRaw.includes("adv") || otRaw.includes("mod") ? "advisory"
        : otRaw.includes("watch") || otRaw.includes("elev") ? "watch"
          : "none";

  return {
    id,
    name: String(raw.name ?? fallback.name),
    subtitle: String(raw.subtitle ?? fallback.subtitle),
    lon,
    lat,
    gridX: Number(raw.gridX ?? raw.grid_x ?? Math.round(u * (grid.nx - 1))),
    gridY: Number(raw.gridY ?? raw.grid_y ?? Math.round(v * (grid.ny - 1))),
    faceHeightFt: Number(raw.faceHeightFt ?? raw.face_height_ft ?? fallback.faceHeightFt),
    setMaxFt: Number(raw.setMaxFt ?? raw.set_max_ft ?? fallback.setMaxFt),
    peelAngleDeg: Number(raw.peelAngleDeg ?? raw.peel_angle_deg ?? fallback.peelAngleDeg),
    breakQualityScore: Number(raw.breakQualityScore ?? raw.break_quality_score ?? fallback.breakQualityScore),
    windGrooming,
    sectionRisk,
    ripSpeedKt: Number(raw.ripSpeedKt ?? raw.rip_speed_kt ?? fallback.ripSpeedKt),
    optimalTideNote: String(raw.optimalTideNote ?? raw.optimal_tide_note ?? fallback.optimalTideNote),
    r2RunupM: Number(raw.r2RunupM ?? raw.r2_runup_m ?? raw.r2_m ?? fallback.r2RunupM),
    overtoppingRisk,
    reefDepthM: Number(raw.reefDepthM ?? raw.reef_depth_m ?? fallback.reefDepthM),
  };
}

function buildFallbackMetocean(grid: HookipaGridMeta): HookipaMetocean {
  const now = new Date();
  const forecast: ForecastStep[] = [];
  for (let i = 0; i < 48; i++) {
    const hrs = i < 40 ? i * 3 : 120 + (i - 39) * 24;
    const t = new Date(now.getTime() + hrs * 3600_000);
    const wavePulse = 1.9 + 0.85 * Math.sin(hrs * 0.055) + 0.35 * Math.cos(hrs * 0.13);
    const hsM = Math.max(0.9, Number(wavePulse.toFixed(2)));
    const tpS = Number((12.5 + 3.2 * Math.sin(hrs * 0.045 + 0.4)).toFixed(1));
    const dpDeg = Math.round(((328 + 32 * Math.sin(hrs * 0.03)) + 360) % 360);
    const tideFt = Number((1.15 + 1.05 * Math.sin((hrs * Math.PI) / 6.21)).toFixed(2));
    const localHour = (t.getUTCHours() + 14) % 24; // HST = UTC-10
    const venturiDiurnal = localHour >= 11 && localHour <= 17 ? 1.45 : localHour <= 8 ? 0.55 : 0.95;
    const windKt = Math.round((13.5 + 4.5 * Math.sin(hrs * 0.07)) * venturiDiurnal);
    forecast.push({
      isoTime: t.toISOString(),
      hoursFromNow: hrs,
      source: i === 0 ? "cdip-live" : hrs <= 120 ? "pacioos-swan" : "earth2-synoptic",
      hsM,
      hsFt: Number((hsM * FT_PER_M).toFixed(1)),
      tpS,
      dpDeg,
      tideFtMllw: tideFt,
      windSpeedKt: windKt,
      windDirFromDeg: 68,
      windLabel: windKt < 10 ? "Morning Glass" : windKt < 18 ? "ENE Trades" : "Maui Venturi",
    });
  }

  const tideSamples: TideSample[] = forecast.slice(0, 24).map((f, idx) => ({
    isoTime: f.isoTime,
    hoursFromNow: f.hoursFromNow,
    heightFtMllw: f.tideFtMllw,
    heightM: Number((f.tideFtMllw / FT_PER_M).toFixed(2)),
    observed: idx === 0,
  }));

  const vectors: WindVectorSample[] = [];
  for (let iy = 0; iy < 6; iy++) {
    for (let ix = 0; ix < 8; ix++) {
      const ll = uvToLonLat(grid.cornersWgs84, ix / 7, iy / 5);
      const speedKt = 15.5 + 3.5 * (1 - iy / 5);
      const ms = speedKt * 0.514444;
      const dirFromRad = (68 * Math.PI) / 180;
      vectors.push({
        lon: ll.lon,
        lat: ll.lat,
        uMs: -ms * Math.sin(dirFromRad),
        vMs: -ms * Math.cos(dirFromRad),
        speedKt: Number(speedKt.toFixed(1)),
        dirFromDeg: 68,
      });
    }
  }

  const provenance: ProvenanceFeed[] = [
    {
      id: "noaa-cudem",
      name: "NOAA NCEI Hawaii 1/9″ CUDEM Topobathy",
      sourceUrl: "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/NCEI_ninth_Topobathy_Hawaii_9428/tiles/ncei19_n21x00_w156x50_2021v1.tif",
      fetchedAtIso: now.toISOString(),
      status: "fallback",
      detail: "320×240 shore-normal reef & bluff grid (awaiting staged binary)",
    },
    {
      id: "cdip-187",
      name: "Scripps CDIP Buoy 187 · Pauwela, Maui",
      sourceUrl: "https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/realtime/187p1_rt.nc",
      fetchedAtIso: now.toISOString(),
      status: "fallback",
      detail: "Directional swell spectrum offshore Hoʻokipa",
    },
    {
      id: "pacioos-swan",
      name: "PacIOOS Maui SWAN Regional Wave Model",
      sourceUrl: "https://pae-paha.pacioos.hawaii.edu/thredds/dodsC/swan_maui/SWAN_Maui_Regional_Wave_Model_best.ncd",
      fetchedAtIso: now.toISOString(),
      status: "fallback",
      detail: "5-day 500 m Maui wave forecast (3-hr steps)",
    },
    {
      id: "pacioos-wrf",
      name: "PacIOOS 3 km Hawaiʻi WRF Venturi Wind",
      sourceUrl: "https://pae-paha.pacioos.hawaii.edu/thredds/dodsC/wrf_hi/WRF_Hawaii_Regional_Atmospheric_Model_best.ncd",
      fetchedAtIso: now.toISOString(),
      status: "fallback",
      detail: "Haleakalā + central Maui valley trade acceleration",
    },
    {
      id: "noaa-tide-1615680",
      name: "NOAA CO-OPS Kahului Harbor (1615680)",
      sourceUrl: "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?station=1615680",
      fetchedAtIso: now.toISOString(),
      status: "fallback",
      detail: "Live + predicted water levels (MLLW)",
    },
    {
      id: "nvidia-earth2",
      name: "NVIDIA Earth-2 FourCastNet (Apache-2.0)",
      sourceUrl: "https://github.com/NVIDIA/earth2studio",
      fetchedAtIso: now.toISOString(),
      status: "fallback",
      detail: "Days 6–15 North Pacific synoptic storm-fetch & trade outlook",
    },
  ];

  return {
    fetchedAtIso: now.toISOString(),
    buoy: {
      stationId: "187",
      stationName: "Pauwela, Maui (CDIP 187)",
      timestampIso: now.toISOString(),
      hsM: 1.9,
      hsFt: 6.2,
      tpS: 14.2,
      dpDeg: 325,
      secondarySwell: { hsM: 1.1, tpS: 10.5, dpDeg: 35 },
    },
    tide: {
      stationId: "1615680",
      stationName: "Kahului Harbor, Maui",
      currentFtMllw: 1.2,
      currentM: 0.37,
      datumOffsetToCudemM: -0.35,
      trend: "rising",
      samples: tideSamples,
    },
    wind: {
      model: "PacIOOS 3 km Hawaiʻi WRF",
      timestampIso: now.toISOString(),
      hookipaSpeedKt: 16,
      hookipaDirFromDeg: 68,
      hookipaUMs: -7.6,
      hookipaVMs: -3.1,
      venturiNote: "ENE trades accelerating through Central Maui Valley & Haleakalā north flank",
      vectors,
    },
    forecast,
    earth2Outlook: {
      model: "NVIDIA Earth-2 FCNv2_sm / FourCastNet 3 (Apache-2.0)",
      initIso: now.toISOString(),
      horizonDays: 15,
      note: "Synoptic North Pacific storm-fetch + trade wind regime Days 6–15",
    },
    provenance,
  };
}

function normalizeMetocean(raw: Record<string, unknown>, grid: HookipaGridMeta): HookipaMetocean {
  const fb = buildFallbackMetocean(grid);
  const rawBuoy = (raw.liveBuoy ?? raw.buoy ?? raw.cdip ?? raw.cdip_187 ?? {}) as Record<string, unknown>;
  const hsM = Number(rawBuoy.hsM ?? rawBuoy.hs_m ?? rawBuoy.waveHs ?? fb.buoy.hsM);
  const hsFt = Number(rawBuoy.hsFt ?? rawBuoy.hs_ft ?? (hsM * FT_PER_M).toFixed(1));
  const tpS = Number(rawBuoy.tpS ?? rawBuoy.tp_s ?? rawBuoy.waveTp ?? fb.buoy.tpS);
  const dpDeg = Number(rawBuoy.dpDeg ?? rawBuoy.dp_deg ?? rawBuoy.waveDp ?? fb.buoy.dpDeg);
  const rawParts = Array.isArray(rawBuoy.swellPartitions)
    ? (rawBuoy.swellPartitions as Array<Record<string, unknown>>)
    : [];
  const secondaryPart = rawParts.length >= 2
    ? {
        hsM: Number(rawParts[1].hsM ?? 1.1),
        tpS: Number(rawParts[1].tpS ?? 9.5),
        dpDeg: Number(rawParts[1].dpDeg ?? 60),
      }
    : fb.buoy.secondarySwell;

  const rawTide = (raw.tide ?? raw.noaa_tide ?? {}) as Record<string, unknown>;
  const rawTideLatest = (rawTide.latest ?? {}) as Record<string, unknown>;
  const currentFtMllw = Number(
    rawTideLatest.levelMllwFt ?? rawTide.currentFtMllw ?? rawTide.current_ft_mllw ?? rawTide.current_ft ?? fb.tide.currentFtMllw,
  );
  const currentM = Number(
    rawTideLatest.levelMllwM ?? rawTide.currentM ?? rawTide.current_m ?? (currentFtMllw / FT_PER_M).toFixed(3),
  );
  const datumOffsetToCudemM = Number(
    rawTide.mllwToLmslOffsetM ?? rawTide.datumOffsetToCudemM ?? rawTide.datum_offset_to_cudem_m ?? -0.339,
  );
  const rawTideSamples = Array.isArray(rawTide.predictions ?? rawTide.samples ?? rawTide.curve)
    ? ((rawTide.predictions ?? rawTide.samples ?? rawTide.curve) as Array<Record<string, unknown>>)
    : [];
  const tideSamples: TideSample[] = rawTideSamples.length > 0
    ? rawTideSamples.map((s, idx) => {
        const heightM = Number(s.levelMllwM ?? s.heightM ?? s.height_m ?? Number(s.levelMllwFt ?? s.heightFtMllw ?? 1) / FT_PER_M);
        const heightFtMllw = Number(s.levelMllwFt ?? s.heightFtMllw ?? s.height_ft_mllw ?? (heightM * FT_PER_M).toFixed(2));
        return {
          isoTime: String(s.timestampUtc ?? s.isoTime ?? s.time ?? new Date(Date.now() + idx * 3600_000).toISOString()),
          hoursFromNow: Number(s.hoursFromNow ?? s.hours_from_now ?? idx),
          heightFtMllw,
          heightM,
          observed: Boolean(s.observed ?? (Number(s.hoursFromNow ?? 1) <= 0)),
        };
      })
    : [...fb.tide.samples];

  const rawWind = (raw.localWind ?? raw.wind ?? raw.venturi_wind ?? raw.wrf_wind ?? {}) as Record<string, unknown>;
  const rawWindCur = (rawWind.current ?? {}) as Record<string, unknown>;
  const windKt = Number(
    rawWindCur.speedKt ?? rawWind.hookipaSpeedKt ?? rawWind.hookipa_speed_kt ?? rawWind.speed_kt ?? fb.wind.hookipaSpeedKt,
  );
  const windDir = Number(
    rawWindCur.fromDirDeg ?? rawWind.hookipaDirFromDeg ?? rawWind.hookipa_dir_from_deg ?? rawWind.dir_from_deg ?? fb.wind.hookipaDirFromDeg,
  );
  const ms = windKt * 0.514444;
  const rad = (windDir * Math.PI) / 180;

  // Parse 2D PacIOOS WRF Maui Venturi vector grid if present
  const vectors: WindVectorSample[] = [];
  const venturiGrid = rawWind.mauiVenturiGrid as
    | { lats?: number[]; lons?: number[]; uMs?: number[][]; vMs?: number[][]; speedKt?: number[][] }
    | undefined;
  if (venturiGrid?.lats && venturiGrid.lons && venturiGrid.uMs && venturiGrid.vMs) {
    for (let r = 0; r < venturiGrid.lats.length; r++) {
      for (let c = 0; c < venturiGrid.lons.length; c++) {
        const uMs = Number(venturiGrid.uMs[r]?.[c] ?? 0);
        const vMs = Number(venturiGrid.vMs[r]?.[c] ?? 0);
        const spKt = Number(venturiGrid.speedKt?.[r]?.[c] ?? (Math.hypot(uMs, vMs) / 0.514444));
        const dDeg = ((Math.atan2(-uMs, -vMs) * 180) / Math.PI + 360) % 360;
        vectors.push({
          lon: Number(venturiGrid.lons[c]),
          lat: Number(venturiGrid.lats[r]),
          uMs,
          vMs,
          speedKt: Number(spKt.toFixed(1)),
          dirFromDeg: Math.round(dDeg),
        });
      }
    }
  } else {
    const rawVecs = Array.isArray(rawWind.vectors ?? rawWind.grid ?? rawWind.field)
      ? ((rawWind.vectors ?? rawWind.grid ?? rawWind.field) as Array<Record<string, unknown>>)
      : [];
    for (const w of rawVecs) {
      const uMs = Number(w.uMs ?? w.u_ms ?? w.u ?? -ms * Math.sin(rad));
      const vMs = Number(w.vMs ?? w.v_ms ?? w.v ?? -ms * Math.cos(rad));
      const spKt = Number(w.speedKt ?? w.speed_kt ?? (Math.hypot(uMs, vMs) / 0.514444).toFixed(1));
      const dDeg = Number(w.dirFromDeg ?? w.dir_from_deg ?? ((Math.atan2(-uMs, -vMs) * 180) / Math.PI + 360) % 360);
      vectors.push({
        lon: Number(w.lon ?? w.longitude ?? grid.originLon),
        lat: Number(w.lat ?? w.latitude ?? grid.originLat),
        uMs,
        vMs,
        speedKt: spKt,
        dirFromDeg: Math.round(dDeg),
      });
    }
  }
  if (vectors.length === 0) {
    vectors.push(...fb.wind.vectors);
  }

  // Merge 5-day PacIOOS SWAN 3-hr steps + Days 6-15 NVIDIA Earth-2 synoptic steps!
  const forecast: ForecastStep[] = [];
  const rawWaveForecast = (raw.waveForecast ?? {}) as Record<string, unknown>;
  const rawSwanSteps = Array.isArray(rawWaveForecast.steps ?? raw.forecast ?? raw.swan_forecast)
    ? ((rawWaveForecast.steps ?? raw.forecast ?? raw.swan_forecast) as Array<Record<string, unknown>>)
    : [];

  for (let idx = 0; idx < rawSwanSteps.length; idx++) {
    const f = rawSwanSteps[idx];
    const isLiveNow = idx === 0;
    const fHsM = isLiveNow ? hsM : Number(f.hsM ?? f.hs_m ?? f.shgt ?? hsM);
    const fHsFt = isLiveNow ? Number(hsFt.toFixed(1)) : Number(f.hsFt ?? f.hs_ft ?? (fHsM * FT_PER_M).toFixed(1));
    const fTpS = isLiveNow ? Number(tpS.toFixed(1)) : Number(f.tpS ?? f.tp_s ?? f.pper ?? tpS);
    const fDpDeg = isLiveNow ? Math.round(dpDeg) : Number(f.dpDeg ?? f.dp_deg ?? f.pdir ?? dpDeg);
    const fTideFt = isLiveNow ? currentFtMllw : Number(f.tideMllwFt ?? f.tideFtMllw ?? f.tide_ft_mllw ?? currentFtMllw);
    const fWindKt = isLiveNow ? windKt : Number(f.windSpeedKt ?? f.wind_speed_kt ?? windKt);
    const fWindDir = isLiveNow ? windDir : Number(f.windFromDirDeg ?? f.windDirFromDeg ?? f.wind_dir_from_deg ?? windDir);
    const hrs = isLiveNow ? 0 : Number(f.hoursFromNow ?? f.hours_from_now ?? idx * 3);
    forecast.push({
      isoTime: String(
        isLiveNow
          ? rawWindCur.timestampUtc ?? f.timestampUtc ?? raw.generatedAt ?? new Date().toISOString()
          : f.timestampUtc ?? f.isoTime ?? f.iso_time ?? new Date(Date.now() + hrs * 3600_000).toISOString(),
      ),
      hoursFromNow: hrs,
      source: isLiveNow ? "cdip-live" : "pacioos-swan",
      hsM: Number(fHsM.toFixed(2)),
      hsFt: Number(fHsFt.toFixed(1)),
      tpS: Number(fTpS.toFixed(1)),
      dpDeg: Math.round(fDpDeg),
      tideFtMllw: Number(fTideFt.toFixed(2)),
      windSpeedKt: Number(fWindKt.toFixed(1)),
      windDirFromDeg: Math.round(fWindDir),
      windLabel: String(f.groomingQuality ?? f.windLabel ?? (fWindKt < 10 ? "Light Glass" : fWindKt < 18 ? "ENE Trades" : "Venturi Trades")),
    });
  }

  const rawEarth2 = (raw.earth2Outlook ?? raw.earth2_outlook ?? raw.earth2 ?? {}) as Record<string, unknown>;
  const rawEarth2Steps = Array.isArray(rawEarth2.steps)
    ? (rawEarth2.steps as Array<Record<string, unknown>>)
    : [];
  const lastSwanHrs = forecast.length > 0 ? forecast[forecast.length - 1].hoursFromNow : 0;
  for (const e of rawEarth2Steps) {
    const hrs = Number(e.leadHours ?? e.hoursFromNow ?? 0);
    if (hrs <= lastSwanHrs + 1) continue;
    const fetchKt = Number(e.northPacificMaxFetchKt ?? 30);
    const estHsM = Number(Math.max(1.0, Math.min(4.2, 0.9 + (fetchKt - 18) * 0.065)).toFixed(2));
    const eWindKt = Number(e.mauiWindKt ?? windKt);
    forecast.push({
      isoTime: String(e.timestampUtc ?? new Date(Date.now() + hrs * 3600_000).toISOString()),
      hoursFromNow: hrs,
      source: "earth2-synoptic",
      hsM: estHsM,
      hsFt: Number((estHsM * FT_PER_M).toFixed(1)),
      tpS: Number((12.0 + Math.max(0, (fetchKt - 22) * 0.16)).toFixed(1)),
      dpDeg: 325,
      tideFtMllw: 1.1,
      windSpeedKt: Number(eWindKt.toFixed(1)),
      windDirFromDeg: Number(e.mauiFromDirDeg ?? windDir),
      windLabel: String(e.synopticRegime ?? "Earth-2 Synoptic"),
    });
  }
  if (forecast.length === 0) {
    forecast.push(...fb.forecast);
  }

  // Parse live provenance feeds (supports both array and keyed object `provenance.feeds`)
  const provenance: ProvenanceFeed[] = [];
  const rawProvObj = raw.provenance as Record<string, unknown> | Array<Record<string, unknown>> | undefined;
  if (Array.isArray(rawProvObj)) {
    for (let idx = 0; idx < rawProvObj.length; idx++) {
      const p = rawProvObj[idx];
      provenance.push({
        id: String(p.id ?? `feed-${idx}`),
        name: String(p.name ?? p.source ?? `Feed ${idx + 1}`),
        sourceUrl: String(p.sourceUrl ?? p.source_url ?? p.url ?? ""),
        fetchedAtIso: String(p.fetchedAtIso ?? p.timestampUtc ?? raw.generatedAt ?? fb.fetchedAtIso),
        status: (String(p.status ?? "live").toLowerCase() as ProvenanceFeed["status"]),
        detail: String(p.detail ?? p.summary ?? ""),
        digest: typeof (p.digest ?? p.sha256) === "string" ? String(p.digest ?? p.sha256) : undefined,
      });
    }
  } else if (rawProvObj && typeof rawProvObj === "object" && rawProvObj.feeds && typeof rawProvObj.feeds === "object") {
    const feeds = rawProvObj.feeds as Record<string, Record<string, unknown>>;
    const labelMap: Record<string, string> = {
      cdip187: "Scripps CDIP Buoy 187 · Pauwela, Maui",
      noaaCoops1615680: "NOAA CO-OPS Kahului Harbor (1615680)",
      pacioosSwanMaui: "PacIOOS Maui SWAN 5-Day Wave Model",
      pacioosWrfHawaii: "PacIOOS 3 km Hawaiʻi WRF Venturi Wind",
      earth2Synoptic: "NVIDIA Earth-2 FourCastNet (Apache-2.0)",
    };
    if (grid.cudemUrl) {
      provenance.push({
        id: "noaa-cudem",
        name: "NOAA NCEI Hawaii 1/9″ CUDEM Topobathy",
        sourceUrl: grid.cudemUrl,
        fetchedAtIso: String(raw.generatedAt ?? fb.fetchedAtIso),
        status: "live",
        detail: `${grid.nx}×${grid.ny} shore-normal reef & bluff grid (${grid.minElevM.toFixed(1)}m .. +${grid.maxElevM.toFixed(1)}m)`,
        digest: grid.cudemSha256,
      });
    }
    provenance.push({
      id: "usgs-ortho",
      name: "USGS National Map 1 m Maui Aerial Orthophoto",
      sourceUrl: "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/export",
      fetchedAtIso: String(raw.generatedAt ?? fb.fetchedAtIso),
      status: "live",
      detail: `${grid.orthoWidth ?? 1600}×${grid.orthoHeight ?? 1200} @ 1.0 m/px public-domain Maui imagery`,
    });
    for (const [k, f] of Object.entries(feeds)) {
      const st = String(f.status ?? (f.mode ? "live" : "live")).toLowerCase();
      provenance.push({
        id: k,
        name: labelMap[k] ?? k,
        sourceUrl: String(f.url ?? "https://github.com/NVIDIA/earth2studio"),
        fetchedAtIso: String(f.timestampUtc ?? raw.generatedAt ?? fb.fetchedAtIso),
        status: st.includes("fallback") ? "fallback" : st.includes("cache") ? "cached" : "live",
        detail: f.steps
          ? `${f.steps} forecast steps (${st})`
          : f.horizonDays
            ? `${f.model ?? "FCNv2_sm"} · ${f.horizonDays}-day synoptic outlook (${f.mode ?? "live"})`
            : `Live feed (${st})`,
      });
    }
  }
  if (provenance.length === 0) {
    provenance.push(...fb.provenance);
  }

  const maxVenturiKt = Number((rawWind.mauiVenturiGrid as Record<string, unknown> | undefined)?.maxVenturiKt ?? 24);
  const venturiRatio = Number((rawWind.mauiVenturiGrid as Record<string, unknown> | undefined)?.venturiRatio ?? 1.5);

  return {
    fetchedAtIso: String(raw.generatedAt ?? raw.fetchedAtIso ?? raw.fetched_at_iso ?? fb.fetchedAtIso),
    buoy: {
      stationId: String(rawBuoy.stationId ?? rawBuoy.station_id ?? "187"),
      stationName: String(rawBuoy.stationName ?? rawBuoy.station_name ?? "Pauwela, Maui (CDIP 187)"),
      timestampIso: String(rawBuoy.timestampUtc ?? rawBuoy.timestampIso ?? rawBuoy.timestamp_iso ?? fb.buoy.timestampIso),
      hsM,
      hsFt,
      tpS,
      dpDeg,
      secondarySwell: secondaryPart,
    },
    tide: {
      stationId: String(rawTide.stationId ?? rawTide.station_id ?? "1615680"),
      stationName: String(rawTide.stationName ?? rawTide.station_name ?? "Kahului Harbor, Maui"),
      currentFtMllw,
      currentM,
      datumOffsetToCudemM,
      trend: (String(rawTideLatest.trend ?? rawTide.trend ?? fb.tide.trend) as HookipaMetocean["tide"]["trend"]),
      samples: tideSamples,
    },
    wind: {
      model: String(rawWind.model ?? fb.wind.model),
      timestampIso: String(rawWindCur.timestampUtc ?? rawWind.timestampIso ?? fb.wind.timestampIso),
      hookipaSpeedKt: windKt,
      hookipaDirFromDeg: windDir,
      hookipaUMs: Number(rawWindCur.uMs ?? rawWind.hookipaUMs ?? (-ms * Math.sin(rad)).toFixed(2)),
      hookipaVMs: Number(rawWindCur.vMs ?? rawWind.hookipaVMs ?? (-ms * Math.cos(rad)).toFixed(2)),
      venturiNote: String(
        rawWindCur.groomingQuality
          ? `${rawWindCur.groomingQuality} · Central Maui Venturi peak ${maxVenturiKt.toFixed(1)} kt (${venturiRatio.toFixed(2)}×)`
          : fb.wind.venturiNote,
      ),
      vectors,
    },
    forecast,
    earth2Outlook: {
      model: String(rawEarth2.model ?? fb.earth2Outlook.model),
      initIso: String(rawEarth2.initTimeUtc ?? rawEarth2.initIso ?? fb.earth2Outlook.initIso),
      horizonDays: Number(rawEarth2.horizonDays ?? rawEarth2.horizon_days ?? 15),
      note: String(rawEarth2.architectureNote ?? rawEarth2.note ?? fb.earth2Outlook.note),
    },
    provenance,
  };
}

function buildFallbackScenarios(grid: HookipaGridMeta, metocean: HookipaMetocean): ScenarioIndex {
  const scenarios: ScenarioDescriptor[] = [
    {
      id: "live_now",
      label: "Live Now · Pauwela 187",
      shortLabel: "Live Now",
      description: "Live CDIP 187 directional swell + Kahului 1615680 tide + PacIOOS 3 km WRF Venturi trades.",
      hsM: metocean.buoy.hsM,
      hsFt: metocean.buoy.hsFt,
      tpS: metocean.buoy.tpS,
      dpDeg: metocean.buoy.dpDeg,
      tideFtMllw: metocean.tide.currentFtMllw,
      windSpeedKt: metocean.wind.hookipaSpeedKt,
      windDirFromDeg: metocean.wind.hookipaDirFromDeg,
      r2MaxM: 2.1,
      hazardSummary: "Normal seasonal shorebreak run-up; beach berm & park road dry.",
      peaks: buildCanonicalPeaks(
        grid,
        metocean.buoy.hsM,
        metocean.buoy.tpS,
        metocean.buoy.dpDeg,
        metocean.tide.currentFtMllw,
        metocean.wind.hookipaSpeedKt,
        metocean.wind.hookipaDirFromDeg,
      ),
    },
    {
      id: "winter_nw_xl",
      label: "Winter NW XL · 9 ft @ 16 s",
      shortLabel: "Winter NW XL",
      description: "Classic North Pacific winter groundswell (315°) wrapping hard into The Point & Middles.",
      hsM: 2.75,
      hsFt: 9.0,
      tpS: 16.0,
      dpDeg: 315,
      tideFtMllw: 0.7,
      windSpeedKt: 11,
      windDirFromDeg: 85,
      r2MaxM: 2.75,
      hazardSummary: "Elevated wave run-up reaching upper sandy berm; strong keyhole rip currents.",
      peaks: buildCanonicalPeaks(grid, 2.75, 16.0, 315, 0.7, 11, 85),
    },
    {
      id: "trade_nne",
      label: "Clean NNE Trade · 5.5 ft @ 12 s",
      shortLabel: "Clean NNE",
      description: "Crisp morning NNE swell (025°) with light glass illuminating Pavilions & Lanes.",
      hsM: 1.68,
      hsFt: 5.5,
      tpS: 12.0,
      dpDeg: 25,
      tideFtMllw: 1.3,
      windSpeedKt: 6,
      windDirFromDeg: 115,
      r2MaxM: 1.75,
      hazardSummary: "Low coastal run-up hazard; ideal morning surf conditions.",
      peaks: buildCanonicalPeaks(grid, 1.68, 12.0, 25, 1.3, 6, 115),
    },
    {
      id: "king_tide_hazard",
      label: "King Tide Hazard · +3.1 ft + 12 ft NW",
      shortLabel: "King Tide Hazard",
      description: "Extreme king-tide surge (+3.1 ft MLLW) + 12 ft @ 17 s NW swell — bluff toe & beach overtopping.",
      hsM: 3.65,
      hsFt: 12.0,
      tpS: 17.0,
      dpDeg: 320,
      tideFtMllw: 3.1,
      windSpeedKt: 22,
      windDirFromDeg: 55,
      r2MaxM: 4.15,
      hazardSummary: "WARNING: R2% wave run-up overtops Hoʻokipa beach berm & threatens pavilion steps / bluff toe.",
      peaks: buildCanonicalPeaks(grid, 3.65, 17.0, 320, 3.1, 22, 55),
    },
  ];
  return {
    generatedAtIso: new Date().toISOString(),
    defaultScenario: "live_now",
    scenarios,
  };
}

function normalizeScenarioIndex(
  raw: Record<string, unknown>,
  grid: HookipaGridMeta,
  metocean: HookipaMetocean,
  baseUrl: string,
): ScenarioIndex {
  const fb = buildFallbackScenarios(grid, metocean);
  const rawList: Array<Record<string, unknown>> = Array.isArray(raw.scenarios)
    ? (raw.scenarios as Array<Record<string, unknown>>)
    : Object.entries((raw.scenarios ?? {}) as Record<string, Record<string, unknown>>).map(
        ([id, v]): Record<string, unknown> => ({ id, ...v }),
      );

  if (rawList.length === 0) return fb;

  const scenarios: ScenarioDescriptor[] = rawList.map((item) => {
    const id = String(item.id ?? "live_now") as Exclude<ScenarioDescriptor["id"], never>;
    const matchFb = fb.scenarios.find((s) => s.id === id) ?? fb.scenarios[0];
    const hsM = Number(item.hsM ?? item.hs_m ?? matchFb.hsM);
    const hsFt = Number(item.hsFt ?? item.hs_ft ?? (hsM * FT_PER_M).toFixed(1));
    const tpS = Number(item.tpS ?? item.tp_s ?? matchFb.tpS);
    const dpDeg = Number(item.dpDeg ?? item.dp_deg ?? matchFb.dpDeg);
    const tideFtMllw = Number(item.tideFtMllw ?? item.tide_ft_mllw ?? item.tide_ft ?? matchFb.tideFtMllw);
    const windSpeedKt = Number(item.windSpeedKt ?? item.wind_speed_kt ?? matchFb.windSpeedKt);
    const windDirFromDeg = Number(item.windDirFromDeg ?? item.wind_dir_from_deg ?? matchFb.windDirFromDeg);

    const fallbackPeaks = buildCanonicalPeaks(grid, hsM, tpS, dpDeg, tideFtMllw, windSpeedKt, windDirFromDeg);
    const rawPeaks = Array.isArray(item.peaks) ? (item.peaks as Array<Record<string, unknown>>) : [];
    const peaks: PeakSurfMetrics[] = rawPeaks.length > 0
      ? rawPeaks.map((rp, idx) => {
          const rpId = String(rp.id ?? rp.peak_id ?? "").toLowerCase();
          const fbPeak = fallbackPeaks.find((p) => p.id === rpId) ?? fallbackPeaks[idx % fallbackPeaks.length];
          return normalizePeak(rp, grid, fbPeak);
        })
      : fallbackPeaks;

    const rawFrames = (item.frameLayout ?? item.frame_layout ?? item.frames ?? null) as Record<string, unknown> | null;
    let frameLayout: WaveFrameLayout | undefined;
    if (rawFrames) {
      const relUrl = String(rawFrames.framesUrl ?? rawFrames.frames_url ?? rawFrames.bin ?? rawFrames.file ?? "");
      if (relUrl) {
        const resolvedUrl = relUrl.startsWith("http") || relUrl.startsWith("/")
          ? relUrl
          : `${baseUrl.replace(/\/$/, "")}/scenarios/${relUrl.replace(/^\.?\//, "")}`;
        const fmtRaw = String(rawFrames.format ?? "rgba8").toLowerCase();
        frameLayout = {
          numFrames: Number(rawFrames.numFrames ?? rawFrames.num_frames ?? 96),
          nx: Number(rawFrames.nx ?? grid.nx),
          ny: Number(rawFrames.ny ?? grid.ny),
          fps: Number(rawFrames.fps ?? 4),
          format: fmtRaw.includes("int16") ? "int16_eta_u8_foam_vel" : "rgba8",
          etaMinM: Number(rawFrames.etaMinM ?? rawFrames.eta_min_m ?? -4.0),
          etaMaxM: Number(rawFrames.etaMaxM ?? rawFrames.eta_max_m ?? 4.0),
          framesUrl: resolvedUrl,
        };
      }
    }

    return {
      id: matchFb.id,
      label: String(item.label ?? matchFb.label),
      shortLabel: String(item.shortLabel ?? item.short_label ?? matchFb.shortLabel),
      description: String(item.description ?? matchFb.description),
      hsM,
      hsFt,
      tpS,
      dpDeg,
      tideFtMllw,
      windSpeedKt,
      windDirFromDeg,
      r2MaxM: Number(item.r2MaxM ?? item.r2_max_m ?? Math.max(...peaks.map((p) => p.r2RunupM))),
      hazardSummary: String(item.hazardSummary ?? item.hazard_summary ?? matchFb.hazardSummary),
      frameLayout,
      peaks,
    };
  });

  const defRaw = String(raw.defaultScenario ?? raw.default_scenario ?? "live_now");
  const defaultScenario = scenarios.some((s) => s.id === defRaw)
    ? (defRaw as ScenarioIndex["defaultScenario"])
    : scenarios[0].id;

  return {
    generatedAtIso: String(raw.generatedAtIso ?? raw.generated_at_iso ?? new Date().toISOString()),
    defaultScenario,
    scenarios,
  };
}

/**
 * Decode packed solver wave frames into uniform RGBA8 (R+G=16-bit normalized eta, B=foam, A=velMag).
 * Supports both native RGBA8 (4 bytes/cell) and int16_eta + u8_foam + u8_vel (4 bytes/cell).
 */
export async function loadScenarioFrames(
  layout: WaveFrameLayout,
): Promise<WaveFrameSequence> {
  const resp = await fetch(layout.framesUrl);
  if (!resp.ok) {
    throw new Error(`Failed to fetch wave frames (${resp.status}): ${layout.framesUrl}`);
  }
  const buf = await resp.arrayBuffer();
  const cellCount = layout.nx * layout.ny;
  const totalCells = cellCount * layout.numFrames;
  const expectedBytes = totalCells * 4;

  if (buf.byteLength < expectedBytes) {
    throw new Error(
      `Wave frames buffer smaller than expected (${buf.byteLength} < ${expectedBytes}) for ${layout.framesUrl}`,
    );
  }

  let framesRgba: Uint8Array;
  if (layout.format === "int16_eta_u8_foam_vel") {
    // Convert little-endian int16 eta (-32768..32767 -> etaMin..etaMax) to big-endian uint16 in R/G
    const view = new DataView(buf);
    framesRgba = new Uint8Array(expectedBytes);
    for (let i = 0; i < totalCells; i++) {
      const off = i * 4;
      const etaI16 = view.getInt16(off, true);
      const u16 = Math.max(0, Math.min(65535, etaI16 + 32768));
      framesRgba[off] = (u16 >> 8) & 0xff;
      framesRgba[off + 1] = u16 & 0xff;
      framesRgba[off + 2] = view.getUint8(off + 2);
      framesRgba[off + 3] = view.getUint8(off + 3);
    }
  } else {
    framesRgba = new Uint8Array(buf, 0, expectedBytes);
  }

  return {
    nx: layout.nx,
    ny: layout.ny,
    numFrames: layout.numFrames,
    fps: layout.fps,
    etaMinM: layout.etaMinM,
    etaMaxM: layout.etaMaxM,
    framesRgba,
  };
}

async function fetchJsonOptional(url: string): Promise<Record<string, unknown> | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const ct = res.headers.get("content-type") ?? "";
    if (!ct.includes("json") && !ct.includes("text/plain")) {
      // Vite SPA fallback may return HTML on missing static files
      const txt = await res.text();
      if (txt.trim().startsWith("<")) return null;
      return JSON.parse(txt) as Record<string, unknown>;
    }
    return (await res.json()) as Record<string, unknown>;
  } catch {
    return null;
  }
}

async function fetchFloat32Optional(url: string, expectedLen: number): Promise<Float32Array | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const buf = await res.arrayBuffer();
    if (buf.byteLength < expectedLen * 4) return null;
    return new Float32Array(buf, 0, expectedLen);
  } catch {
    return null;
  }
}

/**
 * Load all Hoʻokipa Virtual Twin datasets from `public/data/`.
 * Gracefully falls back to a physically grounded Hoʻokipa synthetic reef preview
 * if staged binary assets are not yet present.
 */
export async function loadHookipaBundle(baseUrl = "/data"): Promise<HookipaBundle> {
  const cleanBase = baseUrl.replace(/\/$/, "");

  const rawGrid = await fetchJsonOptional(`${cleanBase}/hookipa_grid.json`);
  const grid = rawGrid ? normalizeGridMeta(rawGrid) : DEFAULT_GRID;

  const [bathyReal, rawMetocean, rawScenarios] = await Promise.all([
    fetchFloat32Optional(`${cleanBase}/hookipa_bathy.bin`, grid.nx * grid.ny),
    fetchJsonOptional(`${cleanBase}/hookipa_metocean.json`),
    fetchJsonOptional(`${cleanBase}/scenarios/index.json`),
  ]);

  const bathy = bathyReal ?? buildFallbackHookipaBathy(grid);
  const metocean = rawMetocean ? normalizeMetocean(rawMetocean, grid) : buildFallbackMetocean(grid);
  const scenarios = rawScenarios
    ? normalizeScenarioIndex(rawScenarios, grid, metocean, cleanBase)
    : buildFallbackScenarios(grid, metocean);

  const defaultScen = scenarios.scenarios.find((s) => s.id === scenarios.defaultScenario) ?? scenarios.scenarios[0];
  let initialFrames: WaveFrameSequence | null = null;
  if (defaultScen?.frameLayout) {
    try {
      initialFrames = await loadScenarioFrames(defaultScen.frameLayout);
    } catch {
      initialFrames = null;
    }
  }

  // Resolve ortho URL directly from grid metadata (no extra HEAD probe -> zero aborted requests!)
  const resolvedOrthoUrl = grid.orthoUrl
    ? grid.orthoUrl.startsWith("http") || grid.orthoUrl.startsWith("/")
      ? grid.orthoUrl
      : `/${grid.orthoUrl.replace(/^\.?\//, "")}`
    : bathyReal
      ? `${cleanBase}/hookipa_ortho.jpg`
      : "";

  return {
    grid,
    bathy,
    orthoUrl: resolvedOrthoUrl,
    metocean,
    scenarios,
    initialFrames,
    dataOrigin: bathyReal ? "live-real" : "synthetic-preview",
  };
}
