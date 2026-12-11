import type { DashboardBundle } from "./types.js";

/** Real WGS84 Lahaina fallback bundle used when `/data/lahaina_dashboard.json` has not been generated yet. */
const FALLBACK_BUNDLE: DashboardBundle = {
  sourceLabel: "Illustrative Lahaina Fixture",
  provenance: {
    processId: "nvidia.geonemo.wildfire_burn_impact",
    jobId: "aws-batch-gpu-4821",
    attemptId: "1",
    compute: {
      device: "nvidia-geonemo-clay-fp16 @ cuda:0 (NVIDIA L4)",
      uid: 1001,
      imdsDisabled: true,
    },
    model: {
      id: "clay-v1.5-sentinel2",
      weightsSha256: "9f4a22c8b0e17d5e41c2f7a0b3e8d9103f55b4e2a1d88c4b0e92b1d7c3f8c21e",
    },
    summary: {
      burned_acres: 2170.0,
      burn_scar_polygons: 14,
      impacted_parcels: 10,
      sliver_flagged_parcels: 2,
      impacted_buildings: 28,
      likely_destroyed_buildings: 19,
      clay_only_wui_catches: 6,
      confidence_threshold: 0.7,
    },
    artifacts: {
      "burn_scars.parquet": { sizeBytes: 421800, sha256: "4e9b2189c01d8f3ab45e9876d3f1a87d" },
      "impacted_parcels.parquet": { sizeBytes: 1843200, sha256: "91c4e27a8b09d44e12f8a3c65e77f201" },
      "impacted_buildings.parquet": { sizeBytes: 1126400, sha256: "7a02f5c199b8e1440c6a221d8b51c908" },
      "burn_severity_preview.tif": { sizeBytes: 6412800, sha256: "3d80a19c7e44f9b2011a5f4c82d6e440" },
      "trace.json": { sizeBytes: 34820, sha256: "c8e190b7a42f11d850e7f3a129c4b006" },
    },
  },
  trace: {
    totalDurationMs: 17420,
    steps: [
      {
        index: 1,
        stepId: "stac_discovery",
        name: "STAC Discovery & AOI Window Read",
        durationMs: 1210,
        status: "ok",
        details: {
          pre_stac_id: "S2A_4QGJ_20230803_0_L2A",
          post_stac_id: "S2A_4QGJ_20230813_0_L2A",
          crs: "EPSG:32604",
        },
        warnings: [],
      },
      {
        index: 2,
        stepId: "scl_mask",
        name: "SCL Cloud & Water Mask",
        durationMs: 820,
        status: "ok",
        details: { cloud_pct: 6.74, valid_pixel_pct: 91.8 },
        warnings: [],
      },
      {
        index: 3,
        stepId: "clay_dnbr_inference",
        name: "GeoNeMo Clay GPU Inference & dNBR Fusion",
        durationMs: 11430,
        status: "ok",
        details: { backend: "nvidia-geonemo-clay-fp16", tile_count: 4, peak_vram_mb: 7420 },
        warnings: ["TILE #07: 16.4% masked cloud/water edge"],
      },
      {
        index: 4,
        stepId: "polygonize_scars",
        name: "Burn Severity Polygonization & Preview COG",
        durationMs: 1860,
        status: "ok",
        details: { burn_scar_polygons: 14, high_polygons: 6, moderate_polygons: 8 },
        warnings: [],
      },
      {
        index: 5,
        stepId: "parcel_building_join",
        name: "PostGIS RLS TMK Parcel & Building Join",
        durationMs: 2100,
        status: "ok",
        details: { parcels_evaluated: 10, sliver_flagged_parcels: 2, buildings_evaluated: 28 },
        warnings: ["2 TMK parcel(s) flagged with <10% / <5m sliver_edge_flag for review."],
      },
    ],
  },
  burn_scars: {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: { severity_class: "moderate", fused_impact_score: 0.72 },
        geometry: {
          type: "Polygon",
          coordinates: [
            [
              [-156.6875, 20.8965],
              [-156.666, 20.896],
              [-156.656, 20.883],
              [-156.662, 20.865],
              [-156.678, 20.8635],
              [-156.6865, 20.878],
              [-156.6875, 20.8965],
            ],
          ],
        },
      },
      {
        type: "Feature",
        properties: { severity_class: "high", fused_impact_score: 0.89 },
        geometry: {
          type: "Polygon",
          coordinates: [
            [
              [-156.6835, 20.889],
              [-156.6685, 20.888],
              [-156.6635, 20.877],
              [-156.6695, 20.869],
              [-156.6815, 20.871],
              [-156.6845, 20.881],
              [-156.6835, 20.889],
            ],
          ],
        },
      },
    ],
  },
  impacted_parcels: {
    type: "FeatureCollection",
    features: [
      makeParcel("2-4-6-008:012", "Front St Historic Core", -156.6815, 20.8765, 0.0036, 0.0028, 0.42, 94, 3, 3, "high", 0.93, 0.76, 0.89, 1.2, false),
      makeParcel("2-4-6-008:019", "Front St Waterfront", -156.6802, 20.8732, 0.0038, 0.0029, 0.58, 97, 4, 4, "high", 0.95, 0.84, 0.92, 0.8, false),
      makeParcel("2-4-6-009:004", "Lahaina Banyan / Harbor", -156.6762, 20.8738, 0.0042, 0.0031, 0.86, 88, 5, 4, "high", 0.89, 0.68, 0.83, 1.5, false),
      makeParcel("2-4-5-014:031", "Lahainaluna Mauka", -156.6712, 20.8795, 0.0044, 0.0031, 0.35, 91, 2, 2, "high", 0.91, 0.82, 0.88, 2.1, false),
      makeParcel("2-4-6-002:014", "Front St North", -156.6822, 20.8802, 0.0038, 0.0030, 0.47, 86, 3, 3, "high", 0.88, 0.64, 0.81, 1.9, false),
      makeParcel("2-4-5-021:007", "Kahoma Residential", -156.6765, 20.8842, 0.0042, 0.0032, 0.49, 68, 3, 2, "moderate", 0.77, 0.59, 0.72, 3.4, false),
      makeParcel("2-4-5-033:018", "Wahikuli Terrace", -156.6838, 20.8898, 0.0042, 0.0032, 0.52, 62, 3, 1, "moderate", 0.75, 0.61, 0.71, 4.0, false),
      makeParcel("2-4-5-033:044", "Wahikuli North Edge", -156.6790, 20.8938, 0.0044, 0.0032, 0.64, 8, 2, 0, "uncertain", 0.61, 0.48, 0.57, 14.8, true),
      makeParcel("2-4-6-015:009", "Puamana Boundary", -156.6745, 20.8648, 0.0044, 0.0032, 0.71, 9, 2, 0, "uncertain", 0.64, 0.44, 0.58, 17.6, true),
      makeParcel("2-4-5-018:022", "Bypass Foothills", -156.6635, 20.8798, 0.0046, 0.0034, 0.92, 41, 1, 0, "low", 0.66, 0.55, 0.63, 5.1, false),
    ],
  },
  impacted_buildings: {
    type: "FeatureCollection",
    features: [
      makeBldg("b1", "2-4-6-008:012", -156.6805, 20.8774, "likely_destroyed", 0.93, 0.76, 0.89, false),
      makeBldg("b2", "2-4-6-008:019", -156.6790, 20.8742, "likely_destroyed", 0.95, 0.84, 0.92, false),
      makeBldg("b3", "2-4-6-009:004", -156.6745, 20.8748, "likely_destroyed", 0.89, 0.64, 0.81, true),
      makeBldg("b4", "2-4-6-002:014", -156.6808, 20.8812, "likely_destroyed", 0.88, 0.62, 0.80, true),
      makeBldg("b5", "2-4-5-021:007", -156.6748, 20.8852, "damaged", 0.77, 0.59, 0.72, false),
      makeBldg("b6", "2-4-6-015:009", -156.6728, 20.8658, "unimpacted", 0.64, 0.44, 0.58, false),
    ],
  },
};

function makeParcel(
  tmk: string,
  zone: string,
  lon: number,
  lat: number,
  w: number,
  h: number,
  acres: number,
  burnPct: number,
  bldgs: number,
  destroyed: number,
  severity: "high" | "moderate" | "low" | "uncertain",
  clay: number,
  dnbr: number,
  fused: number,
  cloud: number,
  sliver: boolean
) {
  return {
    type: "Feature" as const,
    properties: {
      tmk,
      zone,
      gis_acres: acres,
      burned_area_pct: burnPct,
      building_count: bldgs,
      likely_destroyed_count: destroyed,
      severity_class: severity,
      mean_clay_change: clay,
      mean_dnbr: dnbr,
      fused_impact_score: fused,
      cloud_pct: cloud,
      uncertainty_score: sliver ? 0.14 : 0.03,
      sliver_edge_flag: sliver,
      uncertainty_flag: sliver || cloud >= 12,
      job_id: "aws-batch-gpu-4821",
      attempt_id: "1",
      pre_stac_id: "S2A_4QGJ_20230803_0_L2A",
      post_stac_id: "S2A_4QGJ_20230813_0_L2A",
      trace_step_ref: "parcel_building_join",
    },
    geometry: {
      type: "Polygon" as const,
      coordinates: [
        [
          [lon, lat],
          [lon + w, lat],
          [lon + w, lat + h],
          [lon, lat + h],
          [lon, lat],
        ],
      ],
    },
  };
}

function makeBldg(
  id: string,
  tmk: string,
  lon: number,
  lat: number,
  cls: "likely_destroyed" | "damaged" | "unimpacted",
  clay: number,
  dnbr: number,
  fused: number,
  clayOnly: boolean
) {
  const s = 0.0009;
  return {
    type: "Feature" as const,
    properties: {
      building_id: id,
      tmk,
      impact_class: cls,
      clay_change_score: clay,
      dnbr_score: dnbr,
      fused_impact_score: fused,
      clay_only_wui_catch: clayOnly,
      cloud_pct: 1.4,
      uncertainty_flag: false,
    },
    geometry: {
      type: "Polygon" as const,
      coordinates: [
        [
          [lon, lat],
          [lon + s, lat],
          [lon + s, lat + s * 0.8],
          [lon, lat + s * 0.8],
          [lon, lat],
        ],
      ],
    },
  };
}

export async function loadDashboardBundle(): Promise<DashboardBundle> {
  try {
    const resp = await fetch("/data/lahaina_dashboard.json");
    if (resp.ok) {
      const json = (await resp.json()) as Omit<DashboardBundle, "sourceLabel">;
      if (json.impacted_parcels?.features?.length) {
        return { ...json, sourceLabel: "Live GeoNeMo POC Output" };
      }
    }
  } catch {
    // Fall back to illustrative Lahaina bundle
  }
  return FALLBACK_BUNDLE;
}
