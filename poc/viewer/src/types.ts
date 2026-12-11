import type { FeatureCollection, Geometry } from "geojson";

export interface ParcelProperties {
  tmk: string;
  zone: string;
  qpub_link?: string;
  gis_acres: number;
  burned_area_pct: number;
  building_count: number;
  likely_destroyed_count: number;
  severity_class: "high" | "moderate" | "low" | "uncertain";
  mean_clay_change: number;
  mean_dnbr: number;
  fused_impact_score: number;
  cloud_pct: number;
  uncertainty_score: number;
  sliver_edge_flag: boolean;
  uncertainty_flag: boolean;
  job_id: string;
  attempt_id: string;
  pre_stac_id: string;
  post_stac_id: string;
  trace_step_ref: string;
}

export interface BuildingProperties {
  building_id: string;
  tmk: string;
  impact_class: "likely_destroyed" | "damaged" | "unimpacted";
  clay_change_score: number;
  dnbr_score: number;
  fused_impact_score: number;
  clay_only_wui_catch: boolean;
  cloud_pct: number;
  uncertainty_flag: boolean;
}

export interface TraceStep {
  index: number;
  stepId: string;
  name: string;
  durationMs: number;
  status: string;
  details: Record<string, unknown>;
  warnings: string[];
}

export interface DashboardBundle {
  sourceLabel: string;
  provenance: {
    processId: string;
    jobId: string;
    attemptId: string;
    compute: { device: string; uid: number; imdsDisabled: boolean };
    model: { id: string; weightsSha256: string };
    summary: {
      burned_acres: number;
      burn_scar_polygons: number;
      impacted_parcels: number;
      sliver_flagged_parcels: number;
      impacted_buildings: number;
      likely_destroyed_buildings: number;
      clay_only_wui_catches: number;
      confidence_threshold: number;
    };
    artifacts: Record<string, { sizeBytes: number; sha256: string }>;
  };
  trace: {
    steps: TraceStep[];
    totalDurationMs: number;
  };
  image_overlays?: {
    pre_fire_rgb?: { url: string; coordinates: [[number, number], [number, number], [number, number], [number, number]] };
    post_fire_rgb?: { url: string; coordinates: [[number, number], [number, number], [number, number], [number, number]] };
  };
  burn_scars: FeatureCollection<Geometry, Record<string, unknown>>;
  impacted_parcels: FeatureCollection<Geometry, ParcelProperties>;
  impacted_buildings: FeatureCollection<Geometry, BuildingProperties>;
}
