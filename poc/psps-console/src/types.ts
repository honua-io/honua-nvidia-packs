export type ScenarioId = "live_maui_today" | "downslope_red_flag_48h" | "post_event_patrol";

export type ZoneId = "WM" | "UC" | "CS";

export type SpanRiskState = "normal" | "watch" | "breach" | "deenergized" | "patrol_cleared";

export type CameraPresetId =
  | "west_maui_ridge"
  | "maui_venturi"
  | "upcountry_kula"
  | "central_maalaea";

export type SectionalizingMode = "full_zone" | "surgical";

export type SwitchState = "closed" | "open";

export type PatrolMode = "ground" | "helicopter" | "drone";

export type PatrolStatus = "pending" | "in_progress" | "cleared";

export type CriticalAssetKind =
  | "substation"
  | "water_pump"
  | "hospital"
  | "shelter"
  | "fire_station";

export type RightDrawerTab = "governance" | "patrol";

export interface MauiTerrainMeta {
  readonly nx: number;
  readonly ny: number;
  /** [westLon, southLat, eastLon, northLat] in WGS84 degrees */
  readonly bbox: readonly [number, number, number, number];
  readonly minElevM: number;
  readonly maxElevM: number;
  /** Whether row y=0 in the binary file is northLat ("north_to_south") or southLat ("south_to_north") */
  readonly rowOrder: "north_to_south" | "south_to_north";
  readonly source: string;
}

export interface PspsSpan {
  readonly id: string;
  readonly circuitId: string;
  readonly zoneId: ZoneId;
  readonly name: string;
  /** Polyline vertices in WGS84 [lon, lat][] */
  readonly coords: readonly (readonly [number, number])[];
  readonly elevM: number;
  readonly poleElevFt: number;
  readonly groundElevFt: number;
  readonly slopeDeg: number;
  readonly voltageKv: number;
  readonly lengthMiles: number;
  readonly tmkCount: number;
  readonly isRidgeSpan: boolean;
  readonly upstreamSwitchId: string | null;
  readonly gustMphPole: number;
  readonly gustMphGround: number;
  readonly rhPct: number;
  readonly fuelCuring: number;
  readonly windDirFromDeg: number;
}

export interface SectionalizingSwitch {
  readonly id: string;
  readonly name: string;
  readonly circuitId: string;
  readonly zoneId: ZoneId;
  readonly lon: number;
  readonly lat: number;
  readonly elevM: number;
  readonly kind: "recloser" | "sectionalizer" | "breaker";
  readonly defaultState: SwitchState;
  readonly surgicalState: SwitchState;
  readonly isolatesSpanIds: readonly string[];
  readonly preservesTmks: number;
  readonly preservesWaterPumps: number;
  readonly note: string;
}

export interface PspsCircuit {
  readonly id: string;
  readonly name: string;
  readonly zoneId: ZoneId;
  readonly zoneName: string;
  readonly substationId: string;
  readonly voltageKv: number;
  readonly totalMiles: number;
  readonly totalTmks: number;
  readonly isDemoTopology: boolean;
  readonly focusLon: number;
  readonly focusLat: number;
}

export interface CriticalAsset {
  readonly id: string;
  readonly name: string;
  readonly kind: CriticalAssetKind;
  readonly zoneId: ZoneId;
  readonly circuitId: string;
  readonly spanId: string | null;
  readonly lon: number;
  readonly lat: number;
  readonly elevM: number;
  readonly backupPowerHrs: number;
  readonly protectedBySurgical: boolean;
  readonly detail: string;
}

export interface Wind3DGrid {
  readonly nx: number;
  readonly ny: number;
  readonly bbox: readonly [number, number, number, number];
  readonly levelsAglM: readonly number[];
  /** Flattened [level * ny * nx + y * nx + x] eastward wind component (mph) */
  readonly uMph: Float32Array;
  /** Flattened [level * ny * nx + y * nx + x] northward wind component (mph) */
  readonly vMph: Float32Array;
  /** Flattened [level * ny * nx + y * nx + x] wind speed magnitude (mph) */
  readonly speedMph: Float32Array;
}

export interface HourlyForecastStep {
  readonly hourOffset: number;
  readonly isoTime: string;
  readonly label: string;
  readonly windScale: number;
  readonly rhDelta: number;
  readonly maxRidgeGustMph: number;
  readonly coastalGustMph: number;
  readonly minRhPct: number;
  readonly fuelCuring: number;
  readonly phase: "Normal" | "PSPS Watch" | "Active Breach" | "Subsiding / Patrol";
}

export interface PatrolSegment {
  readonly id: string;
  readonly circuitId: string;
  readonly zoneId: ZoneId;
  readonly label: string;
  readonly mode: PatrolMode;
  readonly miles: number;
  readonly status: PatrolStatus;
  readonly maxWindMph: number;
  readonly crewUnit: string;
  readonly spanIds: readonly string[];
}

export interface PoleVsGroundCallout {
  readonly id: string;
  readonly title: string;
  readonly zoneId: ZoneId;
  readonly ridgeLon: number;
  readonly ridgeLat: number;
  readonly ridgeElevFt: number;
  readonly ridgeGustMph: number;
  readonly coastalName: string;
  readonly coastalElevFt: number;
  readonly coastalGustMph: number;
  readonly speedupMph: number;
}

export interface McpToolTraceStep {
  readonly tool: string;
  readonly status: "completed" | "awaiting_approval" | "approved";
  readonly durationMs: number;
  readonly summary: string;
}

export interface PucComplianceReceipt {
  readonly docket: string;
  readonly orderRef: string;
  readonly receiptId: string;
  readonly generatedAtUtc: string;
  readonly scenarioId: ScenarioId;
  readonly sectionalizingMode: SectionalizingMode;
  readonly approvalStatus: "awaiting_approval" | "approved";
  readonly approvedBy: string | null;
  readonly approvedAtUtc: string | null;
  readonly sha256Digest: string;
  readonly thresholds: {
    readonly windGustMphMin: number;
    readonly rhPctMax: number;
    readonly fuelCuringMin: number;
    readonly reenergizeWindMphMax: number;
  };
  readonly observedPeak: {
    readonly ridgePoleGustMph: number;
    readonly coastalGroundGustMph: number;
    readonly poleVsGroundDeltaMph: number;
    readonly minRhPct: number;
    readonly maxFuelCuring: number;
    readonly concurrentCriteriaMet: boolean;
  };
  readonly impactComparison: {
    readonly fullZoneTmks: number;
    readonly surgicalTmks: number;
    readonly activeTmks: number;
    readonly savedTmks: number;
    readonly savedPct: number;
    readonly waterPumpsOnline: number;
    readonly waterPumpsTotal: number;
    readonly openSwitchIds: readonly string[];
  };
  readonly provenance: {
    readonly wrfModelRun: string;
    readonly earth2EnsembleDigest: string;
    readonly sentinel2StacIds: readonly string[];
    readonly demSource: string;
    readonly tmkSource: string;
    readonly gridTopologyNote: string;
  };
}

export interface PspsScenarioData {
  readonly id: ScenarioId;
  readonly name: string;
  readonly shortName: string;
  readonly subtitle: string;
  readonly timestampUtc: string;
  readonly defaultHourIndex: number;
  readonly defaultMode: SectionalizingMode;
  readonly defaultTab: RightDrawerTab;
  readonly spans: readonly PspsSpan[];
  readonly switches: readonly SectionalizingSwitch[];
  readonly circuits: readonly PspsCircuit[];
  readonly criticalAssets: readonly CriticalAsset[];
  readonly timeline: readonly HourlyForecastStep[];
  readonly patrolSegments: readonly PatrolSegment[];
  readonly wind3d: Wind3DGrid;
  readonly mcpTrace: readonly McpToolTraceStep[];
  readonly provenance: PucComplianceReceipt["provenance"];
}

export interface PspsBundle {
  readonly terrainMeta: MauiTerrainMeta;
  readonly terrainElevM: Float32Array;
  readonly orthoUrl: string;
  readonly scenarios: Record<ScenarioId, PspsScenarioData>;
  readonly defaultScenario: ScenarioId;
  readonly dataOrigin: "exported_real" | "embedded_fallback";
}

export interface EvaluatedSpan extends PspsSpan {
  readonly liveGustMphPole: number;
  readonly liveGustMphGround: number;
  readonly liveRhPct: number;
  readonly liveFuelCuring: number;
  readonly state: SpanRiskState;
  readonly criteriaMetCount: number;
  readonly deenergizedBySwitchId: string | null;
}

export interface EvaluatedCircuit extends PspsCircuit {
  readonly state: SpanRiskState;
  readonly maxRidgeGustMph: number;
  readonly coastalGustMph: number;
  readonly minRhPct: number;
  readonly maxFuelCuring: number;
  readonly breachedSpanCount: number;
  readonly deenergizedSpanCount: number;
  readonly impactedTmks: number;
}

export interface EvaluatedAsset extends CriticalAsset {
  readonly energized: boolean;
}

export interface ImpactSummary {
  readonly activeTmks: number;
  readonly fullZoneTmks: number;
  readonly surgicalTmks: number;
  readonly savedTmks: number;
  readonly savedPct: number;
  readonly activeWaterPumpsOffline: number;
  readonly activeWaterPumpsOnline: number;
  readonly fullZoneWaterPumpsOffline: number;
  readonly surgicalWaterPumpsOffline: number;
  readonly waterPumpsPreserved: number;
  readonly totalWaterPumps: number;
  readonly activeHospitalsOffline: number;
  readonly deenergizedMiles: number;
  readonly fullZoneMiles: number;
  readonly patrolMilesSaved: number;
  readonly breachedSpanCount: number;
  readonly watchSpanCount: number;
  readonly deenergizedSpanCount: number;
  readonly patrolClearedSpanCount: number;
  readonly peakRidgeGustMph: number;
  readonly coastalGroundGustMph: number;
  readonly minRhPct: number;
  readonly maxFuelCuring: number;
  readonly concurrentBreachActive: boolean;
}

export interface PatrolGateState {
  readonly segments: readonly PatrolSegment[];
  readonly totalMiles: number;
  readonly clearedMiles: number;
  readonly remainingMiles: number;
  readonly pctCleared: number;
  readonly allPatrolled: boolean;
  readonly currentMaxGustMph: number;
  readonly windSafe: boolean;
  readonly canReenergize: boolean;
  readonly lockReasons: readonly string[];
  readonly reenergizeAuthorized: boolean;
  readonly authorizedAtUtc: string | null;
}

export interface EvaluatedPspsSnapshot {
  readonly scenario: PspsScenarioData;
  readonly hourStep: HourlyForecastStep;
  readonly spans: readonly EvaluatedSpan[];
  readonly circuits: readonly EvaluatedCircuit[];
  readonly assets: readonly EvaluatedAsset[];
  readonly switchStates: Record<string, SwitchState>;
  readonly impact: ImpactSummary;
  readonly callouts: readonly PoleVsGroundCallout[];
  readonly patrol: PatrolGateState;
  readonly receipt: PucComplianceReceipt;
}

export interface CameraGeoView {
  readonly lon: number;
  readonly lat: number;
  readonly height: number;
  readonly headingDeg: number;
  readonly pitchDeg: number;
}

export interface LayerVisibilityState {
  readonly wind3d: boolean;
  readonly fuelOverlay: boolean;
  readonly criticalAssets: boolean;
  readonly poleCallouts: boolean;
  readonly reliefExaggeration: boolean;
}

export interface PspsAppState {
  readonly scenarioId: ScenarioId;
  readonly hourIndex: number;
  readonly playingTimeline: boolean;
  readonly sectionalizingMode: SectionalizingMode;
  readonly activePreset: CameraPresetId | null;
  readonly selectedCircuitId: string | null;
  readonly selectedSwitchId: string | null;
  readonly layers: LayerVisibilityState;
  readonly rightTab: RightDrawerTab;
  readonly leftDrawerCollapsed: boolean;
  readonly rightDrawerCollapsed: boolean;
  readonly proposalApproved: boolean;
  readonly approvedAtUtc: string | null;
  readonly reenergizeAuthorized: boolean;
  readonly reenergizeAuthorizedAtUtc: string | null;
  readonly snapshot: EvaluatedPspsSnapshot;
}
