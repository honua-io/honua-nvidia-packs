import type * as Cesium from "cesium";
import type {
  SceneStateSyncRendererPort,
  SceneStateSynchronizer,
  SceneWorkspace,
} from "@honua/sdk-js/scene-workspace";

export type AppMode = "surf" | "hazard";

export type CameraPresetId = "lookout" | "pavilions" | "point" | "lanes" | "bathymetry";

export type SunPresetId = "morning" | "midday" | "golden";

export type PeakId = "hpoko" | "lanes" | "the_point" | "middles" | "pavilions";

export type ScenarioId =
  | "live_now"
  | "winter_nw_xl"
  | "trade_nne"
  | "king_tide_hazard"
  | "interactive";

export interface LonLat {
  readonly lon: number;
  readonly lat: number;
}

export interface HookipaGridCorners {
  readonly nw: LonLat;
  readonly ne: LonLat;
  readonly se: LonLat;
  readonly sw: LonLat;
}

export interface HookipaGridMeta {
  readonly nx: number;
  readonly ny: number;
  readonly dx: number;
  readonly dy: number;
  readonly utmEpsg: number;
  readonly originLat: number;
  readonly originLon: number;
  readonly originUtmX: number;
  readonly originUtmY: number;
  readonly rotationDeg: number;
  /** Unit vector in UTM meters along +x (West -> East alongshore). */
  readonly axisXUtm: readonly [number, number];
  /** Unit vector in UTM meters along +y (North/offshore -> South/onshore). */
  readonly axisYUtm: readonly [number, number];
  /** Exact WGS84 corners of the rotated grid: nw=(0,0), ne=(nx-1,0), se=(nx-1,ny-1), sw=(0,ny-1). */
  readonly cornersWgs84: HookipaGridCorners;
  readonly minElevM: number;
  readonly maxElevM: number;
  readonly cudemUrl?: string;
  readonly cudemSha256?: string;
  readonly orthoUrl?: string;
  readonly orthoWidth?: number;
  readonly orthoHeight?: number;
}

export interface PeakSurfMetrics {
  readonly id: PeakId;
  readonly name: string;
  readonly subtitle: string;
  readonly lon: number;
  readonly lat: number;
  readonly gridX: number;
  readonly gridY: number;
  readonly faceHeightFt: number;
  readonly setMaxFt: number;
  readonly peelAngleDeg: number;
  readonly breakQualityScore: number; // 0..100
  readonly windGrooming: "glassy" | "clean-offshore" | "cross-trade" | "choppy-onshore";
  readonly sectionRisk: "low" | "moderate" | "heavy";
  readonly ripSpeedKt: number;
  readonly optimalTideNote: string;
  readonly r2RunupM: number;
  readonly overtoppingRisk: "none" | "watch" | "advisory" | "warning";
  readonly reefDepthM: number;
}

export interface WindVectorSample {
  readonly lon: number;
  readonly lat: number;
  readonly uMs: number;
  readonly vMs: number;
  readonly speedKt: number;
  readonly dirFromDeg: number;
}

export interface ForecastStep {
  readonly isoTime: string;
  readonly hoursFromNow: number;
  readonly source: "cdip-live" | "pacioos-swan" | "earth2-synoptic";
  readonly hsM: number;
  readonly hsFt: number;
  readonly tpS: number;
  readonly dpDeg: number;
  readonly tideFtMllw: number;
  readonly windSpeedKt: number;
  readonly windDirFromDeg: number;
  readonly windLabel: string;
}

export interface TideSample {
  readonly isoTime: string;
  readonly hoursFromNow: number;
  readonly heightFtMllw: number;
  readonly heightM: number;
  readonly observed: boolean;
}

export interface ProvenanceFeed {
  readonly id: string;
  readonly name: string;
  readonly sourceUrl: string;
  readonly fetchedAtIso: string;
  readonly status: "live" | "cached" | "fallback";
  readonly detail: string;
  readonly digest?: string;
}

export interface HookipaMetocean {
  readonly fetchedAtIso: string;
  readonly buoy: {
    readonly stationId: string;
    readonly stationName: string;
    readonly timestampIso: string;
    readonly hsM: number;
    readonly hsFt: number;
    readonly tpS: number;
    readonly dpDeg: number;
    readonly secondarySwell?: {
      readonly hsM: number;
      readonly tpS: number;
      readonly dpDeg: number;
    };
  };
  readonly tide: {
    readonly stationId: string;
    readonly stationName: string;
    readonly currentFtMllw: number;
    readonly currentM: number;
    readonly datumOffsetToCudemM: number;
    readonly trend: "rising" | "falling" | "high" | "low";
    readonly samples: readonly TideSample[];
  };
  readonly wind: {
    readonly model: string;
    readonly timestampIso: string;
    readonly hookipaSpeedKt: number;
    readonly hookipaDirFromDeg: number;
    readonly hookipaUMs: number;
    readonly hookipaVMs: number;
    readonly venturiNote: string;
    readonly vectors: readonly WindVectorSample[];
  };
  readonly forecast: readonly ForecastStep[];
  readonly earth2Outlook: {
    readonly model: string;
    readonly initIso: string;
    readonly horizonDays: number;
    readonly note: string;
  };
  readonly provenance: readonly ProvenanceFeed[];
}

export interface WaveFrameLayout {
  readonly numFrames: number;
  readonly nx: number;
  readonly ny: number;
  readonly fps: number;
  readonly format: "rgba8" | "int16_eta_u8_foam_vel";
  readonly etaMinM: number;
  readonly etaMaxM: number;
  readonly framesUrl: string;
}

export interface ScenarioDescriptor {
  readonly id: Exclude<ScenarioId, "interactive">;
  readonly label: string;
  readonly shortLabel: string;
  readonly description: string;
  readonly hsM: number;
  readonly hsFt: number;
  readonly tpS: number;
  readonly dpDeg: number;
  readonly tideFtMllw: number;
  readonly windSpeedKt: number;
  readonly windDirFromDeg: number;
  readonly r2MaxM: number;
  readonly hazardSummary: string;
  readonly frameLayout?: WaveFrameLayout;
  readonly peaks: readonly PeakSurfMetrics[];
}

export interface ScenarioIndex {
  readonly generatedAtIso: string;
  readonly defaultScenario: Exclude<ScenarioId, "interactive">;
  readonly scenarios: readonly ScenarioDescriptor[];
}

export interface InteractiveWaveParams {
  /** Offshore significant wave height in meters (0.4 .. 5.0). */
  hsM: number;
  /** Peak swell period in seconds (8 .. 22). */
  tpS: number;
  /** Incoming swell direction (degrees from true North, 270 .. 360 or 0 .. 70). */
  dirDeg: number;
  /** Tide offset relative to MLLW in feet (-0.8 .. +3.5). */
  tideFt: number;
  /** Local Venturi wind speed in knots (0 .. 35). */
  windKt: number;
  /** Wind direction blowing FROM in degrees from North (e.g. 65 = ENE trade). */
  windDirDeg: number;
}

export interface WaveFrameSequence {
  readonly nx: number;
  readonly ny: number;
  readonly numFrames: number;
  readonly fps: number;
  readonly etaMinM: number;
  readonly etaMaxM: number;
  /** Packed RGBA8 per cell per frame: R=etaHi, G=etaLo (16-bit normalized eta), B=foam (0..255), A=velMag (0..255). */
  readonly framesRgba: Uint8Array;
}

export interface HookipaBundle {
  readonly grid: HookipaGridMeta;
  readonly bathy: Float32Array;
  readonly orthoUrl: string;
  readonly metocean: HookipaMetocean;
  readonly scenarios: ScenarioIndex;
  readonly initialFrames: WaveFrameSequence | null;
  readonly dataOrigin: "live-real" | "synthetic-preview";
}

export interface HookipaSceneState {
  readonly mode: AppMode;
  readonly scenarioId: ScenarioId;
  readonly activePreset: CameraPresetId | null;
  readonly selectedPeak: PeakId | null;
  readonly sunPreset: SunPresetId;
  readonly bathyXray: number;
  readonly showWindRibbons: boolean;
  readonly showPeakBeacons: boolean;
  readonly playing: boolean;
  readonly playbackSpeed: number;
  readonly interactiveParams: InteractiveWaveParams;
  readonly webgpuActive: boolean;
  readonly webgpuSupported: boolean;
  readonly fpsEstimate: number;
}

export interface CameraGeoView {
  readonly lon: number;
  readonly lat: number;
  readonly height: number;
  readonly headingDeg: number;
  readonly pitchDeg: number;
}

export interface HookipaSceneController {
  readonly viewer: Cesium.Viewer;
  readonly workspace: SceneWorkspace;
  readonly synchronizer: SceneStateSynchronizer;
  readonly cesiumSyncPort: SceneStateSyncRendererPort;
  readonly grid: HookipaGridMeta;
  readonly bathy: Float32Array;
  readonly webgpuSupported: boolean;
  setMode(mode: AppMode): void;
  setScenario(scenarioId: ScenarioId): Promise<void>;
  setInteractiveParams(params: Partial<InteractiveWaveParams>): void;
  getInteractiveParams(): InteractiveWaveParams;
  setBathyXray(value: number): void;
  setShowWindRibbons(show: boolean): void;
  setShowPeakBeacons(show: boolean): void;
  setSunPreset(preset: SunPresetId): void;
  setPlaying(playing: boolean): void;
  setPlaybackSpeed(speed: number): void;
  setForecastStep(step: ForecastStep): void;
  flyToPreset(preset: CameraPresetId, durationSec?: number): void;
  flyToPeak(peakId: PeakId, durationSec?: number): void;
  selectPeak(peakId: PeakId | null): void;
  getSelectedPeak(): PeakId | null;
  getCameraGeoView(): CameraGeoView;
  getActivePeaks(): readonly PeakSurfMetrics[];
  getState(): HookipaSceneState;
  onPeakSelect(listener: (peakId: PeakId | null) => void): () => void;
  onStateChange(listener: (state: HookipaSceneState) => void): () => void;
  dispose(): void;
}
