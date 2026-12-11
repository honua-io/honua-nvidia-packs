import "maplibre-gl/dist/maplibre-gl.css";
import "./styles.css";

import {
  buildSwitchStatesForMode,
  evaluatePspsSnapshot,
  loadPspsBundle,
} from "./data";
import { mountPspsHud } from "./hud";
import { mountMauiMinimap } from "./map2d";
import { createMauiPspsScene3D } from "./scene3d";
import type {
  CameraPresetId,
  LayerVisibilityState,
  PatrolStatus,
  PspsAppState,
  RightDrawerTab,
  ScenarioId,
  SectionalizingMode,
  SwitchState,
} from "./types";

async function bootstrap(): Promise<void> {
  const cesiumEl = document.getElementById("cesium-container");
  const hudEl = document.getElementById("hud-root");
  const minimapEl = document.getElementById("minimap-root");
  if (!cesiumEl || !hudEl || !minimapEl) {
    throw new Error("Missing required PSPS console mount nodes");
  }

  const bundle = await loadPspsBundle();

  // Support optional ?scenario= query param while defaulting to Red-Flag showcase
  const params = new URLSearchParams(window.location.search);
  const requestedScenario = params.get("scenario");
  const initialScenarioId: ScenarioId =
    requestedScenario === "live_maui_today" ||
    requestedScenario === "downslope_red_flag_48h" ||
    requestedScenario === "post_event_patrol"
      ? requestedScenario
      : bundle.defaultScenario;

  let scenarioId: ScenarioId = initialScenarioId;
  let scenario = bundle.scenarios[scenarioId];
  let hourIndex = scenario.defaultHourIndex;
  let playingTimeline = false;
  let sectionalizingMode: SectionalizingMode = scenario.defaultMode;
  let switchStates: Record<string, SwitchState> = buildSwitchStatesForMode(
    scenario,
    sectionalizingMode,
  );
  let patrolOverrides: Record<string, PatrolStatus> = {};
  let activePreset: CameraPresetId | null = "west_maui_ridge";
  let selectedCircuitId: string | null = null;
  let selectedSwitchId: string | null = null;
  let rightTab: RightDrawerTab = scenario.defaultTab;
  let leftDrawerCollapsed = false;
  let rightDrawerCollapsed = false;
  let proposalApproved = false;
  let approvedAtUtc: string | null = null;
  let reenergizeAuthorized = false;
  let reenergizeAuthorizedAtUtc: string | null = null;

  let layers: LayerVisibilityState = {
    wind3d: true,
    fuelOverlay: false,
    criticalAssets: true,
    poleCallouts: true,
    reliefExaggeration: true,
  };

  const computeState = (): PspsAppState => {
    const snapshot = evaluatePspsSnapshot({
      scenario,
      hourIndex,
      sectionalizingMode,
      switchStates,
      patrolOverrides,
      proposalApproved,
      approvedAtUtc,
      reenergizeAuthorized,
      reenergizeAuthorizedAtUtc,
    });
    return {
      scenarioId,
      hourIndex,
      playingTimeline,
      sectionalizingMode,
      activePreset,
      selectedCircuitId,
      selectedSwitchId,
      layers,
      rightTab,
      leftDrawerCollapsed,
      rightDrawerCollapsed,
      proposalApproved,
      approvedAtUtc,
      reenergizeAuthorized,
      reenergizeAuthorizedAtUtc,
      snapshot,
    };
  };

  let appState = computeState();

  const scene3d = createMauiPspsScene3D(cesiumEl, bundle, appState.snapshot, layers);
  const minimap = mountMauiMinimap(minimapEl, scene3d, bundle, appState.snapshot);

  const syncAll = (): void => {
    appState = computeState();
    const appRoot = document.getElementById("app");
    if (appRoot) {
      appRoot.dataset.scenario = appState.scenarioId;
      appRoot.dataset.breach = String(appState.snapshot.impact.concurrentBreachActive);
    }
    scene3d.syncSnapshot(
      appState.snapshot,
      appState.layers,
      appState.selectedCircuitId,
      appState.selectedSwitchId,
      appState.activePreset,
    );
    minimap.updateSnapshot(appState.snapshot);
    hud.render(appState);
  };

  let playbackTimer: number | null = null;
  const stopPlayback = (): void => {
    if (playbackTimer !== null) {
      window.clearInterval(playbackTimer);
      playbackTimer = null;
    }
    playingTimeline = false;
  };

  const startPlayback = (): void => {
    stopPlayback();
    playingTimeline = true;
    playbackTimer = window.setInterval(() => {
      hourIndex = (hourIndex + 1) % scenario.timeline.length;
      syncAll();
    }, 650);
  };

  const toggleSwitch = (switchId: string): void => {
    const curr = switchStates[switchId] ?? "closed";
    switchStates = {
      ...switchStates,
      [switchId]: curr === "open" ? "closed" : "open",
    };
    selectedSwitchId = switchId;
    // Manual switch toggling always operates in surgical mode so individual isolations are visible
    if (sectionalizingMode === "full_zone") {
      sectionalizingMode = "surgical";
    }
    proposalApproved = false;
    approvedAtUtc = null;
    syncAll();
  };

  const hud = mountPspsHud(hudEl, {
    onSelectScenario(nextId) {
      if (nextId === scenarioId) return;
      stopPlayback();
      scenarioId = nextId;
      scenario = bundle.scenarios[scenarioId];
      hourIndex = scenario.defaultHourIndex;
      sectionalizingMode = scenario.defaultMode;
      switchStates = buildSwitchStatesForMode(scenario, sectionalizingMode);
      patrolOverrides = {};
      rightTab = scenario.defaultTab;
      selectedCircuitId = null;
      selectedSwitchId = null;
      proposalApproved = false;
      approvedAtUtc = null;
      reenergizeAuthorized = false;
      reenergizeAuthorizedAtUtc = null;
      syncAll();
    },
    onSelectCameraPreset(preset) {
      activePreset = preset;
      scene3d.flyToPreset(preset, false);
      syncAll();
    },
    onSelectSectionalizingMode(mode) {
      sectionalizingMode = mode;
      switchStates = buildSwitchStatesForMode(scenario, mode);
      proposalApproved = false;
      approvedAtUtc = null;
      syncAll();
    },
    onToggleLayer(layerKey) {
      layers = { ...layers, [layerKey]: !layers[layerKey] };
      syncAll();
    },
    onSelectCircuit(circuitId) {
      selectedCircuitId = selectedCircuitId === circuitId ? null : circuitId;
      const circuit = scenario.circuits.find((c) => c.id === circuitId);
      if (circuit && selectedCircuitId) {
        activePreset = null;
        scene3d.flyToLonLat(circuit.focusLon, circuit.focusLat, 5600);
      }
      syncAll();
    },
    onToggleSwitch(switchId) {
      toggleSwitch(switchId);
    },
    onSetHourIndex(idx) {
      stopPlayback();
      hourIndex = Math.max(0, Math.min(scenario.timeline.length - 1, idx));
      syncAll();
    },
    onTogglePlayTimeline() {
      if (playingTimeline) {
        stopPlayback();
      } else {
        startPlayback();
      }
      syncAll();
    },
    onSelectRightTab(tab) {
      rightTab = tab;
      rightDrawerCollapsed = false;
      syncAll();
    },
    onToggleLeftDrawer() {
      leftDrawerCollapsed = !leftDrawerCollapsed;
      syncAll();
    },
    onToggleRightDrawer() {
      rightDrawerCollapsed = !rightDrawerCollapsed;
      syncAll();
    },
    onApproveProposal() {
      proposalApproved = true;
      approvedAtUtc = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
      syncAll();
    },
    onTogglePatrolSegment(segmentId) {
      const seg = appState.snapshot.patrol.segments.find((s) => s.id === segmentId);
      if (!seg) return;
      const nextStatus: PatrolStatus = seg.status === "cleared" ? "pending" : "cleared";
      patrolOverrides = { ...patrolOverrides, [segmentId]: nextStatus };
      if (nextStatus !== "cleared") {
        reenergizeAuthorized = false;
        reenergizeAuthorizedAtUtc = null;
      }
      syncAll();
    },
    onClearAllPatrols() {
      const next: Record<string, PatrolStatus> = { ...patrolOverrides };
      for (const seg of appState.snapshot.patrol.segments) {
        next[seg.id] = "cleared";
      }
      patrolOverrides = next;
      syncAll();
    },
    onAuthorizeReenergize() {
      if (!appState.snapshot.patrol.canReenergize) return;
      reenergizeAuthorized = true;
      reenergizeAuthorizedAtUtc = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
      // Close all switches on authorized re-energization
      const closedAll: Record<string, SwitchState> = {};
      for (const sw of scenario.switches) closedAll[sw.id] = "closed";
      switchStates = closedAll;
      syncAll();
    },
  });

  // Bind 3D entity picking: clicking any 3D switch toggles Open/Closed live!
  scene3d.onEntityPick((payload) => {
    if (payload.kind === "switch") {
      toggleSwitch(payload.id);
    } else if (payload.circuitId) {
      selectedCircuitId = payload.circuitId;
      syncAll();
    }
  });

  // Initial render
  syncAll();

  window.addEventListener("beforeunload", () => {
    stopPlayback();
    hud.dispose();
    minimap.dispose();
    scene3d.dispose();
  });
}

void bootstrap();
