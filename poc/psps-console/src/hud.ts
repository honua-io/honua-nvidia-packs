import { renderPatrolTabHtml } from "./patrol";
import type {
  CameraPresetId,
  EvaluatedCircuit,
  LayerVisibilityState,
  PspsAppState,
  RightDrawerTab,
  ScenarioId,
  SectionalizingMode,
} from "./types";

export interface PspsHudCallbacks {
  onSelectScenario(scenarioId: ScenarioId): void;
  onSelectCameraPreset(preset: CameraPresetId): void;
  onSelectSectionalizingMode(mode: SectionalizingMode): void;
  onToggleLayer(layer: keyof LayerVisibilityState): void;
  onSelectCircuit(circuitId: string): void;
  onToggleSwitch(switchId: string): void;
  onSetHourIndex(hourIndex: number): void;
  onTogglePlayTimeline(): void;
  onSelectRightTab(tab: RightDrawerTab): void;
  onToggleLeftDrawer(): void;
  onToggleRightDrawer(): void;
  onApproveProposal(): void;
  onTogglePatrolSegment(segmentId: string): void;
  onClearAllPatrols(): void;
  onAuthorizeReenergize(): void;
}

export interface PspsHudController {
  render(state: PspsAppState): void;
  dispose(): void;
}

const CAMERA_PRESETS: readonly { id: CameraPresetId; label: string }[] = [
  { id: "west_maui_ridge", label: "West Maui" },
  { id: "maui_venturi", label: "Venturi" },
  { id: "upcountry_kula", label: "Upcountry" },
  { id: "central_maalaea", label: "Maalaea Jet" },
];

const SCENARIO_TABS: readonly { id: ScenarioId; label: string }[] = [
  { id: "live_maui_today", label: "Live Today" },
  { id: "downslope_red_flag_48h", label: "Red-Flag 48h" },
  { id: "post_event_patrol", label: "Post-Event Patrol" },
];

function escapeHtml(s: string): string {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function brandMarkSvg(): string {
  return `<svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 2 4.5 11h5l-1 7L15.5 9h-5L11 2Z" fill="currentColor" fill-opacity="0.18"/></svg>`;
}

function chevronSvg(dir: "left" | "right"): string {
  const path = dir === "left" ? "M10 4 6 8l4 4" : "M6 4l4 4-4 4";
  return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`;
}

function playPauseSvg(playing: boolean): string {
  if (playing) {
    return `<svg width="13" height="13" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><rect x="3.5" y="3" width="3.2" height="10" rx="0.8"/><rect x="9.3" y="3" width="3.2" height="10" rx="0.8"/></svg>`;
  }
  return `<svg width="13" height="13" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M4.2 3.1a.7.7 0 0 1 1.05-.6l7.5 4.9a.7.7 0 0 1 0 1.2l-7.5 4.9a.7.7 0 0 1-1.05-.6V3.1Z"/></svg>`;
}

function shieldCheckSvg(): string {
  return `<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 1.8 2.8 4v4c0 3.2 2.2 5.4 5.2 6.3 3-.9 5.2-3.1 5.2-6.3V4L8 1.8Z"/><path d="M5.6 8.2 7.2 9.8 10.6 6.4"/></svg>`;
}

function downloadSvg(): string {
  return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2.5v7.5m0 0L5.2 7.2M8 10l2.8-2.8M2.8 12.8h10.4"/></svg>`;
}

function renderCircuitRow(c: EvaluatedCircuit, selected: boolean): string {
  const stateLabel =
    c.state === "breach"
      ? "BREACH"
      : c.state === "deenergized"
        ? "DE-ENG"
        : c.state === "patrol_cleared"
          ? "CLEAR"
          : c.state === "watch"
            ? "WATCH"
            : "NORM";
  const cleanName = c.name.replace(/^Demo Feeder\s+[A-Z0-9-]+\s*[·—-]\s*/i, "");
  return `
    <button
      type="button"
      class="psps-circuit-row ${selected ? "is-selected" : ""}"
      data-action="select-circuit"
      data-id="${escapeHtml(c.id)}"
    >
      <span class="psps-status-dot is-${c.state}" aria-hidden="true"></span>
      <span class="psps-circuit-info">
        <span class="psps-circuit-top">
          <strong class="psps-mono">${escapeHtml(c.id)}</strong>
          <span class="psps-circuit-name" title="${escapeHtml(cleanName)}">${escapeHtml(cleanName)}</span>
        </span>
        <span class="psps-circuit-sub">
          <span>${c.voltageKv}kV · ${c.totalTmks.toLocaleString()} TMKs</span>
          <span class="psps-mono">${c.maxRidgeGustMph} mph</span>
        </span>
      </span>
      <span class="psps-state-chip is-${c.state}">${stateLabel}</span>
    </button>
  `;
}

function renderGovernanceTabHtml(state: PspsAppState, showRawJson: boolean): string {
  const { snapshot, proposalApproved } = state;
  const { scenario, receipt } = snapshot;

  const traceRows = scenario.mcpTrace
    .map((step) => {
      const effectiveStatus =
        step.status === "awaiting_approval" && proposalApproved ? "approved" : step.status;
      const badge =
        effectiveStatus === "approved"
          ? "APPROVED"
          : effectiveStatus === "awaiting_approval"
            ? "PENDING"
            : `${step.durationMs}ms`;
      return `
        <div class="psps-mcp-step is-${effectiveStatus}">
          <div class="psps-mcp-step-head">
            <span class="psps-mono psps-mcp-tool">${escapeHtml(step.tool)}</span>
            <span class="psps-mcp-badge is-${effectiveStatus}">${badge}</span>
          </div>
          <div class="psps-mcp-summary">${escapeHtml(step.summary)}</div>
        </div>
      `;
    })
    .join("");

  const approveBtnLabel = proposalApproved
    ? "PUC Receipt Approved & Signed"
    : "Approve & Issue PUC Receipt";

  const receiptJson = JSON.stringify(receipt, null, 2);

  return `
    <div class="psps-gov-panel">
      <div class="psps-section-block">
        <div class="psps-block-head">
          <span>Governed Honua MCP Pipeline</span>
          <span class="psps-pill-subtle">Human-in-the-Loop</span>
        </div>
        <div class="psps-mcp-chain">${traceRows}</div>
        <button
          type="button"
          class="psps-primary-btn ${proposalApproved ? "is-authorized" : "is-action"}"
          data-action="approve-proposal"
          ${proposalApproved ? "disabled" : ""}
        >
          ${shieldCheckSvg()}
          <span>${approveBtnLabel}</span>
        </button>
      </div>

      <div class="psps-section-block">
        <div class="psps-block-head">
          <span>PUC Docket 2025-0156 Receipt</span>
          <div class="psps-inline-actions">
            <button
              type="button"
              class="psps-mini-btn"
              data-action="toggle-raw-json"
            >${showRawJson ? "Formatted" : "JSON"}</button>
            <button
              type="button"
              class="psps-mini-btn"
              data-action="download-receipt"
              title="Download puc_compliance_receipt.json"
            >${downloadSvg()}<span>JSON</span></button>
          </div>
        </div>

        ${
          showRawJson
            ? `<pre class="psps-json-pre">${escapeHtml(receiptJson)}</pre>`
            : `<div class="psps-receipt-grid">
                 <div class="psps-receipt-kv">
                   <span>Receipt ID</span>
                   <strong class="psps-mono">${escapeHtml(receipt.receiptId)}</strong>
                 </div>
                 <div class="psps-receipt-kv">
                   <span>Status</span>
                   <strong class="psps-mono ${receipt.approvalStatus === "approved" ? "is-ok-text" : "is-warn-text"}">${receipt.approvalStatus === "approved" ? "SIGNED · APPROVED" : "AWAITING SIGN-OFF"}</strong>
                 </div>
                 <div class="psps-receipt-kv">
                   <span>Pole vs. Coast</span>
                   <strong class="psps-mono">${receipt.observedPeak.ridgePoleGustMph} vs ${receipt.observedPeak.coastalGroundGustMph} mph (+${receipt.observedPeak.poleVsGroundDeltaMph})</strong>
                 </div>
                 <div class="psps-receipt-kv">
                   <span>TMK Savings</span>
                   <strong class="psps-mono is-ok-text">${receipt.impactComparison.savedTmks.toLocaleString()} saved (${receipt.impactComparison.savedPct}%)</strong>
                 </div>
                 <div class="psps-receipt-kv">
                   <span>Open Switches</span>
                   <strong class="psps-mono">${receipt.impactComparison.openSwitchIds.length > 0 ? escapeHtml(receipt.impactComparison.openSwitchIds.join(", ")) : "None (All Closed)"}</strong>
                 </div>
                 <div class="psps-receipt-kv">
                   <span>Digest</span>
                   <strong class="psps-mono psps-truncate" title="${escapeHtml(receipt.sha256Digest)}">${escapeHtml(receipt.sha256Digest.slice(0, 22))}…</strong>
                 </div>
                 <div class="psps-receipt-prov">
                   <div><strong>WRF:</strong> ${escapeHtml(receipt.provenance.wrfModelRun)}</div>
                   <div><strong>Earth-2:</strong> <span class="psps-mono">${escapeHtml(receipt.provenance.earth2EnsembleDigest.slice(0, 26))}…</span></div>
                   <div><strong>Sentinel-2:</strong> <span class="psps-mono">${escapeHtml(receipt.provenance.sentinel2StacIds.join(", "))}</span></div>
                 </div>
               </div>`
        }
      </div>
    </div>
  `;
}

export function mountPspsHud(
  container: HTMLElement,
  callbacks: PspsHudCallbacks,
): PspsHudController {
  let lastState: PspsAppState | null = null;
  let showRawJson = false;

  const triggerDownload = (): void => {
    if (!lastState) return;
    const blob = new Blob([JSON.stringify(lastState.snapshot.receipt, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "puc_compliance_receipt.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const onClick = (ev: Event): void => {
    const target = (ev.target as HTMLElement | null)?.closest<HTMLElement>("[data-action]");
    if (!target) return;
    const action = target.dataset.action;
    const id = target.dataset.id ?? "";

    switch (action) {
      case "select-scenario":
        callbacks.onSelectScenario(id as ScenarioId);
        break;
      case "select-preset":
        callbacks.onSelectCameraPreset(id as CameraPresetId);
        break;
      case "select-mode":
        callbacks.onSelectSectionalizingMode(id as SectionalizingMode);
        break;
      case "toggle-layer":
        callbacks.onToggleLayer(id as keyof LayerVisibilityState);
        break;
      case "select-circuit":
        callbacks.onSelectCircuit(id);
        break;
      case "toggle-switch":
        callbacks.onToggleSwitch(id);
        break;
      case "toggle-play":
        callbacks.onTogglePlayTimeline();
        break;
      case "select-right-tab":
        callbacks.onSelectRightTab(id as RightDrawerTab);
        break;
      case "toggle-left-drawer":
        callbacks.onToggleLeftDrawer();
        break;
      case "toggle-right-drawer":
        callbacks.onToggleRightDrawer();
        break;
      case "approve-proposal":
        callbacks.onApproveProposal();
        break;
      case "clear-all-patrols":
        callbacks.onClearAllPatrols();
        break;
      case "authorize-reenergize":
        callbacks.onAuthorizeReenergize();
        break;
      case "toggle-raw-json":
        showRawJson = !showRawJson;
        if (lastState) render(lastState);
        break;
      case "download-receipt":
        triggerDownload();
        break;
    }
  };

  const onChange = (ev: Event): void => {
    const el = ev.target as HTMLInputElement | null;
    if (!el) return;
    if (el.dataset.patrolToggle) {
      callbacks.onTogglePatrolSegment(el.dataset.patrolToggle);
    }
  };

  const onInput = (ev: Event): void => {
    const el = ev.target as HTMLInputElement | null;
    if (!el) return;
    if (el.dataset.action === "scrub-hour") {
      callbacks.onSetHourIndex(Number(el.value));
    }
  };

  container.addEventListener("click", onClick);
  container.addEventListener("change", onChange);
  container.addEventListener("input", onInput);

  const render = (state: PspsAppState): void => {
    lastState = state;
    const { snapshot, layers, sectionalizingMode, activePreset, rightTab } = state;
    const { impact, hourStep, scenario } = snapshot;

    // Preserve scroll positions of drawers across updates
    const prevLeftScroll = container.querySelector(".psps-left-body")?.scrollTop ?? 0;
    const prevRightScroll = container.querySelector(".psps-right-body")?.scrollTop ?? 0;

    const gustStatus =
      impact.peakRidgeGustMph >= 45 ? "breach" : impact.peakRidgeGustMph >= 35 ? "watch" : "normal";
    const rhStatus =
      impact.minRhPct < 45 ? "breach" : impact.minRhPct <= 50 ? "watch" : "normal";
    const fuelStatus = impact.maxFuelCuring >= 65 ? "breach" : "normal";

    // Build 48-hr timeline spark-bars showing PSPS breach intensity across the horizon
    const timelineBarsHtml = scenario.timeline
      .map((step, idx) => {
        const cls =
          step.phase === "Active Breach"
            ? "is-breach"
            : step.phase === "PSPS Watch"
              ? "is-watch"
              : step.phase === "Subsiding / Patrol"
                ? "is-patrol"
                : "is-normal";
        const hPct = Math.max(18, Math.min(100, Math.round((step.maxRidgeGustMph / 70) * 100)));
        const activeCls = idx === state.hourIndex ? "is-current" : "";
        return `<span class="psps-tbar ${cls} ${activeCls}" style="height:${hPct}%"></span>`;
      })
      .join("");

    const savingsHeadline =
      scenario.id === "live_maui_today"
        ? "All 9 Feeders Normal · Zero Shutoffs Active"
        : sectionalizingMode === "surgical"
          ? `${impact.savedTmks.toLocaleString()} TMKs Saved (${impact.savedPct}%)`
          : `Full-Zone Shutoff · ${impact.activeTmks.toLocaleString()} TMKs Offline`;

    const leftBodyHtml = `
      <div class="psps-left-body">
        <div class="psps-section-block">
          <div class="psps-block-head">
            <span>Sectionalizing Strategy</span>
            <span class="psps-pill-subtle">Demo Topology</span>
          </div>
          <div class="psps-seg-toggle" role="radiogroup" aria-label="Sectionalizing strategy">
            <button
              type="button"
              class="psps-seg-btn ${sectionalizingMode === "full_zone" ? "is-active is-danger" : ""}"
              data-action="select-mode"
              data-id="full_zone"
              aria-pressed="${sectionalizingMode === "full_zone"}"
            >Full-Zone</button>
            <button
              type="button"
              class="psps-seg-btn ${sectionalizingMode === "surgical" ? "is-active is-surgical" : ""}"
              data-action="select-mode"
              data-id="surgical"
              aria-pressed="${sectionalizingMode === "surgical"}"
            >Surgical Isolation</button>
          </div>

          <div class="psps-savings-summary ${sectionalizingMode === "surgical" ? "is-surgical" : "is-fullzone"}">
            <div class="psps-savings-headline">${escapeHtml(savingsHeadline)}</div>
            <div class="psps-stat-grid">
              <div class="psps-stat-cell">
                <span>Impacted TMKs</span>
                <strong class="psps-mono">${impact.activeTmks.toLocaleString()}</strong>
              </div>
              <div class="psps-stat-cell">
                <span>DWS Water Pumps</span>
                <strong class="psps-mono ${impact.activeWaterPumpsOffline > 1 ? "is-breach-text" : "is-ok-text"}">${impact.activeWaterPumpsOnline} / ${impact.totalWaterPumps} online</strong>
              </div>
              <div class="psps-stat-cell">
                <span>Full-Zone Baseline</span>
                <strong class="psps-mono">${impact.fullZoneTmks.toLocaleString()}</strong>
              </div>
              <div class="psps-stat-cell">
                <span>Patrol Miles Saved</span>
                <strong class="psps-mono">${impact.patrolMilesSaved.toFixed(1)} mi</strong>
              </div>
            </div>
            <div class="psps-micro-note">Click any 3D switch marker to toggle live downstream isolation.</div>
          </div>
        </div>

        <div class="psps-section-block">
          <div class="psps-block-head">
            <span>3D Scene Layers</span>
          </div>
          <div class="psps-layer-grid">
            ${(
              [
                ["wind3d", "3D Wind Streamlines"],
                ["fuelOverlay", "Fuel Curing Overlay"],
                ["criticalAssets", "Critical Assets"],
                ["poleCallouts", "Pole vs. Ground Callouts"],
                ["reliefExaggeration", "1.5× Vertical Relief"],
              ] as const
            )
              .map(
                ([key, label]) => `
                  <button
                    type="button"
                    class="psps-layer-toggle ${layers[key] ? "is-on" : ""}"
                    data-action="toggle-layer"
                    data-id="${key}"
                    aria-pressed="${layers[key]}"
                  >
                    <span class="psps-toggle-dot" aria-hidden="true"></span>
                    <span>${label}</span>
                  </button>
                `,
              )
              .join("")}
          </div>
        </div>

        <div class="psps-section-block">
          <div class="psps-block-head">
            <span>Maui Overhead Feeders</span>
            <span class="psps-mono psps-muted">${snapshot.circuits.length} circuits</span>
          </div>
          <div class="psps-circuit-list">
            ${snapshot.circuits
              .map((c) => renderCircuitRow(c, c.id === state.selectedCircuitId))
              .join("")}
          </div>
        </div>
      </div>
    `;

    const rightBodyHtml = `
      <div class="psps-right-body">
        ${
          rightTab === "governance"
            ? renderGovernanceTabHtml(state, showRawJson)
            : renderPatrolTabHtml(snapshot.patrol)
        }
      </div>
    `;

    container.innerHTML = `
      <header class="psps-topbar psps-glass" role="banner">
        <div class="psps-brand">
          <span class="psps-brand-icon">${brandMarkSvg()}</span>
          <span class="psps-brand-title">HONUA <span class="psps-brand-sep">·</span> MAUI ELECTRIC PSPS OPS</span>
        </div>

        <nav class="psps-scenario-bar" aria-label="PSPS Scenarios">
          ${SCENARIO_TABS.map(
            (sc) => `
              <button
                type="button"
                class="psps-pill-btn ${state.scenarioId === sc.id ? "is-active" : ""}"
                data-action="select-scenario"
                data-id="${sc.id}"
                aria-pressed="${state.scenarioId === sc.id}"
              >${sc.label}</button>
            `,
          ).join("")}
        </nav>

        <div class="psps-criteria-group" aria-label="HECO PUC 2025-0156 Concurrent Criteria">
          <span class="psps-crit-pill is-${gustStatus}" title="HECO Threshold: Ridge pole wind gust >= 45 mph">
            <span class="psps-crit-dot"></span>
            <span>Gust ${impact.peakRidgeGustMph} mph</span>
          </span>
          <span class="psps-crit-pill is-${rhStatus}" title="HECO Threshold: Relative Humidity < 45%">
            <span class="psps-crit-dot"></span>
            <span>RH ${impact.minRhPct}%</span>
          </span>
          <span class="psps-crit-pill is-${fuelStatus}" title="Sentinel-2 Dry-Fuel Curing Index >= 65">
            <span class="psps-crit-dot"></span>
            <span>Fuel ${impact.maxFuelCuring}</span>
          </span>
        </div>

        <div class="psps-camera-bar" role="group" aria-label="3D Camera Presets">
          ${CAMERA_PRESETS.map(
            (p) => `
              <button
                type="button"
                class="psps-cam-btn ${activePreset === p.id ? "is-active" : ""}"
                data-action="select-preset"
                data-id="${p.id}"
                aria-pressed="${activePreset === p.id}"
              >${p.label}</button>
            `,
          ).join("")}
        </div>
      </header>

      <aside class="psps-drawer psps-left-drawer psps-glass ${state.leftDrawerCollapsed ? "is-collapsed" : ""}" aria-label="Sectionalizing and Layer Controls">
        <div class="psps-drawer-header">
          <span class="psps-drawer-title">Grid Sectionalizing</span>
          <button
            type="button"
            class="psps-icon-btn"
            data-action="toggle-left-drawer"
            title="${state.leftDrawerCollapsed ? "Expand left panel" : "Collapse left panel"}"
            aria-label="${state.leftDrawerCollapsed ? "Expand left panel" : "Collapse left panel"}"
            aria-expanded="${!state.leftDrawerCollapsed}"
          >${chevronSvg(state.leftDrawerCollapsed ? "right" : "left")}</button>
        </div>
        ${state.leftDrawerCollapsed ? "" : leftBodyHtml}
      </aside>

      <aside class="psps-drawer psps-right-drawer psps-glass ${state.rightDrawerCollapsed ? "is-collapsed" : ""}" aria-label="Governance and Patrol Operations">
        <div class="psps-drawer-header">
          <div class="psps-tab-bar" role="tablist">
            <button
              type="button"
              role="tab"
              class="psps-tab-btn ${rightTab === "governance" ? "is-active" : ""}"
              data-action="select-right-tab"
              data-id="governance"
              aria-selected="${rightTab === "governance"}"
            >MCP &amp; PUC Receipt</button>
            <button
              type="button"
              role="tab"
              class="psps-tab-btn ${rightTab === "patrol" ? "is-active" : ""}"
              data-action="select-right-tab"
              data-id="patrol"
              aria-selected="${rightTab === "patrol"}"
            >Patrol Gate</button>
          </div>
          <button
            type="button"
            class="psps-icon-btn"
            data-action="toggle-right-drawer"
            title="${state.rightDrawerCollapsed ? "Expand right panel" : "Collapse right panel"}"
            aria-label="${state.rightDrawerCollapsed ? "Expand right panel" : "Collapse right panel"}"
            aria-expanded="${!state.rightDrawerCollapsed}"
          >${chevronSvg(state.rightDrawerCollapsed ? "left" : "right")}</button>
        </div>
        ${state.rightDrawerCollapsed ? "" : rightBodyHtml}
      </aside>

      <section class="psps-timeline psps-glass" aria-label="48-Hour PSPS Forecast Scrubber">
        <button
          type="button"
          class="psps-play-btn ${state.playingTimeline ? "is-playing" : ""}"
          data-action="toggle-play"
          aria-label="${state.playingTimeline ? "Pause 48-hour forecast playback" : "Play 48-hour forecast playback"}"
          title="${state.playingTimeline ? "Pause timeline" : "Play 48-hr forecast"}"
        >${playPauseSvg(state.playingTimeline)}</button>

        <div class="psps-timeline-main">
          <div class="psps-timeline-readout">
            <span class="psps-mono psps-timeline-hour">${escapeHtml(hourStep.label)}</span>
            <span class="psps-phase-tag is-${hourStep.phase === "Active Breach" ? "breach" : hourStep.phase === "PSPS Watch" ? "watch" : hourStep.phase === "Subsiding / Patrol" ? "patrol" : "normal"}">${escapeHtml(hourStep.phase)}</span>
            <span class="psps-timeline-metrics psps-mono">
              Ridge ${impact.peakRidgeGustMph} mph · Coast ${impact.coastalGroundGustMph} mph · RH ${impact.minRhPct}% · ${impact.breachedSpanCount} breach spans
            </span>
          </div>
          <div class="psps-timeline-track-wrap">
            <div class="psps-timeline-spark" aria-hidden="true">${timelineBarsHtml}</div>
            <input
              type="range"
              class="psps-timeline-slider"
              data-action="scrub-hour"
              min="0"
              max="${scenario.timeline.length - 1}"
              step="1"
              value="${state.hourIndex}"
              aria-label="Forecast hour offset"
            />
          </div>
        </div>
      </section>
    `;

    const newLeft = container.querySelector(".psps-left-body");
    if (newLeft) newLeft.scrollTop = prevLeftScroll;
    const newRight = container.querySelector(".psps-right-body");
    if (newRight) newRight.scrollTop = prevRightScroll;
  };

  return {
    render,
    dispose() {
      container.removeEventListener("click", onClick);
      container.removeEventListener("change", onChange);
      container.removeEventListener("input", onInput);
    },
  };
}
