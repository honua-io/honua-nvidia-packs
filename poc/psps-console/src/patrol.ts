import type { PatrolGateState, PatrolMode, PatrolSegment } from "./types";

function modeIconSvg(mode: PatrolMode): string {
  if (mode === "helicopter") {
    return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 3.5h12M8 3.5v3M4.5 9.5a3 3 0 0 1 3-3h3.2a2.8 2.8 0 0 1 2.8 2.8v.7a1.5 1.5 0 0 1-1.5 1.5H6a1.5 1.5 0 0 1-1.5-1.5v-.5ZM2.5 8.5l2 1.2M4.5 13h8.5"/></svg>`;
  }
  if (mode === "drone") {
    return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="3.5" cy="4.5" r="1.8"/><circle cx="12.5" cy="4.5" r="1.8"/><circle cx="3.5" cy="11.5" r="1.8"/><circle cx="12.5" cy="11.5" r="1.8"/><path d="M5 5.8 11 10.2M11 5.8 5 10.2"/></svg>`;
  }
  return `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="5" width="8.5" height="6" rx="1.2"/><path d="M10.5 7h2.4l1.1 1.6V11h-3.5"/><circle cx="4.5" cy="12" r="1.3"/><circle cx="12" cy="12" r="1.3"/></svg>`;
}

function lockIconSvg(unlocked: boolean): string {
  if (unlocked) {
    return `<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="7" width="10" height="7" rx="1.5"/><path d="M5.5 7V4.8a2.5 2.5 0 0 1 4.9-.7"/></svg>`;
  }
  return `<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="7" width="10" height="7" rx="1.5"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2"/></svg>`;
}

function checkIconSvg(): string {
  return `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.2 8.4 6.5 11.7 12.8 4.8"/></svg>`;
}

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderSegmentRow(seg: PatrolSegment): string {
  const isCleared = seg.status === "cleared";
  const statusLabel =
    seg.status === "cleared" ? "Cleared" : seg.status === "in_progress" ? "Patrolling" : "Pending";
  const statusClass =
    seg.status === "cleared"
      ? "is-cleared"
      : seg.status === "in_progress"
        ? "is-progress"
        : "is-pending";
  const modeLabel =
    seg.mode === "helicopter" ? "Heli" : seg.mode === "drone" ? "UAS" : "Ground";

  return `
    <label class="psps-patrol-row ${statusClass}" data-patrol-id="${escapeHtml(seg.id)}">
      <input
        type="checkbox"
        class="psps-patrol-checkbox"
        data-patrol-toggle="${escapeHtml(seg.id)}"
        ${isCleared ? "checked" : ""}
        aria-label="Mark ${escapeHtml(seg.label)} patrol cleared"
      />
      <span class="psps-patrol-check-ui" aria-hidden="true">${isCleared ? checkIconSvg() : ""}</span>
      <span class="psps-patrol-main">
        <span class="psps-patrol-title-line">
          <span class="psps-patrol-circuit">${escapeHtml(seg.circuitId)}</span>
          <span class="psps-patrol-name">${escapeHtml(seg.label)}</span>
        </span>
        <span class="psps-patrol-meta">
          <span class="psps-patrol-mode">${modeIconSvg(seg.mode)} ${modeLabel}</span>
          <span>${seg.miles.toFixed(1)} mi</span>
          <span>${seg.maxWindMph} mph</span>
          <span class="psps-patrol-status-tag ${statusClass}">${statusLabel}</span>
        </span>
      </span>
    </label>
  `;
}

export function renderPatrolTabHtml(patrol: PatrolGateState): string {
  const windPillClass = patrol.windSafe ? "is-ok" : "is-breach";
  const patrolPillClass = patrol.allPatrolled ? "is-ok" : "is-warn";

  const authBtnLabel = patrol.reenergizeAuthorized
    ? "Re-Energization Authorized"
    : patrol.canReenergize
      ? "Authorize Safe Re-Energization"
      : "Authorize Re-Energization (Locked)";

  const lockBanner = patrol.reenergizeAuthorized
    ? `<div class="psps-gate-banner is-authorized" role="status">
         ${checkIconSvg()}
         <div>
           <strong>Re-Energization Cleared & Logged</strong>
           <span>Signed ${escapeHtml(patrol.authorizedAtUtc ?? "now")} · PUC Docket 2025-0156</span>
         </div>
       </div>`
    : patrol.canReenergize
      ? `<div class="psps-gate-banner is-ready" role="status">
           ${lockIconSvg(true)}
           <div>
             <strong>All Safety Gates Satisfied</strong>
             <span>100% circuit miles patrolled &amp; ridge gusts ${patrol.currentMaxGustMph} mph (&lt; 35 mph limit).</span>
           </div>
         </div>`
      : `<div class="psps-gate-banner is-locked" role="status">
           ${lockIconSvg(false)}
           <div>
             <strong>Re-Energization Gate Strictly Locked</strong>
             <span>${escapeHtml(patrol.lockReasons.join(" · "))}</span>
           </div>
         </div>`;

  return `
    <div class="psps-patrol-panel">
      <div class="psps-patrol-summary">
        <div class="psps-patrol-progress-head">
          <span>Physical Circuit Patrol</span>
          <strong class="psps-mono">${patrol.clearedMiles.toFixed(1)} / ${patrol.totalMiles.toFixed(1)} mi (${patrol.pctCleared}%)</strong>
        </div>
        <div class="psps-progress-track" role="progressbar" aria-valuenow="${patrol.pctCleared}" aria-valuemin="0" aria-valuemax="100">
          <div class="psps-progress-fill ${patrol.allPatrolled ? "is-complete" : ""}" style="width: ${patrol.pctCleared}%"></div>
        </div>
        <div class="psps-patrol-gates">
          <span class="psps-gate-chip ${patrolPillClass}">
            ${patrol.allPatrolled ? "100% Patrolled" : `${patrol.remainingMiles.toFixed(1)} mi Remaining`}
          </span>
          <span class="psps-gate-chip ${windPillClass}">
            Max Wind ${patrol.currentMaxGustMph} mph ${patrol.windSafe ? "< 35" : "≥ 35"}
          </span>
        </div>
      </div>

      ${lockBanner}

      <div class="psps-patrol-actions">
        <button
          type="button"
          class="psps-primary-btn ${patrol.reenergizeAuthorized ? "is-authorized" : patrol.canReenergize ? "is-unlocked" : "is-locked"}"
          data-action="authorize-reenergize"
          ${!patrol.canReenergize || patrol.reenergizeAuthorized ? "disabled" : ""}
        >
          ${lockIconSvg(patrol.canReenergize || patrol.reenergizeAuthorized)}
          <span>${authBtnLabel}</span>
        </button>
      </div>

      <div class="psps-block-head">
        <span>Inspection Checklist (${patrol.segments.filter((s) => s.status !== "cleared").length} open)</span>
        ${
          !patrol.allPatrolled
            ? `<button type="button" class="psps-mini-btn" data-action="clear-all-patrols">Clear Remaining</button>`
            : `<span class="psps-pill-subtle">All Clear</span>`
        }
      </div>

      <div class="psps-patrol-list" role="group" aria-label="Circuit patrol inspection segments">
        ${[...patrol.segments]
          .sort((a, b) => (a.status === "cleared" ? 1 : 0) - (b.status === "cleared" ? 1 : 0))
          .map(renderSegmentRow)
          .join("")}
      </div>
    </div>
  `;
}
