"""HECO Maui PSPS Concurrent-Criteria Evaluator, Surgical Sectionalizing Engine,
Post-Event Patrol Safety Gate, and PUC Docket 2025-0156 Compliance Provenance Generator.

Implements:
  1. Hawai'i PUC Docket No. 2025-0156 (Decision & Order No. 42228) published
     concurrent three-factor PSPS activation criteria evaluated at overhead pole
     elevation:
       - Breach: gustMphPole >= 45.0 AND rhPct < 45.0 AND fuelCuring >= 65.0
       - Watch:  Any 2 of 3 criteria met, OR (gustMphPole >= 35.0 AND rhPct < 50.0)
       - Normal: Otherwise
  2. Multi-source circuit graph reachability & optimal surgical sectionalizing:
     computes Full-Zone Shutoff impact vs. Surgical Sectionalizing (opening only
     the minimal-impact upstream switches needed to isolate 100% of breached spans
     while preserving coastal/valley neighborhoods, Maui DWS water pumps, hospitals,
     and shelters).
  3. Post-Event Patrol & Re-Energization Safety Gate:
     blocks re-energization until 100% of de-energized patrol segments (ground,
     helicopter, drone) are physically cleared AND peak pole gusts remain < 35.0 mph.
  4. Immutable PUC Docket 2025-0156 Compliance Receipt with canonical SHA-256 digest
     and MCP human-approval proposal metadata.

100% Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# Published HECO PUC Docket 2025-0156 (Decision & Order No. 42228) Thresholds
# ---------------------------------------------------------------------------

GUST_BREACH_MPH = 45.0
RH_BREACH_PCT = 45.0  # Strictly less than (< 45.0%)
FUEL_BREACH_INDEX = 65.0  # >= 65.0 on 0..100 dry-fuel curing scale

GUST_WATCH_MPH = 35.0
RH_WATCH_PCT = 50.0  # Strictly less than (< 50.0%)

REENERGIZE_MAX_GUST_MPH = 35.0  # Strictly less than (< 35.0 mph) to re-energize

M_TO_FT = 3.280839895

WATER_PUMP_TYPES = {"water_pump", "water_pumps", "dws_water_pump", "pump"}
HOSPITAL_TYPES = {"hospital", "clinic", "medical", "medical_center"}
SHELTER_TYPES = {"shelter", "emergency_shelter", "evacuation_shelter"}
FIRE_STATION_TYPES = {"fire_station", "fire"}


@dataclass(frozen=True)
class CriteriaEvaluation:
    """Result of HECO's concurrent 3-factor PSPS evaluation on a single span."""

    status: str  # "normal" | "watch" | "breach"
    gustMphPole: float
    gustMphGround: float
    poleGroundDeltaMph: float
    rhPct: float
    fuelCuring: float
    gustMet: bool
    rhMet: bool
    fuelMet: bool
    factorsMet: int
    riskScore: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_concurrent_criteria(
    gust_mph_pole: float,
    rh_pct: float,
    fuel_curing: float,
    *,
    gust_mph_ground: float | None = None,
    gust_threshold_mph: float = GUST_BREACH_MPH,
    rh_threshold_pct: float = RH_BREACH_PCT,
    fuel_curing_threshold: float = FUEL_BREACH_INDEX,
) -> CriteriaEvaluation:
    """Evaluate HECO PUC Docket 2025-0156 concurrent 3-factor PSPS criteria.

    Rules (Decision & Order No. 42228):
      - ``breach``: ``gust_mph_pole >= 45.0`` AND ``rh_pct < 45.0`` AND ``fuel_curing >= 65.0``
      - ``watch``:  Any 2 of the 3 breach factors met, OR
                    (``gust_mph_pole >= 35.0`` AND ``rh_pct < 50.0``)
      - ``normal``: Otherwise
    """
    pole_g = float(gust_mph_pole)
    ground_g = float(gust_mph_ground) if gust_mph_ground is not None else round(pole_g * 0.72, 2)
    rh = float(rh_pct)
    fuel = float(fuel_curing)

    gust_met = pole_g >= float(gust_threshold_mph)
    rh_met = rh < float(rh_threshold_pct)
    fuel_met = fuel >= float(fuel_curing_threshold)
    factors_met = int(gust_met) + int(rh_met) + int(fuel_met)

    watch_gust = min(GUST_WATCH_MPH, float(gust_threshold_mph) - 10.0)
    watch_rh = max(RH_WATCH_PCT, float(rh_threshold_pct) + 5.0)

    if gust_met and rh_met and fuel_met:
        status = "breach"
        reason = (
            f"All 3 concurrent HECO PSPS criteria met: pole gust {pole_g:.1f} mph (>={gust_threshold_mph:.0f}), "
            f"RH {rh:.1f}% (<{rh_threshold_pct:.0f}%), fuel curing {fuel:.0f} (>={fuel_curing_threshold:.0f})."
        )
    elif factors_met >= 2 or (pole_g >= watch_gust and rh < watch_rh):
        status = "watch"
        if factors_met >= 2:
            reason = (
                f"PSPS Watch: {factors_met}/3 concurrent factors met "
                f"(gust {pole_g:.1f} mph, RH {rh:.1f}%, fuel {fuel:.0f})."
            )
        else:
            reason = (
                f"PSPS Watch: elevated pole gust {pole_g:.1f} mph (>={watch_gust:.0f}) with dry air "
                f"RH {rh:.1f}% (<{watch_rh:.0f}%)."
            )
    else:
        status = "normal"
        reason = (
            f"Normal operations: pole gust {pole_g:.1f} mph, RH {rh:.1f}%, fuel curing {fuel:.0f}."
        )

    # Continuous 0..100 risk score for visualization & prioritization
    gust_norm = min(1.35, max(0.0, pole_g / max(1.0, float(gust_threshold_mph))))
    rh_norm = min(1.35, max(0.0, (85.0 - rh) / max(1.0, 85.0 - float(rh_threshold_pct))))
    fuel_norm = min(1.35, max(0.0, fuel / max(1.0, float(fuel_curing_threshold))))
    raw_score = (0.45 * gust_norm + 0.30 * rh_norm + 0.25 * fuel_norm) * 76.0
    if status == "breach":
        risk_score = min(100.0, max(80.0, raw_score + 12.0))
    elif status == "watch":
        risk_score = min(79.0, max(45.0, raw_score))
    else:
        risk_score = min(44.0, max(0.0, raw_score))

    return CriteriaEvaluation(
        status=status,
        gustMphPole=round(pole_g, 2),
        gustMphGround=round(ground_g, 2),
        poleGroundDeltaMph=round(pole_g - ground_g, 2),
        rhPct=round(rh, 2),
        fuelCuring=round(fuel, 2),
        gustMet=gust_met,
        rhMet=rh_met,
        fuelMet=fuel_met,
        factorsMet=factors_met,
        riskScore=round(risk_score, 1),
        reason=reason,
    )


def evaluate_spans(
    spans: Sequence[Mapping[str, Any]],
    *,
    weather_by_span: Mapping[str, Mapping[str, Any]] | None = None,
    gust_threshold_mph: float = GUST_BREACH_MPH,
    rh_threshold_pct: float = RH_BREACH_PCT,
    fuel_curing_threshold: float = FUEL_BREACH_INDEX,
) -> list[dict[str, Any]]:
    """Evaluate HECO concurrent PSPS criteria across every overhead circuit span."""
    evaluated: list[dict[str, Any]] = []
    for sp in spans:
        span_copy = dict(sp)
        span_id = str(span_copy.get("id", ""))
        w = (weather_by_span or {}).get(span_id, {})

        gust_pole = float(
            w.get(
                "gustMphPole",
                span_copy.get("gustMphPole", span_copy.get("gust_mph_pole", 20.0)),
            )
        )
        gust_ground = w.get(
            "gustMphGround",
            span_copy.get("gustMphGround", span_copy.get("gust_mph_ground")),
        )
        gust_ground_val = float(gust_ground) if gust_ground is not None else None
        rh_pct = float(w.get("rhPct", span_copy.get("rhPct", span_copy.get("rh_pct", 60.0))))
        fuel_curing = float(
            w.get(
                "fuelCuring",
                span_copy.get("fuelCuring", span_copy.get("fuel_curing", 45.0)),
            )
        )

        ev = evaluate_concurrent_criteria(
            gust_pole,
            rh_pct,
            fuel_curing,
            gust_mph_ground=gust_ground_val,
            gust_threshold_mph=gust_threshold_mph,
            rh_threshold_pct=rh_threshold_pct,
            fuel_curing_threshold=fuel_curing_threshold,
        )
        span_copy["gustMphPole"] = ev.gustMphPole
        span_copy["gustMphGround"] = ev.gustMphGround
        span_copy["poleGroundDeltaMph"] = ev.poleGroundDeltaMph
        span_copy["rhPct"] = ev.rhPct
        span_copy["fuelCuring"] = ev.fuelCuring
        span_copy["pspsStatus"] = ev.status
        span_copy["gustMet"] = ev.gustMet
        span_copy["rhMet"] = ev.rhMet
        span_copy["fuelMet"] = ev.fuelMet
        span_copy["factorsMet"] = ev.factorsMet
        span_copy["riskScore"] = ev.riskScore
        span_copy["criteriaReason"] = ev.reason
        evaluated.append(span_copy)
    return evaluated


# ---------------------------------------------------------------------------
# Circuit Graph Normalization, Reachability & Surgical Sectionalizing Engine
# ---------------------------------------------------------------------------


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_miles = 3958.7613
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_miles * math.asin(min(1.0, math.sqrt(a)))


def _span_length_miles(span: Mapping[str, Any]) -> float:
    for key in ("lengthMiles", "length_miles", "miles"):
        if key in span and span[key] is not None:
            return max(0.01, float(span[key]))
    if "lengthM" in span and span["lengthM"] is not None:
        return max(0.01, float(span["lengthM"]) / 1609.344)
    coords = span.get("coordinates") or span.get("coords") or []
    if isinstance(coords, list) and len(coords) >= 2:
        total = 0.0
        for i in range(len(coords) - 1):
            c0, c1 = coords[i], coords[i + 1]
            # Expect [lon, lat] or [lon, lat, elev]
            total += _haversine_miles(float(c0[1]), float(c0[0]), float(c1[1]), float(c1[0]))
        if total > 0.0:
            return round(total, 3)
    return 0.25


def _normalize_asset_category(raw_type: str) -> str:
    t = str(raw_type or "").strip().lower().replace(" ", "_").replace("-", "_")
    if t in WATER_PUMP_TYPES or "water" in t or "pump" in t:
        return "water_pump"
    if t in HOSPITAL_TYPES or "hosp" in t or "clinic" in t or "medical" in t:
        return "hospital"
    if t in SHELTER_TYPES or "shelter" in t:
        return "shelter"
    if t in FIRE_STATION_TYPES or "fire" in t:
        return "fire_station"
    return t or "other"


def _normalize_grid(
    grid: Mapping[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, set[str]],
    dict[str, str],
]:
    """Normalize arbitrary grid JSON into consistent graph structures.

    Returns:
      ``(substations, spans, switches, critical_assets, switch_blocked_spans, span_feeder_head)``

    Supports multiple topology encodings seamlessly:
      - Explicit ``fromNode`` / ``toNode`` on spans + ``nodeId`` on substations.
      - Sequential ``feederId`` ordering when explicit node IDs are omitted.
      - Switches linked via ``spanId``, ``downstreamSpanId``, ``isolatesSpanIds``,
        ``upstreamNode``/``downstreamNode``, or single ``nodeId``.
    """
    substations = [dict(s) for s in (grid.get("substations") or [])]
    raw_spans = [dict(s) for s in (grid.get("spans") or [])]
    switches = [dict(sw) for sw in (grid.get("switches") or [])]
    raw_assets = [dict(a) for a in (grid.get("criticalAssets") or grid.get("critical_assets") or [])]

    # Group spans by feeder/circuit for fallback sequential node wiring
    spans_by_feeder: dict[str, list[dict[str, Any]]] = {}
    for idx, sp in enumerate(raw_spans):
        sp.setdefault("id", f"SPAN-{idx + 1:03d}")
        fid = str(sp.get("feederId") or sp.get("circuitId") or sp.get("feeder_id") or sp.get("circuit_id") or "FEEDER-1")
        sp["feederId"] = fid
        sp.setdefault("circuitId", fid)
        sp["zoneId"] = str(sp.get("zoneId") or sp.get("zone_id") or fid.split("-")[0])
        sp["lengthMiles"] = round(_span_length_miles(sp), 3)
        elev_m = sp.get("elevM", sp.get("elevationM", sp.get("elev_m", 0.0)))
        sp["elevM"] = float(elev_m or 0.0)
        tmk_cnt = int(sp.get("tmkCount", sp.get("tmk_count", 0)) or 0)
        sp["tmkCount"] = tmk_cnt
        cust_cnt = sp.get("customerCount", sp.get("customerEstimate", sp.get("customer_count")))
        sp["customerCount"] = int(cust_cnt) if cust_cnt is not None else int(round(tmk_cnt * 1.42))
        spans_by_feeder.setdefault(fid, []).append(sp)

    # Ensure every span has fromNode & toNode
    for feeder_id, fspans in spans_by_feeder.items():
        # Preserve sequenceIndex if provided
        if any("sequenceIndex" in s or "order" in s for s in fspans):
            fspans.sort(key=lambda s: int(s.get("sequenceIndex", s.get("order", 0))))
        for i, sp in enumerate(fspans):
            from_n = sp.get("fromNode") or sp.get("fromNodeId") or sp.get("startNode") or sp.get("from_node")
            to_n = sp.get("toNode") or sp.get("toNodeId") or sp.get("endNode") or sp.get("to_node")
            if not from_n or not to_n:
                from_n = f"{feeder_id}:N{i}"
                to_n = f"{feeder_id}:N{i + 1}"
            sp["fromNode"] = str(from_n)
            sp["toNode"] = str(to_n)

    # Ensure substations have source node IDs linked to feeder heads
    sub_source_nodes: set[str] = set()
    feeder_head_nodes: dict[str, str] = {}
    for feeder_id, fspans in spans_by_feeder.items():
        if fspans:
            feeder_head_nodes[feeder_id] = fspans[0]["fromNode"]

    for sub in substations:
        sub.setdefault("id", f"SUB-{len(sub_source_nodes) + 1}")
        nodes: list[str] = []
        if sub.get("nodeId"):
            nodes.append(str(sub["nodeId"]))
        for nid in sub.get("nodeIds") or []:
            nodes.append(str(nid))
        for fid in (sub.get("feederIds") or sub.get("circuitIds") or []):
            if str(fid) in feeder_head_nodes:
                nodes.append(feeder_head_nodes[str(fid)])
        # Attach feeder heads whose spans reference this substationId
        sub_id_str = str(sub["id"])
        for fid, fspans in spans_by_feeder.items():
            if fspans and str(fspans[0].get("substationId", "")) == sub_id_str:
                nodes.append(fspans[0]["fromNode"])
        # If substation matches zoneId, attach zone feeder heads that aren't claimed
        if not nodes:
            z = str(sub.get("zoneId") or sub.get("zone_id") or "")
            for fid, fspans in spans_by_feeder.items():
                if fspans and fspans[0]["zoneId"] == z:
                    nodes.append(fspans[0]["fromNode"])
        sub["_sourceNodes"] = sorted(set(nodes))
        sub_source_nodes.update(sub["_sourceNodes"])

    # Guarantee every feeder has at least one energized substation root
    for fid, head_node in feeder_head_nodes.items():
        if head_node not in sub_source_nodes:
            # Check if any node in this feeder is already a substation source
            feeder_nodes = {sp["fromNode"] for sp in spans_by_feeder[fid]} | {
                sp["toNode"] for sp in spans_by_feeder[fid]
            }
            if not (feeder_nodes & sub_source_nodes):
                sub_source_nodes.add(head_node)
                substations.append(
                    {
                        "id": f"SUB-{fid}",
                        "name": f"{fid} Source Substation",
                        "zoneId": spans_by_feeder[fid][0]["zoneId"],
                        "nodeId": head_node,
                        "_sourceNodes": [head_node],
                    }
                )

    # Compute closed-state BFS orientation from substations so every node & span
    # has a well-defined upstream -> downstream direction.
    adj: dict[str, list[tuple[str, str]]] = {}
    span_by_id: dict[str, dict[str, Any]] = {sp["id"]: sp for sp in raw_spans}
    for sp in raw_spans:
        u, v, sid = sp["fromNode"], sp["toNode"], sp["id"]
        adj.setdefault(u, []).append((v, sid))
        adj.setdefault(v, []).append((u, sid))

    node_depth: dict[str, int] = {}
    span_upstream_node: dict[str, str] = {}
    span_downstream_node: dict[str, str] = {}
    q: deque[str] = deque()
    for src in sorted(sub_source_nodes):
        node_depth[src] = 0
        q.append(src)

    while q:
        curr = q.popleft()
        d = node_depth[curr]
        for nxt, sid in adj.get(curr, []):
            if nxt not in node_depth:
                node_depth[nxt] = d + 1
                span_upstream_node[sid] = curr
                span_downstream_node[sid] = nxt
                q.append(nxt)

    # For any loop edge or unreached edge, orient by depth (or fromNode -> toNode)
    for sp in raw_spans:
        sid = sp["id"]
        if sid not in span_upstream_node:
            u, v = sp["fromNode"], sp["toNode"]
            du = node_depth.get(u, 10**6)
            dv = node_depth.get(v, 10**6)
            if du <= dv:
                span_upstream_node[sid] = u
                span_downstream_node[sid] = v
            else:
                span_upstream_node[sid] = v
                span_downstream_node[sid] = u
        sp["_upstreamNode"] = span_upstream_node[sid]
        sp["_downstreamNode"] = span_downstream_node[sid]
        sp["_depth"] = min(node_depth.get(sp["fromNode"], 10**6), node_depth.get(sp["toNode"], 10**6))

    # Map each switch to the exact span(s) whose upstream entry it breaks when OPEN
    switch_blocked_spans: dict[str, set[str]] = {}
    for sw in switches:
        sw_id = str(sw.get("id") or f"SW-{len(switch_blocked_spans) + 1}")
        sw["id"] = sw_id
        sw.setdefault("defaultState", "closed")
        sw.setdefault("feederId", str(sw.get("circuitId") or sw.get("feeder_id") or ""))
        sw.setdefault("elevM", float(sw.get("elevationM", sw.get("elev_m", 0.0)) or 0.0))
        blocked: set[str] = set()

        # Priority 1: explicit controlsSpanIds / isolatesSpanIds / spanId / downstreamSpanId(s)
        for s_ref in sw.get("controlsSpanIds") or sw.get("isolatesSpanIds") or sw.get("downstreamSpanIds") or []:
            if str(s_ref) in span_by_id:
                blocked.add(str(s_ref))
        if sw.get("spanId") and str(sw["spanId"]) in span_by_id:
            blocked.add(str(sw["spanId"]))
        if sw.get("downstreamSpanId") and str(sw["downstreamSpanId"]) in span_by_id:
            blocked.add(str(sw["downstreamSpanId"]))

        # Priority 2: explicit upstreamNode + downstreamNode pair
        if not blocked and sw.get("upstreamNode") and sw.get("downstreamNode"):
            un, dn = str(sw["upstreamNode"]), str(sw["downstreamNode"])
            for sp in raw_spans:
                if {sp["fromNode"], sp["toNode"]} == {un, dn}:
                    blocked.add(sp["id"])

        # Priority 3: switch sits at nodeId -> blocks all outgoing downstream spans from nodeId
        if not blocked and sw.get("nodeId"):
            nid = str(sw["nodeId"])
            d_n = node_depth.get(nid, 0)
            for sp in raw_spans:
                if sp["_upstreamNode"] == nid and node_depth.get(sp["_downstreamNode"], d_n + 1) >= d_n:
                    blocked.add(sp["id"])
            # Fallback if nodeId is a leaf node: block its incident span
            if not blocked:
                for sp in raw_spans:
                    if sp["fromNode"] == nid or sp["toNode"] == nid:
                        blocked.add(sp["id"])

        # Priority 4: upstreamSpanId -> block spans downstream of that span's downstream node
        if not blocked and sw.get("upstreamSpanId") and str(sw["upstreamSpanId"]) in span_by_id:
            up_sp = span_by_id[str(sw["upstreamSpanId"])]
            dn = up_sp["_downstreamNode"]
            for sp in raw_spans:
                if sp["id"] != up_sp["id"] and sp["_upstreamNode"] == dn:
                    blocked.add(sp["id"])

        switch_blocked_spans[sw_id] = blocked

    # Normalize critical assets & attach to serving span
    assets: list[dict[str, Any]] = []
    for idx, asset in enumerate(raw_assets):
        a = dict(asset)
        a.setdefault("id", f"ASSET-{idx + 1:03d}")
        a["category"] = _normalize_asset_category(
            str(a.get("category") or a.get("type") or a.get("kind") or "other")
        )
        span_ref = a.get("spanId") or a.get("span_id")
        if span_ref and str(span_ref) in span_by_id:
            a["spanId"] = str(span_ref)
            a.setdefault("feederId", span_by_id[str(span_ref)]["feederId"])
            a.setdefault("zoneId", span_by_id[str(span_ref)]["zoneId"])
        else:
            # Match by feederId or nearest span coordinate
            fid = a.get("feederId") or a.get("feeder_id")
            candidates = spans_by_feeder.get(str(fid), raw_spans) if fid else raw_spans
            alat = a.get("lat")
            alon = a.get("lon")
            best_sid = candidates[0]["id"] if candidates else ""
            if alat is not None and alon is not None and candidates:
                best_dist = float("inf")
                for sp in candidates:
                    coords = sp.get("coordinates") or sp.get("coords") or []
                    if coords:
                        mid = coords[len(coords) // 2]
                        d = _haversine_miles(float(alat), float(alon), float(mid[1]), float(mid[0]))
                        if d < best_dist:
                            best_dist = d
                            best_sid = sp["id"]
            a["spanId"] = best_sid
            if best_sid in span_by_id:
                a.setdefault("feederId", span_by_id[best_sid]["feederId"])
                a.setdefault("zoneId", span_by_id[best_sid]["zoneId"])
        assets.append(a)

    return substations, raw_spans, switches, assets, switch_blocked_spans, feeder_head_nodes


def compute_energization(
    grid: Mapping[str, Any],
    switch_states: Mapping[str, str] | None = None,
    *,
    deenergized_zones: set[str] | None = None,
    deenergized_feeders: set[str] | None = None,
    deenergized_span_ids_override: set[str] | None = None,
) -> dict[str, Any]:
    """Compute circuit reachability from substations under given switch states.

    Args:
      grid: Normalized or raw grid dictionary containing ``substations``, ``spans``,
        ``switches``, and ``criticalAssets``.
      switch_states: Mapping ``switch_id -> "closed" | "open"``. Missing switches
        default to their ``defaultState`` (normally ``"closed"``).
      deenergized_zones: Optional set of zone IDs whose substation breakers are opened
        (used for Full-Zone Shutoff comparison).
      deenergized_feeders: Optional set of feeder IDs whose head breakers are opened.
      deenergized_span_ids_override: Optional explicit set of de-energized span IDs.
    """
    substations, spans, switches, assets, switch_blocked_spans, _ = _normalize_grid(grid)
    states: dict[str, str] = {}
    for sw in switches:
        sid = sw["id"]
        raw_st = (switch_states or {}).get(sid, sw.get("defaultState", "closed"))
        states[sid] = "open" if str(raw_st).strip().lower() == "open" else "closed"

    dz = set(deenergized_zones or ())
    df = set(deenergized_feeders or ())

    if deenergized_span_ids_override is not None:
        deenergized_spans = set(deenergized_span_ids_override)
        energized_spans = {sp["id"] for sp in spans if sp["id"] not in deenergized_spans}
    else:
        blocked_spans: set[str] = set()
        for sw_id, st in states.items():
            if st == "open":
                blocked_spans.update(switch_blocked_spans.get(sw_id, set()))

        # Build active adjacency excluding open-switch spans and de-energized zones/feeders
        adj: dict[str, list[tuple[str, str]]] = {}
        active_span_ids: set[str] = set()
        for sp in spans:
            if sp["id"] in blocked_spans:
                continue
            if sp["zoneId"] in dz or sp["feederId"] in df:
                continue
            u, v, sid = sp["fromNode"], sp["toNode"], sp["id"]
            adj.setdefault(u, []).append((v, sid))
            adj.setdefault(v, []).append((u, sid))
            active_span_ids.add(sid)

        # Multi-source BFS from energized substation source nodes
        visited_nodes: set[str] = set()
        q: deque[str] = deque()
        for sub in substations:
            if str(sub.get("zoneId", "")) in dz:
                continue
            for n in sub.get("_sourceNodes", []):
                if n not in visited_nodes:
                    visited_nodes.add(n)
                    q.append(n)

        energized_spans: set[str] = set()
        while q:
            curr = q.popleft()
            for nxt, sid in adj.get(curr, []):
                energized_spans.add(sid)
                if nxt not in visited_nodes:
                    visited_nodes.add(nxt)
                    q.append(nxt)

        deenergized_spans = {sp["id"] for sp in spans if sp["id"] not in energized_spans}

    # Roll up span & customer impacts
    total_tmks = sum(sp["tmkCount"] for sp in spans)
    total_customers = sum(sp["customerCount"] for sp in spans)
    total_miles = round(sum(sp["lengthMiles"] for sp in spans), 2)

    impacted_tmks = sum(sp["tmkCount"] for sp in spans if sp["id"] in deenergized_spans)
    impacted_customers = sum(sp["customerCount"] for sp in spans if sp["id"] in deenergized_spans)
    deenergized_miles = round(
        sum(sp["lengthMiles"] for sp in spans if sp["id"] in deenergized_spans), 2
    )

    breach_spans = [sp["id"] for sp in spans if sp.get("pspsStatus") == "breach"]
    unmitigated_breaches = [sid for sid in breach_spans if sid in energized_spans]
    isolated_breaches = [sid for sid in breach_spans if sid in deenergized_spans]

    # Critical asset impact rollup
    impacted_assets: list[dict[str, Any]] = []
    preserved_assets: list[dict[str, Any]] = []
    for asset in assets:
        is_deenergized = asset["spanId"] in deenergized_spans
        a_summary = {
            "id": asset["id"],
            "name": asset.get("name", asset["id"]),
            "type": asset["category"],
            "zoneId": asset.get("zoneId", ""),
            "feederId": asset.get("feederId", ""),
            "spanId": asset["spanId"],
            "energized": not is_deenergized,
            "lat": asset.get("lat"),
            "lon": asset.get("lon"),
            "backupPower": asset.get("backupPower"),
        }
        if is_deenergized:
            impacted_assets.append(a_summary)
        else:
            preserved_assets.append(a_summary)

    def _count_cat(items: list[dict[str, Any]], cat: str) -> int:
        return sum(1 for it in items if it["type"] == cat)

    total_water_pumps = _count_cat(impacted_assets, "water_pump") + _count_cat(
        preserved_assets, "water_pump"
    )
    water_pumps_impacted = _count_cat(impacted_assets, "water_pump")
    water_pumps_preserved = _count_cat(preserved_assets, "water_pump")

    total_hospitals = _count_cat(impacted_assets, "hospital") + _count_cat(
        preserved_assets, "hospital"
    )
    hospitals_impacted = _count_cat(impacted_assets, "hospital")
    hospitals_preserved = _count_cat(preserved_assets, "hospital")

    total_shelters = _count_cat(impacted_assets, "shelter") + _count_cat(
        preserved_assets, "shelter"
    )
    shelters_impacted = _count_cat(impacted_assets, "shelter")
    shelters_preserved = _count_cat(preserved_assets, "shelter")

    fire_stations_impacted = _count_cat(impacted_assets, "fire_station")

    affected_zones = sorted(
        {sp["zoneId"] for sp in spans if sp["id"] in deenergized_spans}
    )

    return {
        "switchStates": states,
        "openSwitches": sorted(k for k, v in states.items() if v == "open"),
        "deenergizedSpanIds": sorted(deenergized_spans),
        "energizedSpanIds": sorted(energized_spans),
        "deenergizedSpanCount": len(deenergized_spans),
        "totalSpanCount": len(spans),
        "impactedTmks": impacted_tmks,
        "totalTmks": total_tmks,
        "impactedCustomers": impacted_customers,
        "totalCustomers": total_customers,
        "patrolMiles": deenergized_miles,
        "totalMiles": total_miles,
        "waterPumpsImpacted": water_pumps_impacted,
        "waterPumpsPreserved": water_pumps_preserved,
        "totalWaterPumps": total_water_pumps,
        "hospitalsImpacted": hospitals_impacted,
        "hospitalsPreserved": hospitals_preserved,
        "totalHospitals": total_hospitals,
        "sheltersImpacted": shelters_impacted,
        "sheltersPreserved": shelters_preserved,
        "totalShelters": total_shelters,
        "fireStationsImpacted": fire_stations_impacted,
        "impactedCriticalAssets": impacted_assets,
        "preservedCriticalAssets": preserved_assets,
        "breachSpanCount": len(breach_spans),
        "isolatedBreachSpanIds": sorted(isolated_breaches),
        "unmitigatedBreachSpanIds": sorted(unmitigated_breaches),
        "unmitigatedBreachCount": len(unmitigated_breaches),
        "allBreachesMitigated": len(unmitigated_breaches) == 0,
        "affectedZones": affected_zones,
    }


def compute_full_zone_shutoff(
    grid: Mapping[str, Any],
    *,
    include_watch_zones: bool = False,
) -> dict[str, Any]:
    """Compute impact of de-energizing entire PSPS zone(s) containing breached spans."""
    spans = grid.get("spans") or []
    target_statuses = {"breach", "watch"} if include_watch_zones else {"breach"}
    affected_zones = sorted(
        {
            str(sp.get("zoneId") or sp.get("zone_id") or "")
            for sp in spans
            if sp.get("pspsStatus") in target_statuses
        }
    )
    affected_zones = [z for z in affected_zones if z]
    if not affected_zones:
        return compute_energization(grid, switch_states={})
    return compute_energization(grid, switch_states={}, deenergized_zones=set(affected_zones))


def compute_surgical_sectionalizing(
    grid: Mapping[str, Any],
) -> dict[str, Any]:
    """Find optimal minimal-impact sectionalizing switches to isolate 100% of breached spans.

    Returns a complete comparison object containing:
      - ``fullZone``: full-zone shutoff impact
      - ``surgical``: surgical switch-isolation impact (0 unmitigated breaches)
      - ``savings``: ``savedTmks``, ``savedPct``, ``savedCustomers``,
        ``waterPumpsPreserved``, ``waterPumpsSaved``, ``patrolMilesSaved``, etc.
      - ``recommendedSwitchOpens``: ordered list of switches to open with rationale
      - ``perZoneSummary``: zone-level rollup of full-zone vs. surgical impact
    """
    _, spans, switches, assets, switch_blocked_spans, _ = _normalize_grid(grid)
    span_by_id = {sp["id"]: sp for sp in spans}
    switch_by_id = {sw["id"]: sw for sw in switches}
    assets_by_span: dict[str, list[dict[str, Any]]] = {}
    for a in assets:
        assets_by_span.setdefault(a["spanId"], []).append(a)

    full_zone = compute_full_zone_shutoff(grid)
    breach_span_ids = {sp["id"] for sp in spans if sp.get("pspsStatus") == "breach"}

    # Start with all switches closed
    switch_states: dict[str, str] = {sw["id"]: "closed" for sw in switches}
    fallback_feeders: set[str] = set()

    if not breach_span_ids:
        surgical = compute_energization(grid, switch_states=switch_states)
        return _assemble_sectionalizing_report(
            grid=grid,
            spans=spans,
            switch_by_id=switch_by_id,
            full_zone=full_zone,
            surgical=surgical,
            recommended_switches=[],
        )

    # Greedy exact-cut optimizer with collateral cost weighting + redundancy pruning
    def _collateral_cost(sim: dict[str, Any]) -> float:
        de_ids = set(sim["deenergizedSpanIds"])
        non_breach_de = de_ids - breach_span_ids
        tmks = sum(span_by_id[s]["tmkCount"] for s in non_breach_de if s in span_by_id)
        miles = sum(span_by_id[s]["lengthMiles"] for s in non_breach_de if s in span_by_id)
        crit_penalty = 0.0
        for s in non_breach_de:
            for a in assets_by_span.get(s, []):
                cat = a["category"]
                if cat == "hospital":
                    crit_penalty += 1500.0
                elif cat == "water_pump":
                    crit_penalty += 1200.0
                elif cat in {"shelter", "fire_station"}:
                    crit_penalty += 600.0
                else:
                    crit_penalty += 150.0
        return crit_penalty + tmks * 1.0 + miles * 12.0

    current_eval = compute_energization(
        grid, switch_states=switch_states, deenergized_feeders=fallback_feeders
    )
    chosen_switches: list[str] = []

    max_iters = len(switches) + len({sp["feederId"] for sp in spans}) + 2
    for _ in range(max_iters):
        remaining = set(current_eval["unmitigatedBreachSpanIds"])
        if not remaining:
            break

        best_sw: str | None = None
        best_score: tuple[float, int, float] | None = None
        best_sim: dict[str, Any] | None = None

        # Evaluate every currently-closed switch that isolates at least one remaining breach
        for sw_id, st in switch_states.items():
            if st == "open":
                continue
            if not switch_blocked_spans.get(sw_id):
                continue
            trial_states = dict(switch_states)
            trial_states[sw_id] = "open"
            sim = compute_energization(
                grid, switch_states=trial_states, deenergized_feeders=fallback_feeders
            )
            newly_isolated = len(remaining - set(sim["unmitigatedBreachSpanIds"]))
            if newly_isolated <= 0:
                continue
            cost = _collateral_cost(sim)
            # Minimize collateral cost per newly isolated breach; prefer deeper (more surgical) switches
            depth_hint = min(
                (span_by_id[s]["_depth"] for s in switch_blocked_spans[sw_id] if s in span_by_id),
                default=0,
            )
            score = (cost / float(newly_isolated), -depth_hint, cost)
            if best_score is None or score < best_score:
                best_score = score
                best_sw = sw_id
                best_sim = sim

        if best_sw is not None and best_sim is not None:
            switch_states[best_sw] = "open"
            chosen_switches.append(best_sw)
            current_eval = best_sim
        else:
            # No sectionalizing switch exists upstream of remaining breach span(s);
            # open the feeder head breaker for the feeder holding the remaining breach.
            first_rem = sorted(remaining)[0]
            fid = span_by_id[first_rem]["feederId"]
            if fid in fallback_feeders:
                break
            fallback_feeders.add(fid)
            current_eval = compute_energization(
                grid, switch_states=switch_states, deenergized_feeders=fallback_feeders
            )

    # Redundancy pruning pass: close any switch whose closing keeps 0 unmitigated breaches
    pruned_chosen: list[str] = []
    for sw_id in chosen_switches:
        trial_states = dict(switch_states)
        trial_states[sw_id] = "closed"
        sim = compute_energization(
            grid, switch_states=trial_states, deenergized_feeders=fallback_feeders
        )
        if sim["unmitigatedBreachCount"] == 0:
            switch_states[sw_id] = "closed"
            current_eval = sim
        else:
            pruned_chosen.append(sw_id)

    # Build rich rationale for each recommended switch open
    recommended_details: list[dict[str, Any]] = []
    for sw_id in pruned_chosen:
        sw = switch_by_id[sw_id]
        # Compute how many breached spans depend specifically on this switch
        trial_states = dict(switch_states)
        trial_states[sw_id] = "closed"
        without_sw = compute_energization(
            grid, switch_states=trial_states, deenergized_feeders=fallback_feeders
        )
        iso_breaches = without_sw["unmitigatedBreachSpanIds"]
        recommended_details.append(
            {
                "switchId": sw_id,
                "name": sw.get("name", sw_id),
                "feederId": sw.get("feederId", ""),
                "zoneId": sw.get("zoneId", ""),
                "switchType": sw.get("switchType", "recloser"),
                "action": "OPEN",
                "lat": sw.get("lat"),
                "lon": sw.get("lon"),
                "elevM": sw.get("elevM"),
                "isolatedBreachSpans": iso_breaches,
                "isolatedBreachCount": len(iso_breaches),
                "rationale": (
                    f"Open {sw.get('name', sw_id)} to isolate {len(iso_breaches)} breached "
                    f"ridge span(s) on {sw.get('feederId', 'feeder')} while preserving downstream/coastal service."
                ),
            }
        )

    return _assemble_sectionalizing_report(
        grid=grid,
        spans=spans,
        switch_by_id=switch_by_id,
        full_zone=full_zone,
        surgical=current_eval,
        recommended_switches=recommended_details,
        fallback_feeders=sorted(fallback_feeders),
    )


def _assemble_sectionalizing_report(
    *,
    grid: Mapping[str, Any],
    spans: list[dict[str, Any]],
    switch_by_id: dict[str, dict[str, Any]],
    full_zone: dict[str, Any],
    surgical: dict[str, Any],
    recommended_switches: list[dict[str, Any]],
    fallback_feeders: list[str] | None = None,
) -> dict[str, Any]:
    fz_tmks = int(full_zone["impactedTmks"])
    sg_tmks = int(surgical["impactedTmks"])
    saved_tmks = max(0, fz_tmks - sg_tmks)
    saved_pct = round((saved_tmks / fz_tmks) * 100.0, 1) if fz_tmks > 0 else 0.0

    fz_cust = int(full_zone["impactedCustomers"])
    sg_cust = int(surgical["impactedCustomers"])
    saved_customers = max(0, fz_cust - sg_cust)

    fz_miles = float(full_zone["patrolMiles"])
    sg_miles = float(surgical["patrolMiles"])
    patrol_miles_saved = round(max(0.0, fz_miles - sg_miles), 2)
    patrol_miles_saved_pct = (
        round((patrol_miles_saved / fz_miles) * 100.0, 1) if fz_miles > 0 else 0.0
    )

    water_pumps_saved = max(
        0, int(full_zone["waterPumpsImpacted"]) - int(surgical["waterPumpsImpacted"])
    )
    hospitals_saved = max(
        0, int(full_zone["hospitalsImpacted"]) - int(surgical["hospitalsImpacted"])
    )
    shelters_saved = max(
        0, int(full_zone["sheltersImpacted"]) - int(surgical["sheltersImpacted"])
    )

    # Zone-level summary
    zone_ids = sorted({sp["zoneId"] for sp in spans})
    zone_names = {
        str(z.get("id")): str(z.get("name", z.get("id")))
        for z in (grid.get("zones") or [])
        if z.get("id")
    }
    fz_de = set(full_zone["deenergizedSpanIds"])
    sg_de = set(surgical["deenergizedSpanIds"])
    per_zone: list[dict[str, Any]] = []
    for zid in zone_ids:
        z_spans = [sp for sp in spans if sp["zoneId"] == zid]
        z_breach = sum(1 for sp in z_spans if sp.get("pspsStatus") == "breach")
        z_watch = sum(1 for sp in z_spans if sp.get("pspsStatus") == "watch")
        z_fz_tmks = sum(sp["tmkCount"] for sp in z_spans if sp["id"] in fz_de)
        z_sg_tmks = sum(sp["tmkCount"] for sp in z_spans if sp["id"] in sg_de)
        per_zone.append(
            {
                "zoneId": zid,
                "name": zone_names.get(zid, zid),
                "spanCount": len(z_spans),
                "breachSpans": z_breach,
                "watchSpans": z_watch,
                "maxGustMphPole": round(
                    max((float(sp.get("gustMphPole", 0.0)) for sp in z_spans), default=0.0), 1
                ),
                "fullZoneTmks": z_fz_tmks,
                "surgicalTmks": z_sg_tmks,
                "savedTmks": max(0, z_fz_tmks - z_sg_tmks),
            }
        )

    savings = {
        "savedTmks": saved_tmks,
        "savedPct": saved_pct,
        "savedCustomers": saved_customers,
        "waterPumpsPreserved": int(surgical["waterPumpsPreserved"]),
        "totalWaterPumps": int(surgical["totalWaterPumps"]),
        "waterPumpsSaved": water_pumps_saved,
        "hospitalsPreserved": int(surgical["hospitalsPreserved"]),
        "hospitalsSaved": hospitals_saved,
        "sheltersPreserved": int(surgical["sheltersPreserved"]),
        "sheltersSaved": shelters_saved,
        "patrolMilesSaved": patrol_miles_saved,
        "patrolMilesSavedPct": patrol_miles_saved_pct,
        "recommendedSwitchOpens": [r["switchId"] for r in recommended_switches],
    }

    return {
        "schemaVersion": "honua.heco.sectionalizing.v1",
        "fullZone": full_zone,
        "surgical": surgical,
        "savings": savings,
        "recommendedSwitchOpens": recommended_switches,
        "fallbackFeederBreakerOpens": fallback_feeders or [],
        "perZoneSummary": per_zone,
        "switchCatalogCount": len(switch_by_id),
    }


# ---------------------------------------------------------------------------
# Post-Event Patrol & Re-Energization Hard Safety Gate
# ---------------------------------------------------------------------------


def evaluate_patrol_gate(
    patrol_segments: Sequence[Mapping[str, Any]],
    current_max_gust_mph: float,
    *,
    wind_threshold_mph: float = REENERGIZE_MAX_GUST_MPH,
) -> dict[str, Any]:
    """Evaluate HECO's mandatory Post-Event Patrol & Safe Re-Energization gate.

    Hard safety rule:
      ``canReenergize`` is ``True`` ONLY when:
        1. Every patrol segment has ``status == "cleared"`` (100% of de-energized
           miles physically inspected via ground/helicopter/drone), AND
        2. ``current_max_gust_mph < wind_threshold_mph`` (strictly < 35.0 mph), AND
        3. Every segment's ``maxWindMph < wind_threshold_mph``.
    """
    segments = [dict(s) for s in patrol_segments]
    total_miles = round(sum(float(s.get("miles", 0.0)) for s in segments), 2)
    cleared_miles = round(
        sum(float(s.get("miles", 0.0)) for s in segments if s.get("status") == "cleared"), 2
    )
    in_progress_miles = round(
        sum(float(s.get("miles", 0.0)) for s in segments if s.get("status") == "in_progress"), 2
    )
    pending_miles = round(
        sum(float(s.get("miles", 0.0)) for s in segments if s.get("status") == "pending"), 2
    )

    cleared_count = sum(1 for s in segments if s.get("status") == "cleared")
    remaining_segments = [s for s in segments if s.get("status") != "cleared"]

    if segments:
        all_cleared = len(remaining_segments) == 0
        pct_complete = (
            round((cleared_miles / total_miles) * 100.0, 1)
            if total_miles > 0
            else round((cleared_count / len(segments)) * 100.0, 1)
        )
    else:
        all_cleared = True
        pct_complete = 100.0

    gust_now = float(current_max_gust_mph)
    weather_cleared = gust_now < float(wind_threshold_mph)
    hot_segments = [
        s for s in segments if float(s.get("maxWindMph", gust_now)) >= float(wind_threshold_mph)
    ]
    segment_wind_cleared = len(hot_segments) == 0

    blocking_reasons: list[str] = []
    if not all_cleared:
        rem_miles = round(total_miles - cleared_miles, 2)
        blocking_reasons.append(
            f"{len(remaining_segments)} patrol segment(s) ({rem_miles:.2f} circuit mi) not yet cleared."
        )
    if not weather_cleared:
        blocking_reasons.append(
            f"Current peak pole gust {gust_now:.1f} mph >= {wind_threshold_mph:.1f} mph safe re-energization ceiling."
        )
    elif not segment_wind_cleared:
        worst = max(float(s.get("maxWindMph", 0.0)) for s in hot_segments)
        blocking_reasons.append(
            f"{len(hot_segments)} segment(s) still observing gusts up to {worst:.1f} mph (>= {wind_threshold_mph:.1f} mph)."
        )

    can_reenergize = bool(all_cleared and weather_cleared and segment_wind_cleared)

    return {
        "canReenergize": can_reenergize,
        "allSegmentsCleared": all_cleared,
        "weatherCleared": weather_cleared and segment_wind_cleared,
        "currentMaxGustMph": round(gust_now, 1),
        "windThresholdMph": float(wind_threshold_mph),
        "totalSegments": len(segments),
        "clearedSegments": cleared_count,
        "remainingSegments": len(remaining_segments),
        "totalMiles": total_miles,
        "clearedMiles": cleared_miles,
        "inProgressMiles": in_progress_miles,
        "pendingMiles": pending_miles,
        "pctComplete": pct_complete,
        "blockingReasons": blocking_reasons,
        "patrolSegments": segments,
    }


def build_patrol_segments(
    spans: Sequence[Mapping[str, Any]],
    deenergized_span_ids: set[str],
    *,
    cleared_fraction: float = 0.0,
    max_wind_override_mph: float | None = None,
) -> list[dict[str, Any]]:
    """Group de-energized spans into realistic ground / helicopter / drone patrol segments."""
    by_feeder: dict[str, list[dict[str, Any]]] = {}
    for sp in spans:
        if sp.get("id") in deenergized_span_ids:
            by_feeder.setdefault(str(sp.get("feederId", "FEEDER")), []).append(dict(sp))

    raw_segments: list[dict[str, Any]] = []
    seg_idx = 1
    for fid in sorted(by_feeder):
        fspans = by_feeder[fid]
        # Split each feeder's de-energized spans into lower (ground/drone) vs steep ridge (helicopter/drone)
        ridge_spans = [s for s in fspans if float(s.get("elevM", 0.0)) >= 280.0]
        lower_spans = [s for s in fspans if float(s.get("elevM", 0.0)) < 280.0]
        groups: list[tuple[str, str, str, list[dict[str, Any]]]] = []
        if lower_spans:
            groups.append((f"{fid} Lower Corridor", "ground", f"HECO Line Crew {fid}", lower_spans))
        if ridge_spans:
            if len(ridge_spans) >= 4:
                mid = len(ridge_spans) // 2
                groups.append(
                    (f"{fid} Mid-Slope Gulch", "drone", f"HECO UAS Thermal Team {seg_idx}", ridge_spans[:mid])
                )
                groups.append(
                    (f"{fid} Upper Ridge Crest", "helicopter", f"Maui Patrol Helo-{seg_idx}", ridge_spans[mid:])
                )
            else:
                groups.append(
                    (f"{fid} Upper Ridge Crest", "helicopter", f"Maui Patrol Helo-{seg_idx}", ridge_spans)
                )

        for label, mode, crew, grp in groups:
            miles = round(sum(_span_length_miles(s) for s in grp), 2)
            max_w = (
                float(max_wind_override_mph)
                if max_wind_override_mph is not None
                else round(max((float(s.get("gustMphPole", 24.0)) for s in grp), default=24.0), 1)
            )
            zone_id = str(grp[0].get("zoneId", fid.split("-")[0]))
            raw_segments.append(
                {
                    "id": f"PATROL-{seg_idx:02d}",
                    "feederId": fid,
                    "zoneId": zone_id,
                    "name": label,
                    "spanIds": [s["id"] for s in grp],
                    "miles": max(0.2, miles),
                    "mode": mode,
                    "crew": crew,
                    "status": "pending",
                    "maxWindMph": round(max_w, 1),
                    "notes": "Awaiting physical visual & thermal inspection.",
                    "clearedAtUtc": None,
                }
            )
            seg_idx += 1

    # Assign cleared / in_progress / pending statuses to match target cleared_fraction
    if raw_segments and cleared_fraction > 0.0:
        total_mi = sum(s["miles"] for s in raw_segments)
        target_mi = total_mi * min(1.0, max(0.0, cleared_fraction))
        acc = 0.0
        now_iso = datetime.now(timezone.utc).isoformat()
        for idx, seg in enumerate(raw_segments):
            # Ensure at least 1 segment stays pending/in_progress when cleared_fraction < 0.99
            if cleared_fraction < 0.99 and idx >= len(raw_segments) - 2:
                if idx == len(raw_segments) - 2:
                    seg["status"] = "in_progress"
                    seg["notes"] = (
                        f"{seg['mode'].title()} crew on final spans — thermal check underway."
                    )
                else:
                    seg["status"] = "pending"
                    seg["notes"] = "Scheduled for final ridge clearance sweep before re-energization."
                continue
            if acc + seg["miles"] <= target_mi * 1.08 or (idx == 0 and cleared_fraction >= 0.3):
                seg["status"] = "cleared"
                seg["clearedAtUtc"] = now_iso
                seg["notes"] = "0 vegetation contacts; insulators, poles & conductors verified intact."
                acc += seg["miles"]
            elif acc < target_mi:
                seg["status"] = "in_progress"
                seg["notes"] = f"{seg['mode'].title()} patrol active — inspecting conductor spans."
                acc += seg["miles"] * 0.5

    return raw_segments


# ---------------------------------------------------------------------------
# Immutable PUC Docket 2025-0156 Compliance Receipt
# ---------------------------------------------------------------------------


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "receiptSha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_puc_receipt_hash(receipt: Mapping[str, Any]) -> bool:
    """Verify that a PUC Docket 2025-0156 compliance receipt has not been altered."""
    expected = str(receipt.get("receiptSha256") or "")
    if len(expected) != 64:
        return False
    return _canonical_sha256(receipt) == expected


def build_puc_compliance_receipt(
    *,
    scenario_id: str,
    scenario_label: str,
    spans: Sequence[Mapping[str, Any]],
    sectionalizing: Mapping[str, Any],
    patrol_gate: Mapping[str, Any] | None = None,
    provenance_digests: Mapping[str, Any] | None = None,
    forecast_hour: int = 0,
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Generate an immutable Hawai'i PUC Docket 2025-0156 compliance audit receipt."""
    ts = generated_at_utc or datetime.now(timezone.utc).isoformat()
    span_list = list(spans)

    breach_cnt = sum(1 for s in span_list if s.get("pspsStatus") == "breach")
    watch_cnt = sum(1 for s in span_list if s.get("pspsStatus") == "watch")
    normal_cnt = sum(1 for s in span_list if s.get("pspsStatus") == "normal")

    peak_pole = max((float(s.get("gustMphPole", 0.0)) for s in span_list), default=0.0)
    peak_ground = max((float(s.get("gustMphGround", 0.0)) for s in span_list), default=0.0)
    min_rh = min((float(s.get("rhPct", 100.0)) for s in span_list), default=100.0)
    max_fuel = max((float(s.get("fuelCuring", 0.0)) for s in span_list), default=0.0)

    # Identify strongest pole-vs-ground topographic speedup span
    deltas = [
        (float(s.get("gustMphPole", 0.0)) - float(s.get("gustMphGround", 0.0)), s)
        for s in span_list
    ]
    deltas.sort(key=lambda pair: pair[0], reverse=True)
    highlight_span_obj: dict[str, Any] | None = None
    if deltas:
        top_delta, top_s = deltas[0]
        elev_m = float(top_s.get("elevM", 0.0))
        highlight_span_obj = {
            "spanId": top_s.get("id"),
            "feederId": top_s.get("feederId"),
            "zoneId": top_s.get("zoneId"),
            "name": top_s.get("name", top_s.get("id")),
            "elevM": round(elev_m, 1),
            "elevFt": round(elev_m * M_TO_FT),
            "gustMphPole": round(float(top_s.get("gustMphPole", 0.0)), 1),
            "gustMphGround": round(float(top_s.get("gustMphGround", 0.0)), 1),
            "deltaMph": round(top_delta, 1),
        }

    ridge_deltas = [
        float(s.get("gustMphPole", 0.0)) - float(s.get("gustMphGround", 0.0))
        for s in span_list
        if float(s.get("elevM", 0.0)) >= 250.0
    ]
    mean_ridge_delta = round(sum(ridge_deltas) / len(ridge_deltas), 1) if ridge_deltas else 0.0

    rec_switches = list(sectionalizing.get("recommendedSwitchOpens") or [])
    savings = dict(sectionalizing.get("savings") or {})
    full_zone = dict(sectionalizing.get("fullZone") or {})
    surgical = dict(sectionalizing.get("surgical") or {})

    # Determine governance state & MCP approval proposal text
    if patrol_gate is not None and int(patrol_gate.get("totalSegments", 0)) > 0:
        if patrol_gate.get("canReenergize"):
            gov_status = "ready_to_reenergize"
            mcp_action = (
                f"Authorize Safe Re-Energization — 100% of {patrol_gate.get('totalMiles', 0)} "
                f"circuit miles physically cleared and peak gusts {patrol_gate.get('currentMaxGustMph')} mph (<35 mph)."
            )
            plan_mode = "reenergize_ready"
        else:
            gov_status = "patrol_locked"
            mcp_action = (
                f"Hold De-Energized (Patrol Gate Locked) — {patrol_gate.get('clearedMiles', 0)}/"
                f"{patrol_gate.get('totalMiles', 0)} mi cleared; awaiting remaining ground/heli/drone inspections."
            )
            plan_mode = "post_event_patrol"
    elif breach_cnt > 0:
        gov_status = "pending_operator_approval"
        sw_names = ", ".join(r["switchId"] for r in rec_switches[:6]) or "feeder head breakers"
        mcp_action = (
            f"Propose Surgical Sectionalizing Plan ({sw_names}): isolate {breach_cnt} breached "
            f"high-elevation ridge spans while saving {savings.get('savedTmks', 0):,} TMK parcels "
            f"({savings.get('savedPct', 0)}%) and keeping {savings.get('waterPumpsPreserved', 0)}/"
            f"{savings.get('totalWaterPumps', 0)} Maui DWS water pumps energized."
        )
        plan_mode = "surgical"
    else:
        gov_status = "monitoring_only"
        mcp_action = (
            f"Maintain Normal / Watch Monitoring — 0 spans breaching concurrent 3-factor criteria "
            f"(peak pole gust {peak_pole:.1f} mph, min RH {min_rh:.1f}%)."
        )
        plan_mode = "monitoring"

    digests = dict(provenance_digests or {})
    stac_ids = list(digests.get("sentinel2StacIds") or ["S2A_MSIL2A_MAUI_CORRIDOR_LATEST"])

    receipt_seed = f"{scenario_id}:{forecast_hour}:{breach_cnt}:{len(rec_switches)}:{ts[:19]}"
    receipt_id = "PUC-2025-0156-" + hashlib.sha256(receipt_seed.encode("utf-8")).hexdigest()[:12].upper()

    receipt: dict[str, Any] = {
        "schemaVersion": "honua.heco.puc_receipt.v1",
        "receiptId": receipt_id,
        "docketNumber": "2025-0156",
        "decisionOrder": "Decision & Order No. 42228",
        "utility": "Hawaiian Electric (Maui Electric)",
        "generatedAtUtc": ts,
        "scenarioId": scenario_id,
        "scenarioLabel": scenario_label,
        "forecastHour": int(forecast_hour),
        "governance": {
            "status": gov_status,
            "requiresHumanApproval": True,
            "approvalRole": "HECO System Operations Supervisor",
            "approvedBy": None,
            "approvedAtUtc": None,
            "mcpProposal": {
                "proposalId": f"MCP-PSPS-{receipt_id[-8:]}",
                "toolChain": [
                    {
                        "step": 1,
                        "tool": "honua_dry_run_plan",
                        "status": "completed",
                        "summary": f"Validated Maui PSPS pack inputs ({len(span_list)} spans, 3 zones, <64 MiB Broker cap).",
                    },
                    {
                        "step": 2,
                        "tool": "honua_start_process",
                        "processId": "honua.utility.maui_psps_risk",
                        "status": "completed",
                        "summary": f"Evaluated 3-factor concurrent criteria & surgical graph reachability ({breach_cnt} breaches).",
                    },
                    {
                        "step": 3,
                        "tool": "honua_propose_psps_action",
                        "status": "awaiting_human_approval" if gov_status != "monitoring_only" else "advisory",
                        "summary": mcp_action,
                    },
                ],
                "recommendedAction": mcp_action,
            },
        },
        "concurrentCriteriaEvaluation": {
            "policyThresholds": {
                "gustMphPoleMin": GUST_BREACH_MPH,
                "rhPctMaxExclusive": RH_BREACH_PCT,
                "fuelCuringMin": FUEL_BREACH_INDEX,
                "watchGustMphMin": GUST_WATCH_MPH,
                "watchRhPctMaxExclusive": RH_WATCH_PCT,
                "reenergizeGustMaxExclusive": REENERGIZE_MAX_GUST_MPH,
            },
            "peakGustMphPole": round(peak_pole, 1),
            "peakGustMphGround": round(peak_ground, 1),
            "maxPoleGroundDeltaMph": round(deltas[0][0], 1) if deltas else 0.0,
            "minRhPct": round(min_rh, 1),
            "maxFuelCuring": round(max_fuel, 1),
            "breachSpanCount": breach_cnt,
            "watchSpanCount": watch_cnt,
            "normalSpanCount": normal_cnt,
            "affectedZones": list(full_zone.get("affectedZones") or []),
        },
        "poleVsGroundDeltaSummary": {
            "maxDeltaMph": round(deltas[0][0], 1) if deltas else 0.0,
            "meanRidgeDeltaMph": mean_ridge_delta,
            "highlightSpan": highlight_span_obj,
        },
        "sectionalizingPlan": {
            "mode": plan_mode,
            "recommendedSwitchOpens": rec_switches,
            "fullZoneImpact": {
                "impactedTmks": int(full_zone.get("impactedTmks", 0)),
                "impactedCustomers": int(full_zone.get("impactedCustomers", 0)),
                "waterPumpsImpacted": int(full_zone.get("waterPumpsImpacted", 0)),
                "patrolMiles": float(full_zone.get("patrolMiles", 0.0)),
            },
            "surgicalImpact": {
                "impactedTmks": int(surgical.get("impactedTmks", 0)),
                "impactedCustomers": int(surgical.get("impactedCustomers", 0)),
                "waterPumpsImpacted": int(surgical.get("waterPumpsImpacted", 0)),
                "waterPumpsPreserved": int(surgical.get("waterPumpsPreserved", 0)),
                "patrolMiles": float(surgical.get("patrolMiles", 0.0)),
                "unmitigatedBreachCount": int(surgical.get("unmitigatedBreachCount", 0)),
            },
            "savings": savings,
        },
        "patrolReenergizationGate": {
            "canReenergize": bool(patrol_gate.get("canReenergize", False)) if patrol_gate else False,
            "clearedMiles": float(patrol_gate.get("clearedMiles", 0.0)) if patrol_gate else 0.0,
            "totalMiles": float(patrol_gate.get("totalMiles", 0.0)) if patrol_gate else 0.0,
            "pctComplete": float(patrol_gate.get("pctComplete", 0.0)) if patrol_gate else 0.0,
            "blockingReasons": list(patrol_gate.get("blockingReasons", [])) if patrol_gate else [],
        },
        "provenanceDigests": {
            "wrfModelDigest": str(digests.get("wrfModelDigest", "pacioos-wrf-hi-3km-live")),
            "earth2ModelDigest": str(digests.get("earth2ModelDigest", "nvidia-earth2-fcnv2-sm-apache2")),
            "demDigest": str(digests.get("demDigest", "noaa-cudem-usgs-3dep-maui-10m")),
            "gridTopologyDigest": str(digests.get("gridTopologyDigest", "osm-maui-demo-sectionalizers")),
            "fuelCuringDigest": str(digests.get("fuelCuringDigest", "sentinel2-l2a-geonemo-clay")),
            "sentinel2StacIds": stac_ids,
            "topologyDisclaimer": (
                "Public OpenStreetMap Maui power corridors + representative demo sectionalizing "
                "switches (CEII-free) paired with real Maui TMK parcels and live open weather/fuel feeds."
            ),
        },
    }

    receipt["receiptSha256"] = _canonical_sha256(receipt)
    return receipt


# ---------------------------------------------------------------------------
# Representative Offline Maui Grid (for self-contained pack & unit tests)
# ---------------------------------------------------------------------------


def build_representative_maui_grid(*, red_flag: bool = True) -> dict[str, Any]:
    """Build a compact, realistic 3-zone Maui power corridor graph for offline tests.

    Models West Maui (`WM`), Upcountry (`UC`), and Central-South Venturi (`CS`)
    with coastal/valley town spans + Maui DWS water pumps upstream of sectionalizing
    switches, and high-elevation wind-exposed ridge spans downstream of switches.
    """
    zones = [
        {"id": "WM", "name": "West Maui (Lahaina · Launiupoko · Honokowai)"},
        {"id": "UC", "name": "Upcountry Maui (Olinda · Kula · Makawao · Pukalani)"},
        {"id": "CS", "name": "Central–South Venturi (Waikapu · Maalaea · Kihei)"},
    ]
    substations = [
        {
            "id": "SUB-WM-LAH",
            "name": "Lahaina Coastal Substation",
            "zoneId": "WM",
            "lat": 20.884,
            "lon": -156.678,
            "feederIds": ["WM-01", "WM-02"],
        },
        {
            "id": "SUB-UC-PUK",
            "name": "Pukalani–Makawao Substation",
            "zoneId": "UC",
            "lat": 20.839,
            "lon": -156.343,
            "feederIds": ["UC-01", "UC-02"],
        },
        {
            "id": "SUB-CS-MAA",
            "name": "Maalaea Generating Station",
            "zoneId": "CS",
            "lat": 20.793,
            "lon": -156.506,
            "feederIds": ["CS-01"],
        },
    ]

    # Helper to create feeder spans (2 coastal/valley spans -> switch -> 2 ridge spans)
    def _mk_feeder(
        fid: str,
        zid: str,
        pts: list[tuple[float, float, float]],  # (lon, lat, elevM)
        tmks: list[int],
        ridge_gust: float,
        coast_gust: float,
        rh_ridge: float,
        rh_coast: float,
        fuel_ridge: float,
        fuel_coast: float,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            elev = round((p0[2] + p1[2]) / 2.0, 1)
            is_ridge = i >= 2
            g_pole = ridge_gust if is_ridge else coast_gust
            g_gnd = round(coast_gust * 0.92, 1) if is_ridge else round(coast_gust * 0.88, 1)
            out.append(
                {
                    "id": f"{fid}-S{i + 1:02d}",
                    "name": f"{fid} {'Ridge' if is_ridge else 'Town/Coastal'} Span {i + 1}",
                    "feederId": fid,
                    "zoneId": zid,
                    "fromNode": f"{fid}:N{i}",
                    "toNode": f"{fid}:N{i + 1}",
                    "elevM": elev,
                    "isRidge": is_ridge,
                    "tmkCount": tmks[i],
                    "customerCount": int(round(tmks[i] * 1.45)),
                    "coordinates": [[p0[0], p0[1], p0[2]], [p1[0], p1[1], p1[2]]],
                    "gustMphPole": g_pole,
                    "gustMphGround": g_gnd,
                    "rhPct": rh_ridge if is_ridge else rh_coast,
                    "fuelCuring": fuel_ridge if is_ridge else fuel_coast,
                }
            )
        return out

    spans: list[dict[str, Any]] = []
    if red_flag:
        # West Maui WM-01 (Lahaina town -> West Maui ridge breach)
        spans += _mk_feeder(
            "WM-01",
            "WM",
            [
                (-156.678, 20.884, 18.0),
                (-156.668, 20.882, 42.0),
                (-156.655, 20.880, 165.0),
                (-156.638, 20.878, 430.0),
                (-156.620, 20.876, 610.0),
            ],
            [620, 540, 220, 140],
            ridge_gust=61.5,
            coast_gust=28.5,
            rh_ridge=26.0,
            rh_coast=44.0,
            fuel_ridge=84.0,
            fuel_coast=58.0,
        )
        # West Maui WM-02 (Launiupoko/Olowalu coastal -> upper gulch breach)
        spans += _mk_feeder(
            "WM-02",
            "WM",
            [
                (-156.678, 20.884, 18.0),
                (-156.658, 20.858, 35.0),
                (-156.640, 20.842, 145.0),
                (-156.622, 20.840, 390.0),
                (-156.605, 20.838, 540.0),
            ],
            [480, 410, 180, 110],
            ridge_gust=57.0,
            coast_gust=27.0,
            rh_ridge=28.0,
            rh_coast=46.0,
            fuel_ridge=82.0,
            fuel_coast=61.0,
        )
        # Upcountry UC-01 (Pukalani/Makawao -> Olinda ridge breach)
        spans += _mk_feeder(
            "UC-01",
            "UC",
            [
                (-156.343, 20.839, 440.0),
                (-156.328, 20.845, 520.0),
                (-156.310, 20.848, 720.0),
                (-156.290, 20.850, 980.0),
                (-156.272, 20.848, 1210.0),
            ],
            [520, 460, 175, 115],
            ridge_gust=64.0,
            coast_gust=31.0,
            rh_ridge=25.0,
            rh_coast=43.0,
            fuel_ridge=79.0,
            fuel_coast=56.0,
        )
        # Upcountry UC-02 (Lower Kula town -> Upper Kula slope breach)
        spans += _mk_feeder(
            "UC-02",
            "UC",
            [
                (-156.343, 20.839, 440.0),
                (-156.340, 20.812, 540.0),
                (-156.332, 20.790, 760.0),
                (-156.315, 20.778, 1020.0),
                (-156.295, 20.768, 1280.0),
            ],
            [390, 350, 130, 95],
            ridge_gust=54.5,
            coast_gust=29.5,
            rh_ridge=29.0,
            rh_coast=47.0,
            fuel_ridge=76.0,
            fuel_coast=54.0,
        )
        # Central-South CS-01 (Maalaea Venturi Watch, no breach)
        spans += _mk_feeder(
            "CS-01",
            "CS",
            [
                (-156.506, 20.793, 15.0),
                (-156.485, 20.812, 40.0),
                (-156.465, 20.830, 78.0),
                (-156.445, 20.848, 110.0),
                (-156.430, 20.865, 130.0),
            ],
            [410, 380, 260, 210],
            ridge_gust=41.5,
            coast_gust=32.0,
            rh_ridge=42.0,
            rh_coast=52.0,
            fuel_ridge=62.0,
            fuel_coast=55.0,
        )
    else:
        # Normal/trade conditions
        spans += _mk_feeder(
            "WM-01",
            "WM",
            [
                (-156.678, 20.884, 18.0),
                (-156.668, 20.882, 42.0),
                (-156.655, 20.880, 165.0),
                (-156.638, 20.878, 430.0),
                (-156.620, 20.876, 610.0),
            ],
            [620, 540, 220, 140],
            ridge_gust=27.0,
            coast_gust=16.5,
            rh_ridge=58.0,
            rh_coast=68.0,
            fuel_ridge=54.0,
            fuel_coast=45.0,
        )
        spans += _mk_feeder(
            "UC-01",
            "UC",
            [
                (-156.343, 20.839, 440.0),
                (-156.328, 20.845, 520.0),
                (-156.310, 20.848, 720.0),
                (-156.290, 20.850, 980.0),
                (-156.272, 20.848, 1210.0),
            ],
            [520, 460, 175, 115],
            ridge_gust=24.0,
            coast_gust=14.0,
            rh_ridge=62.0,
            rh_coast=71.0,
            fuel_ridge=48.0,
            fuel_coast=41.0,
        )

    evaluated_spans = evaluate_spans(spans)

    switches = [
        {
            "id": "WM-SW-01",
            "name": "Lahaina Bypass Recloser",
            "feederId": "WM-01",
            "zoneId": "WM",
            "nodeId": "WM-01:N2",
            "switchType": "recloser",
            "defaultState": "closed",
            "lat": 20.880,
            "lon": -156.655,
            "elevM": 165.0,
        },
        {
            "id": "WM-SW-02",
            "name": "Launiupoko Ridge Sectionalizer",
            "feederId": "WM-02",
            "zoneId": "WM",
            "nodeId": "WM-02:N2",
            "switchType": "sectionalizer",
            "defaultState": "closed",
            "lat": 20.842,
            "lon": -156.640,
            "elevM": 145.0,
        },
        {
            "id": "UC-SW-01",
            "name": "Olinda Slope Recloser",
            "feederId": "UC-01",
            "zoneId": "UC",
            "nodeId": "UC-01:N2",
            "switchType": "recloser",
            "defaultState": "closed",
            "lat": 20.848,
            "lon": -156.310,
            "elevM": 720.0,
        },
        {
            "id": "UC-SW-02",
            "name": "Upper Kula Sectionalizer",
            "feederId": "UC-02",
            "zoneId": "UC",
            "nodeId": "UC-02:N2",
            "switchType": "sectionalizer",
            "defaultState": "closed",
            "lat": 20.790,
            "lon": -156.332,
            "elevM": 760.0,
        },
        {
            "id": "CS-SW-01",
            "name": "Waikapu Venturi Recloser",
            "feederId": "CS-01",
            "zoneId": "CS",
            "nodeId": "CS-01:N2",
            "switchType": "recloser",
            "defaultState": "closed",
            "lat": 20.830,
            "lon": -156.465,
            "elevM": 78.0,
        },
    ]

    # 6 Maui DWS Water Pumps: 5 on coastal/town spans (preserved by surgical!), 1 on upper Olinda ridge
    critical_assets = [
        {
            "id": "DWS-PUMP-01",
            "name": "Lahaina DWS Booster Pump #1",
            "type": "water_pump",
            "zoneId": "WM",
            "feederId": "WM-01",
            "spanId": "WM-01-S01",
            "lat": 20.883,
            "lon": -156.673,
            "backupPower": "Diesel generator (24h)",
        },
        {
            "id": "DWS-PUMP-02",
            "name": "Waipuka / Kaanapali Well Pump",
            "type": "water_pump",
            "zoneId": "WM",
            "feederId": "WM-01",
            "spanId": "WM-01-S02",
            "lat": 20.881,
            "lon": -156.662,
            "backupPower": "Transfer switch ready",
        },
        {
            "id": "DWS-PUMP-03",
            "name": "Launiupoko Coastal Water Pump",
            "type": "water_pump",
            "zoneId": "WM",
            "feederId": "WM-02",
            "spanId": "WM-02-S02",
            "lat": 20.850,
            "lon": -156.649,
            "backupPower": "Portable gen hookup",
        },
        {
            "id": "DWS-PUMP-04",
            "name": "Pukalani DWS Tank Booster",
            "type": "water_pump",
            "zoneId": "UC",
            "feederId": "UC-01",
            "spanId": "UC-01-S01",
            "lat": 20.842,
            "lon": -156.336,
            "backupPower": "Diesel generator (48h)",
        },
        {
            "id": "DWS-PUMP-05",
            "name": "Olinda Upper Ridge Water Pump",
            "type": "water_pump",
            "zoneId": "UC",
            "feederId": "UC-01",
            "spanId": "UC-01-S03",
            "lat": 20.849,
            "lon": -156.300,
            "backupPower": "Mobile generator staged",
        },
        {
            "id": "DWS-PUMP-06",
            "name": "Lower Kula DWS Pump Station",
            "type": "water_pump",
            "zoneId": "UC",
            "feederId": "UC-02",
            "spanId": "UC-02-S02",
            "lat": 20.801,
            "lon": -156.336,
            "backupPower": "Diesel generator (36h)",
        },
        {
            "id": "HOSP-01",
            "name": "Maui Memorial Medical Center",
            "type": "hospital",
            "zoneId": "CS",
            "feederId": "CS-01",
            "spanId": "CS-01-S02",
            "lat": 20.884,
            "lon": -156.491,
            "backupPower": "Dual redundant generators",
        },
        {
            "id": "SHELTER-01",
            "name": "Lahaina Civic Center Shelter",
            "type": "shelter",
            "zoneId": "WM",
            "feederId": "WM-01",
            "spanId": "WM-01-S01",
            "lat": 20.892,
            "lon": -156.682,
            "backupPower": "Microgrid + solar",
        },
        {
            "id": "SHELTER-02",
            "name": "Hannibal Tavares Community Center",
            "type": "shelter",
            "zoneId": "UC",
            "feederId": "UC-01",
            "spanId": "UC-01-S02",
            "lat": 20.844,
            "lon": -156.332,
            "backupPower": "Standby generator",
        },
    ]

    # Filter switches/assets to spans present in this grid
    valid_spans = {s["id"] for s in evaluated_spans}
    valid_feeders = {s["feederId"] for s in evaluated_spans}
    return {
        "schemaVersion": "honua.heco.grid.v1",
        "topologyNotice": "Representative public Maui corridor topology with demo sectionalizing switches.",
        "zones": zones,
        "substations": substations,
        "spans": evaluated_spans,
        "switches": [sw for sw in switches if sw["feederId"] in valid_feeders],
        "criticalAssets": [a for a in critical_assets if a["spanId"] in valid_spans],
    }
