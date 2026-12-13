---
name: geonemo-postfire-triage
description: "Use when an agent must triage structure-level wildfire damage after an incident by choosing commercial-safe post-event imagery, previewing and dispatching a GeoNeMo foundation-model triage pack, and reporting conformal destroyed/intact/human-review buckets with honest imagery-lag and sensor caveats."
---

# GeoNeMo Post-Fire Structure Triage

Rank structures inside a fire perimeter as likely destroyed, likely intact, or
needing human review, using the sensor cascade that held up in blind
cross-fire tests. The output is a triage queue for damage-inspection crews. It
does not replace a field inspection.

## 1. Pick imagery with the proven sensor cascade

Look for imagery in this order and stop at the first tier that covers the AOI:

1. **Immediate public-domain emergency-response aerial imagery** (for example
   NOAA NGS Emergency Response Imagery, 6.2–7.5 cm GSD, flown within days of
   containment). In blind tests, a model trained on one urban-WUI fire and
   scored on the other scored AUC `0.9966` and `0.9973`. Spatial CV on the
   training fire reached `0.9978`. About 90% of structures were auto-triaged
   at 99.4–99.5% singleton accuracy.
2. **Sentinel-2 L2A (10 m) pre/post change with 4x sub-patch GeoNeMo Clay
   v1.5 spatial tokens + BOA-harmonized spectral features.** Use this tier when
   no immediate aerial imagery exists, or to direct reconnaissance aircraft.
   Native 10 m Sentinel-2 `8x8 = 80 m` ViT patches sit above the universal
   `P_ViT / D_roof ~= 3.5–4.5` phase transition (`P_ViT / D_roof ~= 5.6` for
   typical residential roofs), which caused legacy 320 m / CLS Clay to trail
   pixel spectral baselines. Always use the audited zero-retraining **4x
   sub-patch recipe**:
   - Crop compact `72x72` native 10 m windows and run on-GPU bilinear
     `F.grid_sample(..., align_corners=False)` `4x` upsampling to `256x256`
     (`subpatch_upsample_factor=4`), shrinking effective ViT patch size from
     `80 m` to `20 m` (`P_ViT / D_roof ~= 1.4`) with each building centroid
     aligned within `0.5` output px of ViT patch `(15, 15)` center
     `(123.5, 123.5)`.
   - Pass **true physical `gsd = 10.0` m** metadata to Clay v1.5 (never
     override with nominal `2.5 m`) and pool exact building-centered `ctr1`
     (`1x1`) + `ring3` (`3x3` surround excl. center) tokens
     (`token_pooling="ctr1_plus_ring"`, with `ctr1_minus_ring` available in the
     same forward pass at zero extra GPU cost).
   - Across 39 unseen California wildfires (`20,442` inspections, zero
     target-fire peeking), `4x GeoNeMo + BOA Spectral` achieved `0.976`
     (First 15, `15W/0L`) and `0.972` (Next 24, `18W/6L`; `33W/6L` overall,
     Wilcoxon `p = 0.00002`) vs legacy 320 m Clay (`0.964 / 0.961`), and
     collapsed `-17` to `-20 pp` (`100 m` pairs to chance) under a `+100 m`
     spatial-shift placebo.
3. **Active blind-spot aircraft tasking (`15%`-area rule).** When immediate
   aerial coverage is partial or flight hours are limited, rank `500 m`
   tasking cells using zero-target-label optical blind-spot risk: targeting the
   top **`15%` of fire area** captures **`~61.7%`** of hidden optical false
   negatives (`+17.7 pp` over structure-density ranking alone).
4. Report **dNBR alone** only as a labelled baseline — never as a standalone
   destroyed/intact triage output — **except** retain raw BOA-corrected `dNBR`
   alongside `4x` GeoNeMo whenever light partial exterior scorch
   (`Affected 1–9%`, `Minor 10–25%`) is in scope (see Section 2).

Discover scenes with `search_stac_catalog`, using an explicit WGS84 `bbox`, a
`datetime` interval, `collections`, `maxCloudCover`, an allowlisted
`catalogId`, and `limit <= 20`. When the `eo-gpu` profile is not advertised,
use `list_layers`. Before you pick a scene, verify its `id`, `datetime`,
`cloudCover`, `s2:processing_baseline` / `earthsearch:boa_offset_applied`, and
allowlisted `selfHref`.

## 2. Enforce the source, radiometry, and operational guardrails

- **Commercial-safe licenses only.** Use only public-domain, CC0, CC BY,
  Apache-2.0, MIT or OpenMDW sources. Refuse any `CC-BY-NC-*` or other
  non-commercial imagery, including popular open-data disaster programs and
  community aerial mosaics published under non-commercial terms. Name the
  license that blocked the source.
- **Mandatory ESA Sentinel-2 `PB >= 04.00` `-1000` BOA harmonization.** Check
  `s2:processing_baseline` (and `_N(\d{4})_` in scene IDs/hrefs) together with
  `earthsearch:boa_offset_applied` before computing spectral indices or Clay
  embeddings. Subtract `1000` DN (flooring valid positive pixels at `1` DN,
  preserving `0` nodata) **only** when `PB >= 04.00` AND
  `earthsearch:boa_offset_applied` is **not** `true`. Never double-subtract
  already-corrected COGs; verify dark-pixel blue-band `p01 < 500` DN
  (`> 850` DN indicates an unharmonized PB04+ offset).
- **Never trust raw zero-shot embeddings alone.** Zero-shot Clay on 0.6 m
  aerial imagery scored AUC `0.82`, below dNBR at `0.92` on the same fire, and
  unsupervised cosine distance on 10 m S2 flags seasonal snow/phenology shifts
  as change unless projected through a supervised damage probe. Use only the
  supervised, calibrated triage head that the pack release declares.
- **Retain raw BOA-corrected `dNBR` for light exterior scorch
  (`Affected` / `Minor`).** Binary destroyed-roof `4x` GeoNeMo probes learn
  structural collapse (`Major 26–50%` AUC `0.876` vs BOA `dNBR` `0.858`),
  whereas raw BOA-corrected `dNBR` still leads light exterior/yard scorch
  (`Affected 1–9%`: `0.801` vs `0.774`; `Minor 10–25%`: `0.829` vs `0.804`).
  Always retain raw BOA `dNBR` alongside `4x` GeoNeMo when partial/light damage
  grades are evaluated.
- **Skip Sentinel-1 C-band SAR under heavy tree canopy (and gate strictly for
  missing/stale optical).** Under dense coastal redwood canopy it scored AUC
  `0.54` and added no value to the fusion. Do not request it as a cloud-cover
  fallback under heavy canopy. Even in open/suburban WUI where C-band exhibits
  an empirical positive backscatter shift (`+dVH/+dVV`), route clear optical
  directly to `4x` GeoNeMo and reserve VIIRS/SAR fallbacks strictly for
  missing or clouded optical regimes rather than linearly blending them over
  clear optical.
- **Disclose imagery capture lag.** Report the post-event acquisition date
  and the days since containment. Imagery taken many months later, such as a
  routine aerial survey flown about two years later, mixes rebuilding and
  debris removal into the signal. In one test, almost half of an apparent
  lift came from 21-month-late imagery. Label such a run "hindsight" and never
  present it as immediate triage.
- **Use damage-inspection points only as labels or masks.** Point-level
  damage-inspection records (for example CAL FIRE DINS) are the target. Never
  feed their field-only attributes back in as model inputs.

## 3. Preview before you dispatch

1. Keep `aoi_geojson` tight to the burned perimeter plus a small buffer.
2. Run the `dry_run_plan` preview before any GPU dispatch. It takes the
   `validate_plan` partial-plan input. Read `estimatedTiles`, `estimatedGpuMinutes`,
   `requiresHeavyOperationConfirmation`, `selectedRuntime` and
   `routingReason`.
3. Check that the foundation-model pack routes to a native-BF16 runtime
   profile (`gpu-nvidia-heavy`, Ampere/Ada NVIDIA A10G or L4 with compute
   capability `>= 8.0`). Native BF16 + FlashAttention-2 runs `4x` sub-patch
   Clay v1.5 at `~63.9 chips/s` (**`21.6x` faster** than Turing T4 at
   `2.96 chips/s`). If the preview shows a profile without native BF16, stop
   and report the mismatch. Do not retry with overrides.
4. Dispatch with `start_process`, or with `execute_plan` when `eo-gpu` is not
   advertised. Pass a deterministic `idempotencyKey` such as
   `postfire:<incident>:<postSceneId>:<aoiHash>`. Never pass `resourceHints`,
   and never pass inputs that the process catalog does not declare. If you get
   a `proposalId`, wait for human approval. Use `cancel_job` for a run that
   targets the wrong scene.

## 4. Report conformal triage buckets with containment & `FOR`/`FNR` guardrails

1. Present each structure as a **Mondrian (class-conditional) 90% conformal**
   bucket: `auto-destroyed`, `auto-intact` or `human-review`. Report the
   auto-triage rate and the singleton accuracy next to the bucket counts.
2. **No pre-containment auto-clear.** Gate `auto-intact` / Auto-Clear strictly
   on external incident containment confirmation. VIIRS staleness heuristics
   (`stale < 10%`) are **not** containment and failed on Day +14 when
   uncontained fires later made catastrophic runs (e.g. Day +22). While a fire
   is uncontained or heavily clouded, route structures to `human-review`
   instead of auto-clearing.
3. **Report BOTH `FOR` and `True FNR` explicitly (never conflate them).**
   - `FOR` (False Omission Rate) = `missed_destroyed / n_auto_clear` =
     `P(Destroyed | Auto-Clear)`.
   - `True FNR` (False Negative Rate) = `missed_destroyed / n_destroyed` =
     `P(Auto-Clear | Destroyed)` — the quantity class-conditional conformal
     calibration bounds (`<= alpha`).
   - Always report the cleared-eligible vs gated-to-review fire denominator
     (for example, Day +30 containment-gated pooled `alpha = 0.05` achieved
     `FOR = 1.60%` and `True FNR = 1.89%` across `31` cleared-eligible fires
     with `7` uncontained/cloudy fires gated to review, `0/31` > `5%` FOR).
4. If the completed artifacts do not include calibrated conformal sets, say
   so. Route every structure to `human-review` and do not invent
   auto-triage claims.
5. Keep the server-stamped provenance verbatim: `sources[].sourceId`,
   `releaseLockDigest`, `runtimeImageDigest`, `weightsSha256` and
   `computeDevice`. Also keep the imagery tier used (`4x` sub-patch config &
   BOA harmonization status when on Sentinel-2) and the capture-lag statement.
6. Promote a verified triage Layer only through `publish_result` with the
   terminal job `sourceId`. That files a human-approved publication proposal.

## Anti-patterns

- **Using non-commercial imagery** (`CC-BY-NC-*`) or any source with an
  unknown license, even for a "quick look".
- **Skipping PB04+ `-1000` BOA harmonization** or double-subtracting already
  harmonized (`earthsearch:boa_offset_applied=true`) Sentinel-2 COGs.
- **Using native 10 m CLS / 320 m pooled Clay** for parcel triage instead of
  `4x` sub-patch (`ctr1` + `ring3`, `gsd=10.0`), or running on non-BF16 T4
  GPUs (`21.6x` slower).
- **Shipping raw zero-shot embedding similarity** as damage evidence, dropping
  raw BOA `dNBR` when light scorch (`Affected`/`Minor`) is in scope, or
  falling back to Sentinel-1 C-band SAR under heavy canopy.
- **Auto-clearing before external containment** based on VIIRS staleness
  alone, or mislabelling `FOR` as `FNR` / hiding gated-to-review denominators.
- **Hiding imagery lag**, which presents months-late hindsight imagery as
  immediate post-event triage.
- **Skipping the dry-run preview**, passing `resourceHints`, or dispatching
  without an `idempotencyKey`.
- **Collapsing conformal sets** into a single confident label, dropping the
  `human-review` bucket, or treating triage output as a completed field
  inspection.
- **Claiming a job ran or a Layer was published** when the tool results do not
  show it.
