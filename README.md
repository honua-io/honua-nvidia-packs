# honua-nvidia-packs

Open-source (**Apache-2.0**) NVIDIA `GeoNeMo` GPU Geoprocessing Job Packs for **Honua Server** running on **AWS Batch Managed GPU** (`RuntimeProfiles.NvidiaGpu`, scale-to-zero `min_vcpus = 0`, zero standalone EC2 servers).

## What's Inside

- **`worker-nvidia-geoai/Dockerfile`** — CUDA + Python + NVIDIA `GeoNeMo` (`packs/clay` + `packs/sentinel`) + GDAL + `s5cmd` (S3 model weight sync to local `/work/models`) running non-root (`uid 1001`) with `AWS_EC2_METADATA_DISABLED=true`.
- **`packs/wildfire_burn_impact/`** — Declarative `pack.json` + `execute(context: GpContext) -> GpResult` tool fusing NVIDIA GeoNeMo Clay foundation-model embeddings with Sentinel-2 spectral dNBR (`0.65 Clay + 0.35 dNBR`), spatial joins against **Maui County TMK Parcels** (`sliver_edge_flag` `<10%` / `<5m`) and building footprints, and **3-layer drill-down provenance** (`trace.json` + `provenance.json` + feature-level lineage columns).
- **`poc/lahaina_2023/`** — Verified AWS Open Data Earth Search STAC (`S2A_4QGJ_20230803_0_L2A` vs `S2A_4QGJ_20230813_0_L2A`, `us-west-2`), real Maui TMK parcel seeder, local runner, and USGS/MTBS IoU scorecard evaluator.
- **`poc/viewer/`** — `@honua/sdk-js` + MapLibre **Impact Intelligence Dashboard** using `<honua-swipe-control>`, `@honua/sdk-js/exploration`, cross-filtered totals/charts, and the Click-to-Identify Provenance Inspector.
- **`packs/gpu_raster_ops/`** — Tiled PyTorch CUDA/CPU raster and terrain geoprocessing pack (`surface.hillshade`, `surface.viewshed`, `raster.zonal-statistics`) with strict NoData propagation, single-pass COG compression, and 3-layer provenance.
- **`poc/aws_batch/`** — Ready-to-run AWS Batch Managed GPU bootstrap & job submission scripts for Spot GPU queues (`us-west-2`; configure via `AWS_ACCOUNT_ID`).

## Quickstart (Offline Unit Tests)

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

## Quickstart (`@honua/sdk-js` Impact Intelligence Dashboard)

```bash
cd poc/viewer
npm install
npm run dev
```

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
