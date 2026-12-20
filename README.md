# honua-nvidia-packs

`honua-nvidia-packs` provides the `honua_nvidia` compute package that runs NVIDIA and ECMWF weather models and hands their output to `honua-fire` as plain files. It contains no scoring, statistics, or claims; those live in `honua-fire`.

The runtime dependencies are `honua-fire` (resolved from `../honua-fire`), `xarray`, and `numpy`, with an optional `gym` extra (`nemo-gym` on Python 3.14 or later). The package holds the job contract (`contract`), GeoNeMo knowledge-base entries (`gkb`), station sampling (`earth2`), agent session scoring and its NeMo Gym resources server (`gym`, `gym_server`), Inspect evaluation log export (`sessionlog`), the fire-weather pack (`fire_weather`), and its forecast engines (`engine`).

Earlier demos and experiments from before the rebuild are kept at the git tag `archive-2026-12-14-czu`.

## Model weights and licences

No model weights are stored in this repository. AIFS weights are published by ECMWF under CC-BY-4.0 and are a Python pickle; they are loaded only after the checkpoint SHA-256 matches the model card. FourCastNet 3 cannot be run until its model card carries a weights hash.

## Offline checks

```bash
UV_OFFLINE=1 uv sync --extra dev
UV_OFFLINE=1 uv run pytest -q
UV_OFFLINE=1 uv run ruff check src tests
UV_OFFLINE=1 uv run ruff format --check src tests
UV_OFFLINE=1 uv run mypy
```
