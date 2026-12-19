# honua-nvidia-packs

`honua-nvidia-packs` provides the `honua_nvidia` compute package that runs NVIDIA models and hands their output to `honua-fire` as plain files. It contains no scoring, statistics, or claims; those live in `honua-fire`.

The only runtime dependency is `honua-fire` (resolved from `../honua-fire`). Stage 7a holds the package frame and the job contract (`honua_nvidia.contract`) only. Scored agent sessions can be written as Inspect JSON evaluation logs with `honua_nvidia.sessionlog`.

Earlier demos and experiments from before the rebuild are kept at the git tag `archive-2026-12-14-czu`.

## Offline checks

```bash
UV_OFFLINE=1 uv sync --extra dev
UV_OFFLINE=1 uv run pytest -q
UV_OFFLINE=1 uv run ruff check src tests
UV_OFFLINE=1 uv run ruff format --check src tests
UV_OFFLINE=1 uv run mypy
```
