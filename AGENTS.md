# AGENTS.md

`honua-nvidia-packs` is the compute side of the fire-science guardrails: adapters that run NVIDIA models and hand
their output to `honua-fire` as plain files. It holds no scoring, no statistics and no claims; those live in `honua-fire`.

## Rules

- This package imports `honua-fire`. `honua-fire` never imports this package.
- Build to `docs/API.md`. The files under `tests/standard/` and `docs/API.md` belong to the outside checker: commit them unchanged.
- The job contract in `src/honua_nvidia/contract.py` repeats the server's tool-author surface. Do not add to it, rename in it or remove from it; `tests/standard/test_server_contract.py` compares the two.
- Nothing is made up. A missing input, package, file or weights hash is a refusal with a reason, never a default, a zero or a synthetic stand-in.
- No result number, benchmark figure or claim about model skill in any file of this repository. Numbers come from a `honua-fire` evidence bundle.
- No network call, cloud call, download or spend in tests. Code that reaches the network goes through the outbound guard of `honua-fire`.
- No pickle, joblib or dill. Model weights are loaded only after their SHA-256 has been compared with the model card.
- Everything that was in this repository before the rebuild is kept at the tag `archive-2026-12-14-czu`. Code comes back only for a named adapter, with a test against a published or hand-derivable value.
- Run `uv run pytest -q`, `uv run ruff check src tests` and `uv run mypy` before finishing.
- Commits use the repository's configured identity, without AI attribution.
