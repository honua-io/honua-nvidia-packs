# honua-nvidia-packs: what to build

Version 4 (stages 7a, 7c and 7b). Text marked **(v4)** is new or changed since version 3; **(v3)** and **(v2)** mark what those versions brought. This file belongs to the outside checker. Commit it unchanged.

The package is `honua_nvidia`, under `src/honua_nvidia/`. It is the compute side: it runs NVIDIA models and hands
their output to `honua-fire` as plain files. **(v4)** It holds three modules: the job contract (stage 7a), entries for the
GeoNeMo knowledge base (stage 7c), and the Earth-2 adapter's sampling (stage 7b). The code that starts a model on a GPU
comes in stage 8, where it can be run, and is not to be started.

## Layout

```
AGENTS.md  LICENSE  README.md  pyproject.toml  uv.lock  .gitignore
docs/API.md
src/honua_nvidia/__init__.py      __version__ and nothing else
src/honua_nvidia/contract.py      the job contract
src/honua_nvidia/gkb.py           entries for the GeoNeMo knowledge base            (v4: listed)
src/honua_nvidia/earth2.py        model output taken at stations, as predictions    (v4)
src/honua_nvidia/data/gkb/        the claim schema and its manifest, of the standard (v4: listed)
tests/claims_allow.toml           backing for numbers in your text
tests/standard/                   the checker's files
tests/test_*.py                   your tests
```

Nothing else is tracked. Everything that was in the repository before is kept at the tag `archive-2026-12-14-czu`.

`pyproject.toml`: project name `honua-nvidia-packs`, version `0.3.0`, Python `>=3.11,<3.15`, the range of earth2studio **(v4)**, licence Apache-2.0,
build backend hatchling, the wheel holds the package `honua_nvidia`. The runtime dependencies are `honua-fire`, `xarray` and `numpy` **(v4: the last two, approved by the owner)**;
`honua-fire` is taken from the local folder `../honua-fire` through `[tool.uv.sources]` (not editable). The extra `dev` holds
`pytest`, `ruff` and `mypy`. There is no script entry. The ruff and mypy settings are those of `honua-fire`
(`mypy` strict on `src/honua_nvidia`). **(v2)** The lock file is made for Linux only, the one platform these adapters
run on: `[tool.uv]` holds `environments = ["sys_platform == 'linux'"]`. No ruff rule is switched off for a file and no
file is left out of formatting: the files of the standard now keep the line length themselves.

## contract.py (the job contract; tag JOB)

A GPU job on Honua Server calls a tool as `execute(context) -> GpResult`. The server's harness owns that contract.
This module repeats its tool-author surface, so that a tool written and tested here runs unchanged on the server.
`tests/standard/server_contract_snapshot.json` records the server's surface, and `tests/standard/test_server_contract.py`
compares this module with it.

```python
class GpStatus:            SUCCEEDED = "succeeded"; FAILED = "failed"
class GpResult:            status: str; message: str | None = None        # frozen dataclass
    succeeded(message=None) -> GpResult      failed(message) -> GpResult      ok -> bool
class Artifact:            name: str; path: Path; size_bytes: int          # frozen dataclass
class OutputSizeExceeded(RuntimeError)
class OutputSink:          __init__(*, max_total_bytes); add_artifact(name, path) -> Artifact
                           artifacts -> tuple[Artifact, ...]; total_bytes -> int; max_total_bytes -> int
class ProgressReporter(Protocol):   report(pct, phase)
class Logger(Protocol):             info(message); warn(message)
class JobCancelled(RuntimeError)
class CancellationToken:   cancel(); is_cancelled -> bool; raise_if_cancelled()
class GpContext:           params, inputs, client, output, progress, log, cancellation, workdir   # frozen dataclass

def local_context(params: Mapping[str, Any], inputs: Mapping[str, Path], workdir: Path, *, max_total_bytes: int) -> GpContext
```

Behaviour of the ten classes is the server's, to the letter:

- `GpResult.failed` refuses an empty message with `ValueError`. `ok` is true only for `succeeded`.
- `OutputSink` refuses a `max_total_bytes` that is not positive (`ValueError`).
- `add_artifact` refuses, with `ValueError`, a name that is empty, is `.` or `..`, or contains `/`, `\` or `:`; and a name
  already registered, compared without regard to case. It refuses a path that is not a file with `FileNotFoundError`.
  It refuses with `OutputSizeExceeded` when the file would take the total above the cap; the sink is then unchanged.
  Otherwise it records the artifact with the file's size and returns it.
- `CancellationToken.raise_if_cancelled` raises `JobCancelled` once `cancel` was called.
- The field `client` of `GpContext` has the annotation of the server (`"HonuaClient | None"`, with the import under
  `TYPE_CHECKING`). The package does not depend on `honua_sdk`; one mypy override for that module may be added.
- The default of `GpContext.workdir` is the server's.

`local_context` builds a context for a run outside the server: `client` is `None`, the logger writes lines to stderr
in the server's form (`[tool] INFO  ...`, `[tool] WARN  ...`), the progress reporter logs through it with the
percentage clamped to 0 to 100, and the cancellation token is fresh. It refuses, with `ValueError`: a `workdir` that
is not an existing folder; an input whose path is not an existing file; `params` or `inputs` that is not a mapping;
and a `max_total_bytes` that is not a positive `int` (a `bool` is refused). There is no default cap: the caller states
it. The mappings are copied, so a later change of the caller's dictionaries does not reach the context. **(v2)** The
copies are plain dictionaries, one level deep; an input given as a string or another path-like value becomes a `Path`,
and any other value is refused. `OutputSink` itself keeps the server's test of its cap to the letter. The module has no
`from __future__ import annotations`, so that the three quoted annotations stay as the server writes them.

This module has no network code, reads no environment variable, stages no input and uploads nothing: on the server
the harness does that, and outside it the caller hands over local files.

## __init__.py

`__version__ = "0.3.0"`, equal to the version in `pyproject.toml`, and `__all__ = ["__version__"]`.

## README.md

At most 25 lines: what the package is for (two sentences), that it depends on `honua-fire`, that stage 7a holds the
job contract only, where the earlier content is kept (the tag), and the offline check command. No result number, no
model-skill statement, and none of the words the wording lint lists.

## gkb.py (entries for the GeoNeMo knowledge base; tag GKB) **(v3)**

GeoNeMo keeps findings as Markdown with a YAML front matter and three headings, and lets a pack add its own structure
under a namespaced key of `extensions`. This module turns one honua-fire evidence bundle into one such entry. It writes
text and sends nothing: publishing is the caller's step, through GeoNeMo's own client or tool. Every sentence and number
of the entry comes from the bundle or from honua-fire; the module adds none of its own but the one fixed sentence below.

```python
CLAIM_NAMESPACE = "honua.fire-claim/v1"
GKB_SCHEMA = "1.0"

def claim_extension(claim: Claim, receipt: Receipt) -> dict[str, object]
def claim_artifact(bundle: Path, *, artifact_id: str, project_id: str, visibility: str, created_at: datetime,
                   confidence: float, evidence_uri: str) -> str
```

`Claim` is `honua_fire.claims.Claim`, `Receipt` is `honua_fire.bundle.Receipt`. Ceiling 220 lines. The module imports
`honua_fire`, the standard library and nothing else (no YAML package: the front matter is written as below).

`claim_artifact` reads the bundle file once, replays it with `honua_fire.bundle.replay_bundle`, and takes the claim with
`honua_fire.report.bundle_claim` from the same bytes. It refuses, with `ValueError`, and returns nothing:

- a `bundle` that is not a `Path` to an existing file;
- an `artifact_id` or `project_id` that is not a string matching `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`;
- a `visibility` other than `private`, `shared` or `public`;
- a `created_at` that is not a `datetime` with a time zone;
- a `confidence` that is not an `int` or `float` from 0 to 1 (a `bool` is refused). There is no default: GeoNeMo requires
  the field, honua-fire does not compute one, so the caller states it and the entry says so;
- an `evidence_uri` that is not a non-empty string without white space;
- a bundle whose replay receipt has any problem or a level other than `L2_RECOMPUTED` (a `BundleError` of honua-fire is
  a `ValueError` and passes through);
- `visibility` `public` for a claim that carries the stamp `SYNTHETIC`.

The text returned, exactly (lines joined by a line feed, with one at the end):

```
---
<the fourteen front-matter lines>
---
<empty>
# <title>
<empty>
## Finding
<empty>
<the claim's wording, unchanged>
<empty>
## Evidence
<empty>
- Evidence bundle: <evidence_uri>
- Bundle SHA-256: <receipt.bundle_sha256>
- Evidence level: L2_RECOMPUTED
- Contract digest: <claim.contract_digest>
- Run: <claim.run_id>
- Check <check>: <STATUS>            one line per check of the claim, in the claim's order
<empty>
## Limitations
<empty>
- <text>                             one line per item of claim.does_not_show, then per item of honua_fire.bundle.NOT_SHOWN
- The confidence value was stated by the publisher of this entry. honua-fire did not compute it.
```

`<title>` is `<study_id>: <contract_id>: <VERDICT>`.

A front-matter line is `<key>: <value>`, the value written with
`json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(", ", ": "), allow_nan=False)` (JSON of this form is
YAML). The keys, in this order:

| Key | Value |
|---|---|
| `gkb_schema` | `"1.0"` |
| `artifact_id`, then `document_type`, `kind` | the argument; `"finding"`; `"inference"` |
| `project_id`, `visibility` | the arguments |
| `title` | the title |
| `summary` | the claim's wording |
| `source` | `{"name": "honua-fire", "version": honua_fire.__version__}` |
| `created_at` | the argument in UTC as `YYYY-MM-DDTHH:MM:SSZ` |
| `confidence` | the argument as a float |
| `tags` | `"honua-fire"`, the verdict in lower case, then each stamp in lower case, in the claim's order |
| `evidence` | one item: `{"media_type": "application/zip", "role": "evidence-bundle", "sha256": <bundle_sha256>, "uri": <evidence_uri>}` |
| `extensions` | `{CLAIM_NAMESPACE: claim_extension(claim, receipt)}` |

`claim_extension` returns exactly the keys of the schema file, taken from the claim (`claim_schema` is its
`schema_version`; `verdict`, `metric`, `rule`, each stamp and each check status as their string values; `checks` as a list
of `{"check", "status"}`) and from the receipt (`bundle_sha256`, `evidence_level`), with `honua_fire_version`. It refuses
a receipt with a problem or without a level.

Data files, written by the checker, commit unchanged: `data/gkb/honua.fire-claim-v1.schema.json` (the JSON Schema of the
extension) and `data/gkb/manifest.yaml` (GeoNeMo's registry form, with the digest of the schema's compact JSON). The wheel
carries both.

## Changes in version 3

Stage 7c: the module `gkb.py`, its two data files, the rule tag `GKB`. `contract.py` and `__init__.py` do not change.
The three tests owed from stage 7a are added in this stage.

## earth2.py (model output taken at stations; tag E2) **(v4)**

Earth-2 models give their output as one array per variable on a latitude-longitude grid, with a forecast start time and a
lead time (earth2studio 1.0.0: an `xarray.Dataset` with the dimensions `time`, `lead_time`, `lat`, `lon`). The scoring is
honua-fire's and it works on stations. This module takes the grid values at stations and writes them as a honua-fire
prediction set. It starts no model, reads no file and uses no network; it imports `xarray`, `numpy`, `honua_fire` and
the standard library only. Ceiling 300 lines.

```python
class Station:   id: str; lat: float; lon: float                                         # frozen dataclass
class Sample:    station: str; issued_at: datetime; valid_at: datetime; lead_hours: int; value: float   # frozen dataclass

def unit_id(namespace: str, station: str, valid_at: datetime, lead_hours: int) -> str
def wind_speed(data: xr.Dataset, *, u: str = "u10m", v: str = "v10m", name: str = "ws10m") -> xr.Dataset
def sample(data: xr.Dataset, stations: Sequence[Station], variable: str) -> tuple[Sample, ...]
def to_predictions(samples: Sequence[Sample], *, arm: str, units: str, run_id: str, namespace: str,
                   clusters: Mapping[str, str], synthetic: bool) -> PredictionSet
```

`Station` refuses, with `ValueError`: an `id` that is not a string matching `^[a-z0-9][a-z0-9_]{0,63}$`; a `lat` or `lon`
that is not a finite `int` or `float` (a `bool` is refused); a `lat` outside -90 to 90; a `lon` outside -180 to 360. It
stores both as floats.

`unit_id` is `<namespace>:<station>@<valid_at in UTC as YYYYMMDDTHHMMZ>/f<lead_hours, three digits>`. One station at one
valid time is a different unit at each lead time.

`sample` takes the value of the nearest grid point, and nothing else: no interpolation, no averaging, no filling.

- The variable's dimensions must be exactly `time`, `lead_time`, `lat`, `lon`, in any order. Another dimension (an
  ensemble, a batch) is refused: this stage handles one forecast per start time.
- `time` is a `datetime64` axis of whole seconds and `lead_time` a `timedelta64` axis of whole hours, not negative; both
  non-empty, without a missing or repeated value. `issued_at` is the `time`, `valid_at` is `time` plus `lead_time`, both in UTC.
- `lat` and `lon` are numeric, finite, with at least two values, strictly rising or strictly falling. `lat` lies within
  -90 to 90, `lon` within -180 to 360 and spans less than 360.
- The nearest latitude is the one with the smallest absolute difference. The nearest longitude is the one with the
  smallest difference on the circle (a station at -122.38 and a grid value of 237.5 are 0.12 apart). Of two equally near
  values the one with the lower index is taken.
- A station is outside the grid, and refused, when its nearest latitude or longitude is farther away than the largest
  step of that axis.
- A value that is not finite is refused. So are an empty list of stations, two stations with one `id`, a `data` that is
  not a `Dataset`, and a variable it does not hold. Every refusal is a `ValueError` and nothing is returned.
- The result is ordered by station id, then `issued_at`, then `lead_hours`. Values are Python floats of the stored value.

`wind_speed` returns a new `Dataset` with one more variable, `numpy.hypot` of the two named components. It refuses a
component that is absent, components with different dimensions, and a `name` that exists.

`to_predictions` builds the prediction set with `honua_fire.predictions.make_predictions`, with the column `issued_at`.
The unit id is `unit_id(namespace, sample.station, sample.valid_at, sample.lead_hours)`. The cluster id is
`clusters[<the valid date in UTC as YYYY-MM-DD>]`: the study states which days belong together, the module does not
guess. It refuses an empty list of samples, a date that `clusters` does not hold, and a `namespace` that does not match
`^[a-z][a-z0-9_]*$`; everything else is refused by honua-fire, whose `FormatError` is a `ValueError` and passes through.
No argument has a default.

## Changes in version 4

Stage 7b: the module `earth2.py`, the rule tag `E2`, the dependencies `xarray` and `numpy`, the Python range. The top of
this file now names all three modules. gkb.py: no change of behaviour; its text "reads the bundle file once" means it
reads the file's bytes once and replays the same path. The lock file may be made with the package index reachable
(`uv lock`), once; every other command runs with no network.
