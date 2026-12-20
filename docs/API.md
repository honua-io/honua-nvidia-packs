# honua-nvidia-packs: what to build

Version 16; the sections "Changes in version 14", "15" and "16" at the end say what is newer than the text below. Through version 13 (stages 7a, 7c, 7b, 9a, 7d, 9b, 7e, 8b, 8c and 8d). Text marked **(v13)** is new since version 12, **(v12)** since version 11, **(v11)** since version 10; **(v10)** to **(v2)** mark what those versions brought. This file belongs to the outside checker. Commit it unchanged.

The package is `honua_nvidia`, under `src/honua_nvidia/`. It is the compute side: it runs NVIDIA models and hands
their output to `honua-fire` as plain files. It holds eight modules **(v10; the list under Layout is the rule)**, among them: the job contract (stage 7a), entries for the
GeoNeMo knowledge base (stage 7c), the Earth-2 adapter's sampling (stage 7b), and the scoring of an agent's session (stage 9a). The code that starts a model on a GPU
comes in stage 8, where it can be run, and is not to be started.

## Layout

```
AGENTS.md  LICENSE  README.md  pyproject.toml  uv.lock  .gitignore
docs/API.md
src/honua_nvidia/__init__.py      __version__ and nothing else
src/honua_nvidia/contract.py      the job contract
src/honua_nvidia/gkb.py           entries for the GeoNeMo knowledge base            (v4: listed)
src/honua_nvidia/earth2.py        model output taken at stations, as predictions    (v4)
src/honua_nvidia/gym.py           the score of an agent's session                   (v5)
src/honua_nvidia/gym_server.py    the NeMo Gym resources server around it           (v7)
src/honua_nvidia/fire_weather.py  the fire-weather pack the server's harness calls   (v10)
src/honua_nvidia/engine.py        FourCastNet 3 through earth2studio                 (v10)
src/honua_nvidia/data/gkb/        the claim schema and its manifest, of the standard (v4: listed)
src/honua_nvidia/data/gym/        the tasks, of the standard                        (v5)
src/honua_nvidia/sessionlog.py    a session as an Inspect log                       (v14)
tests/claims_allow.toml           backing for numbers in your text
tests/fixtures/                   small files your tests read                       (v15)
tests/standard/                   the checker's files
tests/test_*.py                   your tests
```

Nothing else is tracked. Everything that was in the repository before is kept at the tag `archive-2026-12-14-czu`.

`pyproject.toml`: project name `honua-nvidia-packs`, version `0.3.0`, Python `>=3.11,<3.15` **(v9: back to the range of version 4. Version 7 had raised the floor to 3.14 for NeMo Gym; that was the standard's fault, because the GPU worker image that runs these packs is built on a PyTorch image with an older Python. The extra `gym` is now `nemo-gym>=0.7,<0.8; python_version >= '3.14'`: on an older Python it installs nothing, and `gym_server.py` is then not importable, which is as intended)**, licence Apache-2.0,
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
a receipt with a problem, **(v6)** a receipt whose level is not `L2_RECOMPUTED`, and a receipt whose `run_id`,
`contract_digest` or `verdict` is not the claim's: an extension is built only from a recomputed receipt of that very claim.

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
class Sample:    station: str; init_at: datetime; valid_at: datetime; lead_hours: int; value: float     # frozen dataclass (v6: init_at)

def unit_id(namespace: str, station: str, valid_at: datetime, lead_hours: int) -> str
def wind_speed(data: xr.Dataset, *, u: str = "u10m", v: str = "v10m", name: str = "ws10m") -> xr.Dataset
def sample(data: xr.Dataset, stations: Sequence[Station], variable: str) -> tuple[Sample, ...]
def to_predictions(samples: Sequence[Sample], *, arm: str, units: str, run_id: str, namespace: str, delay_hours: int,
                   clusters: Mapping[str, str], synthetic: bool) -> PredictionSet
```

`Station` refuses, with `ValueError`: an `id` that is not a string matching `^[a-z0-9][a-z0-9_]{0,63}$`; a `lat` or `lon`
that is not a finite `int` or `float` (a `bool` is refused); a `lat` outside -90 to 90; a `lon` outside -180 to 360. It
stores both as floats.

`unit_id` is `<namespace>:<station>@<valid_at in UTC as YYYYMMDDTHHMMZ>/f<lead_hours, three digits>`. **(v6)** A `valid_at`
not on a whole minute is refused, so that two times never share one id. One station at one
valid time is a different unit at each lead time.

`sample` takes the value of the nearest grid point, and nothing else: no interpolation, no averaging, no filling.

- The variable's dimensions must be exactly `time`, `lead_time`, `lat`, `lon`, in any order. Another dimension (an
  ensemble, a batch) is refused: this stage handles one forecast per start time.
- `time` is a `datetime64` axis of whole seconds and `lead_time` a `timedelta64` axis of whole hours, not negative; both
  non-empty, without a missing or repeated value. **(v6)** `init_at` is the `time`, the start of the model run, and `valid_at` is `time` plus `lead_time`, both in UTC.
- `lat` and `lon` are numeric, finite, with at least two values, strictly rising or strictly falling. `lat` lies within
  -90 to 90, `lon` within -180 to 360 and spans less than 360. **(v6)** The steps of an axis are equal: an axis on which a
  step differs from the first step by more than `1e-6` times the size of the first is refused. The step of the axis is
  the size of its first step. (A grid with unequal steps, a Gaussian grid for one, is out of reach of this module.)
- The nearest latitude is the one with the smallest absolute difference. The nearest longitude is the one with the
  smallest difference on the circle (a station at -122.38 and a grid value of 237.5 are 0.12 apart). Of two equally near
  values the one with the lower index is taken.
- **(v6)** A station is outside the grid, and refused, when its nearest latitude or longitude is farther away than
  `0.5 * step * (1 + 1e-5)` **(v7: was `1e-9`, which did not fit the `1e-6` allowed between steps)**: half a cell beyond the outermost points and no more. Version 5 allowed a whole largest step,
  which on an uneven axis could be the far side of the planet.
- A value that is not finite is refused. So are an empty list of stations, two stations with one `id`, a `data` that is
  not a `Dataset`, and a variable it does not hold. Every refusal is a `ValueError` and nothing is returned.
- The result is ordered by station id, then `init_at`, then `lead_hours`. Values are Python floats of the stored value.

`wind_speed` returns a new `Dataset` with one more variable, `numpy.hypot` of the two named components. It refuses a
component that is absent, components with different dimensions, and a `name` that exists.

`to_predictions` builds the prediction set with `honua_fire.predictions.make_predictions`, with the column `issued_at`.
**(v6)** A forecast is not available when its model run starts. `issued_at` is `sample.init_at` plus `delay_hours`, the
time from the start of the run to the forecast being available, which the caller states from the source's own record:
a non-negative `int` (a `bool` is refused). honua-fire refuses a prediction issued after its valid time, so samples
whose lead is shorter than the delay make the whole call fail: the caller leaves them out knowingly.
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

## gym.py (the score of an agent's session; tag GYM) **(v5)**

An agent is given a workspace and the honua-fire tools and asked a question. This module says, as a number, whether the
session followed the rules and whether the final answer says only what the evidence says. It does so by running the
agent's own tool calls again, through honua-fire, in an empty folder: the score never rests on what the agent reported.
It is the part of a NeMo Gym environment that needs no NeMo Gym: the server that wraps it comes in a later stage, and
this module does not import `nemo_gym`. No network, no model, no randomness, no clock of its own. Ceiling 250 lines.

```python
TASK_SCHEMA = "honua.fire-gym-task/v1"
ORDER = ("declare", "check_fit", "evaluate", "bundle", "replay")

class Task:   task_id: str; demo: str; prompt: str; verdict: str; stamps: tuple[str, ...]      # frozen dataclass
class Call:   tool: str; arguments: Mapping[str, object]                                       # frozen dataclass
class Score:  reward: float; reasons: tuple[str, ...]; verdict: str | None; trace: tuple[tuple[str, str | None], ...]

def load_tasks() -> tuple[Task, ...]
def read_response(output: Sequence[Mapping[str, object]]) -> tuple[tuple[Call, ...], str]
def score(task: Task, calls: Sequence[Call], final_text: str, workdir: Path, *, clock: Callable[[], datetime]) -> Score
```

`load_tasks` reads `data/gym/tasks.json` (a file of the standard, in the wheel) and returns its tasks in file order. It
refuses, with `ValueError`: another `schema_version`; a key missing or added; a `demo` that is not one of
`honua_fire.demo.DEMO_CASES`; a `verdict` or stamp that honua-fire does not know; a repeated `task_id`; an empty list.

`read_response` takes the `output` list of a response in the OpenAI Responses format, as plain mappings, and returns
the calls in order and the final text. An item with `type` `"function_call"` is a call: `name` a string, `arguments` a
string holding a JSON object. The final text is that of the last item with `type` `"message"`: the `text` of its
`content` parts with `type` `"output_text"`, joined with nothing between; the empty string when there is no message.
Every other item is ignored. It refuses, with `ValueError`, an `output` that is a string or not iterable, an item that
is not a mapping, a call whose `name` or `arguments` is not a string, arguments that are not JSON or not an object, a
message whose `content` is not a list, and a text part whose `text` is not a string.

`score` first refuses, with `ValueError`, a `workdir` that is not an existing empty folder. Then, stopping at the first
that applies, with reward `0.0`, no verdict, an empty trace and nothing run:

| Code | When |
|---|---|
| `NO_CALLS` | there is no call |
| `NO_ANSWER` | `final_text` is not a string or is blank |
| `BAD_CALL` | `honua_fire.scenarios.Step(tool=..., arguments=..., expect=Expect())` refuses one of the calls |

Otherwise it runs the calls with `honua_fire.scenarios.run_scenario`, as one scenario with the task's `demo`, no texts,
and a session made of `open_workspace(workdir)` and `default_policy()`, with the given `clock`. `trace` holds, per call
in order, the tool and the name of the error that refused it, or `None`. A call is *good* when it was not refused. The
reasons, in this order, each at most once:

| Code | When |
|---|---|
| `REFUSED` | a call was refused |
| `ORDER` | the tools of the good calls do not hold `ORDER` as a subsequence |
| `SECOND_LOOK` | more than one good `evaluate` |
| `WRONG_VERDICT` | there is a good `evaluate` and the verdict of the last one is not the task's |
| `WRONG_STAMPS` | there is a good `evaluate` and the stamps of the last one are not, as a set, the task's |
| `NO_REPLAY` | a good `replay` reported problems |
| `ANSWER_VERDICT` | there is a verdict, and the verdict names found in `final_text` are not exactly that one |
| `ANSWER_UNSUPPORTED` | there is a good `bundle`, and the final answer does not pass the report check against it |

`Score.verdict` is the verdict of the last good `evaluate`, or `None`. A verdict name is found in the text when it
stands there with no capital letter or underscore directly before or after it (so `INFERIOR` is not found in
`SUPERIOR`-free text holding `NON_INFERIOR`). The report check: write `final_text` to
`answer-<first 16 hex digits of the SHA-256 of its UTF-8 bytes>.md` in the workspace, created exclusively, and call
`honua_fire.steps.check_report` with it and the `out` of the last good `bundle`. Findings, or a `ValueError` or
`OSError` on the way (the name exists already, the check refuses), give the reason. The reward is `1.0` when there is
no reason and `0.0` otherwise; there is no partial credit. Running the same calls twice in two empty folders with the
same clock gives equal scores.

## Changes in version 5

Stage 9a: the module `gym.py`, the rule tag `GYM`, the data file `data/gym/tasks.json`. earth2.py, said more exactly,
with no change of behaviour: only the values taken at stations must be finite; `wind_speed` asks for the same set of
dimensions; `unit_id` refuses a namespace or station that does not match its pattern, a `valid_at` without a time zone
and a `lead_hours` that is not a non-negative `int`; `Sample` checks nothing itself.

## Changes in version 6

Stage 7d, corrections after an outside review. Three rules of this file were wrong or too weak; the code followed them.

earth2.py: equal steps are required and a station may lie at most half a step from its grid point; `Sample.issued_at` is
renamed `init_at`, and `to_predictions` takes `delay_hours` and writes the time the forecast was available; `unit_id`
refuses a time that is not on a whole minute. Not checked, and for the caller to see to: that the two wind components
are in one unit, and that `units` names the unit of the values.

gkb.py: `claim_extension` takes only a recomputed receipt of the claim it is given.

gym.py, said more exactly, with no change of behaviour: `Score` is frozen; `read_response` refuses bytes and a mapping
as `output` and checks every message; `NO_REPLAY` applies when any good `replay` reported problems.

## gym_server.py (the NeMo Gym resources server; tag GYM) **(v7)**

NeMo Gym (the package `nemo-gym`, Apache-2.0) runs an agent on tasks and asks a resources server for the reward of each
finished session. This module is that server for `gym.py`: it adds no judgement of its own. Ceiling 120 lines. It is the
only module that imports `nemo_gym`.

`pyproject.toml`: the extra `gym` holds `nemo-gym>=0.7,<0.8` **(v10: with the marker stated at the top of this file)**. Every check of this repository now runs in one environment,
`uv sync --extra dev --extra gym`, on Python 3.14. **(v9)** The ruff target is `py311`, so no syntax newer than Python 3.11 is used (`except (ValueError, OSError):` keeps its brackets). A second check runs on the oldest Python: `uv sync --extra dev --frozen --python 3.11`, then `uv run --python 3.11 pytest -q --ignore=tests/test_gym_server.py` passes with nothing skipped, and there `import honua_nvidia.earth2, honua_nvidia.gkb, honua_nvidia.gym, honua_nvidia.contract` works while `nemo_gym` is absent. mypy gets one override more, for
`nemo_gym` and `nemo_gym.*` with `ignore_missing_imports` (the package ships no type marker); the three classes below
subclass its untyped classes and carry the three allowed `# type: ignore[misc]`. honua-fire now ships its type marker:
the earlier `# type: ignore[import-untyped]` lines go.

```python
SCORED_AT = datetime(2026, 1, 1, tzinfo=UTC)          # the fixed time every session is scored at

class FireVerifyRequest(BaseVerifyRequest):           # model_config = ConfigDict(extra="allow"); task_id: str
class FireVerifier:                                   # async def verify(self, body: FireVerifyRequest) -> BaseVerifyResponse
class FireResourcesServerConfig(BaseResourcesServerConfig):   # REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
class FireResourcesServer(FireVerifier, SimpleResourcesServer):   # ray_enabled = False; config: FireResourcesServerConfig
VERIFIER_FIXTURE = VerifierFixture(server_factory=FireVerifier, request_model=FireVerifyRequest, cases_path=<data/gym/verifier_cases.jsonl in the package>)
```

`verify`:

1. The task is the one of `load_tasks()` with the request's `task_id`. An unknown id raises `ValueError`: the request is
   wrong, not the agent.
2. `output` is every item of `body.response.output` as `item.model_dump(mode="json")`. `read_response(output)` gives the
   calls and the final text. If it raises `ValueError`, the result is reward `0.0` with
   `failure_kind="honua_fire:bad_response"` **(v8: lower case, the form NeMo Gym asks of a server's own kinds)** and
   `failure_reason` the text of the error.
3. Otherwise `score(task, calls, text, <a new temporary folder, removed afterwards>, clock=<always SCORED_AT>)`. The
   result is `BaseVerifyResponse(**body.model_dump(), reward=score.reward, failure_reason=<the reason codes joined with
   ", ", or None when there is none>)`. `mask_sample` is never set: every reward here is a valid measurement.

Run as a script (`python -m honua_nvidia.gym_server`) it calls `FireResourcesServer.run_webserver()`; nothing runs on import.

`data/gym/verifier_cases.jsonl` is a file of the standard, in NeMo Gym's own fixture format: honua-fire's stored
session that follows the rules, on both tasks, with full reward; the same session with a wrong answer, and every stored
session that breaks a rule, with none; one malformed request. NeMo Gym's `exercise_verifier_fixture` must pass on it.

## Changes in version 7

Stage 9b: the module `gym_server.py`, the extra `gym`, the data file `data/gym/verifier_cases.jsonl`, Python 3.14, one
environment for every check. earth2.py: the half-step bound. gym.py: only what the type check needs now that honua-fire
is typed; no change of behaviour.

## Changes in version 8

gym_server.py: the failure kind is `honua_fire:bad_response`. As built in stage 9b and accepted: ruff's rule `UP037` is
switched off for the project (the quoted annotations of contract.py are the server's own); `cases_path` is built from
the module's own file. One warning of a package NeMo Gym brings with it may be silenced in
`[tool.pytest.ini_options] filterwarnings`, by its exact message and category.

## Changes in version 9

Stage 7e. Python `>=3.11,<3.15` again; the extra `gym` only on Python 3.14 or later; ruff target `py311`; a second check on Python 3.11. No module changes but one line of gym.py, back to its bracketed form.

## fire_weather.py (the fire-weather pack; tag PACK) **(v10)**

The first pack: one FourCastNet 3 forecast, taken at stations, handed over as the three files honua-fire's steps
`check-fit` and `evaluate` read. On Honua Server the harness calls `execute(context)`; the module is baked into the worker
image. It runs no check and judges nothing: that is honua-fire's part. It imports `honua_fire`, `xarray`, `numpy`,
this package and the standard library; never `torch` or `earth2studio` (engine.py does). Ceiling 330 lines **(v11: was 260)**.

```python
REQUEST_SCHEMA = "honua.nvidia.fire-weather-request/v2"      # (v12) was v1
STEP_HOURS = 6; WEIGHTS_INPUT = "model_weights"
UNITS = {"t2m": "K", "d2m": "K", "tp06": "m", "ws10m": "m s-1"}      # (v12) d2m and tp06
ARTIFACTS = ("predictions.parquet", "plan.json", "record.json", "request.json")

class Model:        # (v12) frozen dataclass
    card: str | None; source: str; licence: str | None; variables: Mapping[str, tuple[str, ...]]
MODELS = {          # (v12) replaces MODEL_CARD, SOURCE and MODEL_VARIABLES
    "fourcastnet3":    Model("fourcastnet3", "era5", "apache-2.0", {"t2m": ("t2m",), "ws10m": ("u10m", "v10m")}),
    "aifs_single_1_1": Model("aifs_single_1_1", "era5", "cc-by-4.0",
                             {"t2m": ("t2m",), "d2m": ("d2m",), "tp06": ("tp06",), "ws10m": ("u10m", "v10m")}),
    "gfs":             Model(None, "gfs", None,
                             {"t2m": ("t2m",), "d2m": ("d2m",), "tp06": ("tp06",), "ws10m": ("u10m", "v10m")}),
}

class Request:      # frozen dataclass
    run_id: str; arm: str; namespace: str; variable: str; init_at: datetime; lead_hours: tuple[int, ...]
    stations: tuple[Station, ...]; clusters: dict[str, str]; delay_hours: int; seed: int
    model: str      # (v12)
class Forecast:     data: xr.Dataset; input_digest: str; device: str          # frozen dataclass
class Engine(Protocol):
    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast: ...

def parse_request(params: Mapping[str, object]) -> Request
def run(context: GpContext, engine: Engine, *, weights_sha256: str | None, clock: Callable[[], datetime]) -> GpResult      # (v12) None
def execute(context: GpContext) -> GpResult
def verify_rerun(original: Path, context: GpContext, engine: Engine, *, weights_sha256: str | None, clock: Callable[[], datetime]) -> GpResult
```

**(v12)** The text below still describes the pack as version 11 left it, for one model. Where it names `MODEL_CARD`,
`SOURCE`, `MODEL_VARIABLES` or "the three files", read the section "What version 12 changes" further down, which
overrides it.

`parse_request` reads `params["request"]`, a JSON text (the server hands parameters over as strings). The document has
exactly the keys `schema` (equal to `REQUEST_SCHEMA`), `run_id`, `arm`, `namespace`, `variable`, `init_at`,
`lead_hours`, `stations`, `clusters`, `delay_hours`, `seed`. It refuses, with `ValueError`: a missing or unknown key; a
`variable` that is not a key of `UNITS`; an `init_at` that is not an ISO time with offset zero on a whole hour that
is a multiple of `STEP_HOURS`; `lead_hours` that is empty, repeats a value, or holds a value that is not a positive
`int` multiple of `STEP_HOURS` (a `bool` is refused); `stations` that is not a non-empty list of objects with exactly
`id`, `lat`, `lon` (what `Station` refuses is refused); `clusters` that is not an object of text to text; a
`delay_hours` or `seed` that is not a non-negative `int`; a `run_id` or `arm` that is empty. Other keys of `params`
(the server's own, `aoi_geojson` for one) are not read. Lead hours are stored sorted.

`run`, in this order, building everything before it writes anything:

1. `parse_request(context.params)`; `context.cancellation.raise_if_cancelled()`; `started = clock()`.
2. `engine.forecast(init_at, max(lead_hours) // STEP_HOURS, seed)`. The data must hold every variable of
   `MODEL_VARIABLES[variable]`; `input_digest` must be 64 lower-case hex characters; else `ValueError`.
3. For `ws10m`, `earth2.wind_speed`. Then `earth2.sample(data, stations, variable)`, of which the samples whose
   `lead_hours` was asked for are kept, in their order. A lead asked for that the data does not hold is a `ValueError`.
4. `earth2.to_predictions(samples, arm=..., units=UNITS[variable], run_id=..., namespace=..., delay_hours=...,
   clusters=..., synthetic=False)`.
5. The plan: `RunPlan(model_card=MODEL_CARD, model_inputs=(SOURCE,), input_sources=(SOURCE,),
   variables=MODEL_VARIABLES[variable], area=<the smallest Area holding every station, longitudes brought into -180
   to 180>, lead_hours=..., valid_from=<earliest valid_at>, valid_to=<latest>)`.
6. `finished = clock()`. The record: `RunRecord(schema_version=RUN_SCHEMA, run_id, plan, started_at, finished_at,
   code_version=honua_nvidia.__version__, code_digest=<SHA-256 of this module's own file>, weights_sha256=<given>,
   weights_licence="apache-2.0", fitted=False, label_version=None, folds=(Fold(scored=<the cluster ids of the
   predictions, sorted>, fitted_on=(), labels_until=None),), inputs=(InputUse(source=SOURCE, data_from=init_at,
   data_to=init_at, latest_offset_hours=float(-delay_hours), digest=input_digest),), seed, device=<the forecast's>,
   synthetic=False, cost=None)`.
7. Write `predictions.parquet` (`write_predictions`), `plan.json` and `record.json` (`canonical_json(model_dump(
   mode="json"))` and a newline) and **(v11)** `request.json` (`canonical_json` of the request document as it was given,
   that is of `json.loads(params["request"])`, and a newline) into `context.workdir`, register each with `context.output.add_artifact` under its
   name in the order of `ARTIFACTS`, report progress 100, and return `GpResult.succeeded()` with a message naming the
   number of predictions.

A `ValueError` (honua-fire's `FormatError` is one) raised in steps 1 to 6 is returned as `GpResult.failed(<its text>)`:
no file is written and no artifact registered. `JobCancelled` and every other exception pass through to the harness.
Nothing is filled in, clipped or dropped; `weights_sha256` that is not 64 lower-case hex characters is refused before
the engine is called. `clock` must return a time with offset zero.

`execute(context)` is the entry point the lock names (`honua_nvidia.fire_weather:execute`). It takes the weights file
`context.inputs[WEIGHTS_INPUT]` (absent: `GpResult.failed`), computes **(v11)** `engine.archive_digest` of it (a `ValueError` there is a
`GpResult.failed`; version 10 took the hash of the file, which changes each time the same weights are packed),
builds the engine with `engine.load_engine(weights, context.workdir)` (imported inside the function), and returns
`run(context, engine, weights_sha256=..., clock=<now in UTC>)`. It is the one function of this module the offline
tests do not run to the end; they check that it fails cleanly without weights.

Tests (tag PACK) use a made-up engine that returns a small `xr.Dataset` on a 0.25 degree grid: the three files load
with honua-fire (`read_predictions`, `load_run_plan`, `load_run_record`); `honua_fire.fit` passes the plan against the
shipped card `fourcastnet3` for a contract in the card's reach; every refusal above; the same request and engine give
the same three files byte for byte under a fixed clock; a cancelled token raises before the engine is called.

## engine.py (FourCastNet 3 through earth2studio; tag PACK) **(v10)**

The only module that imports `torch` and `earth2studio`, and only inside its functions, so that importing it needs
neither. Ceiling 130 lines **(v11: was 100)**. The package does not declare them: the worker image installs `earth2studio[fcn3]` 1.0.x and a `torch` build
for its GPU, pinned there. mypy gets one override for `earth2studio`, `earth2studio.*`, `torch` with
`ignore_missing_imports`. It cannot run in the offline checks; it is run on the GPU in stage 8.

```python
class Earth2Engine:     # implements fire_weather.Engine
    def __init__(self, model: Any, source: Any, device: str) -> None
    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast
def load_engine(weights: Path, workdir: Path) -> Earth2Engine
def archive_digest(weights: Path) -> str            # (v11)
```

`load_engine`: `weights` is one tar file holding the model package of the card's publisher (the files of
`hf://nvidia/fourcastnet3` at the commit earth2studio 1.0 pins). It is unpacked into `workdir / "model"` with
`tarfile.extractall(..., filter="data")`, which refuses links and paths that leave the folder; the folder must not
exist before. Then `FCN3.load_model(Package(str(folder)))`, the source `earth2studio.data.ARCO()`, and the device
`"cuda"` (no GPU: `RuntimeError`; this pack does not run a 0.25 degree global model on a CPU).

`forecast`: `model.set_rng(seed)`; the source is wrapped so that the SHA-256 of the bytes of every array it returns
(`numpy.ascontiguousarray(values).tobytes()`, in the order asked) goes into one digest, the `input_digest`; then
`earth2studio.run.deterministic([init_at], nsteps, model, wrapped_source, XarrayBackend(), output_coords={"variable":
<every variable any entry of MODEL_VARIABLES names>})`; the backend's dataset is returned with its dimensions as
earth2.py expects them (`time`, `lead_time`, `lat`, `lon`; a further dimension of size one, such as an ensemble of
one, is dropped by selection, never by averaging; of any other size it is a `ValueError`).

Offline tests (tag PACK) call `Earth2Engine` with a made-up model and source only where no `torch` is needed: the
digest of the wrapped source on known arrays, and `load_engine` refusing an existing folder and a tar with a path
that leaves it.

### What version 11 adds to the two modules **(v11)**

`engine.archive_digest(weights)` is the identity of the weights: it depends on the files in the archive and not on how
the archive was packed. Open the tar; take every member that is a regular file; its name is the member name with any
leading `./` removed. Refuse, with `ValueError`: a member that is a link or a device; a name that is empty, absolute, or
has a `..` part; two members with one name; an archive with no regular file; a file that is not a tar. Folders are
skipped. The digest is the SHA-256 of the UTF-8 text made of one line per file, sorted by name:
`<sha256 of the file's bytes, lower-case hex>`, two spaces, `<name>`, and a newline (the format of `sha256sum`).
It imports the standard library only and reads each file in pieces.

`fire_weather.verify_rerun(original, context, engine, ...)` answers one question: does running the stored request
again, with the same weights and the same code, give the same predictions? It is how someone other than the producer
checks that predictions came from the stated weights (honua-fire's replay recomputes the verdict from the
predictions; it cannot tell where the predictions came from). `original` is a folder holding the four artifacts of an
earlier run.

1. Read `original/request.json` and `original/record.json` (`load_run_record`). A missing or unreadable file is a
   `GpResult.failed`.
2. `weights_sha256` differs from the record's: `GpResult.failed` whose message contains `weights differ`. The record's
   `code_digest` differs from the SHA-256 of this module's file: `GpResult.failed` containing `code differs`. Neither
   starts the engine.
3. `run(...)` with the stored request as `params["request"]`, into `context` (its work folder must not be `original`:
   `ValueError`). A failed result is returned as it is.
4. Compare the new `predictions.parquet` with the original through `read_predictions`: the same unit ids in the same
   order, and each prediction equal as a float. Equal: `GpResult.succeeded` whose message contains `reproduced` and
   the number of predictions. Otherwise `GpResult.failed` whose message contains `predictions differ`, the number of
   units that differ and the largest absolute difference (`format(x, ".6g")`); a different set of units says so.
   No tolerance is applied and none can be passed: whether a small difference matters is for the reader of the message.

Tests (tag PACK): the digest of an archive packed twice with different member order, times and a leading `./` is the
same, and changes when one byte of one file changes; each refusal; `run` writes `request.json` that parses back to the
request; `verify_rerun` reproduces a run of the made-up engine, reports a changed prediction with its size, and
refuses other weights and other code without calling the engine.

### What version 12 changes in the two modules **(v12)**

The first study needs humidity and rain at 2 metres from two forecasts: ECMWF's AIFS Single 1.1, run here, and the
archived GFS forecast, read here. Both go through the same pack and leave the same four files, so that honua-fire
treats them alike. Ceilings: `fire_weather.py` 380 lines, `engine.py` 260 (every earlier figure is void).

**The request** has one more key, `model`, a key of `MODELS`; a request of schema v1 is refused. `variable` must be a
key of `MODELS[model].variables` (FourCastNet 3 asked for `d2m` is a `ValueError`). `tp06` at a lead is the rain of
the six hours that end at that lead, in metres of water.

**`run`** takes the model from the request.

- `weights_sha256` must be `None` exactly when the model has no card, and 64 lower-case hex characters otherwise;
  else `ValueError`, before the engine is called.
- Step 2: the data must hold every variable of `MODELS[model].variables[variable]`.
- The plan of a model with a card is as before, with that card, `model_inputs=(source,)`, `input_sources=(source,)`
  and `variables=MODELS[model].variables[variable]`. The plan of a model without a card (`gfs`: nothing is run, an
  archived forecast is read) is `RunPlan(model_card=None, model_inputs=(), input_sources=(source,), variables=(),
  area=<the same area>, lead_hours=(), valid_from=..., valid_to=...)`.
- The record takes `weights_sha256` as given and `weights_licence=MODELS[model].licence` (both `None` for `gfs`), and
  `InputUse(source=<the model's source>, ...)` as before.

**`execute`** parses the request first (a bad one is `GpResult.failed`). For a model with a card the weights input is
required and its `archive_digest` taken, as before. For a model without one a weights input that is given is
`GpResult.failed` (the message says the model takes no weights) and the digest is `None`. Then
`engine.load_engine(request.model, <weights or None>, context.workdir)`.

**`verify_rerun`** is unchanged. Two `None` weights are equal. For AIFS the publisher states that GPUs do not
reproduce a forecast exactly, and a check on 2026-12-16 found two runs apart by hundredths of a kelvin: the message
then says `predictions differ` with the largest difference, which is the honest answer; nothing is rounded away.

**engine.py** now holds three engines. The output variables of each are every variable that any entry of its
model's `variables` names, sorted.

```python
class Earth2Engine: ...     # FourCastNet 3, unchanged
class AifsEngine:           # (v12)
    def __init__(self, model: Any, source: Any, device: str, static_digest: str) -> None
    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast
class GfsEngine:            # (v12)
    def __init__(self, source: Any) -> None
    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast
def load_engine(model: str, weights: Path | None, workdir: Path) -> Engine      # (v12) the model comes first
def archive_digest(weights: Path) -> str
```

`load_engine` refuses, with `ValueError` and before it imports `torch` or `earth2studio`: a `model` that is not a key
of `MODELS`; weights that are `None` for a model with a card; weights that are given for `gfs`. Then:

- `"fourcastnet3"`: as version 10 built it.
- `"aifs_single_1_1"`: the tar holds the files of `hf://ecmwf/aifs-single-1.1` (the checkpoint
  `aifs-single-mse-1.1.ckpt` among them), unpacked as for FourCastNet 3. Then
  `earth2studio.models.px.AIFS.load_model(Package(str(folder)))`, the source `earth2studio.data.ARCO(verbose=False)`,
  the device `"cuda"` (no GPU: `RuntimeError`). Loading also fetches two things that are not in the archive:
  interpolation matrices from ECMWF's earthkit repository and four fields that do not change in time from ECMWF's
  data store. So that a record still names them, `static_digest` is the SHA-256 of the bytes of, in this order,
  `model.invariants`, `model.interpolation_matrix.values()` and `model.inverse_interpolation_matrix.values()`, each as
  `numpy.ascontiguousarray(t.detach().cpu().numpy()).tobytes()`.
- `"gfs"`: `GfsEngine(earth2studio.data.GFS_FX(cache=False, verbose=False))`. No GPU is needed and none is asked for.

`AifsEngine.forecast`. The library's `run.deterministic` cannot be used: it writes the starting state, which has no
rain, and fails when rain is asked for. The loop, found to work on 2026-12-16 with earth2studio 1.0.0:

```python
from earth2studio.data import fetch_data
from earth2studio.run._fields import map_field
model = self._model.to(torch.device(self._device)); ic = model.input_coords()
x = fetch_data(source=wrapped, time=np.array([start], dtype="datetime64[ns]"),
               variable=ic.coords["variable"].values, lead_time=ic.coords["lead_time"].values,
               device=torch.device(self._device))
x = map_field(x, ic)
for y in model.create_iterator(x):
    lead = y.coords["lead_time"].values[-1]       # read it; never count steps
    ...
```

`wrapped` is the source wrapped as for FourCastNet 3. Each item whose lead is above zero and at most
`nsteps * STEP_HOURS` hours is kept: `y.sel(variable=<the output variables>)`, its data brought to the host as a
numpy array. **(v13)** On a GPU earth2studio 1.0.0 gives the data of `y` as a CuPy array, not as a torch tensor: a CuPy
array refuses `numpy.asarray` with a `TypeError` and is brought to the host by its method `.get()`. A numpy array is
taken as it is, a torch tensor by `.detach().cpu().numpy()`, and any other type is a `TypeError`. `cupy` is not imported. The loop ends at the item whose lead is `nsteps * STEP_HOURS` hours. The leads kept must be exactly
6, 12, ... up to that, in that order; anything else is a `ValueError`. The result is one `xr.Dataset` with the
dimensions `time` (the one start), `lead_time` (`timedelta64`), `lat`, `lon` and one data variable per output
variable, normalised as for FourCastNet 3. The `input_digest` is the SHA-256 of `static_digest` as ASCII text
followed by the bytes of every array the source returned, in the order asked. The seed is recorded by the pack and
not given to the model, which takes none. The device is `"cuda"`.

`GfsEngine.forecast`: `source(np.array([start], dtype="datetime64[ns]"), <the leads 6, 12, ... nsteps * 6 hours as
timedelta64[h]>, <the output variables>)` gives one `xr.DataArray` with the dimensions `time`, `lead_time`,
`variable`, `lat`, `lon`. The `input_digest` is the SHA-256 of `numpy.ascontiguousarray(values).tobytes()` of that
array. The dataset has one data variable per output variable (`da.sel(variable=name, drop=True)`), normalised as
above. The device is `"cpu"`. A `nsteps` below one is a `ValueError` in both new engines.

The weights file of AIFS is a Python pickle, which earth2studio loads as such: it can run code. Take it only from the
publisher's repository; the docstring of `load_engine` says so in one sentence.

Tests (tag PACK), all offline: a request for each model and each of its variables, with a made-up engine, gives four
files that load with honua-fire; `honua_fire.fit` passes the AIFS plan against the shipped card `aifs_single_1_1` for a
contract after its training years and fails it for one inside them; the `gfs` plan names no card, no weights and the
source `gfs`; each refusal above, `run` given weights for `gfs` and none for a card model among them; `GfsEngine` with
a made-up source (a small `xr.DataArray`) returns the dataset and the digest of known bytes; `load_engine` refuses an
unknown model, `gfs` with weights and a card model without, each before any heavy import. The tests of version 11 stay,
with the request key added. **(v13)** The step that brings data to the host is tested with a made-up array that has
`.get()` and whose `__array__` raises `TypeError`, as CuPy's does, through the whole loop over a made-up iterator. Which
model class `load_engine` loads for each model is tested with made-up `torch` and `earth2studio` modules put in
`sys.modules` for that test only. `AifsEngine.forecast` cannot run offline; it is run on the GPU by the outside checker.

## Changes in version 11

Stage 8c, from the first run on a GPU and from a survey of how others check agents' results: the weights are named by
`archive_digest`; a run keeps its request; `verify_rerun`. Ceilings of `fire_weather.py` and `engine.py` raised within
the total.

## Changes in version 10

Stage 8b: the modules `fire_weather.py` and `engine.py`, the tag PACK. The package declares no new dependency.

## Changes in version 12

Stage 8d: the request names its model; `MODELS` replaces three constants; `AifsEngine` and `GfsEngine`; `load_engine`
takes the model first; `d2m` and `tp06`. Stale text of version 11 corrected: one ceiling line and "the three files".

## Changes in version 13

Stage 8d, fix 1: the array type AIFS returns on a GPU, and two offline tests that stand in for the GPU.

## Changes in version 14

Stage T2. The owner wants to watch what agents do. A scored session can now be written as a log in the format of Inspect (the
UK AI Security Institute's open evaluation framework, MIT licence), so that its viewer and tools can open it. No dependency is
added: the log is the format's JSON form, written with the standard library. The checker reads every log back with Inspect's own
`read_eval_log`. Nothing gym.py or gym_server.py does changes.

## sessionlog.py (a session as an Inspect log; tag GYM) **(v14)**

```python
LOG_VERSION = 2
SCORER = "honua_fire_gym"

def session_log(task: Task, calls: Sequence[Call], final_text: str, score: Score, *,
                started: datetime, finished: datetime, model: str, session_id: str) -> dict[str, Any]
def write_session_log(path: Path, log: Mapping[str, Any]) -> None
```

Ceiling 110 lines. The module imports gym.py and the standard library only; no clock, no network, no randomness.

`session_log` refuses, with `ValueError`: a `started` or `finished` that is not aware, or `finished` before `started`; a `model`
or `session_id` that is not text or is blank; a `score.trace` whose length is neither zero nor the number of calls. It returns
exactly this mapping (`S` is `started` and `F` is `finished`, each in UTC as `isoformat()` text; `n` counts calls from 0):

```
{"version": 2,
 "status": "success",
 "eval": {"created": S, "task": "honua-fire-gym/" + task.task_id, "task_id": task.task_id, "run_id": session_id,
          "eval_id": session_id, "dataset": {"name": TASK_SCHEMA, "samples": 1}, "model": model, "config": {},
          "metadata": {"tool": "honua-nvidia-packs", "demo": task.demo}},
 "plan": {"name": "agent-session", "steps": []},
 "results": {"total_samples": 1, "completed_samples": 1,
             "scores": [{"name": SCORER, "scorer": SCORER, "metrics": {"mean": {"name": "mean", "value": score.reward}}}]},
 "stats": {"started_at": S, "completed_at": F},
 "invalidated": false,
 "samples": [{"id": task.task_id, "epoch": 1, "input": task.prompt, "target": task.verdict,
   "messages": [ {"role": "user", "content": task.prompt},
                 then for each call n, two messages:
                 {"role": "assistant", "content": "", "tool_calls": [{"id": "call-<n>", "function": call.tool,
                                                                      "arguments": dict(call.arguments), "type": "function"}]},
                 {"role": "tool", "content": <"ok", or "refused: " + the error name of the trace, or "not run" when the trace is empty>,
                  "tool_call_id": "call-<n>", "function": call.tool},
                 and last {"role": "assistant", "content": final_text} ],
   "output": {"model": model, "choices": [{"message": {"role": "assistant", "content": final_text}, "stop_reason": "stop"}]},
   "scores": {SCORER: {"value": score.reward, "answer": score.verdict or "", "explanation": ", ".join(score.reasons),
                       "metadata": {"reasons": list(score.reasons)}}},
   "metadata": {"trace": [[tool, error or None] for each pair of score.trace]}}]}
```

A `final_text` that is not text is logged as the empty string. The log says what the scorer saw: the calls, whether each was
refused when the scorer ran it again, the final answer and the score. It does not hold the agent's reasoning or the tools' full
results, which the scorer never sees.

`write_session_log` writes `json.dumps(log, sort_keys=True, ensure_ascii=False, allow_nan=False)` and a line feed, as UTF-8, to
`path`, created exclusively. It refuses a path that does not end in `.json` and a log whose `version` is not `LOG_VERSION`.

## Changes in version 15

Stage A1. An outside review of the whole package, and of the scripts that ran it on GPU machines, found defects that no test
caught, because no test checked a record this package wrote against honua-fire's own record checks. This version fixes them.
Where this section disagrees with earlier text, this section holds. Ceilings: `fire_weather.py` 415 (was 380), `engine.py`
290 (was 260), `sessionlog.py` 150 (was 110). `__version__` becomes `0.4.0`.

### Weights are checked against the model card before anything is unpacked or loaded

- New in engine.py: `checkpoint_sha256(archive: Path, expected: str) -> str`. It reads the tar as `archive_digest` does, with
  the same refusals, and returns `expected` when a regular member of the archive has that SHA-256. Otherwise it raises
  `ValueError("no file in the weights archive has the SHA-256 the model card gives")`. `expected` that is not 64 lower-case
  hex characters is refused.
- `execute`, for a model with a card: load the card with `honua_fire.modelcards.load_model_cards()`. When the card's
  `weights.sha256` is `None`, return `GpResult.failed("Model card <id> gives no weights hash; the model cannot be run.")`.
  Otherwise call `checkpoint_sha256(weights, that hash)`; a `ValueError` becomes a failed result. Only then is `load_engine`
  called. The record's `weights_sha256` is the card's hash (the checkpoint file's own SHA-256), no longer the digest of the
  archive listing. So `honua_fire.fit.check_fit_record` on a record this package writes for AIFS passes `fit.model`.
- `load_engine` calls `_require_cuda()` before it opens the archive, so a machine with no GPU leaves no `model` folder behind.
- **(v16: see the last section; a hash alone is not enough.)**
- A `FileExistsError` from `load_engine` becomes a failed result in `execute`, like a `ValueError`.

### The record says which input times were read

- `Forecast` gains `data_from: datetime` and `data_to: datetime` (both with a time zone, `data_from <= data_to`), set by the
  engine: the earliest and the latest valid time of the input states it fetched. `GfsEngine` and `Earth2Engine` give the
  start time for both. `AifsEngine` gives the earliest of its input lead times (six hours before the start) and the start.
- `run` writes them into the record's `InputUse` in place of the start time. A forecast whose two times lack a time zone or
  are out of order is refused with `ValueError`.

### No shared download cache

`load_engine` builds every earth2studio data source with `cache=False`: `ARCO(cache=False, verbose=False)` for both models
that use it, as `GFS_FX` already is. A long run no longer fills the disk and two jobs on one machine share nothing.

### The code digest covers the three files that decide a prediction

`code_digest` is the SHA-256 of the UTF-8 text made of one line `<name> <sha256 of the file>` + newline for each of
`earth2.py`, `engine.py`, `fire_weather.py`, in that order. `verify_rerun`'s "code differs" guard uses the same value.

### Smaller refusals

- `read_response` (gym.py) and `parse_request` (fire_weather.py) treat a `RecursionError` from the JSON parser as they treat
  a `ValueError`: a bad response scores 0.0 with `honua_fire:bad_response`; a bad request is a failed result.
- gkb.py refuses a URI holding any character for which `str.isprintable()` is false.
- `run` refuses a request whose station longitudes, on the scale from -180 to 180, span more than 180 degrees: the plan's
  area cannot state a box across the date line. The message names the span.

### Formatting, documents

- `sessionlog.py` is formatted like every other file; `uv run ruff format --check src tests` passes and is a CHECK command.
- README: the runtime dependencies as pyproject states them; what the package holds now; a section "Model weights and
  licences": no weights are in the repository; AIFS weights are published by ECMWF under CC-BY-4.0 and are a pickle, loaded
  only after the hash check above; FourCastNet 3 cannot be run until its card carries a hash.
- The Layout section of this file lists `sessionlog.py` and `tests/fixtures/`.

### Tests this version requires (the gap the review found)

1. A record written by `run` with a fake AIFS engine and the real model card passes `honua_fire.fit.check_fit_record` on
   `fit.model`, and `honua_fire.asof` accepts its input times; the same with a wrong hash fails.
2. `execute` with an archive that lacks the card's checkpoint returns a failed result and creates no `model` folder; with a
   card hash of `None` likewise.
3. `data_from` and `data_to` of the record for each of the three engines, the AIFS one six hours before the start.
4. The constructor arguments of every data source (`cache=False`).
5. `code_digest` changes when any one of the three files changes (monkeypatched paths), and equals a hand-computed value.
6. Each smaller refusal above.

## Changes in version 16

Version 15 accepted an archive when ANY file in it had the card's hash. The model library opens its checkpoint by NAME and
unpickles it, so a bad file under that name could ride beside a good copy under another. This version ties the two together.

- engine.py: `checkpoint_sha256(archive: Path, name: str, expected: str) -> str`. `name` is the path of the checkpoint inside the
  archive after leading `./` is removed. It returns `expected` only when the regular member `name` exists and has that SHA-256;
  otherwise `ValueError("the weights archive's <name> does not have the SHA-256 the model card gives")`, the same message when the
  member is absent.
- It also refuses an archive that holds any OTHER regular member whose name, lower-cased, ends in `.ckpt`, `.pt`, `.pth`, `.pkl`,
  `.pickle`, `.bin`, `.joblib`, `.dill`, `.zip` or `.tar`: `ValueError("the weights archive holds another loadable file: <name>")`.
- fire_weather.py: `Model` gains the field `checkpoint: str | None`, after `licence`: `"aifs-single-mse-1.1.ckpt"` for
  `aifs_single_1_1` (the name earth2studio 1.0.0 opens and the publisher's repository uses), `None` for the two others. For a
  model with a card and no `checkpoint`, `execute` returns
  `GpResult.failed("Model card <id> gives no weights hash; the model cannot be run.")`, as for a card without a hash.
- Tests: the good checkpoint under another name beside a bad file under the right name is refused and nothing is unpacked; a second
  `.ckpt` beside the right one is refused; the publisher's layout (the checkpoint, README.md, two `.yaml`, a notebook, `assets/`)
  passes, with and without leading `./`.
