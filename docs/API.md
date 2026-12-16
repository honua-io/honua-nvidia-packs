# honua-nvidia-packs: what to build

Version 9 (stages 7a, 7c, 7b, 9a, 7d, 9b and 7e). Text marked **(v9)** is new or changed since version 8; **(v8)** to **(v2)** mark what those versions brought. This file belongs to the outside checker. Commit it unchanged.

The package is `honua_nvidia`, under `src/honua_nvidia/`. It is the compute side: it runs NVIDIA models and hands
their output to `honua-fire` as plain files. It holds four modules **(v5)**: the job contract (stage 7a), entries for the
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
src/honua_nvidia/data/gkb/        the claim schema and its manifest, of the standard (v4: listed)
src/honua_nvidia/data/gym/        the tasks, of the standard                        (v5)
tests/claims_allow.toml           backing for numbers in your text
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

`pyproject.toml`: the extra `gym` holds `nemo-gym>=0.7,<0.8`. Every check of this repository now runs in one environment,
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
