# kartsim-gym - agent guide

`CLAUDE.md` is a symlink to this file. Edit either path; never replace the
symlink with a real file.

## Ground rules

- **Use `just`.** `just --list` is the complete, supported command surface. If
  you need an operation that is not there, add a recipe rather than inventing a
  one-off command.
- **Never call `pip`.** Dependencies change through `uv add` / `uv remove`,
  which update `pyproject.toml` and `uv.lock` together. A `uv pip install` is
  erased by the next `uv sync`.
- **`just check` must pass before you claim a change is done.** It is exactly
  what CI runs.
- **Dev tooling goes in `[dependency-groups]`, runtime deps in
  `[project.dependencies]`.** `uv add --dev <pkg>` for the former.
- **Secrets live in `.env`, which is gitignored.** When you add a setting, add
  it to `settings.py` *and* to `.env.example` with a placeholder value.

## Version and release policy

- Keep the package version only in `[project].version` in `pyproject.toml`.
  Runtime surfaces read the package's metadata-backed `__version__`.
- Before 1.0: incompatible public API/CLI/config/format changes bump minor;
  compatible features and fixes bump patch. This is our project convention.
  From 1.0: breaking = major, feature = minor, fix = patch.
- Add user-visible changes to `CHANGELOG.md` under `Unreleased` with the change.
  Docs/tests/internal refactors alone do not require a bump.
- At release time, update version, lockfile, and dated changelog together;
  run `uv sync`, `just check`, and `uv build`. Verify a fresh wheel install's
  metadata and `__version__` equal the release version (never `unknown`).
- Tag the landed release commit `vX.Y.Z`; never retag published releases.
  Feature commits do not automatically trigger releases or publication.

## Layout

src layout, so `uv run pytest` imports the INSTALLED package rather than the
working directory. `notebooks/` and `scripts/` may import the package; the
package imports neither.

```
src/kartsim_gym/
  _upstream.py      KARTSIM_COMMIT pin; locate / sparse-clone KartSim (never vendored)
  _node.py          find or download Node.js >= 22
  assets.py         fetch game packs on demand (sha256-checked); never commit them
  build.py          Workspace: copy client, npm ci, bundle bench TS, extract tracks;
                    copy + build kart-native (native engine) inside the workspace
  protocol.py       KRL1 binary framing (pure functions)
  backend.py        one env-server process (JS or native)
  config.py         EnvConfig -> env-server argv, presets base/pace/polish
  actions.py        MultiDiscrete <-> KartSim's flat 96 actions
  observation.py    names of the 82 observation features
  env.py            KartSimEnv (gym.Env, one race)
  sensor_rgb.py     opt-in single-env ray projection (not a camera)
  camera_rgb.py     synthetic pinhole camera, JS official starts only
  vector_env.py     KartSimVectorEnv (gymnasium VectorEnv, SAME_STEP autoreset)
  integrations/     sb3.py: SB3 VecEnv adapter
  baselines/        args.py (torch-free), ppo.py (single file), sb3_ppo.py, student.py (distillation)
  baselines/        takeover.py (diagnostic only), vision_variants.py (camera/speed/GRU)
  evaluate.py       timed races, KSV ghost, action save / replay
  benchmark.py      kartsim-gym-benchmark-v1 suite: tasks, seeded episodes, scores, benchmark.json/.md
  wrappers.py       Gymnasium disturbance wrappers: sticky / noisy / delayed actions, obs noise
  fingering.py      standard 指法 export / check / replay via upstream tools (also of action files)
  search.py         TAS-style local search over an action sequence (kartsim-gym search)
  hub.py            Hugging Face Hub push / download + model card
  manifest.py       run manifest.json: commits, engines, argv, KRL1 header, hashes, totals
  tracking.py       optional MLflow tracking (no-op and import-free when off)
  render.py         top-down race video (matplotlib + Pillow + ffmpeg); _js/ Node helpers bundled into the workspace
  _log.py           loguru setup; called by entry points, never at import
  settings.py       pydantic-settings; defaults < .env < environment
  cli/              one dataclass per subcommand
notebooks/colab/    quickstart.ipynb (Open in Colab)
tests/              unit tests run anywhere; `kartsim` marker needs a workspace
scripts/            repo helpers, NOT importable from the package
                    (update_upstream.py: `just update-upstream <sha>`, pin move + gates)
```

## Hard constraints

- **Never commit KartSim code or game data.** KartSim has no license and its
  resources are copyrighted. No vendored upstream files, no `*.rho`, `*.rho5`,
  `*-track.1s`, `kart-profiles.json`, checkpoints or recordings in git.
- **Parity with upstream is the contract.** `config.EnvConfig.argv` must keep
  matching `train.Worker`; `tests/test_integration.py::test_parity_with_upstream_worker`
  proves it byte for byte. Run it (needs `kartsim-gym setup`) after touching
  `config.py`, `protocol.py`, `backend.py` or the pin.
  Move the pin only with `just update-upstream <sha>` (it runs that test and the
  other gates); it never commits.
- **No silent engine fallback.** A native request that falls back to JS must
  raise unless the caller opted in. `just parity` (JS vs native, byte for byte)
  must pass after touching `backend.py`, the native build or the pin.

## Conventions worth knowing

- **Logging.** Library modules use
  `logging.getLogger(__name__)` and never configure anything. Only entry points
  call `_log.configure()`. A library that calls `loguru.logger.add()` hijacks
  the logging of every program that imports it.
- **Commands are data.** Each subcommand is a frozen dataclass with a `run()`
  returning an exit code, so tests exercise it without parsing argv.
- **Exit codes.** `0` success, `1` unexpected error, `2` usage error (tyro),
  `4` validation error. Documented in `src/kartsim_gym/cli/__init__.py`
  and asserted in `tests/test_cli.py`.
- **No `just`?** Every recipe is a plain `uv run ...`. The
  [taskipy](https://github.com/taskipy/taskipy) alternative puts the same
  commands under `[tool.taskipy.tasks]` in `pyproject.toml`, at the cost of a
  runtime dependency that cannot run before the environment exists.

## Research reporting

At the start of each study, compare `git ls-remote https://github.com/kbl13350/KartSim.git HEAD`
with `KARTSIM_COMMIT` and the actual checkout. If upstream moved, fetch and review
that SHA in isolation before freezing the study. Use `just update-upstream <sha>
--revert-on-fail` with a matching isolated checkout (or unset `KARTSIM_ROOT`).
Require Worker and JS/native parity, camera sync, a duel smoke test and a fixed
expert replay before adopting it. Keep the old pin on failure. Record physics or
scoring changes and re-baseline; never mix simulator versions within a comparison.

Update `docs/index.md` alongside material experiments, including negative results.
Record the parent checkpoint, training/evaluation split changes, budget, seeds,
metric definitions, commands and limitations. Keep raw artifacts under `runs/`.
Distinguish a driver, a track specialist and a replay; never label an adaptation
track as held out for its descendants. Keep proposals separate from results.

For site changes, update the English navigation in `zensical.toml`. Each new
lesson under `docs/learn/` links the learning map, a neighbouring lesson and
concrete experiment evidence. Follow `docs/research/note-pattern.md`; run
`just lesson-links` to regenerate backlinks, then `just docs-build`. The site is built only from `docs/`; do not include game
assets, runs, hidden project files or user data. PRs are build-only. Only validated main-branch pushes deploy to Pages.

## Research priorities

Start with `just research-queue --json` and [the operating procedure](docs/research/research-loop.md).
Claim nonconflicting work before running it. Keep new hypotheses and reviewed
findings in `backlog/research.toml`. Run `just research-queue --write` after
changes; do not hand-edit the generated TODO or priority page. A queue entry
is not authorization to launch paid jobs or inspect reserved layouts.

## After changing the CLI

Command names, flags, defaults, and docstrings are documented below from
`--help`. Regenerate and commit:

```bash
just docs-sync
```

`just check` runs `just docs-check`, which fails when this block is stale.

## CLI reference

<!-- BEGIN CLI (generated by scripts/sync_agent_docs.py - do not edit) -->

```console
$ kartsim-gym --help
usage: kartsim-gym [-h] {setup,doctor,smoke,bench,train-ppo,train-sb3,evaluate,benchmark,replay,search,export-fingering,check-fingering,render,hub-push,info}

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help            show this help message and exit                                        │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ subcommands ────────────────────────────────────────────────────────────────────────────────╮
│ (required)                                                                                   │
│   • setup             Clone KartSim (pinned, no LFS), install its npm packages, fetch the    │
│                       packs the tracks need, bundle.                                         │
│   • doctor            Check Python, Node.js, the KartSim checkout, the workspace and         │
│                       optional extras. Changes nothing.                                      │
│   • smoke             Gymnasium check_env plus a random-action episode; proves the install   │
│                       works end to end.                                                      │
│   • bench             Simulation throughput with random actions, for a few worker counts.    │
│   • train-ppo         Train the single-file PPO (KartSim's trainer, re-implemented). Needs   │
│                       the torch extra.                                                       │
│   • train-sb3         Train Stable-Baselines3 PPO. Needs the sb3 extra.                      │
│   • evaluate          Timed races from the official start: one deterministic, plus sampled   │
│                       ones.                                                                  │
│   • benchmark         Seeded robustness / generalisation suite (kartsim-gym-benchmark-v1):   │
│                       starts, disturbances, karts, tracks.                                   │
│   • replay            Re-run a saved action sequence open-loop and check it reproduces the   │
│                       race.                                                                  │
│   • search            TAS-style local search on a race's action sequence (see                │
│                       kartsim_gym.search); verified by replay.                               │
│   • export-fingering  Export a checkpoint's deterministic race as a standard fingering (指法)  │
│                       JSON for the AI 榜.                                                     │
│   • check-fingering   Check a fingering file with KartSim's `fingering.py check`; optionally │
│                       replay it in the simulator.                                            │
│   • render            Draw one race as a top-down video (MP4; GIF without ffmpeg). Needs the │
│                       render extra.                                                          │
│   • hub-push          Upload a folder (best.pt, eval.json, ...) to the Hugging Face Hub with │
│                       a generated model card.                                                │
│   • info              Print the resolved configuration as JSON.                              │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `setup`

```console
$ kartsim-gym setup --help
usage: kartsim-gym setup [-h] [SETUP OPTIONS]

Clone KartSim (pinned, no LFS), install its npm packages, fetch the packs the tracks need, bundle.

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help                show this help message and exit                                    │
│ --tracks [STR [STR ...]]  (default: village_R01)                                             │
│ --kartsim-root {None}|PATH                                                                   │
│                           Use this KartSim checkout instead of cloning one (also: env var    │
│                           KARTSIM_ROOT). (default: None)                                     │
│ --no-node-download, --no-no-node-download                                                    │
│                           Fail instead of downloading Node.js when no Node.js >= 22 is on    │
│                           PATH. (default: False)                                             │
│ --native, --no-native     Also build the C++ engine into the workspace (KartSim's build.sh;  │
│                           needs a C++ compiler), check its math against Node.js and that it  │
│                           runs the first track; exit code 4 if not. (default: False)         │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `doctor`

```console
$ kartsim-gym doctor --help
usage: kartsim-gym doctor [-h] [--track STR]

Check Python, Node.js, the KartSim checkout, the workspace and optional extras. Changes nothing.

╭─ options ────────────────────────────────────╮
│ -h, --help   show this help message and exit │
│ --track STR  (default: village_R01)          │
╰──────────────────────────────────────────────╯
```

### `smoke`

```console
$ kartsim-gym smoke --help
usage: kartsim-gym smoke [-h] [--track STR]

Gymnasium check_env plus a random-action episode; proves the install works end to end.

╭─ options ────────────────────────────────────╮
│ -h, --help   show this help message and exit │
│ --track STR  (default: village_R01)          │
╰──────────────────────────────────────────────╯
```

### `bench`

```console
$ kartsim-gym bench --help
usage: kartsim-gym bench [-h] [BENCH OPTIONS]

Simulation throughput with random actions, for a few worker counts.

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help       show this help message and exit                                             │
│ --track STR      (default: village_R01)                                                      │
│ --workers [INT [INT ...]]                                                                    │
│                  (default: 1 2)                                                              │
│ --envs-per-worker INT                                                                        │
│                  (default: 32)                                                               │
│ --seconds FLOAT  (default: 10.0)                                                             │
│ --engine {js,native}                                                                         │
│                  (default: js)                                                               │
│ --manifest {None}|PATH                                                                       │
│                  Write the run manifest (hosts, env-server argv, per-row throughput) here;   │
│                  None to skip. (default: runs/bench/manifest.json)                           │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `train-ppo`

```console
$ kartsim-gym train-ppo --help
usage: kartsim-gym train-ppo [-h] [TRAIN-PPO OPTIONS]

Train the single-file PPO (KartSim's trainer, re-implemented). Needs the torch extra.

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help         show this help message and exit                                           │
│ --track STR        (default: village_R01)                                                    │
│ --out PATH         (default: runs/ppo)                                                       │
│ --minutes FLOAT    Wall-clock training budget for the whole chain. (default: 60.0)           │
│ --chain STR        kartsim (base -> pace -> polish), base, race (pace -> polish) or polish.  │
│                    (default: kartsim)                                                        │
│ --init {None}|PATH                                                                           │
│                    Start from this KartSim-format checkpoint (fine-tuning). (default: None)  │
│ --num-workers INT  Env processes; 0 = auto (up to 16). Must be a multiple of the weighted    │
│                    track count. (default: 0)                                                 │
│ --envs-per-worker INT                                                                        │
│                    (default: 32)                                                             │
│ --rollout INT      (default: 256)                                                            │
│ --epochs INT       (default: 4)                                                              │
│ --minibatch INT    (default: 4096)                                                           │
│ --lr FLOAT         (default: 0.0003)                                                         │
│ --gamma FLOAT      (default: 0.997)                                                          │
│ --lam FLOAT        (default: 0.95)                                                           │
│ --clip FLOAT       (default: 0.2)                                                            │
│ --entropy FLOAT    (default: 0.01)                                                           │
│ --max-kl FLOAT     (default: 0.03)                                                           │
│ --eval-every INT   Rounds between timed races (deterministic, official start). (default: 10) │
│ --seed INT         (default: 1)                                                              │
│ --engine {js,native}                                                                         │
│                    (default: js)                                                             │
│ --threads INT      Torch threads; 0 = leave one core per env process free when possible.     │
│                    (default: 0)                                                              │
│ --hidden INT       (default: 256)                                                            │
│ --target-seconds {None}|FLOAT                                                                │
│                    Stop early once the deterministic race is this fast. (default: None)      │
│ --config-overrides [STR FLOAT [STR FLOAT ...]]                                               │
│                    (default: )                                                               │
│ --mlflow, --no-mlflow                                                                        │
│                    Log params, per-update metrics and artifacts to MLflow (mlflow extra; or  │
│                    KARTSIM_GYM_MLFLOW=1). (default: False)                                   │
│ --extra-tracks [STR [STR ...]]                                                               │
│                    Train on --track and these additional tracks. Timed races still use       │
│                    --track. (default: )                                                      │
│ --home-weight INT  Workers on --track per worker on each additional track (positive          │
│                    integer). (default: 1)                                                    │
│ --rounds {None}|INT                                                                          │
│                    Run exactly this many PPO updates instead of using --minutes. Stage       │
│                    shares apply to rounds. (default: None)                                   │
│ --kart {None}|INT  Stock kart catalog ID for training and evaluation (default: practice      │
│                    kart). (default: None)                                                    │
│ --reverse-start, --no-reverse-start                                                          │
│                    Face backwards in mid-track practice and favour reverse on a fresh        │
│                    policy. Timed starts stay official. (default: False)                      │
│ --extra-karts [INT [INT ...]]                                                                │
│                    Additional stock kart IDs for balanced training on each track. Timed      │
│                    races use --kart. (default: )                                             │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `train-sb3`

```console
$ kartsim-gym train-sb3 --help
usage: kartsim-gym train-sb3 [-h] [TRAIN-SB3 OPTIONS]

Train Stable-Baselines3 PPO. Needs the sb3 extra.

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help             show this help message and exit                                       │
│ --track STR            (default: village_R01)                                                │
│ --out PATH             (default: runs/sb3)                                                   │
│ --minutes FLOAT        (default: 60.0)                                                       │
│ --preset STR           Reward preset for the whole run: base, pace, polish or default.       │
│                        (default: base)                                                       │
│ --init {None}|PATH     Continue from an SB3 ``model.zip`` (its ``vecnormalize.pkl`` must sit │
│                        next to it). (default: None)                                          │
│ --num-workers INT      (default: 0)                                                          │
│ --envs-per-worker INT  (default: 32)                                                         │
│ --n-steps INT          (default: 256)                                                        │
│ --batch-size INT       (default: 4096)                                                       │
│ --n-epochs INT         (default: 4)                                                          │
│ --lr FLOAT             (default: 0.0003)                                                     │
│ --gamma FLOAT          (default: 0.997)                                                      │
│ --gae-lambda FLOAT     (default: 0.95)                                                       │
│ --ent-coef FLOAT       (default: 0.01)                                                       │
│ --target-kl FLOAT      (default: 0.03)                                                       │
│ --eval-minutes FLOAT   Wall-clock minutes between timed races. (default: 2.0)                │
│ --seed INT             (default: 1)                                                          │
│ --device STR           (default: cpu)                                                        │
│ --mlflow, --no-mlflow  Log params, per-update metrics and artifacts to MLflow (mlflow extra; │
│                        or KARTSIM_GYM_MLFLOW=1). (default: False)                            │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `evaluate`

```console
$ kartsim-gym evaluate --help
usage: kartsim-gym evaluate [-h] [EVALUATE OPTIONS]

Timed races from the official start: one deterministic, plus sampled ones.

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help              show this help message and exit                                      │
│ --checkpoint STR        A best.pt / last.pt (KartSim format), an SB3 model.zip, or           │
│                         hf://<repo>/<file>. (default:                                        │
│                         hf://daviddwlee84/kartsim-ppo-village_R01/best.pt)                   │
│ --track STR             (default: village_R01)                                               │
│ --sampled INT           Extra races with sampled (stochastic) actions, for P50/P95 and       │
│                         finish rate. (default: 4)                                            │
│ --ksv {None}|PATH       Also record the deterministic race as a KartSim ghost (.ksv) file.   │
│                         (default: None)                                                      │
│ --actions {None}|PATH   Also save the deterministic race's actions as JSON (replay with      │
│                         `kartsim-gym replay`). (default: None)                               │
│ --out {None}|PATH       Write the JSON report here as well. (default: None)                  │
│ --engine {js,native}    Physics engine; native never falls back to JS (and cannot record     │
│                         --ksv). (default: js)                                                │
│ --manifest {None}|PATH  Write the run manifest here (default with --out: <out                │
│                         stem>.manifest.json next to it). (default: None)                     │
│ --kart INT              Stock kart catalog ID; defaults to the practice kart, not the        │
│                         checkpoint's training kart. (default: 0)                             │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `benchmark`

```console
$ kartsim-gym benchmark --help
usage: kartsim-gym benchmark [-h] [BENCHMARK OPTIONS]

Seeded robustness / generalisation suite (kartsim-gym-benchmark-v1): starts, disturbances, karts, tracks.

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help        show this help message and exit                                            │
│ --checkpoint STR  A best.pt / last.pt (KartSim format), an SB3 model.zip, or                 │
│                   hf://<repo>/<file>. (default:                                              │
│                   hf://daviddwlee84/kartsim-ppo-village_R01/best.pt)                         │
│ --suite {v1}      (default: v1)                                                              │
│ --track STR       Home track: the one the policy was trained on. (default: village_R01)      │
│ --tasks [STR [STR ...]]                                                                      │
│                   Run only these tasks or groups (official, start, disturbance, kart,        │
│                   track); default all. (default: )                                           │
│ --engine {js,native}                                                                         │
│                   Physics engine; native never falls back to JS. (default: js)               │
│ --out PATH        Folder for benchmark.json, benchmark.md and manifest.json. (default:       │
│                   runs/benchmark)                                                            │
│ --list-tasks, --no-list-tasks                                                                │
│                   Print the suite definition and exit. (default: False)                      │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `replay`

```console
$ kartsim-gym replay --help
usage: kartsim-gym replay [-h] PATH

Re-run a saved action sequence open-loop and check it reproduces the race.

╭─ positional arguments ───────────────────────────────────────────────────╮
│ PATH        JSON written by `kartsim-gym evaluate --actions`. (required) │
╰──────────────────────────────────────────────────────────────────────────╯
╭─ options ────────────────────────────────────────────────────────────────╮
│ -h, --help  show this help message and exit                              │
╰──────────────────────────────────────────────────────────────────────────╯
```

### `search`

```console
$ kartsim-gym search --help
usage: kartsim-gym search [-h] [SEARCH OPTIONS]

TAS-style local search on a race's action sequence (see kartsim_gym.search); verified by replay.

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help      show this help message and exit                                              │
│ --actions {None}|PATH                                                                        │
│                 Start from this actions file (`evaluate --actions`); else from               │
│                 --checkpoint's deterministic race. (default: None)                           │
│ --checkpoint {None}|STR                                                                      │
│                 Policy for the start race and the policy tail (best.pt or                    │
│                 hf://<repo>/<file>; torch extra). (default: None)                            │
│ --track STR     (default: village_R01)                                                       │
│ --budget-evals INT                                                                           │
│                 Stop after this many candidate races (deterministic for a seed). (default:   │
│                 100000)                                                                      │
│ --budget-seconds FLOAT                                                                       │
│                 Stop after this much wall-clock time (in-flight candidates are dropped).     │
│                 (default: 600.0)                                                             │
│ --engine {js,native}                                                                         │
│                 Engine of the search races (native: ~3x faster, never falls back); replay    │
│                 checks on JS. (default: js)                                                  │
│ --workers INT   Env-server processes; each races --envs-per-worker candidates at a time.     │
│                 (default: 4)                                                                 │
│ --envs-per-worker INT                                                                        │
│                 (default: 16)                                                                │
│ --seed INT      (default: 0)                                                                 │
│ --tail {auto,open,policy}                                                                    │
│                 After the changed window: the old decisions open loop, or the policy (auto:  │
│                 policy with a checkpoint). (default: auto)                                   │
│ --margin FLOAT  Abandon a candidate this many metres behind the incumbent at the same        │
│                 decision. (default: 5.0)                                                     │
│ --grace INT     Decisions after the changed window before a candidate may be abandoned.      │
│                 (default: 30)                                                                │
│ --span INT      Decisions in the cursor segment most windows are drawn from. (default: 200)  │
│ --patience INT  Candidates without improvement before the cursor moves half a span on.       │
│                 (default: 1500)                                                              │
│ --out PATH      (default: runs/search)                                                       │
│ --fingering, --no-fingering                                                                  │
│                 Also export the result as a standard fingering file (AI 榜 rule), check and   │
│                 replay it. (default: True)                                                   │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `export-fingering`

```console
$ kartsim-gym export-fingering --help
usage: kartsim-gym export-fingering [-h] [EXPORT-FINGERING OPTIONS]

Export a checkpoint's deterministic race as a standard fingering (指法) JSON for the AI 榜.

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help         show this help message and exit                                           │
│ --checkpoint STR   A best.pt / last.pt (KartSim format) or hf://<repo>/<file>. Needs the     │
│                    torch extra. (default: hf://daviddwlee84/kartsim-ppo-village_R01/best.pt) │
│ --track STR        (default: village_R01)                                                    │
│ --out {None}|PATH  Where to write the file (default: <track>-fingering.json). (default:      │
│                    None)                                                                     │
│ --seconds FLOAT    Game-time limit of the race (at most 300). (default: 300.0)               │
│ --allow-unfinished, --no-allow-unfinished                                                    │
│                    Write the file even when the race does not finish. (default: False)       │
│ --check, --no-check                                                                          │
│                    Also run KartSim's `fingering.py check` and replay the file in the        │
│                    simulator. (default: True)                                                │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `check-fingering`

```console
$ kartsim-gym check-fingering --help
usage: kartsim-gym check-fingering [-h] PATH [--replay | --no-replay]

Check a fingering file with KartSim's `fingering.py check`; optionally replay it in the simulator.

╭─ positional arguments ───────────────────────────────────────────────────────────────────────╮
│ PATH                   A kart-ai-live-trajectory-v1 JSON. (required)                         │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help             show this help message and exit                                       │
│ --replay, --no-replay  Also drive the file in the simulator (AI 榜 dual-boost rule) and       │
│                        report its race time. (default: False)                                │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `render`

```console
$ kartsim-gym render --help
usage: kartsim-gym render [-h] [RENDER OPTIONS]

Draw one race as a top-down video (MP4; GIF without ffmpeg). Needs the render extra.

╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help         show this help message and exit                                           │
│ --checkpoint {None}|STR                                                                      │
│                    Race this checkpoint (best.pt, model.zip or hf://<repo>/<file>) and draw  │
│                    it. (default: None)                                                       │
│ --actions {None}|PATH                                                                        │
│                    Replay an actions file (`kartsim-gym evaluate --actions`) and draw it;    │
│                    its track wins. (default: None)                                           │
│ --ksv {None}|PATH  Draw a KartSim ghost file (no key display: a ghost has no inputs).        │
│                    (default: None)                                                           │
│ --fingering {None}|PATH                                                                      │
│                    Replay standard 8 or 16 ms player input JSON; its track wins. (default:   │
│                    None)                                                                     │
│ --techniques, --no-techniques                                                                │
│                    Show detected techniques on the primary kart's HUD. (default: False)      │
│ --technique-locale {zh-TW,zh-CN,ko,en}                                                       │
│                    Language of technique names only (requires --techniques). (default:       │
│                    zh-TW)                                                                    │
│ --versus [STR [STR ...]]                                                                     │
│                    More races drawn alongside the first: .ksv, actions/fingering .json or    │
│                    checkpoints. (default: )                                                  │
│ --out PATH         .mp4 (needs ffmpeg) or .gif. (default: race.mp4)                          │
│ --track STR        (default: village_R01)                                                    │
│ --fps FLOAT        (default: 20.0)                                                           │
│ --speed FLOAT      Playback speed (2 = twice real time). (default: 1.0)                      │
│ --height INT       Video height in pixels; the width is 16:9. (default: 540)                 │
│ --start {None}|FLOAT                                                                         │
│                    First race second to show (default: one second before START). (default:   │
│                    None)                                                                     │
│ --duration {None}|FLOAT                                                                      │
│                    Seconds of race to show (default: until two seconds after the finish).    │
│                    (default: None)                                                           │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `hub-push`

```console
$ kartsim-gym hub-push --help
usage: kartsim-gym hub-push [-h] [HUB-PUSH OPTIONS] PATH

Upload a folder (best.pt, eval.json, ...) to the Hugging Face Hub with a generated model card.

╭─ positional arguments ───────────────────────────────────────────────────────────────────────╮
│ PATH                     folder (required)                                                   │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ options ────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help               show this help message and exit                                     │
│ --repo-id STR            (default: daviddwlee84/kartsim-ppo-village_R01)                     │
│ --track STR              (default: village_R01)                                              │
│ --private, --no-private  (default: False)                                                    │
│ --notes {None}|PATH      Markdown file inserted into the model card (training details,       │
│                          caveats). (default: None)                                           │
│ --dry-run, --no-dry-run  (default: False)                                                    │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `info`

```console
$ kartsim-gym info --help
usage: kartsim-gym info [-h]

Print the resolved configuration as JSON.

╭─ options ───────────────────────────────────╮
│ -h, --help  show this help message and exit │
╰─────────────────────────────────────────────╯
```

<!-- END CLI -->
