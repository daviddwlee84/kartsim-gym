# kartsim-gym

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/daviddwlee84/kartsim-gym/blob/main/notebooks/colab/quickstart.ipynb)
[![CI](https://github.com/daviddwlee84/kartsim-gym/actions/workflows/ci.yml/badge.svg)](https://github.com/daviddwlee84/kartsim-gym/actions/workflows/ci.yml)

[Gymnasium](https://gymnasium.farama.org/) environments for **KartRider time
attack**, built on [KartSim](https://github.com/kbl13350/KartSim): a
reconstruction of the game's physics with a headless, deterministic,
batched environment server.

KartSim ships its own web training panel and PPO trainer. kartsim-gym puts a
standard RL API in front of the same simulator, so you can use any algorithm or
library, and run it anywhere Python runs, including the free Google Colab CPU
runtime.

- `gym.make("KartSim/TimeAttack-v0")` and a native `gymnasium.vector.VectorEnv`
  (many races per process, several processes), with same-step autoreset.
- **Byte-identical to KartSim's trainer**: same observations, rewards and
  episode ends as `kart-train/webclone/rl/train.py`, checked in the test suite.
- Two PPO baselines: a single-file PPO that reproduces KartSim's trainer
  (checkpoints load in KartSim's panel), and Stable-Baselines3 PPO.
- A **pretrained policy** on the Hugging Face Hub, evaluation that matches how
  KartSim times a race, ghost (`.ksv`) export, bit-exact action replay and
  standard fingering (指法) export for the game's AI leaderboard.
- No KartSim code or game data in this repository: `kartsim-gym setup` fetches
  the pinned simulator and only the ~70 MB of resources one track needs. See
  [NOTICE.md](NOTICE.md).

[Research log and roadmap](docs/index.md) · [Camera driving and open-source baselines](docs/vision.md)

[Research website](https://daviddwlee84.github.io/kartsim-gym/) · New to the game? [Read a first race](docs/guide/first-race.md) and
[compare technique names](docs/techniques.md#hud-names-by-locale).
For a local documentation preview, use `just docs-serve` (or `just docs-serve 8769`).
`just docs-build` checks the static site, search and Markdown exports without deploying.

[Research tree and milestones](docs/roadmap.md) · **[Learn RL by racing](https://daviddwlee84.github.io/kartsim-gym/learn/)**
connects twelve short lessons, worked examples, primary references and the
[measured experiments](docs/index.md). For a new run, follow the
[linked-note pattern](docs/research/note-pattern.md).

## Quick start

Requires Python 3.11+, `git`, and Node.js 22+ (downloaded automatically into
the cache when missing).

```bash
pip install "kartsim-gym[all] @ git+https://github.com/daviddwlee84/kartsim-gym"
kartsim-gym setup --tracks village_R01   # ~1 min: clone KartSim (no LFS), npm ci, fetch packs, bundle
kartsim-gym smoke                        # Gymnasium check_env + a random episode
kartsim-gym evaluate                     # race the pretrained policy from the Hub
```

```python
import gymnasium as gym
import kartsim_gym

env = gym.make("KartSim/TimeAttack-v0", track="village_R01")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

# For training: 4 processes x 32 races = 128 parallel races
vec = kartsim_gym.KartSimVectorEnv("village_R01", num_workers=4, envs_per_worker=32)
```

Train (the wall-clock budget covers KartSim's whole `base -> pace -> polish`
curriculum):

```bash
kartsim-gym train-ppo --minutes 60 --out runs/ppo     # single-file PPO (torch)
kartsim-gym train-sb3 --minutes 60 --out runs/sb3     # Stable-Baselines3
kartsim-gym evaluate --checkpoint runs/ppo/best.pt --ksv best.ksv --actions best.json
kartsim-gym replay best.json                          # reproduces the race to the millisecond
kartsim-gym export-fingering --checkpoint runs/ppo/best.pt --out best-fingering.json
```

## The environment

| | |
|---|---|
| Observation | `Box(82,)` float32, kart-local so one policy can drive any track: 33 kart-state features (speed, slip, drift, nitro gauge, ...), the next 5 route gates in the kart's frame, 11 road rays (distance + wall flag), laps/distance to the finish. Names: `kartsim_gym.observation.NAMES`. |
| Action | `MultiDiscrete([4, 3, 2, 2, 2])`: steer (none, left, right, both), accelerator (none, forward, back), drift, booster, exceed. `action_mode="discrete"` gives KartSim's flat `Discrete(96)`. |
| Decision | Every `repeat=2` physics ticks (32 ms). |
| Reward | Metres of route progress, wall/fall/stuck penalties, optional nitro-gauge and finish-time shaping; computed inside the simulator, configured by `EnvConfig` / presets `base`, `pace`, `polish`. |
| Episode | Ends on finish (2 laps on `village_R01`), fall, stuck, no progress, or the step limit (truncation). |
| Determinism | Fixed by the seed at `reset(seed=...)`: same seed, same actions, same bytes. |

`EnvConfig` mirrors the arguments of KartSim's environment server (see
`kartsim_gym/config.py` for each field and the slot it fills). Evaluation
always uses the official standing start, 2 laps and no practice shaping, like
KartSim's own timed races.

For an official-start JS race, `kartsim_gym.make_eval_env(observation_mode=...)`
selects `state` (82 floats), `sensor_rgb` (96 × 96 road-ray diagram) or
`camera_rgb` (96 × 54 synthetic perspective camera). The camera samples the
3D collision surface at each decision; it is not the textured web client.
See [observation modes and examples](docs/vision.md).

To train small students from matched teacher demonstrations see the
[distillation pilot](docs/research/distillation.md). The student checkpoints use a
separate architecture, not the PPO checkpoint loader.

## Shared-world research

`PackEnv` in `kartsim_gym.pack_env` steps up to eight karts in one local
JS world. This is not a vector of independent solo races. See the
[shared-policy experiment](docs/research/pack.md) for an eight-seat PPO
pilot and opponent masking. [AI board submissions](docs/research/ai-board.md)
use standard inputs, not weights; these tools never log in or submit runs.

## Watching a race

`kartsim-gym render` draws a race as a top-down video: the road from the
track's own geometry, the kart with a short trail, and a HUD with the race
clock, speed, lap, progress, drift/boost state and the keys held at each
moment (laid out like the KartSim client's AI key overlay). It needs the
`render` extra (matplotlib; included in `all`) and `ffmpeg` for MP4, otherwise
it writes a GIF.

```bash
kartsim-gym render --checkpoint runs/ppo/best.pt --out race.mp4      # race it, then draw it
kartsim-gym render --actions best.json --versus runs/ppo/last.pt     # two karts on one map
kartsim-gym render --fingering player.json --techniques --out skills.mp4
kartsim-gym render --actions best.json --techniques --technique-locale ko
kartsim-gym render --ksv best.ksv --speed 2 --out race.gif           # a ghost (no key display)
```

`--techniques` flashes one [technique name](docs/techniques.md) at a time in the
primary kart's status row. `--technique-locale` selects `zh-TW` (default), `zh-CN`,
`ko` or `en` for **names only**; missing system glyphs fall back to English with a
warning. Local recipes: `just render --fingering player.json --techniques` or
`just render-policy --checkpoint best.pt --techniques` (includes policy loaders).

Use a completed `kart-ai-live-trajectory-v1` file for ordered key events, including
release/re-press in the same tick. Native 8 and 16 ms files use their own clock and
dual-boost setting. As in `check-fingering --replay`, the page clock starts on the
first tick, so its finish is one tick earlier than the trainer clock. Actions and
checkpoints only reveal decision boundaries. Ghosts have no input history: only
start, mini and dual boost states can be labelled, not Exceed or combinations.

```python
from kartsim_gym.render import render_race

video = render_race("best.json", "race.mp4", versus=["runs/ppo/last.pt"])
```

A checkpoint or action file is raced once (deterministic, official start) with
the env server recording a ghost; the poses come from that ghost (10 per
second, interpolated) and the keys from the race's actions. The road and the
poses are read from the game files on your machine at run time. The video
therefore shows copyrighted game data: keep it to yourself, do not commit or
publish it. A 103 s race at the default 960x540 and 20 fps renders in 15.5 s
on the free Colab CPU runtime (2 vCPU; 4.4 MB) and in 2 s on an Apple M4;
`--speed 2` halves time and size.
KartSim's own 3D race viewer can also replay a ghost in headless Chromium, but
it needs about 670 MB more game packs and Playwright, so it is not packaged.

## Results

On `village_R01` (城镇 高速公路 / Village Highway, 2 laps, 7.4 km). KartSim's
published best for this track is about 97.8 s.

| Policy | Training | Deterministic race | Sampled races (20): P50 / P95 | Finish rate |
|---|---|---|---|---|
| Pretrained single-file PPO, [`best.pt` on the Hub](https://huggingface.co/daviddwlee84/kartsim-ppo-village_R01) | 3 h, 8 processes x 32 races, 160 M decisions, 10-core Apple M-series | **102.640 s** | 104.224 s / 105.072 s | 21/21 |
| same run, `last.pt` | (end of training) | 103.168 s | 103.760 s / 104.528 s | 21/21 |
| single-file PPO from scratch | 4 min, 6 processes | 138.3 s | 144.0 s / 146.8 s | 4/4 |
| single-file PPO from scratch | 1.5 min, 2 processes (Colab-sized) | 184.0 s (first finish, at 1.1 min) | - | - |
| single-file PPO from scratch, on Colab | 5 min, free CPU runtime | 152.3 s (first finish, at 5.2 min) | - | - |

The pretrained policy is within 5% of KartSim's best; its race telemetry shows
boost 87% of the time, 98 drifts and no wall contact.

Simulator throughput (JS engine, random actions):

| Machine | 1 process | 2 processes | 4 processes |
|---|---|---|---|
| Apple M-series (10 cores) | ~19k decisions/s | - | ~33k |
| GitHub Actions `ubuntu-latest` (2 vCPU) | ~6.4k | ~10.9k | - |
| Google Colab free CPU runtime (2 vCPU, 12 GB) | - | ~2-3k | - |

PPO training runs at about 15k decisions/s overall with 8 processes on the
Mac, and about 1k on the free Colab runtime (measured with `just colab-test`:
the first finished race, 152.3 s, came after 5.2 minutes of training from
scratch). On Colab, loading the pretrained policy or fine-tuning it is the fast
path; a Colab Pro high-RAM runtime (8 vCPU) trains several times faster.

## Track and kart names

Run `just names village_R01 1398` or `just names --search "Village Highway"` with a full pinned checkout (`--upstream PATH`). [Regional labels and lookup examples](docs/names.md) explain aliases and missing values. Race IDs never change.

## Multi-track PPO

`train-ppo` can share one actor, critic and observation normaliser across tracks.
Each worker keeps its own track, including on auto-reset. The list starts with
`--track` followed by `--extra-tracks` and repeats once per group of workers.
By default each track gets equal **decisions**, not necessarily equal numbers
of episodes. For home-track rehearsal, `--home-weight N` assigns N workers to
the home track per worker on each extra track. `--num-workers` must be a
multiple of `(N + extra track count) × (1 + extra kart count)` or 0 for
automatic sizing. Each `--extra-karts` ID gets a full copy of the weighted
track schedule. Only `--kart` is used for timed evaluations. The policy sees
neither a track nor a kart ID in its 82 observations. See the [paired driving
panel](docs/research/driving-panel.md) and [two-driver test](docs/research/duel.md).

```bash
just train-ppo --init best.pt --kart 0 --extra-karts 1398 83 --num-workers 3 \
    --chain base --rounds 1 --envs-per-worker 4 --rollout 8 --threads 1 \
    --epochs 1 --engine native --lr 0 --out runs/multi-kart-smoke
```

This checks worker assignment, not learning. With the reference expert, the
96-decision smoke recorded three distinct training kart IDs (0, 1398, 83) in
`manifest.json` and evaluated kart 0 in 102.640 s.

```bash
kartsim-gym setup --native --tracks village_R01 village_R03 forest_R02 desert_R01
kartsim-gym train-ppo --track village_R01 --extra-tracks village_R03 forest_R02 desert_R01 \
    --num-workers 4 --engine native --init best.pt --rounds 64 --chain race --out runs/mixed
```

`--rounds` replaces `--minutes` with a fixed number of PPO updates, including
for the curriculum split. Stage boundaries round to the nearest update; very
short runs may skip stages. Do not combine it with `--target-seconds`.
`best.pt` is still selected on **the home track only**. Use `last.pt` for a
fixed-budget comparison. `summary.json` reports `worker_tracks` and
`decisions_by_track` (training only, excluding warm-up). In `manifest.json`,
`training_tracks` records each track's hash; use the individual process records
for its track, laps and KRL1 header, not the first worker's aggregate fields.

For a paired experiment from the same local KartSim-format `best.pt`:

```bash
just compare-tracks --init best.pt --out runs/paired --rounds 64 --seed 1
```

This recipe requires native setup and a fresh output directory. It fine-tunes
on `village_R01` alone and on the four tracks above, with the same seed, batch
size, and update count. Only after training does it benchmark the starting
policy and both final policies on `official` and the four held-out `track`
tasks. `comparison.json` contains per-task statistics; the individual benchmark
reports include every episode. Use an initial checkpoint that has never trained
on the held-out tracks. This subset is not a full suite score.

On Colab (8 vCPU, native), each arm trained for 2,097,152 decisions per seed
from the published `village_R01` policy. Each evaluation used the same nine
races per held-out track (one deterministic, eight sampled). The initial policy
finished 5/36, scored 31.99 on the track group and ran 102.640 s at home.

| Training seed | Held-out finishes (single / mixed) | Track score (single / mixed) | Deterministic home time, s (single / mixed) |
|---|---:|---:|---:|
| 1 | 4 / 12 | 30.11 / 43.12 | 103.856 / 105.312 |
| 2 | 5 / 11 | 26.38 / 43.61 | 103.920 / 104.944 |
| 3 | 6 / 8 | 33.85 / 37.75 | 103.824 / 105.648 |

Mixed training finished more held-out races in all three pairs (31/108 vs
15/108) but was 1.435 s slower at home on average. Most of the gain came from
`wkc_R04` (26/27 vs 14/27), with the rest on `china_R07` (5/27 vs 1/27).
Neither arm finished `village_R01_rvs` or `village_R12`. These are three
training seeds on four fixed test tracks, not 108 independent tests of transfer.

### Larger studies and failure diagnostics

The expanded set adds `village_R04`, `forest_R04`, `desert_R02` and `forest_R05`.
The following studies use 160 parallel environments, 256 decisions per rollout,
and 250 updates (10,240,000 training decisions per arm, excluding warm-up).

```bash
for study in scale strategy rehearsal; do
    just compare-tracks --study "$study" --init best.pt --out "runs/$study" --rounds 250 --seed 1
done
```

- `scale`: four vs eight tracks, fine-tuning with `pace -> polish`.
- `strategy`: eight tracks, `base -> pace -> polish`, with and without
  pretraining. Compare the pretrained arm to `scale/eight` for the curriculum effect.
- `rehearsal`: same curriculum and initial weights as `scale/eight`, with
  30% rather than 12.5% home decisions. This changes the worker layout from
  8 x 20 to 10 x 16, so the simulator seed streams are not identical.

Results on Colab (8 vCPU, native, training seed 1, final checkpoints only):

| Policy | Home deterministic (s) | Home mean (s) | Held-out finishes | Track group score |
|---|---:|---:|---:|---:|
| Initial | 102.640 | 104.061 | 5/36 | 31.99 |
| Four tracks | 107.568 | 109.113 | 13/36 | 45.45 |
| Eight tracks | 109.536 | 111.620 | 18/36 | 54.02 |
| Curriculum | 112.960 | 110.814 | 15/36 | 48.19 |
| Scratch | 138.448 | 143.589 | 17/36 | 52.01 |
| Rehearsal | 109.760 | 109.427 | 15/36 | 46.80 |

All policies finished all 17 home races (one deterministic and 16 sampled).
Rehearsal improved mean home time relative to eight-track fine-tuning but not
its deterministic time. Eight-track fine-tuning finished all nine races each
on `china_R07` and `wkc_R04`, and none on the two village tracks. On
`village_R12` all nine runs contacted a wall at 218–223 m; only sampled seeds
1102 and 1108 got past 300 m, reaching 3,169 and 3,220 m. These results describe
one training seed, not a ranking across seeds.

For deterministic failures on the two village tasks, prepare the tracks and run:

```bash
kartsim-gym setup --native --tracks village_R01_rvs village_R12
just diagnose --checkpoint runs/scale/eight/last.pt --out runs/diagnostics --video
```

`--tracks` overrides the two default IDs. Each CSV row pairs the selected
controls with the **post-decision** observation, including the terminal step.
The optional MP4 (requires ffmpeg) shows the next gate relative to the kart,
signed forward speed, front ray distance and wall contact. One frame is one
decision; elapsed seconds start at reset, not the race clock. A front ray
can end at an edge or its range limit; it is not a collision detector.

### Recovery probe (research only)

```bash
kartsim-gym setup --native --tracks village_R01 village_R01_rvs village_R12
just recovery --checkpoint runs/scale/eight/last.pt --out runs/recovery.json --perturb
```

This experiment does not change the policy's actions, publish a race, or add
an R button to KRL1. It separates three interventions:

- **Practice:** every valid practice section, one seeded standing start and
  one flying start with the same initial jitter, on the final lap. `clear`
  means reaching 100 m of progress or finishing. `finished` requires driving
  the remaining route. These are not literal in-race rescue poses. The native
  engine's automatic assistance is unchanged. `--official-only` skips practice.
- **External rescue:** the unmodified JS race must match the reference action
  sequence, outcome, time and progress (within 1 cm). At 16 decisions after
  first wall contact, compare no intervention, one neutral decision, and
  `resetFromCurrentSection()` followed by one neutral decision. The latter
  checks lap and clock preservation. This is simulator assistance, not a
  policy choice or a claim of identical game-client R behaviour.
- **Steering (`--perturb`):** for a finishing native reference, force left or
  right for eight decisions at 10, 30, 50, 70 and 90% of the decision sequence.
  Both runs use the same prefix and keep all non-steering controls identical
  until release. Then either replay the original inputs (forward after the
  sequence runs out) or return control to the policy. Unchanged trials are
  recorded but not scored.

## Reverse practice and cross-kart evaluation

`train-ppo --kart 51167 --reverse-start --chain base` selects a stock kart,
reverses mid-track practice orientation and biases fresh policies toward reverse.
Official starts stay normal. Specify the same `--kart` for `evaluate`; it defaults
to the practice kart. See the [controlled experiments](docs/research/reverse-driving.md)
for reproducible commands and the difference between reverse driving and a reverse layout.

## Benchmark

`evaluate` gives one deterministic time from the official start. `kartsim-gym
benchmark` runs `kartsim-gym-benchmark-v1`, a fixed, seeded suite that asks how
robust and how general a policy is:

```bash
kartsim-gym benchmark --checkpoint hf://daviddwlee84/kartsim-ppo-village_R01/best.pt \
    --engine native --out runs/benchmark/pretrained      # --tasks official kart ... for a subset
kartsim-gym benchmark --list-tasks                       # the suite definition, with its sha256
```

| group | task | what changes | episodes |
|---|---|---|---|
| official | `official` | nothing: official start | 1 deterministic + 16 sampled |
| start | `random-start` | standing start at a random section (±2.5 m sideways, ±0.15 rad heading, drawn by the env server), final lap, drive to the finish | 32 |
| start | `flying-start` | the same at 120-220 km/h with random gauge and 0-2 boosters | 32 |
| disturbance | `sticky-actions` | previous action repeated with p = 0.25 (Machado et al. 2018) | 16 |
| disturbance | `action-noise` | uniformly random action with p = 0.1 | 16 |
| disturbance | `obs-noise` | Gaussian σ = 0.1 (simulator units) on the 54 sensor features | 16 |
| disturbance | `action-delay` | every action applied 2 decisions (64 ms) late | 1 (deterministic) |
| kart | `kart-1398`, `kart-83` | another kart than the practice kart (same engine grade 8; grade 1) | 1 + 8 sampled each |
| track | `track-<id>` | zero-shot: `village_R01_rvs`, `village_R12`, `china_R07`, `wkc_R04` | 1 + 8 sampled each |

Episode `i` of a task uses seed `task.seed + i` for the env-server process (it
draws the practice starts), the disturbance wrapper and, for sampled episodes,
torch's RNG; so any subset reruns the same episodes, and the JS and native
engines give identical episodes. The disturbances are plain Gymnasium wrappers
(`kartsim_gym.wrappers`: `StickyActions`, `ActionNoise`, `DelayedActions`,
`ObservationNoise`), usable for training too.

**Scores** (0-100). An episode's *completion* is 1 when it finishes, else the
share of the route to the finish it covered (from the `km_to_finish`
observation). Task score = 100 x mean completion; group score = mean task
score; **score** = mean of the five group scores (only when every task ran).
**Pace retention** = mean over disturbance episodes of `T_clean / T` (capped at
1, 0 when unfinished), `T_clean` being the deterministic official time.
**Multi-track** = mean completion over the home and zero-shot tracks. Each task
also reports finish rate, best / mean / P50 / P95 finish time and the progress
of unfinished races. Finish times from a mid-track start are decisions x 32 ms
and depend on where the start was.

Output: `benchmark.json` (schema `kartsim-gym-benchmark-result/1`, the suite
definition and its sha256, per-task stats and every episode), `benchmark.md`
and `manifest.json`. The full suite takes about 1 minute with the native engine
and 4 minutes with JS on a 10-core Apple M4 (184 episodes, one process at a
time); zero-shot tracks and karts are prepared on first use (a few MB).

The pretrained policy (`hf://daviddwlee84/kartsim-ppo-village_R01/best.pt`),
native engine:

| task | finish rate | deterministic | best | mean | P50 | P95 | unfinished progress | score |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| official | 100% | 102.640 s | 102.640 s | 104.061 s | 103.968 s | 105.360 s | - | 100.0 |
| random-start | 75% | - | 0.864 s | 27.685 s | 28.560 s | 51.296 s | 0 m (0%) | 75.0 |
| flying-start | 100% | - | 0.160 s | 26.647 s | 33.600 s | 52.544 s | - | 100.0 |
| sticky-actions | 100% | - | 104.768 s | 107.871 s | 108.056 s | 111.056 s | - | 100.0 |
| action-noise | 100% | - | 141.136 s | 145.958 s | 146.104 s | 148.912 s | - | 100.0 |
| obs-noise | 100% | - | 106.896 s | 108.316 s | 108.152 s | 110.512 s | - | 100.0 |
| action-delay | 100% | 120.576 s | 120.576 s | 120.576 s | 120.576 s | 120.576 s | - | 100.0 |
| kart-1398 | 100% | 101.328 s | 101.328 s | 102.046 s | 101.952 s | 103.728 s | - | 100.0 |
| kart-83 | 100% | 139.824 s | 138.896 s | 140.304 s | 140.288 s | 142.496 s | - | 100.0 |
| track-village_R01_rvs | 0% | noProgress | - | - | - | - | 332 m (5%) | 4.9 |
| track-village_R12 | 0% | noProgress | - | - | - | - | 220 m (2%) | 2.4 |
| track-china_R07 | 11% | noProgress | 167.184 s | 167.184 s | 167.184 s | 167.184 s | 2951 m (43%) | 49.1 |
| track-wkc_R04 | 44% | 160.912 s | 140.672 s | 152.604 s | 154.416 s | 160.912 s | 4042 m (49%) | 71.5 |

**Score 83.9** (official 100, start 87.5, disturbance 100, kart 100, track
32.0); pace retention 86.7 (slowdown: sticky +5.1%, action noise +42.2%,
observation noise +5.5%, delay +17.5%); multi-track 53.8. The policy shrugs
off disturbances and other karts (kart 1398 is even 1.3 s faster), but in 8
of 32 standing starts it never presses the accelerator (a hold-forward driver
does move off from the same spots), and it does not transfer to other tracks.

Not in the suite, because the env server cannot do it: placing the kart at an
arbitrary pose or perturbing the official grid start (`eval` mode always uses
the official start; practice starts are section-based with fixed ±2.5 m /
±0.15 rad jitter), randomising physics (friction, mass: no such argument; a
different kart is the closest), opponents or traffic (solo time attack only),
and noise inside the simulator (eval races are deterministic; all randomness
is ours or the start draw).

## RL vs search

How much does a TAS-style search on top of the policy's own action sequence
gain, and at what cost? `kartsim-gym search` starts from the deterministic race
(3208 decisions of 32 ms), changes one short window per candidate (shift a
drift / steering / booster edge by 1-3 decisions, re-sample one head, insert or
remove a booster tap, re-sample whole decisions), races it from the official
start and keeps it if it finishes sooner. With `--checkpoint`, the policy drives
again after the changed window (`--tail policy`); without one, the old
decisions continue open loop (`--tail open`). The design and its reasons are
in the docstring of `kartsim_gym/search.py`.

```bash
kartsim-gym setup --native
kartsim-gym search --checkpoint hf://daviddwlee84/kartsim-ppo-village_R01/best.pt \
    --engine native --workers 5 --envs-per-worker 16 --budget-seconds 2700 \
    --out runs/search/village_R01
```

The env server cannot snapshot or restore a race, so every candidate is a whole
race from the start. Candidates run as the races of eval-mode servers, 16 per
process. A candidate is abandoned once it cannot win: past the incumbent's
decision count, 5 m behind it at the same decision, or back in its exact state.
The result is checked by `kartsim-gym replay` (JS engine, bit-exact) and
exported as a fingering file under the AI 榜 rule (自动双喷 off, booster taps
written as keys), then checked with `fingering.py check` and replayed.

Measured on `village_R01` from the pretrained `best.pt` (10-core Apple M4,
shared with another job; native engine; 16 races per process):

| Run | Start | Result | Candidates | Wall-clock | Throughput |
|---|---|---|---|---|---|
| RL policy alone (deterministic race) | - | 102.640 s | - | - | - |
| search, policy tail, 5 processes, seed 0 | 102.640 s | **101.984 s** (-0.656 s) | 137,406 (83 accepted) | 45 min | 50.9 candidates/s, 141k decisions/s |
| then search, open-loop tail, 5 processes, seed 1 | 101.984 s | **101.968 s** (-0.016 s) | 68,297 (4 accepted) | 15 min | 75.9 candidates/s, 195k decisions/s |
| search, policy tail, 1 process, JS engine | 102.640 s | 102.368 s | 606 | 2 min | 5.1 candidates/s, 14k decisions/s |
| search, policy tail, 1 process, native engine | 102.640 s | 102.192 s | 1,773 | 2 min | 14.8 candidates/s, 39k decisions/s |

Best time of the 45-minute run against wall-clock: 102.368 s after 1 min, 102.144 s
after 5, 102.064 s after 10, 102.048 s after 15 and 20, 101.984 s after 30 (last
improvement at 29 min, candidate 87,286). One hour of search on top of three
hours of PPO training gains 0.67 s (0.65%). KartSim's published best on this track
(about 97.8 s) is still 4.2 s faster. The search tunes the policy's race locally;
it does not find a different line.

Where the time came from: 75 of the 83 accepted changes lie in the last 400
decisions (the final 13 s, often the 16 ms tie-break), and the few early ones
(decisions 883, 1750, 1981, 2353, 2423) gave the largest single steps, up to
80 ms. Edge shifts were accepted most (47 of 52,905), then head re-samples (22),
booster taps (8) and whole-decision re-samples (6). Of all candidates, 69% were
abandoned early (behind or too long), 30% converged back to the incumbent's state,
and 1.2% raced to the line. The open-loop tail is cheaper per candidate (more of
them converge), but on its own start it found little.

Both results replay bit-exactly with `kartsim-gym replay` (JS). Exported under
the AI 榜 rule, both drive the same race (33 dual-boost taps; 101.984 s and
101.968 s), and `fingering.py check` accepts both. Under the rule they finish in
the same time as in the trainer's environment (自动双喷 on), so here the search did
not need to run under the AI 榜 rule. Check `summary.json`
`fingering.survives_ai_rule` for any new result: when it is false, the search
also exports the newest accepted sequence that survives the rule.

Outputs (under `--out`, gitignored like every race recording): `actions.json`
(replay it), `initial-actions.json`, `progress.csv` (best time against
candidate evaluations, wall-clock seconds and simulated decisions),
`summary.json`, `manifest.json` and `fingering.json`.

## Fingering export (指法, AI 榜)

`kartsim-gym export-fingering` writes a checkpoint's deterministic race as a
standard fingering file (`kart-ai-live-trajectory-v1`, defined in KartSim's
`FINGERING_STANDARD.md`): the key events of every 16 ms physics tick. The
game's AI 榜 (AI leaderboard) and KartSim's training panel read this file
directly. The file comes from KartSim's own tools, run from your checkout.
This is the same path as the panel's "导出指法":

1. `kart-train/webclone/live/export_policy.py` turns the checkpoint into a
   driver JSON. kartsim-gym first converts the checkpoint to the minimal
   `train.py` layout that script reads (actor, normaliser, `heads`, explicit
   `args.repeat`). This step needs the `torch` extra.
2. `bench/race-probe.ts` (`faithful=1 racers=1`) drives one race and records it,
   using the AI 榜's rule: 自动双喷 (automatic dual boost) is off, and the
   environment taps the booster key at the first tick that arms each dual boost.
   The taps are written into the file as ordinary key events, so the file
   drives the same race in the game.
3. `rl/fingering.py check` validates the file. Then `bench/trajectory-to-ksv.ts`
   (the panel's "指法转 KSV") replays it and reports its race time.

```bash
kartsim-gym export-fingering                                 # pretrained policy from the Hub
kartsim-gym check-fingering village_R01-fingering.json --replay
```

For the pretrained `village_R01` policy, the file has 6415 ticks, 4502 key
events and 33 dual-boost taps. `fingering.py check` reports "符合指法标准。可以直接上传游戏的 AI 榜。"
The replay finishes in `raceMs` 102 624 ms. That is the same race as the 102.640 s
timed race: the file and the replay use the page's clock, which reads 0 on the
start tick, so they are one 16 ms tick shorter than the trainer's clock
(`race_s` in the output converts back). Two exports produce the same ticks.
If you remove the 33 taps, the race does not finish. The validated file names
the practice kart (item 0), the kart these policies train on. Before you
upload, check that the AI 榜 lets you select that kart. Fingering files are
outputs: do not commit them.

## How it depends on KartSim

kartsim-gym pins one KartSim commit (`kartsim_gym.KARTSIM_COMMIT`) and finds
it in this order:

1. `KARTSIM_ROOT` (an existing checkout, such as a git submodule);
2. `~/.cache/kartsim-gym/KartSim-<sha>` (a previous clone);
3. a sparse, shallow clone of that commit with Git LFS disabled (~275 MB).

Build products (a copy of KartSim's client, `node_modules`, bundles, extracted
tracks, downloaded packs) go to `~/.cache/kartsim-gym/work-<sha>`, never into
the KartSim checkout. `kartsim-gym doctor` reports what was found.
A checkout at a different commit gets a warning
(`KARTSIM_GYM_STRICT_UPSTREAM=1` makes it an error): the protocol is checked at
start-up (82 observations, 96 actions), but rewards may differ.

To move the pin, see [Moving the KartSim pin](#moving-the-kartsim-pin).

## Reproducibility

KartSim changes physics, rewards and the observation schema between commits,
and a checkpoint alone does not say which version it was trained under. So
`train-ppo`, `train-sb3`, `bench` and `evaluate --out` each write a
`manifest.json` (`evaluate` writes `<out>.manifest.json`; `bench` writes
`runs/bench/manifest.json`, `--manifest` to change either; `benchmark` writes
`<out>/manifest.json`) holding:

- kartsim-gym's version and git commit (`-dirty` with uncommitted changes), the
  pinned KartSim commit and the one actually checked out;
- per env-server process: engine requested and engine that ran, seed, the exact
  `env-server` argv and the KRL1 header (obs dim, actions, lap length); tick
  length, action repeat, workers x races and the full `EnvConfig` per stage;
- sha256 of the extracted track, `kart-profiles.json`, the bundled
  `env-server.mjs` and every resource pack in the workspace: hashes only, never
  the data, so the file is safe to publish;
- Python, Node.js, OS and CPU, seeds and the command line (no install or
  checkout paths; the home directory is written as `~`);
- `totals`: wall-clock, env steps, decisions, physics ticks, simulated seconds,
  decisions/s and ticks/s. `summary.json` and the bench rows carry the same
  totals, so throughput compares across repeat and worker settings.

`evaluate` also records the checkpoint's sha256 and, when the checkpoint sits
next to its training `manifest.json`, what it was trained under. `hub-push`
uploads `manifest.json` with the checkpoint and shows its key fields in the
model card (`--dry-run` prints them).

**Experiment tracking (optional).** With the `mlflow` extra
(`pip install "kartsim-gym[mlflow]"`), `train-ppo --mlflow` / `train-sb3 --mlflow`
(or `KARTSIM_GYM_MLFLOW=1`) log the arguments and provenance as params, every
update's metrics (decisions/s, entropy, KL, losses, race times), and the
manifest, summary, progress log and checkpoints as artifacts. The server is
MLflow's `MLFLOW_TRACKING_URI` (also read from `.env`); unset, runs go to
`./mlflow.db` and `./mlruns`. Without the flag, MLflow is never imported.

### Moving the KartSim pin

```bash
just update-upstream <sha> --dry-run                    # the plan; changes nothing
just update-upstream <sha> --kartsim-root /path/to/KartSim   # a checkout already at <sha>
just update-upstream <sha>                              # or clone <sha> into the cache
```

The recipe rewrites `KARTSIM_COMMIT`, prepares a workspace for that commit
(`~/.cache/kartsim-gym/work-<sha>`), then runs the regression gates in fresh
interpreters with `KARTSIM_GYM_STRICT_UPSTREAM=1`: `setup`, `doctor`, the KRL1
header (82 observations, 96 actions, a lap length), the byte-for-byte parity
test against the new `train.Worker` (needs the `torch` extra), `smoke` and a
3-second `bench`. It prints a pass/fail table and exits 4 on any failure, and it
never commits nor moves an existing checkout. When every gate passes: add a
`CHANGELOG.md` entry and commit the one-line pin change.

If KartSim is a git submodule of a superproject that also holds this package,
its gitlink moves *with* the pin: after the kartsim-gym commit is pushed, check
out `<sha>` in the KartSim submodule (`GIT_LFS_SKIP_SMUDGE=1`), then record both
gitlinks (KartSim at `<sha>`, kartsim-gym at the pin commit) in a single outer
commit, so no checkout of the superproject ever pairs a pin with a different
KartSim.

## Engines

The default engine is KartSim's JavaScript reference physics. KartSim's C++
port (`engine="native"`) answers the same protocol and is about 3x faster.
`kartsim-gym setup --native` builds it with KartSim's own `build.sh` into the
workspace (`<workspace>/kart-native/build/`, never the KartSim checkout), runs
KartSim's check of its `Math.*` against your Node.js, and starts it once; it
exits with code 4 if any of that fails. Upstream silently falls back to JS for
races it cannot run natively (a KSV ghost recording, a JS source changed since
the port); kartsim-gym raises instead unless you pass `engine_fallback=True`,
so you always know which physics you trained on (`vec.engines`,
`evaluate --engine native` reports `"engine"`).

`just parity [CHECKPOINT]` builds it and runs `tests/test_native_parity.py`:
the same config, seed and random actions in both engines (base/pace/polish
rewards, train and eval mode, 4-16 races, 1,500 steps, 118 race ends),
comparing every byte of every answer and reporting the first differing step,
field and index; with a checkpoint it also races the policy on both engines.

| Platform | Math check | Step parity (54k decisions) | `best.pt` race | 1 process | 2 processes |
|---|---|---|---|---|---|
| Apple M-series, arm64 (JS / native) | 0 of 5.2 M different | identical | 102.640 s / 102.640 s | ~18k / ~58k decisions/s | ~34k / ~109k |
| GitHub Actions `ubuntu-latest`, x86-64, clang++ (JS / native) | 0 of 5.2 M different | identical | 102.640 s / 102.640 s | ~8-12k / ~31-44k | ~15-21k / ~61-84k |

(`kartsim-gym bench --workers 1 2 --engine js|native`, 32 races per process,
on a shared machine; the Linux row is two CI runs. CI runs the build and the
parity test on every push. Windows is untested.)

## Development

```bash
uv sync --all-extras
just check                     # ruff format + lint, ty, pytest, CLI docs sync
KARTSIM_ROOT=/path/to/KartSim just test   # include simulator tests (marker `kartsim`)
```

Tests marked `kartsim` run against the real simulator and are skipped when no
workspace is prepared; CI runs them in a separate job.

The notebook itself is tested on a real Colab runtime with the official
[Colab CLI](https://pypi.org/project/google-colab-cli/): `just colab-install`
once (then `colab usage` to sign in), and `just colab-test` runs every cell of
`notebooks/colab/quickstart.ipynb` on a fresh CPU runtime against the pushed
`HEAD`, with short training budgets, and stops the runtime afterwards. Each
cell's output and a `summary.json` (timings, compute units) land in
`runs/colab-<time>/`.

## License

MIT for the code in this repository. KartSim and the game resources keep their
own terms: see [NOTICE.md](NOTICE.md).
