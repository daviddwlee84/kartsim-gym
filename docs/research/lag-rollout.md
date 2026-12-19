# Does training through actuator lag improve driving without a compensator?

**Status: proposed development protocol. No results here.** The earlier
[delay pilots](learned-delay.md) changed inference. Here the intervention is
which actions the simulator executes during PPO collection. Can a policy using
only its ordinary observations finish more changing-lag races than both the
same-budget clean update and the [frozen controls](adaptive-delay.md), without
losing clean finishes?

## Training contrast

Start all four runs from the eight-road PPO `runs/r3-inputs/eight.pt` (SHA-256
`36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`).
Use KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`, native physics and
CPU PPO. Pair clean and delayed training within seeds **131 and 132**. Run
clean first for 131 and delayed first for 132. Each arm uses the `race`
pace/polish curriculum, learning rate 0.0001, KL early stop disabled, two Torch
threads and `transfer_controls` with its ordinary lag-free 150-step warmup per
slot. Neither warmup nor timed checks count toward the update budget.

One worker per `road_diversity.BASE` road: `village_R01`, `village_R03`,
`forest_R02`, `desert_R01`, `village_R04`, `forest_R04`, `desert_R02` and
`forest_R05`. Each arm gets 64 updates × 8 workers × 8 slots × 128 decisions
= **524,288 proposals**, exactly 65,536 per road. No checkpoint selection.

- Clean applies the sampled proposal immediately.
- Delayed draws an integer target uniformly from 0 through 5 per slot at the
  first rollout decision, on episode reset and every 256 decisions within the
  episode. A redraw need not change the target. With zero-based decision `i`,
  play proposal `max(previous_cursor, i - target)`, starting at cursor zero.
  Repeat the first proposal during fill. Hold or skip, never rewind. No
  cross-episode history. PPO credits the **proposal**, not the applied action.

The feed-forward policy gets the ordinary 82 fields including previous applied
inputs, never queue contents, lag, switch times or a new clock. The trajectories
can diverge, so matching the seed does not imply matched states or RNG draws.

## Fixed scoring panel

For each of the five development pairs, run all five profiles and six modes
from the official start at reset seed **20700**. Use one CPU inference thread,
greedy actions and strict native evaluation. No JS fallback or time-budget
cutoff. These pairs and schedules have already been used in development;
**additional** means additional to pulse/step, not a blind test.

- `village_R01` / 0 and 1398 (training road), `wkc_R04` / 1398,
  `china_R07` / 0 and `village_R12` / 83.
- Frozen parent raw and continuous `AdaptiveEcho`, each scored once per case.
  The latter estimates pending commands from prior proposals and observed
  echoes, projecting only the five echo fields before each decision from reset.
  Require identical parent traces on clean starts.
- Raw final PPO for `131-clean`, `131-delay`, `132-clean`, `132-delay`.
  No external action overrides, prefix replay, contact guard or queue access.
  No mode sees the schedule. The evaluator checks the cursor and applied
  proposal against an independent indexed FIFO and checks all five echoed
  inputs exactly after every decision, including the terminal step.

Evaluator-only schedule entries are `first decision:target lag` in 32 ms
units, zero-based. Use the original pulse/step, not the GRU follow-up.

| Block | Profile | Schedule |
| --- | --- | --- |
| Clean | clean | 0:0 |
| Repeat | pulse | 0:0, 347:3, 1261:0 |
| Repeat | step | 0:3, 283:1, 1129:4 |
| Additional | ramp | 0:1, 431:2, 821:3, 1409:4 |
| Additional | return | 0:0, 377:4, 1087:1, 1883:0 |

## Decision rule and diagnostics

Require **150 unique terminal rows**. Per training seed, compare delayed PPO
against its own clean-trained control, raw parent and continuous parent. For
each comparator require strictly more finishes on **each** ten-case switching
block and no lost finish on any of the five matched clean cases. Both seeds
must pass all comparisons to advance to an independent replication. A tie on
switches fails. Otherwise retain the controls; do not select a seed or schedule.
An interrupted panel or failed integrity check is invalid, not a negative result.

Only `finished` counts. Report gains and losses by track, kart and profile.
Keep all DNFs by terminal reason, including those before a switch, with final
progress in metres. Compare seconds only on shared finishes (delayed-trained
minus comparator; negative is faster), including clean. The two parent modes
are shared controls, not independent repeats across training seeds.

Separately, record the first pre-action wall contact with absolute forward speed
below 20 km/h anywhere in each race, or null if absent. Report the decision,
progress, signed speed, maximum forward progress gain over the next 375 decisions
(12 s, or to terminal if earlier), whether it reached 100 m, and eventual outcome.
A local 100 m gain can still end in DNF. Contacts are policy-dependent, not
matched recovery forks; neither avoidance nor local gain substitutes for a finish.

## Separate 64 ms contact test

Run each of the four continuations unaided on all nine [contact-panel](contact-response.md)
starts. The actor always sees the same 82 fields, no queue state, profile or
external steering. Record local gains only for qualifying contacts. Reproduce
all nine parent controls, then for its seven first eligible slow contacts
replay the full prefix with the same two commands still pending and branch to
each continuation. Compare complete prefix digests and queue execution. A
switch to a new driver after a contact is a diagnostic, not an autonomous
recovery. Do not combine these denominators. Require more finishes in both
the nine autonomous starts and the seven paired forks for **each** training
seed vs its own clean-trained counterpart before advancing the recovery claim.

```bash
just lag-forks --study runs/lag-study --out runs/lag-forks
```

## Reproduce

Use a prepared pinned workspace with all training and scoring roads. Keep raw
artifacts under `runs/` and use fresh directories. Run scoring only after all
four training arms finish.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_lag_score.py
just lag-study --init runs/r3-inputs/eight.pt --out runs/lag-study
just lag-score --study runs/lag-study --out runs/lag-score --init runs/r3-inputs/eight.pt
```

The scorer checks the `lag-rollout-v1` plan against the simulator pin, parent,
seeds, road order and local track digests. It checks per-arm budgets, exposure
reports and SHA-256 for both `last.pt` and `actor.pt`. It loads only the pinned
parent and the final flat policy exports with `weights_only=True`; `last.pt`
is hashed, not deserialized. These checks establish consistency with the training
report, not independent proof of export provenance. The output `plan.json`
records inputs, protocol digest and panel before racing. Read `summary.json`
for the gate, per-profile counts, matched comparisons, individual outcomes,
trace digests, verified steps and CPU time. No partial score is issued.
