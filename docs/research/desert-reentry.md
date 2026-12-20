# Can steering after the first Desert rescue prevent a second one?

[Desert reset triggers](desert-resets.md) · [Frozen teachers](teacher-gaps.md) · [Evaluation](../learn/evaluation.md)

**No, not with either fixed pulse.** All 12 interventions changed the observed
trajectory. Every second rescue came **earlier** than in the corresponding
original race, by 1–69 physics ticks (16–1,104 ms). No driver reached 2,850 m
on re-entry or on a later attempt.

## Paired test

R28 uses the six final [R15](source-scale.md) Eight and Sixteen actors, training
seeds 151–153. `desert_R01` is a training source for all six. No training,
checkpoint selection, split change or reserve evaluation. Use greedy official
starts, JS `6c631c8`, practice kart 0 and evaluation seed 999.

Freeze the R27 summary, plan, actor and workspace hashes. Run all six originals
before either intervention. Require the same terminal records, all 18 rescue
ticks and the progress on both sides of every rescue decision. All matched.
For each actor, repeat twice from the official start. Require identical commands,
observations and progress through the first rescue decision, and the identical
first rescue tick. Both arms passed for every actor.

- Starting on the **next** decision, force left or right steering for eight
  consecutive decisions (256 ms). Query the actor on every live observation;
  keep its other four heads and release steering after the eighth decision.
  Do not repeat the pulse after another rescue.
- Count changes against the actor's **live** steering request. A matching
  request is a command no-op. Separately compare the observation/progress
  sequence and its length with the original race.
- The frozen progress threshold was 2,850 m, beyond the highest R27 pre-reset
  sample (2,840.931 m). Take the maximum from the end of the first rescue
  decision up to but excluding the decision containing the second rescue.
  Also check all remaining decision boundaries to include later attempts.
  This is a progress proxy, not a contact location.

## Results

| Arm | Changed commands | Second rescue | Peak before second, range (m) | Reached 2,850 m before second / ever | Finished |
|---|---:|---:|---:|---:|---:|
| Original | — | 6/6 | 2,827.436–2,840.931 | 0/6 · 0/6 | 0/6 |
| Left | 44/48 | 6/6 | 2,826.945–2,839.073 | 0/6 · 0/6 | 0/6 |
| Right | 47/48 | 6/6 | 2,827.163–2,838.962 | 0/6 · 0/6 | 0/6 |

The table below counts 16 ms ticks from rescue one to rescue two. The largest
change was Eight 152, not a uniform reduction across teachers.

| Actor | Original | Left | Right |
|---|---:|---:|---:|
| Eight 151 | 236 | 233 | 235 |
| Sixteen 151 | 234 | 232 | 232 |
| Eight 152 | 400 | 331 | 335 |
| Sixteen 152 | 244 | 238 | 237 |
| Eight 153 | 237 | 236 | 236 |
| Sixteen 153 | 234 | 231 | 232 |

Four left requests for Eight 152 and one right request for Eight 151 already
matched the pulse. No entire pulse was a no-op. All 18 races recorded three
rescues and ended `fell` at 2,718.908 m. The protocol requires exact stock JS
replay of commands, time, progress and outcome for every finish; none qualified.
The intervention counter does not identify the later reset writers or prove a
physical fall. These are six paired drivers, not 12 independent replications.

Do not advance either pulse as a remedy. This tests one timing and duration,
not whether steering closer to the next approach could help. A future assisted
finish would still include the first rescue and external commands; it would
not demonstrate learned recovery or provide a rescue-free example.

## Reproduce offline

Use the private `desert-resets-r27` archive, original R15 actors, prepared stock
JS server and local torch environment. Use a fresh output directory.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
export KARTSIM_GYM_MLFLOW=0 PYTHONDONTWRITEBYTECODE=1
just test -p no:cacheprovider -q tests/test_desert_reentry.py
just desert-reentry --out runs/desert-reentry-local
```

One JS worker at a time, 41,490 decisions. The 190 CPU-second allowance covered
45.75 CPU seconds through summary creation (46.03 CPU seconds for the command,
42.11 s wall). Six targeted tests passed separately in 4.10 s wall. CPU guards
run between workers. The summary includes timing; compare rows on repetition.

- R27 summary SHA256: `59aaef94b8821880890b8fc56318a1faaf67bd181da38ad46dddce131fe687d1`
- R28 plan SHA256: `fd41d02a73974ae824762303817879fbf4a61c72ce04b2a29d069cc602f4e2da`
- R28 summary SHA256: `3f6ec73872fb38c04e7494b2933f75673d340b8f35be701644a4a9cef01892ac`

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
