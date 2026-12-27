# Can a live wall warning trigger useful assistance?

[Recovery](../learn/recovery.md) · [Retrospective handoffs](pre-wall-handoffs.md) · [Student observations](student-state-labels.md)

The successful short handoff in R57 used a future wall time from a recorded
failure. Here a detector must decide **before** seeing the first wall flag.
It cannot read the original race clock or choose a time from a replay.
The intervention still requires a frozen teacher. This is a test of live
assistance, not a student learning to recover by itself.

## Fit the warning model

For each evaluated student seed (281–283), train one detector on the other
two seeds' R55 trajectories from five roads. Exclude `village_R03` entirely
from detector fitting, including normalization. Each fit uses ten histories.
The five other roads are seen by the detector through different students;
they are retention checks, not independent road tests. The student and its
teacher have trained on the target road, and the researchers know it too.

Use only pre-rescue states. A clear observation is positive if any of the
**next 16 observations** in that trajectory has the wall flag. Exclude states
already in contact and the incomplete tail. These examples include clear
states after earlier contacts, whereas the test permits one warning before
the first contact only. Adjacent examples are correlated.

The detector reads 58 current values: 11 kart dynamics features, 25 gate
features and 22 road rays. The wall flag controls eligibility but is not an
input to the network. There is no step number, route progress, track ID,
finish context or teacher proposal in the feature vector. Standardize using
only the selected training states and clamp to ±8. Fit a 32-unit tanh network
with Adam at 0.001, seed 58,000 plus the held student seed and 256 updates of
128 positive and 128 negative draws each. The balanced sampling means the
sigmoid score is **not** a calibrated probability of contact in a race.

## Compare three drivers on the same starts

Freeze all three detectors before reading the target observations for
evaluation. Run each student on all six source roads with stock kart 0,
JS `6c631c8` and reset 999. The base driver is unchanged in all arms.

- **Student:** no intervention. Reproduce the original R55 history.
- **Reactive:** start at the first observed wall flag. On the target road,
  require the same tape and rescue events as the lead-zero R57 control.
- **Predictive:** on the first clear observation with a score at least 0.5,
  trigger once. If a wall flag arrives first, disable the alarm for the race.

Both assisted arms let the same road-specific teacher act for eight live
decisions (256 ms), then return control to the student. Record which commands
actually differed from the student's proposals on those same states. Check
prefixes, rescue counters and stock replay for every start, including no-ops,
misses and failures.

## Score prediction separately from driving

Use the unmodified student's first wall flag to classify the alarm. An alert
1–16 decisions before that flag is a hit. An earlier one is a false alarm
for this horizon, even if wall contact eventually occurs. A missed trigger
on a wall run is a miss. A clear run without an alarm is a true negative.
If a clear run ends before the full prediction horizon, censor the alert.
Using the original run avoids judging a warning by the outcome it changed.

The driving gate requires at least two target seeds to finish without rescue
where **both** Student and Reactive failed to finish strictly. Count a gain
only if at least one command changed and the student resumed. Predictive
must also retain every Student strict finish on the five other roads.
Alert accuracy alone cannot satisfy this rule.

## Results: all 18 first alarms were too early

**No alarm landed in the next-16-decision window.** Every Predictive run
triggered before its unmodified student's first wall flag, but the leads
ranged from 17 to 2,147 decisions (median 543.5). All 18 were false alarms
under the registered horizon. There were no missed triggers, clear runs or
censored alarms. This is a first-alarm result, not a claim that every
individual frame was misclassified.

| Held student seed | Positive training frames | Negative training frames | Target alarm | Original first flag | Lead (decisions) | Changed commands /8 | Predictive target result |
|---|---:|---:|---:|---:|---:|---:|---|
| 281 | 1,030 | 51,777 | 104 | 121 | 17 | 6 | noProgress |
| 282 | 944 | 49,348 | 94 | 119 | 25 | 4 | 136.864 s, strict |
| 283 | 898 | 49,287 | 4 | 121 | 117 | 5 | noProgress |

The positive class was under 2% of eligible training frames for every fit,
but supplied half of every batch. Repeatedly testing a score until its first
crossing also gives an early false alarm many chances to consume the only
intervention. The study did not isolate the effects of sampling, threshold
or first-alarm selection. The threshold was not retuned after scoring.

### Driving outcomes

| Driver | Target strict /3 | Other roads strict /15 | All finishes /18 | All strict /18 | Rescue events | Changed interventions /18 |
|---|---:|---:|---:|---:|---:|---:|
| Student | 0 | 14 | 15 | 14 | 2 | — |
| Reactive | 0 | 13 | 14 | 13 | 2 | 17 |
| Predictive | 1 | 12 | 14 | 13 | 1 | 14 |

Both assisted arms triggered 18 times and always returned control. Reactive
had one command no-op; Predictive had four. The latter changed 46 commands
across all 18 windows, compared with 63 for Reactive. Predictive lost strict
finishes on `village_R04` for seeds 281 and 282. It therefore failed both
the two-seed target requirement and the retention check.

**The single target gain is not a correct warning.** For seed 282, the
teacher changed commands at decisions 96, 97, 99 and 101, then the student
resumed at 102 and drove another 4,175 decisions. Its first wall flag still
occurred at 119, just as in the unmodified race. The 800 ms warning was
outside the specified 512 ms horizon. The result shows a changed race after
live assistance, not prevention of the first contact or autonomous recovery.

All 54 races matched stock replay across 267,590 decisions. There were 43
finishes, ten `noProgress` outcomes and one `stuck`. Re-evaluating the frozen
detectors on the unmodified R55 states reproduced all first threshold
crossings. The study used 208.31 CPU seconds including children. Local
summary SHA256:
`a79ee6dd6de3af799692d33b514b110570382f33dd79e8fbb7480d901f95738e`.

## How many first alarms could fall 16–32 decisions before the flag?

**Between 2 and 8 of the 18 reported leads** fit this post hoc window,
including both endpoints. The original 1–16 window still has zero hits.
The two windows share only 16, and the shortest lead was 17. This uses
the same first crossings reproduced offline on unmodified Student states.
No new races were run.

The `village_R03` leads of 17 and 25 guarantee two hits. Sort all 18 leads
from shortest to longest. The median of 543.5 means the ninth and tenth
sum to 1,087, so the tenth is at least 544. Only the first nine can hit,
and the third target lead, 117, takes one of those places without hitting.

Both bounds are attainable from these summaries. These **invented sorted
examples** illustrate the arithmetic only; they do not reconstruct any race.

- 2 hits: `17, 25, 33, 33, 33, 33, 33, 33, 117, 970, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 2147`
- 8 hits: `17, 25, 32, 32, 32, 32, 32, 32, 117, 970, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 2147`

Counting all 18 flags as pre-rescue relies on the [R59 audit](wall-prior-control.md)
matching each original first flag to the [R55 histories](student-state-labels.md).
R55 retained 16 full histories and only the pre-rescue prefixes for
`forest_R05` (281) and `village_R03` (282). We did not recheck private
records here. With no flag-free runs, the whole-race false alarm rate is
undefined. These timing bounds say nothing about driving benefit.

## Reproduce offline

Requires the private R55 labelled trajectories, R57 summary, six-road source
bank, student and teacher weights, and prepared JS workspace. One Torch
thread and one JS worker at a time, 360 CPU seconds including children. Use
a fresh output directory.

```bash
just live-wall-trigger --out runs/live-wall-trigger-local
just test tests/test_live_wall_trigger.py tests/test_pre_wall_handoffs.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
