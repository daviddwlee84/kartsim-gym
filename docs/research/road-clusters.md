# How to locate a shared driving bottleneck

[Research log](../index.md) · [First visits](first-visits.md) · [Paired reset schedules](road-diversity.md#paired-replications-seeds-6163)

Which failed road is worth instrumenting first? Look for checkpoints that end
near each other **on the same road**, then check whether the same training arm
accounts for every endpoint. An average can land in a stretch where nobody
stopped.

## Reproduce the window search

Use a private copy of the three frozen JSON files from [first visits](first-visits.md#reproduce-offline)
and a new output directory:

```bash
just road-clusters --study runs/first-visits-b --out runs/road-clusters
just test tests/test_road_clusters.py
```

The reader checks the published summary SHA256 and follows its byte hashes back
to the screen and plan. It requires one evaluated row with finite terminal
progress per eligible layout and model. No simulator, checkpoints, geometry,
new layouts or training are needed. Repeating the calculation on the same
inputs reproduced the output byte for byte.

1. Keep the original development split. The compact eight-track parent (P) and
   its 128-round default (D) and 75% official-reset (H) descendants, paired at
   training seeds 61–63, each drove 11 eligible roads. These were deterministic
   official starts on JS `6c631c8`, stock kart 0, evaluation seed 999. The 77
   starts include 15 finishes, 34 `noProgress`, 18 `stuck` and 10 `fell`.
2. Exclude any road with a finish. For each remaining road, sort all seven
   terminal `progress_m` values. At each observed start, include all endpoints
   up to **20 m from that start**, inclusive. For example, 0, 20 and 40 cannot
   all belong to one window. Count coincident endpoints separately.
3. Choose the largest count, then the smallest observed span, then the earliest
   start. Repeat independently at 5 and 50 m. Round only for display. In the
   output `summary.json`, each road and each window has separate outcome and arm
   counts. A seed is not a new arm.

## Worked example: support versus breadth

Each count below is out of seven. Bounds are the first and last observed
endpoints in the winning 20 m window, not a mapped obstacle. S = `stuck`,
N = `noProgress`, F = `fell`.

| Road | All outcomes | Count at 5 / 20 / 50 m | 20 m bounds (m) | Inside | P / D / H |
|---|---|---|---|---|---|
| `china_R06` | 7 S | 4 / 6 / 7 | 450.48–462.91 | 6 S | 1 / 3 / 2 |
| `village_R13` | 7 N | 4 / 4 / 4 | 513.53–516.19 | 4 N | 1 / 1 / 2 |
| `village_R05` | 4 F, 2 N, 1 S | 3 / 3 / 3 | 6857.49–6857.49 | 3 F | 1 / 1 / 1 |
| `ice_R04` | 3 S, 3 N, 1 F | 2 / 3 / 4 | 1310.86–1321.82 | 2 N, 1 F | 0 / 2 / 1 |
| `moonhill_R02` | 7 N | 2 / 3 / 3 | 1290.11–1297.19 | 3 N | 0 / 0 / 3 |

Compare the last three rows. The same 3/7 support can mean an exact tie across
all arms, a mix of failure labels, or only H checkpoints. Even 7/7 identical
outcome labels on Moonhill do not establish a shared failure location. At 5 m,
China and Village R13 tie on count; only Village R13 still includes all arms.

## Decide what to instrument next

Terminal progress is **not** maximum progress, first contact, or a physical
position. A driver can backtrack, and a reset or a termination rule can produce
identical endpoints. The models share ancestry, the windows were selected after
seeing failures, and the five roads were selected for zero finishes. These are
diagnostic counts, not independent trials or evidence that geometry caused a
failure. Keep the panel in development, not as fresh validation.

**Proposed check, not measured:** trace the seven frozen China R06 starts before
training another model. Record peak progress, first sustained stall, position,
heading and resets. For the six endpoints in the primary window, require at
least four first stalls spanning all three arms at the same physical feature
within a 20 m stretch. If they stall elsewhere and only converge after rollback,
or fail that threshold, drop the shared-obstacle hypothesis for this window.
Apply the same trace protocol independently to Village R13 as a `noProgress`
contrast. Only a confirmed common approach warrants a targeted recovery trial.
