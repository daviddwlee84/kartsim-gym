# How to distinguish a first stall from a shared endpoint

[Endpoint windows](road-clusters.md) · [Frozen development panel](first-visits.md) · [Research cycle](research-loop.md)

## Protocol v1

Use this diagnostic before allocating a recovery trial. Its input is the
**existing** R7 development panel, not a new split. Trace only `china_R06`
(primary) and `village_R13` (contrast). Keep the compact eight-road parent P
and both 128-round descendants D (default) and H (75% official resets) for
training seeds 61–63. Use JS `6c631c8`, stock kart 0, deterministic official
starts, evaluation seed 999. No training, interventions or new roads. Run
serially with a 90 CPU-second ceiling. This is an offline continuation of R7;
check the actual local pin, not a newer remote revision.

1. Lock membership to each road's original [20 m terminal window](road-clusters.md#reproduce-the-window-search)
   using unrounded values (six China, four Village). Trace **all seven** per road.
   Require exact agreement with all 14 original rows, including outcome, seconds,
   decision count and float32 terminal progress. Replay each action stream with
   the pose adapter; match every KRL1 observation, step, progress and end flag.
   A mismatch or incomplete panel stops scoring. Never use the auto-reset pose.
2. Sample at decision boundaries. Peak is the earliest maximum of KRL1 progress.
   First sustained stall is the earliest strict running record at or beyond 20 m
   for which **no** sample in the next 1,024 ms exceeds that record by more than
   2 m. Require the full interval on the physics clock. This excludes launch,
   admits rollback and does not require low speed. Do not substitute a peak or
   terminal pose for an unobserved stall. Save 3D position, body forward vector,
   route section, lap and cumulative simulator rescues. Record rescue increments
   separately; rollback alone is not a reset.
3. Search subsets of the original members only. Require at least four distinct
   drivers including P, D and H, no rescue through stall confirmation, same lap
   and section, at most 20 m range of stall progress **and** 20 m maximum pairwise
   3D separation, at most 2 m vertical spread and 45° pairwise horizontal heading
   difference at onset. No chaining. Require a common mapped feature as well:
   all onsets within 2 m in XZ of an edge of the **same wall triangle** in the
   frozen top-down map. Never merge adjacent triangles or expand tolerances.
   Apply independently to Village; it cannot rescue a failed China gate.
4. Failure of any necessary condition means no targeted trial on this evidence.
   Even a match is a candidate for review, not proof of collision: the map has
   no wall heights or collision events. The strict proxy can miss a shared bend,
   adjacent faces or a stall cut short by termination. Do not infer absence of
   a physical obstacle from missing evidence. Related policies and post-selected
   endpoints are not independent validation.

## Measured: do not trigger targeted training

All 14 prior outcomes reproduced, 13,822 synchronized observations were
checked and there were no rescues. Of the six China R06 drivers in the original
terminal window, only the parent showed a qualifying first stall. It peaked
and first stalled at **500.43 m**, rolled back 37.52 m, then ended at 462.91 m.
The other five did not supply a qualifying window. They do not count as
positive evidence for a common obstacle.

On Village R13 all four members first stalled within 514.60–515.84 m. Their
location and heading passed the spatial test, but no group met the mapped
feature gate. Neither road qualifies. A new approach-speed test could be
informative; it would not retroactively change these thresholds. A missing
mapped match does not establish the absence of a real collision.

One sequential worker used 40.57 CPU seconds. Local summary SHA256
`a0b47f92adf63fb9c289bffa6bdc16c17177cb58f6e26ebf6181495ffb097c32`.

## Run locally

Use a prepared private R7 workspace with its cached maps and trusted original
weights. The pinned local client must already have the matching JS pose helper
from `just camera-sync`; do not rebuild in the R7 directory. Use a fresh output
path. The command hashes this protocol, script, helpers, maps and inputs before
driving. Keep all raw traces private.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
just test tests/test_stall_trace.py
just stall-trace --visits runs/first-visits-b --init runs/r3-inputs/eight.pt \
  --studies runs/r6-starts-a/out/starts runs/r6-rep-c/out/seed-62 runs/r6-rep-c/out/seed-63 \
  --out runs/stall-trace
```

Read `plan.json` before interpreting `summary.json`. Check `control.json` and
`traces.json` against their digests. Inspect missing stalls, peak minus terminal
progress and rescue events before comparing the spatial and feature filters.
A missing summary is an incomplete run, not a negative result.
