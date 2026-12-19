# Does the center ray warn early enough to prevent falls?

[Hard-road draws](source-scale.md#separate-stochastic-feasibility-probe) · [Research queue](research-queue.md) · [Research log](../index.md)

**Not established.** The first alert came more than 96 decisions before the
end in every fall, but also in every successful race. Near the terminal step,
alerts were more frequent in falls. These are different questions. Neither
result identifies a safe moment to brake or an irreversible departure.

**Label clarification:** `fell` below is a simulator outcome, not a physical
classification. [Direct inspection of eight China R09 runs](reset-cause.md)
identified the rescue limit in all five of their `fell` endings. Do not
extrapolate that mechanism to the other 103 `fell` endings without tracing them.

## Fixed diagnostic

Reconstruct all 192 stochastic JS runs from the four code 5–6 development
directions, two source counts, three training seeds and action seeds 7110–7117.
Same six final policies, pin `6c631c8`, stock kart 0 and official seed 999.
No new training or roads. Require identical outcome, time, length and terminal
progress, plus the full recorded action sequence and file digest for each
finish. All matched, covering 816,018 pre-action observations. Failed runs
have no archived full action trace; matching their terminal fields does not
prove state-by-state identity.

A warning requires the center drop bit, positive center-ray distance no greater
than 0.75 times forward speed in metres per second, and forward speed above
20 km/h. Multiply the normalized distance by 80 and speed by 60. Zero distance
does not qualify. This is distance at current speed, not predicted time to an
actual fall. The ray can see a gap the kart never traverses.

## Retrospective windows

Count a race once per window if it contains at least one warning. Offset 1
is the observation used for the final decision. No window was missing. The
windows are disjoint, but the same race can contribute to several columns.

| Ending | At any point | 64–96 decisions before end | 32–63 | 1–31 |
|---|---:|---:|---:|---:|
| Fell | 108/108 | 15/108 | 95/108 | 71/108 |
| All other endings | 71/84 | 2/84 | 1/84 | 0/84 |
| Finished (subset of other) | 7/7 | 0/7 | 0/7 | 0/7 |

Require a greater **early-window fraction** before falls than other endings
for every training seed, pooling the paired source counts within that seed.
The pooled contrast passes, but the registered per-seed gate fails.

| Training seed | Falls with early alert | Other endings with early alert |
|---|---:|---:|
| 151 | 0/29 | 1/35 |
| 152 | 6/44 | 1/20 |
| 153 | 9/35 | 0/29 |

The early window spans approximately 2.05–3.07 seconds at 32 ms per decision.
KartSim can terminate after a grace period of 120 physics ticks without ground,
from an engine fall signal or after repeated rescues. None is a timestamp for
the first physical loss of support. Even the 95/108 middle-window count might
reflect an event already underway. Terminal-relative windows cannot be selected
online. Non-fall endings include other failures, not just successful navigation.

## What a live trigger would see

The median first alert preceded a `fell` terminal by 4,388 decisions (about
140.4 seconds). For successful runs the median was 7,197 decisions (230.3 s).
Across all 84 non-fall runs, 70 first alerted more than 96 decisions before
the end, one alerted later, and 13 never alerted. The counts are not an
online false-positive rate: a nonterminal drop or rescue can occur before any
of these endings. Do not enable an automatic brake on the first warning.
The next test should align alerts to the first independently measured loss of
ground, retain non-events and check matched control actions before that event.

## Reproduce locally

Use the original frozen scale studies, screened workspace and corresponding
hard-draw folders. Keep raw reports under `runs/`. Each output must be new.

```bash
for seed in 151 152 153; do
    just fall-warning --study "runs/source-scale/out/seed-$seed" --reference "runs/draws-$seed" --baseline runs/fold-drive-a --screened runs/fold-screen-a --out "runs/warnings-$seed"
done
just fall-report --studies runs/warnings-151 runs/warnings-152 runs/warnings-153 --out runs/fall-report
```

The report command is a strict reproduction check for the three published
summary digests, not a general-purpose scorer for new seeds or modified runs.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
