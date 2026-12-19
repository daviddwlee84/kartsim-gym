# Can the frozen generalist finish an unfamiliar road?

[Research log](../index.md) · [First scouting panel](road-scout.md) · [Family audit](families.md) · [Transfer protocol](transfer.md)

**Yes on two of six runnable layouts, not reliably.** The eight-track policy
finished both laps of `gold_R01` and `mechanic_R01` on its first trial. The home
expert finished none. This is an exploratory zero-shot result for two specific
checkpoints, not a sealed family test or a training-seed comparison.

## Before driving

Take the next eight standard `track_[a-z]+_R01.rho` themes in lexical order
from the local mirror after excluding the [earlier scout](road-scout.md), all
previous training and benchmark themes, and Ice. Do not replace blocked roads.
We found no policy exposure to these themes in the reviewed scripts, research
notes, preparation cache and available run manifests, summaries, benchmark
reports and logs. A complete pack listing is not a training record. These
checks cannot rule out undocumented exposure. Retire all eight themes from
fresh tests now, including the two blocked layouts. This panel did not use a
registered adaptation or sealed split.

`plan.json` froze the IDs, policies, simulator, settings and exclusion threshold
before preparing the candidates. `screen.json` recorded route comparisons and
setup failures before loading either policy. Local SHA256 digests:

- Plan: `90738d86fb7a0846e73a08425bc641c9ba2d2ab4d95be879bbbed186c9b7ff82`
- Screen: `eac8b52df772b8615d2afa261fc34e1977bb5004b27e52d9fb6c206a1ea53b6d`

The screen rejects repeated track bytes or a whole-route similarity of at least
0.99. Sample the first-branch planar centreline at 256 equally spaced distances
around a closed lap. Centre the points and normalise their complex vector to
unit length. Take the largest absolute complex inner product over cyclic shifts,
reversal and reflection. This discounts translation, rotation, uniform scale,
start position (approximately) and driving direction. A score is **not** the
fraction of shared road. Local overlaps, alternative branches and elevation can
be missed. The threshold is a heuristic for nearly duplicated loops.

Compare six runnable candidates with 12 earlier training/benchmark layouts and
three previously runnable scouting roads, plus each earlier candidate in this
panel. The maximum over 105 comparisons was 0.9544. No layout was excluded by
similarity. Unsupported routes lack a usable geometry comparison.

## All planned roads

Use the [same two frozen state policies](driving-panel.md#reproduce-the-state-panel),
KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`, JS, kart 0, seed 999,
official starts, deterministic feedback, default assistance. No training,
search, controller overrides or manual rescue. Times denote finishes; metres
are terminal progress, not distance remaining. Compare distance only within a row.

| Layout | Laps | Closest comparison | Expert | Generalist |
|---|---:|---|---|---|
| `fairy_R01` | — | — | Not run | Special surface |
| `gold_R01` | 2 | `village_R04` · 0.9349 | 1,892.046 m | **144.912 s** |
| `jurassic_R01` | 2 | `village_R03` · 0.9544 | 623.781 m | 572.642 m |
| `mechanic_R01` | 2 | `wkc_R04` · 0.9450 | 470.744 m | **158.432 s** |
| `mine_R01` | 1 | `jurassic_R01` · 0.9339 | 187.748 m | 953.674 m · stuck |
| `moonhill_R01` | 2 | `beach_R01` · 0.8764 | 1,381.848 m | 2,853.353 m |
| `nemo_R01` | — | — | Not run | Moving road, road descriptor, special surface |
| `northeu_R01` | 1 | `mine_R01` · 0.8909 | 189.318 m | 326.701 m |

All other non-finishes were `noProgress`. The 12 trials took 18,272 decisions.
The generalist advanced farther on five of six roads; Jurassic is the exception.
In particular, a two-lap success on one new layout does not make all other
layouts passable. Neither unsupported road counts as a driving failure.

A second isolated run reproduced both registration digests and all 12 outcomes,
times, progress values and decision counts. Both finishes also reproduced on
fresh JS playback of the full action sequences (4,529 and 4,951 decisions,
respectively). These are verification runs, not additional independent trials.

## Reproduce locally

Use the previous [scout's offline setup](road-scout.md#reproduce-offline), plus
the prepared 12 historical tracks and the installed render helper (`.ts` and
`.mjs`). Use a new output directory for each run. The private workspace includes
links to game resources; do not publish it or its replay data.

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 just novel-roads \
    --expert "$EXPERT" --generalist "$GENERALIST" \
    --packs "$KARTSIM_ROOT/mirror/p3553" --out runs/novel-roads/repeat
```

<!-- related-lessons:begin -->
## Related lessons

- [11 · Transfer](../learn/transfer.md)
<!-- related-lessons:end -->
