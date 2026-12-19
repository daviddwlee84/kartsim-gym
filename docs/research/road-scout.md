# First look at four additional roads

[Research log](../index.md) · [Family audit](families.md) · [Transfer design](transfer.md) · [Driving panel](driving-panel.md)

**The eight-track driver went farther on all three runnable roads, but neither
policy finished any of them.** One of four planned roads could not be admitted
by the simulator. This is development scouting, not the sealed transfer test.

## What was frozen?

Before running either policy, we checked the previous training and evaluation
scripts and notes, prepared track IDs, and available study manifests, benchmark
reports, summaries and logs. The eight-track training manifest links back to
the same compact home expert. A complete local mirror lists even unused packs;
pack presence alone does not mean a model saw the road.

Take the first four IDs in lexical order among `track_[a-z]+_R01.rho` packs
with a new theme. Exclude the previous Village, Forest, Desert, China and WKC
themes and the previously inspected Ice theme; skip reverse, regional and
suffixed variants. Keep all four selections even if setup fails. The local
pre-run registration SHA256 was
`ac94c1cf172d04b2021c65de2dc5d6479bc7b633b66ec334d4835ed3c5293043`.
No model training, action search, task selection by outcome or fallback roads.

No earlier policy exposure to these IDs was found in the reviewed records.
The three extracted track hashes were distinct from each other and from the
12 cached historical tracks. Neither file hashes nor theme names establish
geometric independence or exclude unrecorded exposure. **Treat all four IDs,
including the blocked one, and their route families as development from now
on.** Do not count these toward the four fresh adaptation or four sealed families.

## Results

Same [frozen state policies](driving-panel.md#reproduce-the-state-panel),
KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`, JS, official start,
stock kart 0, default assistance, seed 999, deterministic feedback, one run per
model per supported track. Report terminal route progress in metres, not best
progress or a finish time. Distances compare drivers **within** a row only.

| Planned track | Laps | Home expert | Eight-track generalist |
|---|---:|---|---|
| `beach_R01` | 2 | 2,631.692 · noProgress | 3,374.971 · noProgress |
| `brodi_R01` | — | Not run: special-surface | Not run: special-surface |
| `castle_R01` | 2 | 1,244.522 · noProgress | 1,928.998 · noProgress |
| `factory_R01` | 1 | 308.526 · noProgress | 3,464.910 · fell |

Setup: **3/4** tracks. Official finishes: **0/3 per model**, not 0/4. The
six races took 10,770 decisions. A second isolated run reproduced the blocker,
track hashes, outcomes, decision counts and terminal progress. It does not add
independent samples. In particular the longer Factory run ended in a fall;
more progress is not evidence that the driver can recover from that error.

## Reproduce offline

Start with a prepared, pinned JS workspace, its bundled tools, a complete local
`p3553` pack directory and both trusted checkpoint paths. Use a fresh output
directory under `runs/` on each invocation. The script records the plan before
track preparation and writes `summary.json` afterward. The isolated workspace
contains private local artifacts and links to the mirror; never publish it.

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 just road-scout \
    --expert "$EXPERT" --generalist "$GENERALIST" \
    --packs "$KARTSIM_ROOT/mirror/p3553" --out runs/road-scout/first
```

<!-- related-lessons:begin -->
## Related lessons

- [11 · Transfer](../learn/transfer.md)
<!-- related-lessons:end -->
