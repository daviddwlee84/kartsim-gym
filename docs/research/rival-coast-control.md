# Does coasting help specifically when the rival lifts?

[Evaluation](../learn/evaluation.md) · [Rival lift](grid-rival-lift.md) · [Residual scale](rival-residual-scale.md)

**R100 · 2026-12-26 · Gate failed.** Coasting reduced contact-positive
approaches from 8 to 5 under Lift but increased them from 1 to 2 under
Normal. Mean progress fell by 4.59 m and 5.39 m respectively. Keep Live.

## Closed-loop comparison

R100 keeps the 13 [R96 approaches](rival-lift-logits.md) where the selected
rival previously slowed. Use the same seed-41 Set adapter and frozen Home
expert rivals on familiar `village_R01`, JS `6c631c8`, practice karts,
reset 999, collisions and slipstream on, catchup off. Local archives only;
no upstream refresh, training, new layouts or new opponents.

First run both controls for every slot from reset. Check the track, weights,
plans, reports and input tapes by SHA256. Require the original approach,
commands and recorded frames through the end of the 32-decision window
against R79 Normal and R93 Lift. Check the rival proposals and speeds too.
Hash all observation and info packets and intervening actions through the
pre-lift state, then through the pre-coast state within each branch.

- **Rival:** Normal or replace its Forward proposals with Neutral at offsets
  0–15 from the approach, as in R93.
- **Focal:** Live or set only acceleration to Neutral at offsets 1–4
  (128 ms). Steering, drift and boost remain live. From offset 5 the
  policy again controls every head. Recompute every driver's commands on
  every step, including after contact.
- **Clock:** 32 actions starting at offset 1, ending at frame 33 (1.024 s).
  Stop on focal or selected rival retirement. An interruption fails the
  gate and suppresses the paired progress comparison.

Count each approach once if the focal kart registers any kart impact.
Report the underlying impact counter separately: a smaller positive count
still means contact. An avoided event goes from positive to zero; a new
event does the reverse. Rescue counts and signed route metres use the same
window. Progress change is Coast minus Live. The gate requires fewer
contact-positive Lift windows at every size, no newly positive Normal
windows, no extra focal rescues, and nonnegative mean progress change for
each size and rival condition. Compare net avoided events under Lift minus
Normal to check whether any benefit is specific to the rival intervention.

## Paired results

All 26 control replays matched before the 26 Coast runs began. All 104
forced commands replaced Forward. All 52 windows ran to completion with
every seat active and no new rescues. Each row counts approaches with at
least one focal impact, followed by raw focal impact totals. Arrows show
Live → Coast. Means weight approaches equally, including zero-contact runs.

| Karts | Rival | Events / starts | Avoided | New | Impacts | Mean change (m) |
|---|---|---:|---:|---:|---:|---:|
| 3 | Normal | 0→0 / 2 | 0 | 0 | 0→0 | −7.177 |
| 3 | Lift | 2→1 / 2 | 1 | 0 | 2→1 | −5.677 |
| 5 | Normal | 0→1 / 4 | 0 | 1 | 0→1 | −5.980 |
| 5 | Lift | 2→2 / 4 | 0 | 0 | 3→2 | −4.489 |
| 8 | Normal | 1→1 / 7 | 1 | 1 | 12→2 | −4.544 |
| 8 | Lift | 4→2 / 7 | 2 | 0 | 7→4 | −4.342 |
| All | Normal | 1→2 / 13 | 1 | 2 | 12→3 | −5.391 |
| All | Lift | 8→5 / 13 | 3 | 0 | 12→7 | −4.593 |

The paired difference in net avoided events was +4/13 for Lift relative
to Normal (3 minus −1). Only two avoidances occurred exclusively under
Lift: three karts slot 0 and eight karts slot 1. Eight karts slot 2 avoided
contact under **both** conditions. Its 12 Normal impacts account for the
entire original Normal impact total. Five karts showed no improvement in
Lift incidence. Thus the aggregate interaction does not establish an
exclusive or consistent benefit. Field pair-contact ticks fell from 29 to
20 under Normal and 20 to 15 under Lift.

### Individual approaches

Zero-based slots. Cut is the original approach decision. Impacts are focal
counter increments; progress changes are metres. Rescue deltas were zero
for every row and branch.

| Karts | Slot | Cut | Normal impacts | Normal Δm | Lift impacts | Lift Δm |
|---|---|---:|---:|---:|---:|---:|
| 3 | 0 | 212 | 0→0 | −10.316 | 1→0 | −7.761 |
| 3 | 2 | 2051 | 0→0 | −4.037 | 1→1 | −3.592 |
| 5 | 0 | 1940 | 0→0 | −3.745 | 0→0 | −3.782 |
| 5 | 2 | 846 | 0→1 | −9.014 | 1→1 | −7.628 |
| 5 | 3 | 640 | 0→0 | −4.616 | 2→1 | 0.000 |
| 5 | 4 | 562 | 0→0 | −6.546 | 0→0 | −6.546 |
| 8 | 0 | 691 | 0→0 | −4.144 | 0→0 | −4.144 |
| 8 | 1 | 128 | 0→0 | −1.474 | 1→0 | −1.450 |
| 8 | 2 | 635 | 12→0 | −3.501 | 2→0 | −2.804 |
| 8 | 3 | 128 | 0→2 | +0.031 | 3→3 | −0.962 |
| 8 | 4 | 871 | 0→0 | −9.198 | 0→0 | −9.191 |
| 8 | 6 | 456 | 0→0 | −3.872 | 1→1 | −2.195 |
| 8 | 7 | 248 | 0→0 | −9.651 | 0→0 | −9.651 |

These are selected, dependent starts on one development road with one
adapter. Impacts may involve any other kart. The clock cannot distinguish
permanent avoidance from delay beyond 1.024 s or establish finish, rank or
intent. A next diagnostic would follow the same 52 branches to 96 steps
without changing the trigger, checking for delayed hits and persistent
progress losses before considering another intervention.

## Reproduce locally

Requires the prepared pinned JS workspace and the private runs directory
containing R79 Set tapes, R93 summary and lift tapes, R96/R97 summaries
and plans, `set-opponents/seed-41/set.pt` and `r2-state-a-send/init.pt`.
The archive is read only. Choose a fresh output under `runs/`.

```bash
just rival-coast-control --archive "$ARCHIVE" --out runs/rival-coast-control-r100
just test tests/test_rival_coast_control.py
```

One local run: 39,348 world decisions including prefixes, 40.89 CPU seconds
including children (180 s cap), 33.63 s elapsed. Summary SHA256 including
timing: `d6560a725ab8358891c451257232904a3a836dbca9b1e47888d258986ea3d24f`.
Compare the individual record hashes across runs; elapsed time will vary.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
