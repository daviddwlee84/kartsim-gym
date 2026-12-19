# Does clearing a section predict finishing the rest of the lap?

[Reflection](mirror-probe.md) · [Direction audit](direction-gap.md) · [Research queue](research-queue.md)

**No.** On Village R12, reflection cleared 100 m more often than the original
actor but finished none of the remaining laps. On Village R01 reverse, all
three policies failed at the same early sections. Do not use local passage as
a substitute for an official full race or an unseen-layout test.

## Fixed development conditions

Freeze the eight-road parent `36b5a5e11e98`, stock kart 0, strict native pin
`6c631c8`. Per track and section, use eight standing and eight flying practice
starts on the final lap (`official=0`, `laps=1`), one worker with eight slots,
seed 65100 plus section. Compare the initial observation bytes for every pair.
After testing greedy vs reflected logits, add stochastic draws from the same
parent without changing its weights. Reset the Torch seed to 71200 + section
+ 100 for flying + 1000 for R12 (the additions apply independently). The
repeated greedy controls reproduced exactly and are not counted twice.

Each cell shows **cleared / finished** out of sixteen. Cleared means peak
progress of at least 100 m or finishing earlier. Finished means reaching the
end of the remaining practice lap. Never count a subsequent auto-reset race.
There are 192 starting states and three policy modes, not 576 training seeds.

| Road | Section | Greedy | Reflection | Sampled |
|---|---:|---:|---:|---:|
| R01 reverse | 4 | 0 / 0 | 0 / 0 | 0 / 0 |
| R01 reverse | 5 | 0 / 0 | 0 / 0 | 0 / 0 |
| R01 reverse | 6 | 0 / 0 | 0 / 0 | 0 / 0 |
| R01 reverse | 7 | 16 / 14 | 16 / 10 | 16 / 13 |
| R01 reverse | 20 | 16 / 11 | 16 / 9 | 16 / 11 |
| R01 reverse | 40 | 16 / 16 | 16 / 16 | 16 / 16 |
| R12 | 4 | 0 / 0 | 9 / 0 | 2 / 0 |
| R12 | 5 | 3 / 0 | 8 / 0 | 4 / 1 |
| R12 | 6 | 0 / 0 | 0 / 0 | 0 / 0 |
| R12 | 7 | 16 / 1 | 16 / 0 | 16 / 2 |
| R12 | 20 | 16 / 1 | 16 / 0 | 16 / 2 |
| R12 | 40 | 15 / 1 | 16 / 0 | 16 / 1 |

R01 reverse: 41/96 vs 35/96 vs 40/96 finishes. R12: 3/96 vs 0/96 vs
6/96. The first three reverse sections tested here all ended in `noProgress`
for the greedy actor. Section 7 is a different initial state, not an action
the actor took to recover. One draw per slot does not establish an advantage
for stochastic driving. Neither changing argmax nor reflecting inputs suffices
for these bottlenecks.

```bash
just section-transfer --init "$GENERALIST" --out runs/section-reflection
just section-transfer --init "$GENERALIST" --sampling --out runs/section-sampling
```
