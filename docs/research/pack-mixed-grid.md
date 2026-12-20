# Does seeing seven other drivers help on Village Highway?

[Shared racing](pack.md) · [Evaluating a policy](../learn/evaluation.md) · [Same-expert spectator replay](pack-replay.md)

**Seeing other karts changed decisions on every grid but did not improve the
win count.** The adapter won 4/8 races in each mode. All 128 starts finished
without rescue. These are 16 shared races on eight paired grids, not 128
independent trials.

## What changes between races?

Only **one driver** gets explicit information about other karts. Take the
[seed-11 adapter](pack.md#does-a-rival-observation-change-the-action) trained
with peers on top of the frozen Home Expert. In **Visible**, it sees nearby
karts. In **Masked**, the same weights receive an empty mask, so the adapter
zeros all seven peer rows. It still sees its own motion and can feel a hit.
The other seven drivers always act on their own 82 features. They can change
their actions as the race unfolds. No one retrains between races.

Start with `adapter-11`, `single-141`, `eight-141`, `single-142`, `expert`,
`eight-142`, `single-143`, `eight-143` in slots 0–7. The six scratch drivers
come from one-road and eight-road training. The Expert also supplies the
adapter's base policy. These are eight distinct checkpoints, not eight
independent training lineages. Rotate the order one slot at a time, running
both modes on every grid. This balances starting slots but preserves the
cyclic order. It does not sample all possible neighbours.

The pinned JS simulator (`6c631c8`) runs `village_R01`, stock practice kart 0,
reset seed 999, collisions and slipstream on, catchup off. This is a familiar
development road. Each race has one clock and eight simultaneous commands
per decision. A retired kart gets no further policy calls, nonzero commands
or rewards. The last decision can end after one 16 ms physics tick.

## How to read the results

A strict finish requires zero rescues. Rank is one plus the number of strictly
faster finishers, so tied drivers share a rank. A DNF has no rank or finish
time. Means include finishers only and a paired difference needs two finishes.
A pair-contact tick counts a pair touching on one physics tick. A driver's
impact counter is not a count of distinct crashes or a finding of fault.

## Results by driver

All entries are Visible / Masked. Every driver finished 8/8 in each mode,
with zero rescues, DNFs or timeouts. Only the first row changes its inputs
by design. The other seven rows show what happened in those same races.

| Driver | Mean finish rank | Wins | Impacts | Draft bursts |
|---|---:|---:|---:|---:|
| Adapter 11 | 1.5 / 1.5 | 4 / 4 | 473 / 344 | 24 / 18 |
| Single 141 | 4 / 3.875 | 0 / 0 | 862 / 905 | 60 / 48 |
| Eight 141 | 5.25 / 5.625 | 0 / 0 | 964 / 815 | 61 / 66 |
| Single 142 | 5.875 / 5.625 | 0 / 0 | 691 / 762 | 63 / 69 |
| Expert | 1.5 / 1.5 | 4 / 4 | 518 / 331 | 25 / 13 |
| Eight 142 | 8 / 8 | 0 / 0 | 326 / 243 | 43 / 44 |
| Single 143 | 3.75 / 3.25 | 0 / 0 | 642 / 794 | 34 / 42 |
| Eight 143 | 6.125 / 6.625 | 0 / 0 | 990 / 784 | 76 / 87 |

## The same adapter, one starting slot at a time

Time is Visible minus Masked. A negative value means Visible finished sooner.
The first differing command in every pair belonged to the adapter alone.

| Slot | First different decision (from 0) | Rank V / M | Time difference (ms) | Adapter impacts V / M | All pair-contact ticks V / M |
|---:|---:|---:|---:|---:|---:|
| 0 | 19 | 1 / 1 | −400 | 25 / 25 | 375 / 222 |
| 1 | 48 | 2 / 2 | +1,296 | 53 / 87 | 451 / 573 |
| 2 | 0 | 1 / 2 | −848 | 141 / 63 | 371 / 280 |
| 3 | 7 | 2 / 2 | +336 | 53 / 56 | 333 / 312 |
| 4 | 5 | 1 / 1 | −320 | 99 / 28 | 313 / 259 |
| 5 | 133 | 2 / 2 | +320 | 44 / 44 | 312 / 312 |
| 6 | 10 | 1 / 1 | +112 | 28 / 28 | 272 / 209 |
| 7 | 16 | 2 / 1 | −768 | 30 / 13 | 306 / 322 |

Visible ranked better once, worse once and tied six times. It was faster
four times and slower four times (mean −34 ms, median −104 ms). In slot 7,
the adapter improved from 104.048 to 103.280 s but **lost the race**: the
Expert improved from 104.528 to 103.232 s. Rank depends on the field.

The only rank gain, slot 2, came with 78 more adapter impacts. Visible had
2,733 versus 2,489 pair-contact ticks across the field. Dropping any one
paired grid leaves an excess of 91–366 ticks and 51–163 adapter impacts.
This checks sensitivity to one grid, not statistical independence. Slot 0
illustrates the distinction: 153 extra field ticks, no change in adapter
impacts. The sum of all drivers' impacts was twice the field total in every
race. Do not count those as separate collisions.

**Decision:** the rotation and replay checks passed. Keep the masked control;
there is no consistent rank advantage here. A single cyclic order and seed
cannot establish tactical passing, defence or cooperation. Test a different
roster and ordering before generalizing even the contact difference.

## Reproduce offline

The study requires the prepared Home workspace, the original Expert, the
visible adapter and the six local scratch actor and score archives used by
`scripts/pace_grid.py`. The public code does not include them. The runner
checks lineage and freezes the track hash, checkpoint hashes, order and
rules in `plan.json` before driving.

```bash
just pack-mixed-grid --out runs/pack-mixed-grid-r38
```

If recording stops, preserve the original directory. For an uninterrupted
prefix of complete files, use a **new** output directory:

```bash
just pack-mixed-grid --resume-from runs/pack-mixed-grid-r38 --out runs/pack-mixed-grid-r38-resumed
```

The plan must match byte for byte. Missing middle races and completed
archives are rejected. The runner copies the prefix without changing its
hashes and records the remaining races. In a fresh `PackEnv` it checks every
command grid, clock, frame, terminal outcome and observation/telemetry digest.
For recovered files it also recomputes every greedy action from the live
observation. Only a complete replay produces `summary.json`. This study scores
races; its files are not inputs to the single-Expert 3D spectator.

A reboot left two complete recordings for slot 0. The restart matched the
original plan (`7ca9f375de0f5d1a7de6c76ebcd0f9e693daac9ad9fe7b0f0c8f67b6e187a239`),
rechecked both recovered command grids against the policies and replayed
all 72,509 shared decisions across 16 races. The restarted process used 195.56 CPU
seconds including children against a 480 s limit. The interrupted process's
cost is unknown. Local summary SHA256 (includes timing):
`e78dab021687d6674d827e24a824d7a0b7c342caa7c2b90c985a1ed2677f378d`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
