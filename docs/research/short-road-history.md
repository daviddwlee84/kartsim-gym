# Does a second observation help on other roads?

[Imitation](../learn/imitation.md) · [Original students](source-width.md) · [Development panel](width-transfer.md)

Two similar views of a corner can arise while approaching a wall or moving
away from it. The original 82 inputs already include speed, yaw rate and
previous controls. Does adding the state from four decisions earlier supply
useful information beyond those inputs?

## Compare information at the same capacity

- **Original:** the archived 82-input R28 width-256 student.
- **Duplicate:** the current observation twice (164 inputs).
- **History:** the current observation followed by the state four decisions
  earlier (164 inputs, 128 ms between observations).

Build the pairs separately on each of the six verified teacher trajectories
before drawing examples. The first observation is the reset state. For
indices 0 through 3 use reset as the second observation. Index 4 also refers
to reset; index 5 pairs with index 1. Keep the current teacher logits as the
label. During driving, copy the current observation into a four-entry buffer
and start a new buffer for every race. The driver does not query a teacher
or look up a road ID. This tests two snapshots, not a recurrent policy.

For each seed (281, 282, 283), initialize a fresh R28-size policy. Copy its
weights into both wider-input policies, padding the first actor and critic
layers with zero columns. Repeat the current-state normalization statistics
for both halves and require identical initial predictions across the bank.
The two arms share capacity and initialization, but duplicating features can
change optimization relative to the original. That is why both controls matter.

## Driving test

Use the original six-road demonstrations (Eight 141 on five roads and
Sixteen 151 on `village_R03`), R28 draw indices and 40 examples per road per
update. Each fit uses actor-only Adam at 0.0003 for 1,024 updates of 240
examples. Freeze all six fits before driving. Score the six sources and ten
R29 development directions with JS `6c631c8`, official start, kart 0, reset
999 and greedy control. Replay every finish on stock JS and count automatic
rescues separately. Strict means a replayed finish without rescue.

Each seed must improve the strict development count against **both**
Duplicate and Original without losing a strict source finish against either.
The development panel comprises ten known directions repeated across three
seeds. It is outside these students' training lineage, not researcher-blind.
This clean test does not isolate collision recovery.

## Results: no improvement over both controls

**No seed passed.** On the ten development directions, History finished
strictly in 16/30 starts, tying Duplicate and trailing Original by one.
History retained exactly the same strict source finishes as Original.

| Driver | Source finishes /18 | Source strict /18 | Development finishes /30 | Development strict /30 | Development rescue events |
|---|---:|---:|---:|---:|---:|
| Original | 15 | 14 | 18 | 17 | 13 |
| Duplicate | 13 | 13 | 16 | 16 | 10 |
| History | 15 | 14 | 17 | 16 | 13 |

The extra development finish in the History total versus Duplicate did not
translate into an extra strict finish. All six new `village_R03` runs ended
in `noProgress`, including one that used a rescue.

| Seed | Development strict: Original / Duplicate / History | History vs Original | History vs Duplicate |
|---|---|---|---|
| 281 | 6 / 6 / 5 | Lost `beach_R03` | Gained `mine_R02`; lost `beach_R03` and `moonhill_R04` |
| 282 | 5 / 5 / 5 | Same roads | Same roads |
| 283 | 6 / 5 / 6 | Gained `moonhill_R04`; lost `china_R02_rvs` | Gained `moonhill_R04` |

Only 283 passed against Duplicate. It also gained `forest_R02` on the
sources relative to Duplicate, but only exchanged development successes
against Original. On the sources 281 gained `desert_R02` and lost
`forest_R05` relative to Duplicate. The equal development totals for both
164-input arms mask two paired gains and two losses.

Each new actor had 111,373 parameters. All 96 new starts were accounted for:
61 finishes, 25 `noProgress`, six `fell` and four `stuck`. Stock JS replay
verified all 61 finishes over 307,749 commands. The study used 388.44 CPU
seconds including children. Keep Original as the reference. This result
applies to a single 128 ms lag, not all uses of memory.

Local summary SHA256:
`80babe4e2ad21c979680ce3d92ad86269ede0aed815d0fd9703e489e8d42f170`.

## Reproduce offline

Requires the private R28/R29 archives, verified teacher bank and prepared JS
workspace. One Torch thread, one JS worker at a time, 450 CPU seconds including
children. Use a fresh directory.

```bash
just short-road-history --out runs/short-road-history-local
just test tests/test_short_road_history.py tests/test_gate_appendix.py
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
