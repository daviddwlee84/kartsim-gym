# Do target-only command switches recur with a new rival?

[Evaluation](../learn/evaluation.md) · [Original screen](rival-fresh-approaches.md) · [Target swaps](rival-late-attribution.md) · [Exceed fork](rival-exceed-fork.md)

**R109 · 2026-12-27 · No replicated choice change; coverage incomplete.**
Seven fresh approaches had usable common windows. The selected rival
changed scores in all five heads in each approach, but no target-only
swap changed any winner. Only one eight-kart approach was usable.

## Frozen replication

R108 showed that one Exceed command propagated to acceleration three
decisions later on a selected approach. R109 tests whether direct input
sensitivity recurs on new histories. No old case is tuned or driven.

Keep the R106 JS pin `6c631c8`, frozen Set seed 41 and Home expert parent,
practice karts, reset 999, collisions and slipstream on and catchup off.
Replace all nonfocal drivers with the R14 paired Eight 143 actor, distinct
from the R106 Single 141 and Eight 142. Freeze 18 Normal screens before
running: `china_R07` then `wkc_R04`, grids of 3, 5 and 8 in order, focal
slots 0, floor(n/2) and n−1. Every reset counts against 36, including
Lift. No replacements. Capture sorted peer identities and observations
during these runs; no further starts for model queries.

Before pairing, reject matching 128-decision histories against all 36
R106 starts and repeated pre-action openings against 13 R101 and 17 R106
approaches, plus duplicates within this panel. Match each accepted opening
exactly on Lift. Apply the [unchanged R106 rules](rival-fresh-approaches.md):
first qualifying approach at 128–1023 only, edit target Forward to Neutral
at offsets 0–15, verify actual edits and lower mean forward speed at 1–15.
Compare after the first edit until offset 95 or before either branch's
first decision with focal or target contact, rescue or retirement. Require
at least two usable approaches per grid for coverage.

At each common offset, fix the focal state, mask and all other rows. Swap
only the selected seat's eight measurements in both directions. Require
exact original score and command reconstruction and invariant masked swaps.
Count direct replication at the first differing factual command only if
both winners follow the exchanged row and the target-masked, target-zero,
all-zero and solo controls do not reproduce the divergence. Tabulate later
or one-sided flips separately. Count an approach once per head for score
sensitivity above 0.00001 centered logit units on both anchors at the same
offset. Swaps are never executed.

## Screen results

The 18 fixed screens used nine additional Lift starts, **27 resets total**.
Nine screens reached the cap without an approach. All 18 fixed prefixes
were unique and disjoint from R106. No pre-action opening overlapped a
prior case. All nine pairs matched before intervention, with 134 effective
Forward edits and lower mean rival speed in every pair. Two windows had
no post-edit decision before contact. All 18 paired continuations completed
96 decisions without rescue. The unused nine resets were not reassigned.

| Group | Screens | Edited and slower | Usable | Common offsets | Direct flips (events) |
|---|---:|---:|---:|---:|---:|
| All | 18 | 9 | 7 | 241 | 0 |
| china_R07 | 9 | 6 | 4 | 206 | 0 |
| wkc_R04 | 9 | 3 | 3 | 35 | 0 |
| 3 karts | 6 | 2 | 2 | 30 | 0 |
| 5 karts | 6 | 4 | 4 | 195 | 0 |
| 8 karts | 6 | 3 | 1 | 16 | 0 |

### First approaches

C = china_R07, W = wkc_R04. All other karts used Eight 143. The grid and
zero-based slot identify each screen; unscheduled replacements were not
allowed. Δv is mean rival forward speed under Lift minus Normal at offsets
1–15 (m/s). N is common decision count. The final column is the largest
absolute centered Exceed logit change at either anchor. There were no
choice changes on either anchor for any head in any usable row.

| Road | Grid/slot | Trigger | Target | Edits | Δv | N | Max Exceed change |
|---|---|---:|---:|---:|---:|---:|---:|
| C | 3/1 | 480 | 0 | 16 | −5.224 | 29 | 0.0027990 |
| C | 5/0 | 729 | 1 | 16 | −5.236 | 77 | 0.0028085 |
| C | 5/2 | 692 | 3 | 12 | −3.023 | 5 | 0.0002410 |
| C | 5/4 | 210 | 3 | 16 | −5.301 | 95 | 0.0048905 |
| C | 8/4 | 786 | 2 | 15 | −2.312 | 0 | — |
| C | 8/7 | 209 | 4 | 15 | −1.233 | 0 | — |
| W | 3/0 | 228 | 2 | 15 | −4.493 | 1 | 0.0000593 |
| W | 5/2 | 890 | 3 | 13 | −3.731 | 18 | 0.0012609 |
| W | 8/4 | 265 | 6 | 16 | −5.221 | 16 | 0.0003266 |

Both excluded C eight-kart pairs had the first edit at offset 0. Target 2
in slot 4's screen touched seat 0 during that decision. Focal slot 7 in
the other screen touched seat 3 at offset 1. Both contacts occurred on
both branches. Speed differences can include contact effects. These two
screens remain in the manipulation and full-window outcome counts only.

## Scores, actions and limits

All 482 factual anchor checks reconstructed exact logits and commands.
Every target-masked swap left scores invariant. Target rank differed at
18 offsets; none was unresolved. Both-anchor score changes crossed the
threshold at 241 steering, 239 acceleration, 241 drift, 241 booster and
240 Exceed offsets. These are dependent observations within **seven**
approaches. There were no factual command differences during the lift
(80 common offsets) or later in the common windows. There were also zero
one-sided, reciprocal or null-qualified flips in the synthetic swaps.

Across all nine pairs, Normal → Lift focal contact incidence was 4→4
against the target, 3→4 against other karts and 5→6 overall. Mean focal
progress changed by +5.279 m over 96 decisions; the excluded C 8/7 case
alone gained 47.207 m. Among the seven usable pairs the mean was −0.864 m.
These outcomes include post-contact driving and cannot be credited to a
direct response. No swapped input was driven.

The R107 Exceed attribution and R108 command fork remain single-case
findings. This new sample does not establish absence of the mechanism.
Five-kart starts account for 195/241 offsets; only two windows reached
offset 46. A separate preregistered eight-kart screen could use Eight 141
on unused slots 1, 2, 3, 5 and 6 on both roads. Keep the encounter and
overlap rules, report early contact and window length, and analyze that
panel separately. No additional cases were run here.

## Reproduce locally

Use the [R106 inputs](rival-fresh-approaches.md#reproduce-locally), the R106
and R108 plan and summary files under `runs/` and the private R14 actor in
`r14-paired-a/out/study/eight/actor.pt`. Use a fresh output directory.

```bash
just rival-swap-replication --archive "$ARCHIVE" --out runs/rival-swap-replication-r109
just test tests/test_rival_swap_replication.py
```

19,922 world decisions, 35.41 CPU seconds including children (180 s cap),
28.77 s elapsed. Summary SHA256 including timing:
`a620780a1635d590566c1aa89ce92feb76fb7afbf8caf8f7055c859eccc98d57`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
