# Do adjacent gate directions help a student read turns?

[Imitation learning](../learn/imitation.md) · [Original six-road students](source-width.md) · [Development panel](width-transfer.md)

## Same 82 inputs, different reference frames

Each of five upcoming route gates has a position and a horizontal direction
in the kart's frame. Keep all positions and the first direction unchanged.
Express each subsequent direction using its **original predecessor** as the
reference, before observation normalization. This rewrites eight numbers;
the remaining 74 inputs and all teacher labels stay unchanged.

For example, three successive directions might be straight ahead, right,
then back relative to the kart. The new representation says straight ahead,
then two consecutive right turns. A common rotation of all nonzero directions
changes the first direction but not the relative ones. The model can still
see how it is aligned with the first gate.

Let `(c, s)` be the previous horizontal normal divided by its length. For
the current forward and right components `(f, r)`, use:

```text
forward relative to previous = c × f + s × r
right relative to previous   = c × r − s × f
```

The rotation preserves the current horizontal vector length. If the previous
length is at most `1e-6`, keep the current direction in the car frame. Gate
spacing is not used, so this describes **direction changes**, not curvature
per metre. No track identifier, global map or additional simulator input is
provided. The resulting student requires this transformation at inference:
loading its weights into a raw 82-input driver would silently change the
meaning of the inputs.

## Paired comparison

Use the original six teacher trajectories and R28 draws. Pair training seeds
281–283 at width 256, 1,024 Adam updates at 0.0003, 40 examples per road per
update and 240 total. Fit normalization on the same training observations in
each representation. Require exact reproduction of every R28 control tensor,
identical draw hashes and actor sizes, and unchanged normalization outside
the eight rewritten columns. Freeze all three new actors before scoring.

Use greedy actions on JS `6c631c8`, practice kart 0 and reset 999. Check the
48 archived control records and run the new students on six training roads
and ten R29 development directions. Verify rescue counters and replay every
new finish on stock JS. A strict finish requires zero rescues. Each seed must
gain more strict development finishes than it loses and preserve every strict
training-road finish. These directions are outside the training lineage but
known to the researchers. No reserved layout is used.

## Results: better on the sources, worse on the development panel

**No seed passed.** The adjacent-gate representation gained two strict
source finishes and lost one. On the development panel, one gain came with
four losses. Keep the original car-frame representation as the baseline.

| Panel | Starts per arm | Finishes, original → adjacent | Strict finishes | Rescue events |
|---|---:|---:|---:|---:|
| Six training roads | 18 | 15 → 16 | 14 → 15 | 2 → 1 |
| Ten development directions | 30 | 18 → 15 | 17 → 14 | 13 → 14 |

| Seed | Source strict /6 | Development strict /10 | Development gains | Development losses |
|---|---:|---:|---|---|
| 281 | 4 → 5 | 6 → 4 | None | `china_R02_rvs`, `mine_R02` |
| 282 | 5 → 6 | 5 → 4 | None | `china_R02_rvs` |
| 283 | 5 → 4 | 6 → 6 | `moonhill_R04` | `mine_R02` |

Seed 282 finished `village_R03` in 117.344 s without rescue and completed
all six training roads strictly, yet lost a development finish. Seed 281
gained `forest_R05`, while seed 283 needed a rescue there. Seed 283 also
finished `mine_R02` in 153.232 s with two rescues. Its new strict finish on
`moonhill_R04` (147.744 s) offset that loss in the count, not on the same road.

Strict finishes out of six per development fold were 6 → 6, 3 → 3, 6 → 4,
2 → 0 and 0 → 1. The four losses were concentrated on two directions.
These results test this particular change of coordinates and its fitted
normalization, not whether road geometry matters in general.

All three original control models reproduced their R28 tensors. No training
example needed the near-zero fallback. Of 48 new starts, 31 finished, 11
ended in `noProgress`, four fell and two got stuck. All 31 finishes replayed
exactly on stock JS (153,277 commands). The run used 170.64 CPU seconds
including children. Local summary SHA256:
`e326dd6cb94917b06f6f3ca5ba44ca955afce2103217681da252e357441cc56f`.

## Reproduce offline

Use the private R28 and R29 archives, their verified demonstration bank and
the prepared JS workspace. Use a fresh output directory, one Torch thread
and one JS worker at a time. Limit: 450 CPU seconds including children.

```bash
just gate-turns --out runs/gate-turns-local
just test tests/test_gate_turns.py tests/test_mirror_imitation.py
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
