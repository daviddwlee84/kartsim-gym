# Does adding turn information work better than replacing directions?

[Adjacent directions](gate-turns.md) · [Imitation learning](../learn/imitation.md) · [Development split](width-transfer.md)

R52 replaced eight original gate components. Here the simulator still sends
82 features, and the student keeps all of them. Append eight values just
before normalization. Both policies now have the same 90-input architecture.

## What the two students see

- **Duplicate** appends the forward and right components of the last four
  gate normals, still in the kart frame. Those values already appear in the
  first 82 features.
- **Adjacent** appends the same four normals expressed relative to their
  preceding gate, using [the R52 rotation](gate-turns.md). The first gate is
  the reference for the second, not a replacement for the kart's heading.

Both appendices are computed from the current observation only. No road
identifier or new simulator information is supplied. Duplicate matches the
number of trainable weights. It is not equivalent to the original driver:
a second copy can change how quickly the network learns from a feature.
An additional comparison against the original 82-input model checks whether
an advantage over Duplicate also beats the earlier reference.

## Paired training and scoring

Use the six original teacher trajectories and the R28 draw indices for
seeds 281–283. Initialize one width-256 network per seed. Copy its actor and
critic into both students and set the eight new input columns to zero.
Preserve the first 82 normalization statistics; fit the extra statistics
on training data only. Require identical initial actor logits on the entire
training bank before either fit. Optimize the actor for 1,024 Adam steps at
0.0003, with 240 draws per update and identical labels in both arms.

Freeze all six models before driving. Check the saved arm, column order and
fallback threshold when loading. Apply the matching transform at inference.
Use greedy control, JS `6c631c8`, practice kart 0 and reset 999. Run 96 new
starts: six training directions and ten R29 development directions per model.
Verify rescue counters and replay all finishes on the stock simulator.
These development directions are outside training but already inspected.
Do not count the 48 archived original controls as new starts.

A strict finish requires zero rescues. For each seed, Adjacent must gain
more strict development finishes than it loses against Duplicate, without
losing any strict training-road finish. The 82-input reference is reported
separately. Neither comparison is a blind test on the reserve.

## Results: no net gain over duplicate inputs

**Both 90-input arms finished 14/30 development starts without rescue.**
The original 82-input driver finished 17/30 strictly. No seed passed the
paired gate against Duplicate or the separate comparison with Original.
Each 90-input actor had 92,429 parameters. The two initial predictions
matched exactly on all training examples for each seed.

| Panel | Driver | Finishes | Strict finishes | Rescue events |
|---|---|---:|---:|---:|
| Six training roads | Original | 15/18 | 14/18 | 2 |
| Six training roads | Duplicate | 15/18 | 15/18 | 0 |
| Six training roads | Adjacent | 15/18 | 14/18 | 1 |
| Ten development directions | Original | 18/30 | 17/30 | 13 |
| Ten development directions | Duplicate | 16/30 | 14/30 | 20 |
| Ten development directions | Adjacent | 16/30 | 14/30 | 16 |

Rescue counts include events in failed runs. The tables below compare
**Duplicate → Adjacent**, not the archived original.

| Seed | Training strict /6 | Development strict /10 | Development gains | Development losses |
|---|---:|---:|---|---|
| 281 | 5 → 5 | 5 → 5 | None | None |
| 282 | 5 → 4 | 3 → 4 | `desert_R04` | None |
| 283 | 5 → 5 | 6 → 5 | None | `mine_R02` |

Seed 282 gained a strict `desert_R04` finish but needed a rescue on
`forest_R05`. Seed 283 still finished `mine_R02` but needed one rescue.
The other road results did not change strict status between these two arms.
All six new students ended in `noProgress` on `village_R03`.

Against Original, Adjacent gained `moonhill_R04` once but lost two strict
finishes each on `china_R02_rvs` and `mine_R02`. This is the same aggregate
development count as [replacing the gate directions](gate-turns.md), not
evidence that the policies behave identically. Retaining the original
features did not make this representation a reliable improvement. Keep the
82-input baseline.

The 96 new races produced 62 finishes, 22 `noProgress`, eight `fell` and
four `stuck` outcomes. All 62 finishes replayed exactly on stock JS
(310,286 commands). The run used 316.07 CPU seconds including children.
Local summary SHA256:
`b9aeb2d09d3e962d1f755d8c93b2dd48a246fb936de47546f01ce15a3b52d0a8`.

## Reproduce offline

Use the private R28 and R29 archives, their verified teacher inputs and the
prepared JS workspace. One Torch thread, one JS worker at a time and a fresh
output directory. CPU limit: 450 seconds including children.

```bash
just gate-appendix --out runs/gate-appendix-local
just test tests/test_gate_appendix.py tests/test_gate_turns.py
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
