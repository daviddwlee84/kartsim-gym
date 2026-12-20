# R29: Does a sustained lead require a close crossing?

## Archive inputs

`just pass-spacing` reads this contract for an offline paired audit. Regenerate
or obtain the exact local [R22 training panel](same-base-passes.md) and its
[R23 instrumented replay](pass-interruptions.md). R23 adds motion and spacing
flags, **not** new histories. Do not substitute transfer rivals, later delay
grids or the Home Expert pairing.

```json
{
  "r22_sha256": "c0db50d1057d466ace64a4786c899d2817f1f813f96ab3952346db1b0f6601d3",
  "r23_sha256": "24a3fb9af7cf68e93bce4b8082e09b33cb0dffd216459db7906240e2e26a64dc",
  "starts": 64,
  "setups": 23,
  "pairs": 69
}
```

Verify both hash chains, the common training-only Single 141 rival, Eight 142
base, adapter hashes, deterministic reset 999 and all original base and paired
scores. Match by prefix SHA256, slot and seed (161–163). Each pair compares
one frozen adapter with live peer inputs against the **same weights** with the
peer mask zeroed at the same cut. The first post-delay closing setup is fixed.
The three seeds reuse each prefix; 41 starts without setups have no branches.
No simulator, training, new delays or model selection are required.

## How to read the paired counts

Use all 96 post-cut decisions, including interrupted branches. Count crossing
(absolute route gap ≤2 m and physical separation ≤8 m in the same frame) and
held lead (route lead ≥5 m throughout steps 81–96) independently. Record any
contact separately from the number of contact ticks. A motion interruption
prevents a clean pass even when both geometry tests succeed.

The **only gate** is the original one: Visible must produce more clean passes
and no more contact ticks than Masked **in each slot**. Clean means crossing
and held lead, uninterrupted, with no new contact. As a diagnostic, also count
uninterrupted, contact-free leads without requiring crossing, and the subset
that never crossed. These are not new successes or a reward for getting closer.
Neither a close crossing nor a wide lead alone establishes safe driving.

Read `runs/pass-spacing/summary.json` by slot and overall. Each binary metric
splits the original pairs into both, Visible only, Masked only and neither.
Visible-only and Masked-only denote gains and losses for desirable outcomes;
the interpretation reverses for interruptions and contacts. Compare tick costs
pairwise as well as in aggregate. The frozen plan binds the source hashes;
`just test tests/test_pass_spacing.py` checks the accounting. Budget: 180 CPU
seconds offline. Do not infer transfer or a causal benefit of proximity.

## Results

**Visible gained two clean passes, but not by adding close crossings.** Both
modes crossed in 38 pairs. Each had one additional crossing of its own. In the
two Visible-only clean passes, the masked driver already crossed but either
lost the sustained lead or triggered the interruption rule.

| Outcome across 69 pairs | Visible | Masked | Both | Visible only | Masked only |
|---|---:|---:|---:|---:|---:|
| Crossing | 39 | 39 | 38 | 1 | 1 |
| Held lead | 11 | 10 | 10 | 1 | 0 |
| Any contact | 15 | 14 | 13 | 2 | 1 |
| Interrupted | 34 | 31 | 30 | 4 | 1 |
| Clean pass | 5 | 3 | 3 | 2 | 0 |

Slot 0 had 2 vs 1 clean passes in 27 pairs and 10 vs 21 contact ticks.
Slot 1 had 3 vs 2 in 42 pairs and 5 vs 5 ticks. Both slots pass the original
training-rival rule. All uninterrupted, contact-free sustained leads also met
the crossing rule here. This differs from the [Home Expert control](pass-slot-diagnosis.md).

Visible recorded fewer contact ticks overall (15 vs 26), yet had **more**
branches with contact (15 vs 14). One pair saved 13 ticks; two added one
each and 66 were unchanged. This is not a general safety improvement. These
are the same 23 histories as R22, not an independent replication. See the
[separate transfer test](same-base-transfer.md) before interpreting this as
an advantage against other rivals.

The analysis used 1.13 CPU seconds. Summary SHA256:
`506c628b142d9e7a624c2c7fbb55c3fe4c6fd6ec61e11b98d36c4edc3bfc0bca`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
