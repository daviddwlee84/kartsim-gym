# Can partial auxiliary gradients preserve the other five roads?

[Fixed target exposure](matched-target-dose.md) · [Mixed baseline](source-width.md) · [Imitation and KL](../learn/imitation.md)

## Matched comparison

The [R30 isolated student](matched-target-dose.md) gained one strict target
finish but completed only one of 15 other-road starts without rescue. Test one
intermediate weight, fixed **before scoring**. Do not select a ratio from the
outcomes. All six roads are demonstration sources, not unseen layouts.

Use the same Eight 141 and Sixteen 151 demonstrations as R30. Start each
width-256 actor from scratch with Torch seed 281, 282 or 283, and clone the
initialization and normalization from the full 30,332-state bank within a pair.
Use Adam at 0.0003 for 1,024 updates. Check each index matrix against R28.
Each update contains 40 draws per road with replacement, including the same
40 target draws in the final block. Both arms see 40,960 target draws.

Let `mixed` be the five-head mean KL over 240 samples and `target` be the
mean KL over the 40 `village_R03` samples multiplied by 40/240. Train the
new arm on `0.25 * mixed + 0.75 * target`. The target road keeps weight 1/6;
each other road changes from 1/6 to 1/24. Do not renormalize. This fixes the
gradient contribution at identical logits, not the actual Adam step or the
trajectory of later optimizer states.

## Decision rule

Reproduce all mixed control tensors, the target fit and all 18 R28 mixed
race records. Freeze the six final actors before evaluation. Use official JS
starts, KartSim `6c631c8`, practice kart 0, reset 999 and greedy feedback.
Check rescue counters on all 36 races. Replay every finish on stock JS with
identical commands, outcome, progress and time. Strict finishes require zero
rescues. The quarter-weight student must gain a strict `village_R03` finish
and lose **no** strict finish on any other road in each of the three pairs.
Neither a lower training loss nor a better total can cancel a paired loss.

## Results

**No seed passed the driving gate.** The quarter-weight actors made fewer
joint mistakes on the target demonstration in every pair, but all six target
runs ended in `noProgress`. Keep the original mixed reference.

Arrows read mixed → quarter weight. Joint misses count decisions with any
changed greedy head on the 3,839 recorded target states. Strict counts in the
last two columns refer to the other five training roads.

| Seed | Target KL | Target joint misses | Other strict /5 | Change in strict coverage |
|---|---:|---:|---:|---|
| 281 | 0.024059 → 0.010207 | 1,537 → 1,147 | 4 → 5 | Gained `forest_R05` |
| 282 | 0.024495 → 0.010468 | 1,574 → 1,119 | 5 → 4 | Lost `forest_R02` |
| 283 | 0.024509 → 0.010370 | 1,569 → 1,159 | 5 → 5 | No change |

On the other five roads, both arms finished 14/15 starts strictly, but not
the same 14. Mixed 281 finished `forest_R05` with one automatic rescue;
quarter 281 finished it without a rescue. Quarter 282 did not finish
`forest_R02`. Across the six roads, standard finishes fell from 15/18 to
14/18 and strict finishes stayed at 14/18. The comparison is between fresh
fits, not forgetting by an existing driver.

The 36 starts took 178,949 decisions: 29 finishes, six `noProgress` and one
`stuck`. All 154,753 finishing commands replayed. The archive check verified
the six exported weights, paired scores, counters and all 18 R28 control
records. The run used 265.51 CPU seconds including children. Summary SHA256:
`a2554e1fc555fdadc888b44c36736b2e0cb8da7a49be93d7dbca84f46769b902`.

## Reproduce offline

Use the R28 `runs/source-width-r28` archive, its digest-bound demonstration
inputs and prepared JS workspace. Run with one Torch thread and one worker,
390 CPU seconds including children, and a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_auxiliary_weight.py tests/test_matched_target_dose.py
just auxiliary-weight --out runs/auxiliary-weight-local
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
