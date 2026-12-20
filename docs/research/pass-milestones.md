# How to test crossing and held lead separately

[Pass-gap rule](pass-gap.md) · [Same-base approaches](same-base-passes.md) · [Interruption labels](pass-interruptions.md)

Does the same driver reach the rival more often with peers visible? Does it
hold a lead more often? Answer the second question on **all pairs**, not just
those that crossed. Peer visibility can change both crossing and motion, so
filtering on either outcome changes the comparison.

## R24 protocol, fixed before scouting

Use the frozen Eight 142 base against its training rival Single 141 on
`village_R01` only. Use two practice karts with collisions and slipstream,
JS `6c631c8`, reset seed 999. No updates, evaluation rivals or reserved roads.
In each slot run both signs of 2, 6, 10, 12, 14, 18, 20 and 22 neutral decisions:
positive delays Eight, negative delays Single. These are the remaining even
magnitudes through 22 after excluding the R17 holds; R22 used odd delays.
Keep all 32 starts, even if there is no opportunity. Do not extend the grid.

Use `same_base_passes.scout` through decision 2,400. Take at most the first
16-frame setup after the delay: both moving, Eight 5–20 route metres behind,
physical distance at most 22 m throughout, gap closing by at least 1 m. Do not
filter on projected lead, lateral position or anything after the cut. Freeze
all starts before scoring. Reproduce the unadapted continuation and verify
both karts' packets through the cut for every branch. From that same prefix,
run each frozen R17 visible adapter (seeds 161–163) with peers visible and
with the peer mask zeroed. Single continues to react to its own state.

## Read the paired endpoints

Use all 96 post-cut decisions, even after an interruption or contact. Check
`pass_interruptions.replay` against the original paired scores. Count:

- **Crossing** (`close`): absolute route gap ≤2 m and physical distance ≤8 m
  on the same decision at least once. This proximity test need not reverse rank.
- **Held lead** (`lead`): Eight ahead by ≥5 route metres on every decision
  81–96. This test does not require an observed crossing.
- **Clean pass**: both milestones, no new contact ticks and uninterrupted motion
  (both advance ≥0.32 route metres per decision with no rescue increments).
  For example, an interrupted driver that later satisfies both geometry tests
  gets two milestone hits but no clean pass.

For each milestone separately, require more visible-only than masked-only hits
**in each slot** across all seeds. Keep the original clean gate: more clean passes
and no more contact ticks per slot. Require both slots to have opportunities.
A milestone advantage cannot substitute for the clean gate or establish transfer.

## Reproduce offline

Use the private [R17 actors and adapters](peer-substitution.md), a prepared
Home workspace and a fresh output directory. Limit the run to one local JS
worker and 240 CPU seconds including the Python process.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_pass_milestones.py tests/test_same_base_passes.py tests/test_pass_interruptions.py
just pass-milestones --out runs/pass-milestones
```

Follow `summary.json` → `panel.json` → `plan.json` by SHA-256. Check that
`no_setup + setups = starts`, `pairs = 3 × setups` overall and per slot, and
that both, visible-only, masked-only and neither sum to `pairs` for each
endpoint. `interrupted_hits` are already included. The three seeds reuse each
history; they do not triple the number of independent approaches.

## Check a reproduction against R24

The reference run took 128.85 CPU seconds. Match the panel SHA-256
`90b156708ea5fe83382aedc5ded8c62c53b460632c1ca85cfb55d601220ad2fe`
and the counts below, not the elapsed time. Of 32 starts, 18 had no setup.
All 14 base controls reproduced; none passed cleanly. Each cell marked V/M
counts visible and masked branches over the **same** pairs.

| Slot | Setups / starts | Pairs | Crossing V/M | Held lead V/M | Clean V/M | Interrupted V/M | Contact ticks V/M |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8/16 | 24 | 9/9 | 2/2 | 0/0 | 19/19 | 2/2 |
| 1 | 6/16 | 18 | 3/3 | 0/1 | 0/1 | 14/13 | 1/1 |
| All | 14/32 | 42 | 12/12 | 2/3 | 0/1 | 33/32 | 3/3 |

Check the paired counts, not just the totals. Exactly the same 12 pairs
crossed in both modes; neither crossed in the other 30. Interrupted attempts
accounted for 8 visible and 7 masked crossings. Both shared leads came from
one slot 0 history (−14, seeds 161 and 162), interrupted in both modes.
At slot 1, −22, seed 162, both crossed but only masked held the lead and
passed cleanly. Visible fell below the progress threshold on step 75.

Neither milestone nor the clean gate supports a visibility advantage here.
The single discordant lead is not evidence for preferring masking. Keep the
clean endpoint and require new histories before revisiting this comparison;
these repeats against one training rival cannot establish transfer.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
