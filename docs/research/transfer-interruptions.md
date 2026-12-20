# R32: Which driver registered the first interruption?

[Transfer gate](same-base-transfer.md) · [R31 replay](transfer-lead.md) · [Training-rival flags](pass-interruptions.md)

## Offline recount contract

`just transfer-interruptions` reads this registration. The pair counts follow
R31's table order: slots 0 and 1 for Eight 141, Single 143 and Eight 143.

```json
{
  "r31_sha256": "e4813b98438f2fd266bce5743c3e8c2a44c1c8c3cc904de6da1daa4a19c6b68a",
  "cell_pairs": [36, 27, 27, 39, 36, 15],
  "pairs": 180, "budget_cpu_s": 50,
  "first_hold_step": 81
}
```

Require the recorded R31 summary, plan and replay hashes, the original R22
inputs, all controls and paired scores, and exact agreement on every R31
cell, pooled count and gate before counting drivers. No new simulation,
training, layouts, split or upstream query. The Home archive (`village_R01`,
KartSim `6c631c8ca1c8`, reset 999) pairs each Eight 142 adapter (seeds
161–163, trained against Single 141) with itself under a zeroed peer mask.

Count the first flagged step of each 96-step branch once: ego only, rival
only, both on that step (tie), or uninterrupted. A flag means less than
0.32 m of route progress in one step or a change in the rescue counter.
Two flags for one driver are not a tie. Later flags cannot change the first.
For each mode separately, also count branches with a lead of at least 5 m
throughout steps 81–96. Separate first flags before that interval from those
within it. Never require the other mode to have held a lead.

A clean pass still requires a crossing, a held lead, uninterrupted motion
and zero new contact ticks. Visible must beat Masked on clean passes with
no more contact ticks in **every** rival/slot cell.

## Recount regression fixture

All six cells matched R31. Of 192 starts, 132 had no setup. The other 60
supplied 180 pairs, not 180 independent approaches. Each entry below is
Visible / Masked. The four driver columns partition each mode's branches.

| Rival | Slot | Pairs | Ego first | Rival first | Tie | Uninterrupted |
|---|---:|---:|---:|---:|---:|---:|
| eight-141 | 0 | 36 | 6 / 7 | 6 / 6 | 0 / 0 | 24 / 23 |
| eight-141 | 1 | 27 | 4 / 5 | 23 / 22 | 0 / 0 | 0 / 0 |
| single-143 | 0 | 27 | 10 / 10 | 11 / 11 | 0 / 0 | 6 / 6 |
| single-143 | 1 | 39 | 12 / 11 | 17 / 19 | 1 / 0 | 9 / 9 |
| eight-143 | 0 | 36 | 12 / 12 | 3 / 3 | 0 / 0 | 21 / 21 |
| eight-143 | 1 | 15 | 2 / 3 | 9 / 9 | 0 / 0 | 4 / 3 |
| Total | – | 180 | 46 / 48 | 69 / 70 | 1 / 0 | 64 / 62 |

Rival-only flags came first in 69/116 Visible and 70/118 Masked interruptions,
but Eight 143 in slot 0 reversed that pattern (12 ego vs 3 rival in each
mode). The category matched in 175 pairs: 45 ego, 68 rival, 62 uninterrupted.
Only two pairs changed interruption status, both uninterrupted in Visible
and ego-first in Masked. No branch recorded a rescue.

**Held leads:** Of 9 Visible and 8 Masked leads, six in each mode had a
first interruption: four rival, two ego, no ties. All six per mode came
**before** step 81. None first occurred during the required hold, versus
6 / 7 first interruptions in steps 81–96 across the full panel. A first flag
does not tell us whether another flag occurred during the hold. Contact
ruled out two of the three uninterrupted Visible leads and both uninterrupted
Masked leads, leaving **1 / 0 clean passes**. The extra Visible contact tick
in Eight 143 slot 0 still vetoes
that gain. **No cell passed; keep the transfer decision negative.**

Low route progress identifies a threshold crossing, not who caused a
slowdown, whether contact preceded it, or whether anyone yielded. Held leads
are selected after the policies act. Do not infer that masking caused the
difference or relax the motion rule. Distinguishing causes would require
step-aligned evidence beyond these first flags and window totals.

## Reproduce offline

Requires the exact local `runs/transfer-lead` and nested `runs/r22-same-transfer`
archives. No checkpoints or running simulator are needed. The script checks
R31's `registration`, `inputs` and `analyze` before applying
`pass_interruptions.breakdown`. The local test checks the table above.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
export KARTSIM_GYM_MLFLOW=0 PYTHONDONTWRITEBYTECODE=1 UV_NO_CACHE=1
/usr/bin/time -p just transfer-interruptions
just test tests/test_transfer_interruptions.py tests/test_transfer_lead.py -p no:cacheprovider -ra
```

Use a fresh output directory (`--out runs/transfer-interruptions-repeat` for
a repeat). The script measured 1.26 CPU seconds; the full recipe used 1.67
CPU seconds (1.31 user, 0.36 system) and 2.59 s elapsed. R32 `summary.json`
SHA256: `b1fdb34857a25847ff7e5b794b48bdc138e39e46840790c84e33f4351a2a69ae`.
Timing is recorded, so a repeat can have a different summary digest.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
