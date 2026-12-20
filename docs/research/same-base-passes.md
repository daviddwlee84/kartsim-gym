# Peer visibility when the base driver owns the approach

[Unadapted handoff](handoff-control.md) · [Expert approaches](peer-substitution.md) · [Research queue](research-queue.md)

**Visible converted 5/69 and masked 3/69 on the training rival.** The two
extra conversions were on different histories. The other three successes
were shared; 64 pairs failed in both modes. This is a training calibration,
not a claim about independent opponents or a learned team strategy.

## Freeze the approaches before scoring

Keep the R17 Eight 142 base, Single 141 training rival, and visible adapters
161–163. On Village R01 use JS at `6c631c8`, seed 999, practice karts, contact
and drafting enabled. Run both slots with the 32 odd signed delays from −31
through +31. Negative holds the rival neutral, positive holds the focal kart.
No delay repeats the R17 training grid. No updates or new model selection.

Use the first 16-frame closing setup after the delay, through decision 2,400.
Both must be moving, 5–20 route metres apart with Eight behind, within 22
physical metres and closing by at least one route metre. Unlike the Expert
screen, projected lead and lateral offset are descriptive only. Freeze one
prefix at most per history before scoring. Reproduce the base's 96-step
continuation, then compare the same adapter with peer inputs visible and
masked from each exact prefix. Keep all interrupted windows as failures.

## Results

| Slot | Setups / starts | Base clean | Visible / masked clean | Contact ticks V / M | Interrupted V / M |
|---|---:|---:|---:|---:|---:|
| 0 | 9/32 | 0/9 | 2/27 vs 1/27 | 10 / 21 | 11 / 10 |
| 1 | 14/32 | 0/14 | 3/42 vs 2/42 | 5 / 5 | 23 / 21 |

There were **23 histories**, not 69 independent opportunities. Of 64 starts,
41 did not trigger. Four visible successes came from seed 162 and one from
163; 161 had none. Visible gained one pass in each slot without more total
contact ticks per slot, but had three more interruptions overall. Only two
selected histories met the narrower projection and lateral bounds. Changing
both the approach generator and screen prevents a causal comparison to the
Expert panel. The [transfer test](same-base-transfer.md) keeps this rule and the weights fixed.

## Reproduce offline

Use the same private [adapter and actor inputs](peer-substitution.md), plus a
prepared Home workspace. No evaluation layouts or reserved roads are needed.
The single-worker run took 135.2 CPU seconds against a 240-second allowance.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_same_base_passes.py tests/test_peer_substitution.py
just same-base-passes --out runs/same-base-local
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
