# Checking the pass-gap rule on frozen approaches

[Pre-cut geometry](pass-geometry.md) · [Same-base panel](same-base-passes.md) · [Interruption labels](pass-interruptions.md)

Use `just pass-gap` to check whether the gap at the first closing setup predicts
which approaches produce a clean pass. The important distinction is between
**projecting a lead before acting** and **observing a crossing and holding a
lead after acting**. Never select a later cut to make the prediction fit.

## Reproduce the offline comparison

Keep the original R22 `runs/r22-same-base` plan, panel and summary and R23
`runs/pass-interruptions` plan and summary. The script pins both summaries by
SHA-256, follows their hashes back to the plans and panel, and checks the common
track, simulator, actors, adapter seeds and horizon. Use a new output directory.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_pass_gap.py tests/test_pass_geometry.py tests/test_pass_interruptions.py tests/test_same_base_passes.py
just pass-gap --out runs/pass-gap
```

This reads saved JSON only. It needs no simulator, checkpoints, training,
search, threshold fitting, evaluation rivals or reserved layouts. The source
runs used JS `6c631c8`, `village_R01`, practice karts, collisions and slipstream,
reset seed 999, Eight 142 against training rival Single 141. Of 64 starts, 41
had no closing setup. Check that `summary.json` contains the other 23 distinct
prefixes (9 in slot 0 and 14 in slot 1), each with one base control and three
visible/masked pairs for adapter seeds 161–163. **69 pairs are not 69 histories.**

## Read the prediction and outcome fields

- `prediction` uses the R22 setup alone. Add 81 times the mean change in signed
  route gap over the preceding 15 intervals to the gap at the cut. Require at
  least +5 m at step 81 and absolute peer right at most 8 m. This is a screen,
  not a requirement for scoring. Keep even the histories that fail it.
- `base` and `pairs` preserve the R23 labels and the R22 scores. Over the next
  96 steps, an interruption takes precedence. Otherwise check for a crossing
  (absolute route gap ≤2 m and physical distance ≤8 m), then a lead of ≥5 m on
  **every** step 81–96, then zero new contact ticks. `no_lead` does not imply
  the driver ever led. `contact` means contact alone prevented a pass;
  `contact_ticks` includes ticks during other failures too.
- `by_prediction` and `overall` count windows and unique prefixes separately.
  Each `visible_masked` key gives the two reasons for the **same** seed and
  prefix. A prefix can appear in multiple cells across seeds. Use
  `any_adapter_clean_histories` for the union, not the sum across modes.

## Cross-check the frozen example

All 23 prefixes meet the lateral bound. Only two meet the projection bound,
both in slot 1. Their two base controls and 11 of 12 adapter windows were
interrupted; the remaining masked window missed the crossing. Both passing
modes have counterexamples to the screen: all five visible and three masked
clean windows came from the other 21 prefixes, spanning just **four** distinct
histories (four visible, three masked). For instance, slot 0 at delay −29
projected −4.88 m but seed 162 passed with peers visible.

To distinguish crossing from lead failures, check all 69 pairs first: 30 had
two interruptions, four only visible interrupted, one only masked interrupted.
Of the 34 mutually uninterrupted pairs (16 histories), 30 failed in both modes
(14 histories). In 16 pairs both missed the crossing (9 histories); in 12 both
crossed but missed the held lead (8 histories). One split those failures and
one failed on contact alone in both modes. Three pairs passed in both modes;
one visible pass was paired with a missed lead.

Do not use the projection to discard attempts on this panel. Missing a crossing
is not proof of insufficient closing speed, and the lateral bound has no negative
examples here. Motion is a post-action outcome. These repeated approaches to one
training rival cannot establish a causal visibility effect or transfer. A new
check would need distinct training histories with uninterrupted opportunities
on both sides of the unchanged rule.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
