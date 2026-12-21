# R95: Should the driver steer right at first contact?

[Recovery](../learn/recovery.md) · [R88 controls](steering-retention.md) · [Delayed steering](steering-abstention.md)

## Frozen protocol

Can local clearance suppress harmful steering without waiting for another wall flag?
Freeze this rule before reading any new observations. Use all 51 paired R88 starts,
with unchanged seeds, driver, split and stock JS physics (`6c631c8`). Bind the
controls to R88 SHA-256 `d1d8400a187fdd3ca93ed959a13c46bca6d03a22860282a87d5c754c2907e726`.

1. Replay the common action tape up to the **first pre-action** `wall_contact`.
   Verify the prefix and decision against R88. A mismatch invalidates the run;
   it is not a reason to exclude a start.
2. At that observation only, sum the distances at +12°, +25° and +40° (right),
   and separately at −12°, −25° and −40° (left). Each ray with a nonzero drop
   contributes zero. Do not normalize by the number of remaining rays.
3. Choose the verified eight-decision **Right** branch immediately if and only if
   the right sum strictly exceeds the left. Otherwise choose **Live**, including
   ties. Never trigger again. Keep all 12 no-contact starts as Live.
4. Score the selected R88 branch, including misses and no-ops. Require **48/48**
   strict finishes on the clean controls **and 3/3** original conversions.
   One lost finish or conversion stops this rule. No retuning or retraining.

Use frozen R28 width-256 Students 281–283, practice kart 0, official starts and
reset 999. The 48 controls cover the same 16 development directions as R88;
the three conversions are on `village_R14`. Strict means finished without a
rescue. A conversion also requires a direct edit and a return to live control
after the eight decisions (256 ms). Only steering changes during the pulse.

Budget: one local pass, 120 CPU seconds including children, one JS worker at a
time and one Torch thread. Reuse verified outcomes, not new full races. No new
seeds, roads or held-out evaluation. This is a paired branch-selection
diagnostic, not an independent replication or a new driver.

## Archive acceptance

**Stop: 46/48 strict finishes and 2/3 conversions.** Keep Live as the default.
The selector avoided the R88 loss on `china_R02` for Student 282. It still chose
Right on `beach_R04` (283) and `china_R02_rvs` (281), both `noProgress`.
More clearance on the right did not guarantee a safe pulse. Conversely, on
`village_R14` Student 283 had zero right clearance after masking drops. The rule
chose Live (`stuck`) instead of the verified conversion. Students 281 and 282
kept their conversions. Do not fit another threshold to these starts.

Across all 51 starts, 12 never made contact and 20 abstained at contact. Of
19 Right selections, 4 made no direct edit and 15 changed steering. Verify
39 stock prefixes (50,603 decisions) against the R88 tapes and wall flags.
The run used 49.68 CPU seconds and 33.13 elapsed seconds. The archive test
checks the original digests below; fresh runs include new timings.

- Plan SHA-256: `ef5cd81a27d6360de8054420b9574d25e477485074972feab4c24d759be02c1b`
- Summary SHA-256: `bf40126cbcc2dc6ba2dbeb789e74f8dc9c27f63ef4eacfdaeacd8d3f20ac86a0`

## Reproduce

Requires the private R88 archive, R28 checkpoints and prepared stock JS
workspace. Use a fresh output directory. The archive test reads the original
`first-contact-abstention-r95` directory when available.

```bash
just test tests/test_first_contact_abstention.py
just first-contact-abstention --out runs/first-contact-abstention-local
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
