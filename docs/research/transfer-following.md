# R34: Does opponent input increase contact-free following?

[R33 recorded decisions](transfer-motion-timing.md) · [R32 interruptions](transfer-interruptions.md) · [Original transfer gate](same-base-transfer.md)

## Frozen comparison

`just transfer-following` freezes this registration before reading the archive.
The digest identifies the private R33 summary, which binds its plan and samples.

```json
{
  "r33_sha256": "884d34ee1f0f641b06eac4b488fd44459f2b720d332277f16fd26bc37d76e587",
  "pairs": 180, "cell_pairs": [36, 27, 27, 39, 36, 15],
  "horizon": 96, "exclude_cut": true, "consecutive": 16,
  "behind_route_m": [5, 20], "max_distance_m": 22,
  "window": "zero new contact ticks and no interruption over all 96 decisions",
  "gate": "strictly more following windows and no more contact ticks for Visible in every rival/slot cell",
  "budget_cpu_s": 50
}
```

Use only R33's recorded Home (`village_R01`) continuations. These are the R22
Eight 142 base and R17 adapters trained against Single 141 (seeds 161–163),
with odd start delays from −31 to +31, reset 999, JS `6c631c8ca1c8`, collisions
and slipstream on. Match rival, slot, prefix and adapter seed. **Visible** and
**Masked** use the same weights; Masked zeroes the peer mask, not the recorded
geometry. No new starts, training, simulator, remote checks or split changes.

At decisions 1–96 after the cut, require the rival to be 5–20 route metres
ahead of ego and at most 22 m away in 3D, inclusive, for at least 16 consecutive
decisions (512 ms). Count a window at most once. Use the cut only as a baseline.
A new contact tick, a rescue change or less than 0.32 m of progress by either
kart in **any** decision of the 3.072 s window disqualifies it, even outside
the streak. Keep such windows, ties and nontriggers in the denominator. Sum
contact ticks over all branches in each mode, not just qualifying windows.

Separately retain the original clean-pass gate: a crossing (absolute route gap
at most 2 m and distance at most 8 m), a lead of at least 5 route metres at
every decision 81–96, no interruption and no new contact. Require strictly more
clean passes for Visible without more contact ticks in every cell. Neither a
pooled gain nor a following result can replace this test.

## Results: neither gate passed

**Following improved without extra contact in 2 of 6 cells.** Visible qualified
in 48/180 windows and Masked in 46/180. Only four pairs differed: three
Visible-only and one Masked-only. The other 176 pairs tied, including 131
where neither qualified. Both Single 143 cells tied. Against Eight 143 in
slot 0, Visible had **one fewer** qualifying window and **one more** contact
tick. Do not advance on the pooled difference.

Of 192 original starts, 132 never produced a setup. All 60 shared prefixes
and their three seeds remained: 180 pairs, 360 windows and 34,560 post-cut
decisions. N is the denominator per mode. Paired columns partition N by
following outcome; V / M means Visible / Masked. Ticks include all windows.

| Rival slot | N | Following V / M | Both | V only | M only | Neither | Ticks V / M | Following gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| eight-141 0 | 36 | 18 / 16 | 16 | 2 | 0 | 18 | 6 / 7 | Pass |
| eight-141 1 | 27 | 0 / 0 | 0 | 0 | 0 | 27 | 18 / 18 | Fail |
| single-143 0 | 27 | 6 / 6 | 6 | 0 | 0 | 21 | 7 / 7 | Fail |
| single-143 1 | 39 | 7 / 7 | 7 | 0 | 0 | 32 | 5 / 5 | Fail |
| eight-143 0 | 36 | 15 / 16 | 15 | 0 | 1 | 20 | 7 / 6 | Fail |
| eight-143 1 | 15 | 2 / 1 | 1 | 1 | 0 | 13 | 20 / 22 | Pass |
| Total | 180 | 48 / 46 | 45 | 3 | 1 | 131 | 63 / 65 | Fail |

**Original clean-pass gate: 0 of 6 cells.** The sole clean pass (Visible,
Eight 143 slot 0) came in the cell with 7 versus 6 ticks. The other five
cells had no clean passes in either mode.

The streak column ignores interruptions and contact. Clear means the entire
window was uninterrupted and contact-free, regardless of spacing. Following
requires both. These columns overlap; all counts use N, not just clear windows.

| Rival slot | N | Streak V / M | Interrupted V / M | Clear V / M | Clean passes V / M | Clean gate |
|---|---:|---:|---:|---:|---:|---|
| eight-141 0 | 36 | 26 / 25 | 12 / 13 | 19 / 17 | 0 / 0 | Fail |
| eight-141 1 | 27 | 27 / 27 | 27 / 27 | 0 / 0 | 0 / 0 | Fail |
| single-143 0 | 27 | 20 / 20 | 21 / 21 | 6 / 6 | 0 / 0 | Fail |
| single-143 1 | 39 | 33 / 33 | 30 / 30 | 7 / 7 | 0 / 0 | Fail |
| eight-143 0 | 36 | 29 / 29 | 15 / 15 | 16 / 17 | 1 / 0 | Fail |
| eight-143 1 | 15 | 10 / 10 | 11 / 12 | 2 / 1 | 0 / 0 | Fail |
| Total | 180 | 145 / 144 | 116 / 118 | 50 / 48 | 1 / 0 | Fail |

Against Eight 141 in slot 1, **all 27 pairs** met the spacing criterion in
both modes, yet every window was interrupted. Conversely, only two clear
windows per mode lacked a streak. Spacing alone says little about uninterrupted
motion here. This is a geometric observation, not evidence of intent,
cooperation, drafting benefit or the cause of an interruption. The three
seeds share each approach, and the panel reuses earlier transfer histories;
these are not 180 independent starts or a fresh generalization test.

## Reproduce offline

Use the original private `runs/transfer-motion-timing` archive and its linked
`runs/transfer-interruptions`, `runs/transfer-lead` and `runs/r22-same-transfer`
archives. The R33 verifier rechecks nested plans, controls, seed grids and the
original gate, then checks clocks, float32 motion, contact increments, geometry
and timing totals before scoring following. A mismatch stops the recount.
No workspace or model inference is needed. Use a fresh `--out` directory for
a repeat. The local test also checks the tables against the verified samples.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
export KARTSIM_GYM_MLFLOW=0 PYTHONDONTWRITEBYTECODE=1 UV_NO_CACHE=1
/usr/bin/time -p just transfer-following
just test tests/test_transfer_following.py tests/test_transfer_motion_timing.py -p no:cacheprovider -ra
```

The recount recorded 1.58 CPU seconds against a 50 s cap. The full recipe
used 1.98 CPU seconds (1.63 user, 0.35 system), 2.60 s elapsed, with no new
simulation or training. Private summary SHA256:
`c54c60b46bdd2d7fd548fd30832abd8125507b8d99a5a434a60b75276ac3abd0`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
