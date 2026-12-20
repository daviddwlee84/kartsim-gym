# R30: Does one approach explain the transfer contact difference?

**No.** On the [R22 transfer panel](same-base-transfer.md), Visible saved one
contact tick on each of four approaches and added one on each of two others.
The two-tick net saving survives omission of any one prefix. It does **not**
establish safer passing: no rival/slot cell passed the original gate, and the
only cell with a clean gain also had an extra contact tick.

## What was compared

This is an offline recount, not another replication. Keep the Eight 142 base
(`21dde271e45151718b3c724c92588902dd96af9e43d3aef69116246b1b4145d7`)
and the R17 adapters trained against Single 141. For each seed (161–163),
compare the same weights with live peer inputs and with the peer mask zeroed.
The three transfer rivals were excluded from adapter training but had appeared
in development. No new road, split, checkpoint or simulator version was used.

R22 used Village R01, JS `6c631c8`, reset 999, collisions and drafting on,
with 32 odd delays from −31 to +31 per rival and slot. The first post-delay
closing setup by decision 2,400 yielded 60 distinct packet prefixes from 192
starts. The other 132 starts had no setup and therefore no paired outcome.
Keep all 180 pairs, including interruptions, over the full 96 post-cut steps.
Three adapter seeds on one prefix are not three independent approaches.

The **only gate** is `same_base_transfer.transfer_pass`: in every nonempty
rival/slot cell Visible needs strictly more clean passes and no more contact
ticks than Masked, and an empty cell fails. A clean pass requires a close
crossing, a held lead, no interruption and no new contact. Use the recorded
clean outcome. **Held lead alone is unmeasured**: the transfer branches store
status, clean outcome, contact ticks and step count, not the route gaps or
lead flag for steps 81–96. A failed pass does not imply a lost lead. The
[instrumented training panel](pass-spacing.md) cannot fill this gap.

## All pairs, before omissions

Entries are Visible / Masked. Any contact counts branches with at least one
new contact tick, divided by all pairs in the row. Ticks measure accumulated
contact, not separate collisions. Interruptions use the archived motion status.

| Rival | Slot | Pairs | Contact ticks | Any contact | Interrupted | Clean |
|---|---:|---:|---:|---:|---:|---:|
| Eight 141 | 0 | 36 | 6 / 7 | 6 / 7 | 12 / 13 | 0 / 0 |
| Eight 141 | 1 | 27 | 18 / 18 | 5 / 5 | 27 / 27 | 0 / 0 |
| Single 143 | 0 | 27 | 7 / 7 | 6 / 6 | 21 / 21 | 0 / 0 |
| Single 143 | 1 | 39 | 5 / 5 | 5 / 5 | 30 / 30 | 0 / 0 |
| Eight 143 | 0 | 36 | 7 / 6 | 7 / 6 | 15 / 15 | 1 / 0 |
| Eight 143 | 1 | 15 | 20 / 22 | 8 / 10 | 11 / 12 | 0 / 0 |
| Total | | 180 | 63 / 65 | 37 / 39 | 116 / 118 | 1 / 0 |

Any-contact rates were **20.56% vs 21.67%** (−1.11 percentage points).
In 35 pairs both arms had contact, with identical counts totaling 61 ticks
per arm. Neither arm had contact in 139 pairs. These 174 ties leave exactly
six unequal pairs, all on different prefixes:

| Rival | Slot | Delay | Seed | Visible ticks | Masked ticks |
|---|---:|---:|---:|---:|---:|
| Eight 141 | 0 | −25 | 162 | 0 | 1 |
| Eight 141 | 0 | −21 | 162 | 1 | 0 |
| Eight 141 | 0 | −15 | 162 | 0 | 1 |
| Eight 143 | 0 | +9 | 162 | 1 | 0 |
| Eight 143 | 1 | −13 | 162 | 0 | 1 |
| Eight 143 | 1 | −5 | 161 | 0 | 1 |

Both arms were interrupted in 116 pairs, Masked only in two, Visible only
in none and neither in 62. The two Masked-only interruptions were seed 162
at Eight 141 slot 0 delay −21 and Eight 143 slot 1 delay −1. The sole clean
pass (Visible, seed 161, Eight 143 slot 0 delay −13) had zero contact in
both arms. The extra tick in that cell came from a different approach.

## Leave one distinct prefix out

For each packet SHA256, omit every matching row together and recompute all
six cells and the pooled comparison. Each of the 60 diagnostics retains 177
pairs. None replaces the primary totals. Differences are Visible minus Masked.

| Difference | −3 | −2 | −1 | 0 | +1 |
|---|---:|---:|---:|---:|---:|
| Contact ticks | 2 | 54 | 4 | 0 | 0 |
| Branches with contact | 2 | 54 | 4 | 0 | 0 |
| Interruptions | 0 | 58 | 2 | 0 | 0 |
| Clean passes | 0 | 0 | 0 | 1 | 59 |

The contact-rate difference ranges from −3/177 to −1/177 (−1.69 to −0.56
percentage points). The transfer gate failed in all 60 omissions. Unlike the
[training-rival result](pass-spacing.md), no long contact explains the net
change. But five of six tick differences came from seed 162, and the omissions
share almost all their data. They are sensitivity checks, not confidence
intervals or evidence of general safety. Keep the negative transfer decision.
A separate instrumented replay would be needed to measure held lead directly.

## Reproduce offline

Use the exact local `runs/r22-same-transfer` archive. The script checks its
summary SHA256 `f490435e6db2abf7034290d7982de31620cae4e8ac2c8c6cdf38c28706e8fee5`
and recounts the linked plans, controls, panels and seed grids. It does not
query upstream, simulate or train. Use a fresh output directory (`--out` to
change it) and an existing local temporary directory.

```bash
export TMPDIR=$PWD/runs/r22-tmp UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just peer-contact-tail
just test tests/test_peer_contact_tail.py tests/test_same_base_transfer.py tests/test_pass_spacing.py -p no:cacheprovider
```

`runs/peer-contact-tail/summary.json` binds the plan and full `pairs.json`
ledger by SHA256. `primary` contains the full panel; `leave_one_out` records
each omitted digest, denominator, cell and pooled result. This run's summary
SHA256 was `3a264d189bd524963dab331fd19ce36796129322acf59578cee9219d41593134`.
Timing is included, so compare the counts rather than expecting identical
output hashes. The script recorded 1.30 CPU seconds before summary output.
The complete recipe used 1.74 CPU seconds (4.22 s elapsed); the 19 passing
targeted tests used another 2.48 CPU seconds including startup. Local budget:
90 CPU seconds. No new simulation or training cost.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
