# Does turning right after first contact preserve clean finishes?

[Recovery](../learn/recovery.md) · [First-contact steering](wall-steering.md) · [Student census](student-development-coverage.md)

**Right retained 45 of 48 clean starts.** It reproduced all three original
`village_R14` conversions, but each seed lost one previously clean finish.
Keep the original policy as the default. The three conversions do not turn
three different losses into a retention pass.

## Keep the successful roads in the test

R88 freezes the [R87](wall-steering.md) rule. At the first pre-action
`wall_contact`, set only steering to Right for eight decisions (256 ms),
then return full control. Compare with uninterrupted Live driving. The
other four heads remain live on the current observation. No track ID,
timestamp, route progress or future information enters the trigger.

Use frozen R28 width-256 Students 281–283, JS `6c631c8`, practice kart 0,
official starts and reset 999. No new training. Take every [R68](student-development-coverage.md)
development direction where all three Students finished without rescue.
That gives 16 directions and 48 paired starts. Require every one to remain
rescue-free. Separately require all three `village_R14` conversions to match
R87's contact, direct edits, commands, progress and terminal records. They
cannot offset any loss. This is a regression test, not a sealed evaluation.

Verify both arms by stock replay, including failures. Compare the first
contact with the Live observation sequence. Keep a miss (no wall flag)
separate from a no-op (flag but no direct steering change); in both cases
require the entire tape and result to match Live. Time differences are
Right minus Live on pairs where both finish strictly, including ties.

## What changed?

| Seed | Retained | Changed | Miss | No-op | Direct edits | Faster / slower | Lost finish |
|---|---:|---:|---:|---:|---:|---:|---|
| 281 | 15/16 | 10 | 2 | 4 | 77 | 5 / 4 | `china_R02_rvs` |
| 282 | 15/16 | 9 | 5 | 2 | 64 | 4 / 4 | `china_R02` |
| 283 | 15/16 | 7 | 5 | 4 | 46 | 3 / 3 | `beach_R04` |
| All | 45/48 | 26 | 12 | 10 | 187 | 12 / 11 | 3 |

All three regressions ended in `noProgress` without a rescue. On `beach_R04`,
seed 283 changed just one command during the pulse starting at decision 1,929.
On `china_R02` and its reverse, the corresponding pulses began at 354 and
713 and changed seven and eight commands. The three losses span two layout
proxies. No triggered branch ended before handoff.

On the 45 retained starts, 22 matched Live exactly and the median difference
was zero. Restricting to the 23 changed runs that still finished gives a
median of −96 ms, ranging from −4.512 s to +4.256 s. This subset excludes
all three failures and is not evidence of an overall speed improvement.

## Paired finish times

Seconds, Live / Right. M means no trigger, N means a trigger with no edit.
DNF denotes `noProgress` here. Every finish below was rescue-free.

| Direction | Student 281 | Student 282 | Student 283 |
|---|---:|---:|---:|
| `beach_R03` | 127.136 / 126.128 | 126.304 / 127.328 | 125.552 / 127.440 |
| `beach_R04` | 64.416 / 64.416 (M) | 68.208 / 68.208 (M) | 68.560 / DNF |
| `china_R02` | 210.176 / 208.368 | 202.736 / DNF | 201.488 / 201.552 |
| `china_R02_rvs` | 202.736 / DNF | 204.768 / 208.416 | 205.344 / 205.344 (N) |
| `desert_R04` | 156.160 / 156.160 (N) | 160.960 / 160.688 | 161.616 / 157.104 |
| `fairy_R03` | 183.920 / 183.200 | 182.048 / 182.048 (N) | 182.688 / 182.688 (N) |
| `forest_R07` | 156.720 / 156.368 | 155.856 / 155.856 (N) | 156.224 / 155.520 |
| `park_R01` | 130.688 / 130.688 (N) | 129.248 / 128.368 | 132.272 / 130.816 |
| `village_I02` | 139.360 / 140.672 | 138.464 / 138.464 (M) | 136.112 / 136.112 (M) |
| `village_R02` | 183.216 / 185.776 | 184.944 / 185.936 | 184.752 / 185.264 |
| `village_R10` | 138.656 / 139.344 | 139.216 / 139.120 | 138.000 / 138.000 (M) |
| `wkc_R01` | 172.560 / 176.816 | 173.408 / 174.352 | 174.960 / 174.960 (N) |
| `wkc_R03` | 167.744 / 167.744 (N) | 163.472 / 159.936 | 169.200 / 169.200 (N) |
| `wkc_R06` | 167.632 / 166.464 | 160.576 / 160.576 (M) | 161.888 / 161.888 (M) |
| `wkc_R07` | 163.808 / 163.808 (N) | 159.568 / 159.568 (M) | 160.000 / 160.000 (M) |
| `wkc_R12` | 137.984 / 137.984 (M) | 128.400 / 128.400 (M) | 131.008 / 131.008 (M) |

Separately, the three Live failures on `village_R14` again converted to
201.920, 205.392 and 205.824 s respectively. A future selector should test
when to leave the command alone, not just which direction to steer.

All 102 races matched stock replay over 491,349 decisions. Cost: 499.04 CPU
seconds including children (820 s limit), 1,179.50 s elapsed. Summary SHA256:
`d1d8400a187fdd3ca93ed959a13c46bca6d03a22860282a87d5c754c2907e726`.

## How sensitive is the time comparison?

In this post hoc comparison, a strict finish beats a failure. When both
finish strictly, the faster time wins. Right had **12 wins, 22 ties and 14
losses** across the 48 pairs. All ties had identical commands and results:
12 misses and 10 no-ops. The 26 changed pairs therefore had **12 wins, no
ties and 14 losses**: 11 slower finishes and three `noProgress` failures.

Only the 23 changed pairs with two strict finishes contribute times. Their
median Right minus Live was **−96 ms**, yet the differences summed to
**+1,376 ms**. The three failures count as losses and have no finish times.

| Student seed | Wins / ties / losses (all 16) | Timed pairs | Sum (ms) |
|---|---:|---:|---:|
| 281 | 5 / 6 / 5 | 9 | +3,760 |
| 282 | 4 / 7 / 5 | 8 | +1,824 |
| 283 | 3 / 9 / 4 | 6 | −4,208 |

No direction had three wins. The sum turned negative when we omitted any
one of `beach_R03`, `china_R02_rvs`, `village_R02` or `wkc_R01` across all
seeds. It stayed positive for the other 12 omissions. The panel includes
only directions where all three drivers finished strictly under Live.
The time comparison further selects on the outcome after intervention. It
cannot establish a general speed benefit or change the failed retention test.

## Reproduce offline

Requires the private R68 and R87 inputs and prepared development workspace.
Use one Torch thread, one JS worker at a time and a fresh output directory.

```bash
just steering-retention --out runs/steering-retention-local
just test tests/test_steering_retention.py tests/test_wall_steering.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
