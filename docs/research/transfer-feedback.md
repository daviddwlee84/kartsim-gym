# Does live feedback help after an input hold on transfer roads?

[Width transfer](width-transfer.md) · [Source imitation](source-width.md) · [Recovery](../learn/recovery.md)

## R34 protocol

Use `w256-281`, the first [R29](width-transfer.md) baseline in registration
order, not a performance selection. This is the final [R28](source-width.md)
student trained from scratch on six demonstration sources, not a specialist
adapted here. Check the teacher inputs, all 16 training exclusions, student
registration, checkpoint and R29 fold selection again. Use both directions
from each of the five folds, including original nonfinishers. These are
model-held-out **development** directions already exposed to researchers.
No training, tuning, new layouts or reserved data.

Freeze the ten direction hashes, actor, protocol and code before driving.
Reproduce all ten unmodified greedy starts first. Require R29 outcome,
decisions, time and rescue counters including event ticks, plus exact action
file bytes for finishes. R29 has no command tapes for nonfinishers; use the
newly reproduced commands on those roads. Run one JS worker at a time, one
Torch thread, stock practice kart 0, official starts, reset seed 999, two
physics ticks per decision, local pin `6c631c8`. Stop without a partial score
if validation fails or the 320 CPU-second budget including children runs out.

For each donor with a tail, send its actual decisions 0–399, then repeat
input 399 at **400–407** (zero-based, nominally 256 ms). At 408 either
recompute greedy actions from live observations or resume the original tape
at index 408 without shifting, padding or a policy tail. Match applied
commands, observation bytes, progress and rescue history up to the hold
against the donor and through release between arms. Record how many inputs
actually changed. Keep short starts and unchanged holds in the panel, not
as losses. Measure actual rescue increments even at tape exhaustion. Replay
every finish on stock JS and require identical commands, outcome, progress
and race time.

On changed pairs reaching release, count **strict** finishes (finished with
zero rescues) by the same decision limit in both arms: that direction's
unmodified donor length, inclusive. Report live-only, tape-only and shared
finishes. A nonterminal tape at its end is censored, not a terminal failure.
Separately count eventual strict live finishes to normal episode termination;
extra time is not a matched advantage. No single hold establishes general
recovery ability.

## Reproduce offline

Use the [R29 inputs](width-transfer.md#reproduce-offline), the prepared local
JS workspace and `runs/width-transfer-r29-retry` with its counters and tapes.
The runner requires a new output directory. No remote revision check is made.

```bash
export TMPDIR=$PWD/runs/r22-tmp UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_transfer_feedback.py tests/test_width_transfer.py
just transfer-feedback --out runs/transfer-feedback-r34
```

## Results

**Live feedback finished without rescue on 2 of 6 changed directions by
the donor horizon, versus 0 of 6 for the original commands.** Both wins were
on roads the unmodified driver already finished. There were no tape-only or
shared strict finishes on changed pairs. Extra time added no live finishes
(2/6 eventual). All six frozen tails reached a terminal outcome before their
tapes ran out; there were zero censored tapes.

All ten original starts matched R29, including six byte-identical finish
tapes. Nine reached release. In three, the donor was already holding the
same input: both branches reproduced the original race. The six changed
pairs all diverged in their commands within four decisions of release.

Cells show terminal outcome and **decision count**, not elapsed seconds.
`Finish` means zero rescues. All other outcomes also had zero rescues unless
marked with a count in parentheses. Δ counts changed inputs out of eight;
first difference is the zero-based index of the first unequal tail commands.

| Direction | Original / horizon | Δ | First difference | Live | Frozen |
|---|---|---:|---:|---|---|
| `beach_R03` | Finish 3973 | 4 | 409 | Finish 3861 | `noProgress` 1200 |
| `park_R01` | Finish 4084 | 5 | 408 | Finish 4072 | `noProgress` 900 |
| `china_R13` | `stuck` 390 | — | — | Too short | Too short |
| `wkc_R06` | Finish 5239 | 0 | — | Finish 5239 | Finish 5239 |
| `china_R02_rvs` | Finish 6336 | 1 | 411 | `noProgress` 2051 | `noProgress` 1200 |
| `desert_R04` | Finish 4880 | 0 | — | Finish 4880 | Finish 4880 |
| `mine_R02` | Finish 4607 | 4 | 408 | `noProgress` 588 | `noProgress` 589 |
| `mine_R06` | `fell` 1687 (3) | 0 | — | `fell` 1687 (3) | `fell` 1687 (3) |
| `moonhill_R04` | `noProgress` 4741 | 6 | 408 | `noProgress` 1333 | `noProgress` 2044 |
| `forest_R03` | `noProgress` 877 (2) | 6 | 409 | `noProgress` 885 (2) | `stuck` 526 |

Including unchanged holds, the nine released pairs had 4 live and 2 frozen
strict finishes by the common horizon. The additional two on each side are
controls, not recoveries. On `forest_R03`, live ran eight decisions past the
donor horizon but still stopped with two rescues.

### What changed the decision?

Keep live feedback for this comparison. On `beach_R03` and `park_R01` it
finished in 123.536 and 130.304 s while the matched frozen commands stopped
making progress. But it retained only **2 of 4** original strict finishes
among changed holds: changing even one input on `china_R02_rvs` preceded a
loss, and both arms stopped early on `mine_R02`. Neither changed original
nonfinisher became a finish. The two wins are in the same fold. One student,
one reset, one offset and one duration cannot establish reliability across
seeds, disturbances or new roads. Before broadening the claim, repeat the
same comparison with the remaining registered baseline seeds and report
losses as well as gains.

### Verification and cost

The 28 measured starts took 79,675 decisions. All 12 finishes replayed on
stock JS (57,290 more decisions). The counter probe also logs a nonterminal
last tape step if reached; it never adds a command. The runner recorded
143.33 CPU seconds including children and 149.43 s elapsed from entry to
summary. External timing of the entire recipe was 143.75 CPU seconds
(129.68 user + 14.07 system) and 152.26 s wall time, below the 320 CPU-second
cap. The targeted R29/R34 tests passed before and after evaluation.
The plan records the script as run, before a line wrap of the result
dictionary comprehension in `summarize`. No scoring logic changed.

| SHA-256 | Digest |
|---|---|
| R29 summary | `85d8ff7583492c556b7cbc9d3efdb4fac35795482f3ba2156bb3916de7d1064e` |
| R28 actor | `78accd3e1e0eba67294c92815586b90bc1cd5af6c367488bc512baffb2b82c95` |
| R34 plan | `8ad39708580f4606994a7ad135ca122ed3a16faa0edd0f1a471acb61396524f9` |
| R34 summary | `35284743d04ca0d46391e4095d02817282f540cb4c5640ddf28adace82fc588b` |

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
