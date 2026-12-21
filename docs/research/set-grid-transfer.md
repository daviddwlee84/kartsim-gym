# Does a stable opponent encoder race better in different grid sizes?

[Evaluation](../learn/evaluation.md) · [Four-seat pilot](set-opponents.md) · [Variable occupancy](grid-sweep.md)

The [original duel](set-opponents.md#frozen-head-to-head-evaluation) offered
only one rival. R79 tests the same two drivers with multiple live rivals.
It asks two separate questions: does reordering opponents change the chosen
command, and does the driver finish higher under normal race conditions?

## What changes between races?

Keep the pilot's frozen Home expert (`222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`)
and the two residual adapters trained with four karts. Flat reads the rows
in order. Set applies the same learned transform to each rival and sums
valid embeddings, with the count supplied separately. Both used training
seed 41, sampling seed 42 and eight 128-step rollouts. No new training or
checkpoint selection takes place here.

Rotate the focal kart through every starting slot in grids of three, five
and eight. For each slot, run Flat and Set separately. All other drivers
are live copies of the unchanged expert. Use `village_R01`, practice karts,
JS `6c631c8`, reset 999, collisions and slipstream on, catchup off. The grid
sizes differ from training; the road and rival are familiar.

That gives 16 paired starts, 32 races and 196 seat starts including rivals.
Seats in a race interact, so they are not independent trials. Replay each
race from its commands and compare every recorded frame, outcome and the
digest of the observation and telemetry stream. Retired seats must issue
neutral commands.

## Two tests

**Order.** At each active focal decision, query the same model twice more:
reverse only valid rivals, then reverse all seven rows including padding.
Move the masks with the rows. Compare each greedy five-head command to the
original. Only the original command drives the race. Set must change zero
commands under both reversals at all three sizes. These comparisons use the
same observation within a decision, not identical trajectories across models.

**Driving.** Rank equals one plus the number of strictly faster finishers.
Equal times share rank. A DNF ranks below any finish for the paired comparison;
two DNFs tie. For each grid size separately require more rank improvements
than regressions, no increase in total focal impact ticks or field pair-contact
ticks, and no loss of a rescue-free finish at any matched seat, including
rivals. Contact ticks measure sustained contact, not distinct crashes.

## Results: stable commands, no consistent rank gain

**Set passed the order test but failed the driving test at every size.**
Both focal drivers finished all 16 starts without rescue. Set placed higher
in five pairs, lower in nine and tied in two. Flat finished first four times
versus once for Set. None of these comparisons establishes tactical intent.

| Karts | Set higher / lower / tied | Focal impacts Flat / Set | Field contacts Flat / Set | Strict seats Flat / Set |
|---|---:|---:|---:|---:|
| 3 | 0 / 2 / 1 | 130 / 188 | 220 / 276 | 9 / 9 |
| 5 | 1 / 3 / 1 | 351 / 579 | 1,116 / 1,214 | 25 / 25 |
| 8 | 4 / 4 / 0 | 902 / 775 | 3,365 / 4,053 | 63 / 63 |

On the eight-kart grid Set had 127 fewer focal impacts but the field had
688 more pair-contact ticks. The equal strict totals also hide a swap. With
Flat in slot 6, rival 3 timed out; with Set it finished without rescue. With
Set in slot 3, rival 1 needed one rescue to finish; with Flat it finished
without rescue. Slots start at zero. Each arm retained 97/98 strict seat
starts overall, but Set did not retain every individual Flat success.

| Karts | Flat decisions | Flat valid / all changes | Set decisions | Set valid / all changes |
|---|---:|---:|---:|---:|
| 3 | 9,841 | 35 / 188 | 9,730 | 0 / 0 |
| 5 | 16,312 | 118 / 366 | 16,250 | 0 / 0 |
| 8 | 26,052 | 287 / 289 | 26,233 | 0 / 0 |

Set was stable on all 52,213 focal decisions, including 51,955 with at least
two active rivals. On Flat's 52,205 decisions, valid-only reversal changed
440 commands and full reversal changed 843. The two probes can change the
same decision; do not add the counts. Moving padding to the front is an
artificial stress test. The result is specific to these two reversals.

All 32 replays matched over 112,494 world decisions (218.08 CPU seconds,
232.02 s elapsed). Summary SHA256:
`ebd72a704d4bbd5e8a2d9c5130e5462fdea06b2ab7258818603cccdb21d586aa`.

**Next decision:** keep Set as an order-stable control, not a competitive
upgrade. Test more training seeds and distinct rival policies before claiming
an advantage. The adapters had different training trajectories, so rank
differences cannot be attributed solely to row order.

## Reproduce locally

Use the verified seed-41 pilot adapters, their original parent and the prepared
Home workspace. Choose a fresh directory. One Torch thread, one JS worker at
a time, 600 CPU seconds including children. The archive test reads the
original local study directory when present.

```bash
just set-grid-transfer --out runs/set-grid-transfer-local
just test tests/test_set_grid_transfer.py tests/test_pack_mixed_grid.py tests/test_set_opponents.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
