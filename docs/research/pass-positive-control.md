# Could a faster driver pass from the same closing windows?

[Training from closing gaps](challenge-training.md) · [Pace-matched grid](pace-grid.md) · [Research queue](research-queue.md)

**The frozen Home Expert made one clean pass in 11 starts, against just one
of the three rivals.** This shows one setup admits a clean conversion under
the existing rule. The per-rival positive control failed. It does not prove
the other ten windows are impossible, nor does it validate an opponent-aware
strategy: the Expert only observes its own 82 features.

## Matched intervention

Keep the [registered closing windows](pace-grid.md#diagnostic-matched-prefixes)
from the original blind Eight 142 driver. Verify the R15 plan and setup archive,
actor digests, simulator pin `6c631c8`, opponent list and both starting slots.
The original first-three cap retained 11 of 19 windows across six grids. Two
grids had none. Do not choose new starts or substitute a rival.

Replay each common two-kart history from JS reset seed 999 on Village R01,
with contact and drafting on. At the final frame of the 16-decision setup,
continue with the original solo actor or switch only the focal driver to the
same frozen Home Expert (SHA256 `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`).
Check both seats' packets at reset and through the prefix. The original
continuation must also reproduce its commands, packets and score. No training,
search, or per-window policy choice. Apply the [same 96-decision pass test](racecraft-probe.md#reading-the-counters)
and charge contacts from the fork onward. Keep interrupted windows as failures.

## Results

Each pair of numbers below is **original / Expert**. Count each history once,
not once per adapter seed. These are local interventions, not full-race wins.

| Rival | Windows | Clean passes | Interrupted | Pair-contact ticks |
|---|---:|---:|---:|---:|
| Eight 141 | 2 | 0 / 0 | 2 / 2 | 0 / 1 |
| Single 143 | 3 | 0 / 0 | 1 / 1 | 0 / 0 |
| Eight 143 | 6 | 0 / 1 | 1 / 4 | 2 / 18 |
| Total | 11 | 0 / 1 | 4 / 7 | 2 / 19 |

The single conversion was against Eight 143, focal slot 0, setup starting
at decision 379. No window was short. Seven Expert attempts failed the
continuous-motion condition. Of its four scored windows, one converted cleanly,
one had contact and two did not convert despite zero contact. A faster solo
lap is not enough to establish that a handoff is feasible at every position.

These data weaken the case for using a zero conversion count by itself to
judge peer perception. Keep the original panel as a regression test. Calibrate
a different opportunity panel on training-only races before evaluating new
actors, without picking evaluation windows by their outcomes.

```bash
just pass-positive-control --init "$EXPERT" --reference runs/r15-pace-forks --out runs/pass-positive-control
```

Two sequential runs reproduced `plan.json` and `summary.json` byte for byte.
The repetition checks determinism and adds no independent opportunities.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
