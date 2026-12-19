# Does practicing from a closing gap teach passing?

[Ordinary adapter training](pace-grid.md) · [Passing definitions](racecraft-probe.md) · [Research queue](research-queue.md)

## Training-only setup search

Use the same frozen Eight 142 base and Single 141 rival as the ordinary
pace-matched study. Hold one of the two cars neutral at the start, then let
both solo actors drive. Try both grids at signed holds −24, −16, −8, −4, 0,
4, 8, 16 and 24 decisions. Negative holds delay the rival. Select the first
16-frame closing setup per history using the existing 5–20 m gap, physical
distance, motion and closing-speed tests. No future conversion label is used.

The initial 600-decision scout failed: only slot 0 qualified. Extend only the
training search horizon to 1,800 decisions and keep the original 18 setups.
Two histories qualify: slot 1 after 1,515 decisions (rival held four steps)
and slot 0 after 187 (no hold). Freeze both command and start-state hashes
before fitting. Do not replace a setup using an evaluation outcome. The local
smoke test covered both slots, 256 learner steps and 1,702 prefix steps per
adapter, and cannot be scored as a full run.

## Matched learner budget, not matched simulation cost

Alternate these two starts for 128 updates of 128 decisions per learner. Use
only own progress reward, no contact penalty, no terminal passing bonus and no
lag. Train the same residual adapter as in the pace grid, blind and visible
for seeds 161, 162 and 163. Recreate the two-car state by replaying the prefix
from reset before each update. Prefix actions never enter PPO. Bootstrap the
last value once at the artificial cutoff, without propagating the advantage
trace across resets. Stop if either car retires before completing the window.

Each full learner uses 16,384 active decisions, four epochs per update and
512 optimizer steps. The additional replay cost is 108,928 decisions per
learner, not counting the setup search. This is a test of exposure to only two
training situations, not a broad curriculum. Neither grid nor position is a
new independent training seed.

## Decision rule

Use the exact three pace-matched evaluation rivals, two grids, JS pin `6c631c8`,
reset seed 999, collisions and drafting on. Compare visible, blind and the
same visible model masked at test time. Retain every scheduled race in win,
contact and DNF totals. Separately replay the [common closing prefixes](pace-grid.md#diagnostic-matched-prefixes)
and verify the same setup keys as the ordinary training baseline. Count
interrupted windows as failures. Require more clean passes on those matched
prefixes against **each** rival than ordinary visible training, with no extra
full-race contacts or DNFs. Before crediting opponent perception also require
an advantage over masking and presence-only on identical opportunities.

```bash
just challenge-train --init "$EIGHT_142" --trainer "$SINGLE_141" --out runs/close-train
just pace-score --challenge --study runs/close-train --out runs/close-score
just pace-score --challenge --forks --study runs/close-train --out runs/close-forks
just challenge-report --score runs/close-score --forks runs/close-forks --out runs/close-report
```

The report verifies the original ordinary-training full races and matched
windows at `runs/r15-pace-score` and `runs/r15-pace-forks`. The same opponents,
seats, input histories and final adapter digests must be used for the two new
evaluations. A new output path is required on every run.
