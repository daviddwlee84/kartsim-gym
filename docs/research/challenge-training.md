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

## Results: more wins, no clean conversion advantage

The six learners each received 16,384 learning decisions and 512 optimizer
steps. Their 98,304 combined learning decisions excluded 653,568 replay
steps. The CPU wrapper took 1,332.1 s including setup and transfers. All
54 challenge-evaluation races finished with both cars and no ties.

| Challenge arm | Wins / 18 | Contact ticks | Following / behind | Draft bursts | Clean passes | Clean retentions |
|---|---:|---:|---:|---:|---:|---:|
| Blind | 4 | 337 | 2,831 / 9,302 | 66 | 0/35 | 3/5 |
| Visible | 5 | 216 | 3,680 / 9,370 | 69 | 0/29 | 6/11 |
| Masked at test | 4 | 416 | 2,939 / 8,867 | 60 | 2/28 | 3/4 |

In the ordinary visible baseline the focal driver won 1/18 with 224 contact
ticks and one DNF. With challenge training it won 5/18 with 216 contact ticks
and no DNF. Behavior totals from free races use 14 common setups in the old
panel and 18 in the new one. Different opportunity counts prevent interpreting
these as matched pass conversions. Following on the new panel occupied 39.3%
of eligible visible decisions vs 30.4% blind and 33.1% masked. This describes
position, not intent.

### Same closing windows

The two evaluations used the same 11 blind-driver prefixes across three
training seeds, 33 matched opportunities per observation condition. These
are 11 different histories, not 33 independent opponents. Of 19 available
setups, the fixed three-per-grid cap omitted eight. The visible, presence-only
and masked branches each converted **0/33** cleanly. They recorded 29, 42
and 30 contact ticks respectively, with 18 interrupted windows per condition
retained as failures and no short windows. The previous ordinary visible
result was also 0/33, with 71 contact ticks. Fewer contacts alone cannot pass
the conversion gate.

| Rival | Ordinary → challenge visible wins | Full-race contacts | Clean passes on matched windows |
|---|---:|---:|---:|
| Eight 141 | 0 → 2 | 36 → 25 | 0/6 → 0/6 |
| Single 143 | 0 → 2 | 105 → 75 | 0/9 → 0/9 |
| Eight 143 | 1 → 1 | 83 → 116 | 0/18 → 0/18 |

Both the training and perception gates failed. Contacts increased against
Eight 143, and the observed increase in wins does not show that the actor
used peer geometry to pass. Training replayed only two closing histories.
Before another run, test whether the frozen windows admit clean conversions
under an independent positive control. Do not tune on the evaluation branches.
