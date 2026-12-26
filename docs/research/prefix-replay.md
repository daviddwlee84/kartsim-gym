# Can a flying start fairly replace a replayed prefix?

[Research log](../index.md) · [Training time and simulation](training-clock.md) · [Evaluation](../learn/evaluation.md)

**We could skip much of the drive to a late corner. We could not match the
state of the kart closely enough to compare learning.** On one training road,
five possible pairings survived checks on position, speed and nitro inventory.
All five failed the boost gauge check. A kart carrying one full canister and
some charge toward the next one has different options from a kart carrying
one canister with an empty gauge.

In these single-kart diagnostics, **A** starts from the official grid (seed
999) and replays the first *k* commands of a successful drive. **B** starts
in motion at a selected road section. Its seed affects the lap, position,
heading, speed and resources. Both use the Eight 141 policy, practice kart,
two laps and the JS simulator at `6c631c8`. A decision advances up to two
16 ms physics ticks. The **suffix** begins when control passes to the policy.
The roads and successful drives were already familiar to the experimenters.

## How much work did the shortcut save?

At decision 3,875 on `village_R01`, each method completed its three scheduled
runs. The ratio of B to A finishes per unit of cost depends on what we charge.
The totals include the initial probes. With equal finish counts, divide A's
cost by B's cost to recover each ratio.

| Cost basis | A: replay | B: flying | B/A finish yield |
| --- | ---: | ---: | ---: |
| Physics ticks consumed, including warm-up | 33,811 | 2,813 | 12.02× |
| Including locked clock steps | 33,811 | 2,848 | 11.87× |
| Elapsed seconds | 2.878 | 1.651 | 1.74× |
| Allocated ticks | 36,000 | 36,000 | 1.00× |

Replay spent 31,000 ticks reaching the cut. The flying start was **93.64 km/h
slower** at handoff: this early test allowed a 60 m progress gap and did not
match speed. The right-steering intervention changed no command in either arm,
leaving only two distinct conditions. Neither arm exhausted its allowance.
The 12.02× figure applies only to finishes per consumed physics tick here.

A separate timed comparison allocated **eight seconds per arm per cut** on
the same road. The 48 seconds per arm included probing, retries, startup and
replay, even at cut 440 where no start matched. A used 39.666 seconds and B
used 45.714. Two attempts per arm ran out of time. We counted distinct sample
IDs that finished without rescue within budget, then paired conditions at the
same cut. The same perturbation rule could produce different commands.

| Cut | 400 | 430 | 440 | 2,148 | 2,153 | 2,160 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A finishes | 6 | 7 | 0 | 7 | 8 | 8 | 36 |
| B finishes | 7 | 4 | 0 | 8 | 7 | 9 | 35 |
| Shared conditions | 6 | 4 | 0 | 7 | 7 | 8 | 32 |

The **32 pairs** comprise five controls and 27 perturbations. Only cut 2,153
matched inventory. The runs share a drive; the one-finish difference cannot
establish equivalence. The costs exclude obtaining the successful drive.

**Cache savings withdrawn.** On a repeat request for flying seed 4110, an
unseeded reset reused an automatically generated start. Before the first
action, 32 of 82 observation fields differed from a fresh seeded process.
We discard all speed and yield estimates based on that equivalence. The
matching analysis below uses cold starts only.

## Where did matching fail?

Six historical collections contained 528 flying probes on five roads. Removing
45 repeats of the same road, entry section and seed left **483 keys** from
467 distinct seeds. The replay side had 22 distinct cuts. With the original
pairings, 13 of 483 comparisons survived through equal inventory. Recombining
starts on the same road left 19 of 2,709 comparisons at that stage. Neither
set contained a pair within a gauge gap of 0.05 or even 0.10. The smallest
gap across the broader screen was 0.151382. These are comparisons of reused
starts, so their counts cannot estimate a population match rate.

### Measuring speed at the handoff

A later replay of **one** `forest_R02` drive measured the three-dimensional
velocity at the instant of observation, after *k* commands and before command
*k*. Speed in km/h is 3.6 times the velocity magnitude in m/s. An estimate
from observation fields mixed cached projections with current measurements.
The synchronized values reproduced the archived speeds to three decimals.
Replacing the estimates with them changed **no candidate** at the speed gate.

Each row starts with the same 96 historical flying keys on this road. Counts
are cumulative: same lap and finish, progress within 30 m, speed within
15 km/h, then equal canister count. The last two columns apply alternative
absolute gauge tolerances to that same inventory-matched set.

| Cut | Estimated → synchronized km/h | Lap and finish | Progress | Speed | Inventory | ≤0.05 | ≤0.10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 410 | 171.221 → 171.224 | 59 | 10 | 4 | 3 | 0 | 0 |
| 2,782 | 190.533 → 190.575 | 59 | 11 | 2 | 1 | 0 | 0 |
| 4,972 | 172.202 → 172.090 | 37 | 6 | 1 | 1 | 0 | 0 |

The closest of these five comparisons missed by a wide margin: the gauges
were 0 and 0.212442 at cut 410. The three cuts share a prefix. The result
describes this pool only; other seeds might produce closer matches.

In a separate refill check on this drive, the flying kart started with a higher
gauge and refilled earlier in all 15 paired runs. Those runs used **three
starting pairs under five conditions each**. At the middle cut the flying kart
was slower in all five runs. Earlier refills alone cannot explain race time.

### What has a current run verified?

The synchronized replay measured A. For B, the **25 historical records**
examined at the three entries (5, 10 and 10) are a subset of the 483 keys.
They supply expected values for some fields. None has a complete process and
packet record, and there is no current measurement of those 25 starts.
Agreement across versions remains unknown.

Two proposed checks stopped before measurement. A new seed screen lacked a
complete history of used and reserved seeds. A separate three-key replay
failed eligibility because the starts had prior uses or repeated probes.
Neither stop yields a failed match or a simulator disagreement. The 25 records
do not replace the excluded keys.

## What did the PPO check establish?

The historical pipeline test deliberately used the imperfect cut-410 pair
(flying seed 8015). Each arm took two full-batch updates of 1,024 new suffix
decisions each, with shared sampling seeds 14100 and 14101. The replayed
commands contributed no training rewards or gradients. Both arms collected
4,096 suffix ticks. A also spent 1,640 prefix ticks and 60 warm-up ticks;
B used ten locked clock steps. The earlier search for the three cuts included
48 flying probes and three replay probes, costing another 18.379 seconds in
total. The training test reused those results.

One official evaluation per model on that same training road and seed 999
finished without rescue: **188.464 s for the parent, 189.248 s for A and
189.568 s for B**. Both updated models were slower on that run. A single
pair and a single evaluation seed cannot distinguish method quality.

In a separate capture, an independent calculation reproduced **one nonzero
update per arm** from stored batches, including the Adam moments and parameter
changes. This verifies the first-update calculation for the new captures.
It cannot recover the unsaved historical batches, verify the second update
or establish a learning benefit.

## Decision and reproducibility

Keep the methods separate for now. A fair comparison of learning from similar
states would need eligible pairs across independent drives, controls for pose
and resources, and separate evaluation seeds. A comparison of total training
cost would also charge the search for starts, rejected probes and replay time.

The historical runs used adapter revision `3300058`. This page summarizes
reviewed records; it adds no runner to the current package. The command tapes,
process logs, batches and weights remain private. Readers can recompute the
ratios and paired totals above. The public checkout alone cannot reconstruct
the starting states, repeat the update audit or validate a current flying start.
