# Does a cost for contact improve 1v1 racing?

[Relative progress](relative-duels.md) · [Matched opportunities](pass-forks.md) · [Research queue](research-queue.md)

## Paired protocol

Start from the same home expert and frozen training rival as the relative
progress study. Use own progress reward in both arms. In the cost arm subtract
0.05 per **new** pair-contact tick (one metre of nominal progress reward)
before normalizing by the frozen parent scale. Count increments rather than
the cumulative race counter. This is not impact severity or fault assignment.
A persistent touch can cost two ticks per decision. No relative reward,
passing bonus, terminal win bonus or changed scoring rule at evaluation.

Match training seeds 121, 122 and 123. Run both arms of each seed on one CPU
VM, alternating their order across seeds. Each arm trains one visible and one
blind learner on `village_R01`, two karts, collisions and drafting on. Keep
16,384 active learner decisions and 512 optimizer steps per learner. Rotate
training seats at reset. No samples from the frozen rival. Use only final
weights, pin `6c631c8`, greedily evaluated at seed 999. Compare blind, visible
and visible masked only at test time, against four historical development
rivals with both starting slots. Each reward × observation cell has 24 races.

**Decision rule:** compared with own-progress visible, require fewer contact
ticks without fewer wins with both cars finishing, a lower clean pass rate or
more DNFs. Use the [original definition](racecraft-probe.md#reading-the-counters)
for clean challenges. Compare behavior only over the intersection of all six
conditions' two-finisher setups. Keep every race in win, DNF and contact counts.
Inspect individual seeds and masking controls before attributing any gains to
opponent perception. This test alone cannot establish cooperative intent.

```bash
for seed in 121 122 123; do
    just contact-duels --init "$EXPERT" --trainer single-1.pt --rivals runs/rivals --seed "$seed" --out "runs/contact-$seed"
done
just relative-report --contact --studies runs/contact-121 runs/contact-122 runs/contact-123 --reference runs/r8-duels-a/out/duels/plan.json --out runs/contact-report
```


## Results: aggregate gate passed, perception effect not established

All 144 races finished with both cars. One cost-blind race was a tie.
Contacts are cumulative pair ticks, not independent crashes. Clean challenges
and threats have their own denominators even within the 24 common setups.

| Reward | Observation | Wins / 24 | Contact ticks | Clean passes | Clean retentions |
|---|---|---:|---:|---:|---:|
| Own | Blind | 21 | 1,445 | 1/18 | 37/52 |
| Own | Visible | 18 | 1,899 | 1/28 | 43/51 |
| Own | Masked | 17 | 1,908 | 2/30 | 49/59 |
| Cost | Blind | 17 | 1,889 | 2/36 | 43/56 |
| Cost | Visible | 19 | 1,731 | 2/27 | 37/47 |
| Cost | Masked | 16 | 1,520 | 2/25 | 29/40 |

Visible vs visible, contact ticks declined by 168 (8.85%), wins increased by
one and clean conversion rose from 3.57% to 7.41%. This clears the predeclared
aggregate screen, **not** the stronger claim of a robust tactical advantage.
All clean passes for the cost-visible arm came from seed 123, which lost two
wins. Own blind won the most races overall. Do not make the cost a default.

| Visible seed | Wins: own / cost | Contacts: own / cost | Clean passes: own / cost |
|---|---|---|---|
| 121 | 4 / 7 | 692 / 525 | 0/11 vs 0/4 |
| 122 | 6 / 6 | 630 / 765 | 1/6 vs 0/8 |
| 123 | 8 / 6 | 577 / 441 | 0/11 vs 2/15 |

Two parallel CPU wrappers took 1,364.6 s and 778.7 s including transfers,
setup and evaluation. All 12 final hashes, input panel identifiers, contact
costs and per-learner budgets matched. Total: 196,608 learner decisions.

## Same-state follow-up

Replay the 24 cost-visible races and repeat the [opportunity intervention](pass-forks.md)
with those three adapters. All 24 local JS controls matched their recorded rows.
The first setup gave **1/15 clean passes in each condition** (visible, presence
only, fully masked) with 27, 27 and 14 contact ticks. Five interrupted windows
remained failures. The first scored window gave 1/13 and three ticks in each
condition. These are two ways to select windows, not independent samples.
No conversion advantage from seeing the geometry was demonstrated. CPU cost:
48.44 seconds. The result is about responses at the chosen point, not about
how often the drivers create such opportunities.

```bash
just pass-forks --contact-studies runs/contact-121 runs/contact-122 runs/contact-123 --out runs/contact-forks
```
