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
