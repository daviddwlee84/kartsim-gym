# Does relative progress teach passing?

[Matched 1v1 training](matched-duels.md) · [Opportunity forks](pass-forks.md) · [Research priorities](research-queue.md)

## Paired intervention

Keep the frozen home expert, seed-1 single-road training rival, four historical
non-training opponents, two grids, collisions and drafting from the matched
1v1 study. Train on the familiar Village R01 only. Pin `6c631c8`, evaluation
seed 999. For each of training seeds 111, 112 and 113, run both reward arms
on the same CPU VM. Alternate which reward runs first. Reset the learner and
optimizer at each training start. Each reward has a blind and a visible
learner. Evaluate each as trained, then mask the visible model at test time.

The control uses own progress reward. When **both** cars were active before
the step, Relative uses `own reward - rival reward`, including the last joint
step. When the rival already retired, keep own progress alone. Use the same
parent reward scale before the critic and GAE. This changes reward variance
as well as incentives. There is no new win, contact, pass or DNF bonus. Blind
training can receive relative rewards but still has no peer observation.

Each of 12 runs has 16,384 learner decisions and 512 optimizer steps. Use
only the final weights. Compare 24 scheduled races per reward × visibility
condition, including losses and DNFs. A win requires both cars to finish.
For behavior, keep only rival/slot/seed cases with both finishers in **all six**
conditions, retaining the [same challenge definition](racecraft-probe.md).
A clean challenge has no contact tick increase through the measurement window.

**Promotion gate:** Relative visible must beat own visible on both total wins
and clean pass conversion without extra DNF or contact ticks. Check each seed
and blind/masked controls separately before crediting the peer observation.
Opportunities can differ between races; a higher aggregate rate alone does
not establish tactical intent or causal value at a given opportunity.

```bash
for seed in 111 112 113; do
    just relative-duels --init "$EXPERT" --trainer single-1.pt --rivals runs/rivals --seed "$seed" --out "runs/relative-$seed"
done
```
