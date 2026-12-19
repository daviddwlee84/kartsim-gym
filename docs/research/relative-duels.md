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

## Result: do not promote relative progress

Both cars finished all 144 races, with no ties. Each row below covers three
training seeds × four rivals × two starting positions. Challenges and threats
are measured on the same 24 setups; opportunity counts still vary by behavior.

| Training reward | Observation | Wins / 24 | Contact ticks | Clean passes | Clean retentions |
|---|---|---:|---:|---:|---:|
| Own | Blind | 17 | 1,625 | 1/37 | 37/50 |
| Own | Visible | 19 | 1,624 | 3/30 | 40/49 |
| Own | Masked at test | 14 | 1,480 | 4/55 | 43/57 |
| Relative | Blind | 15 | 1,527 | 0/51 | 48/67 |
| Relative | Visible | 18 | 1,826 | 3/47 | 43/52 |
| Relative | Masked at test | 17 | 1,584 | 3/37 | 46/56 |

| Visible seed | Own / relative wins | Own / relative clean passes | Own / relative contacts |
|---|---:|---|---:|
| 111 | 6 / 6 | 1/7 vs 2/16 | 677 / 535 |
| 112 | 7 / 7 | 1/18 vs 1/20 | 530 / 588 |
| 113 | 6 / 5 | 1/5 vs 0/11 | 417 / 703 |

The relative visible actor won no more races for any seed. It made the same
number of clean passes in more opportunities (6.38% vs 10.00%) and accumulated
202 more contact ticks. Own visible beat its test-time mask on aggregate wins
but had more contact ticks too. Neither comparison identifies deliberate
passing, drafting or defense. Keep the original reward as the control.
These opponents and the single road are familiar development conditions.

The 12 runs used 196,608 learner decisions. The two CPU wrappers took 1,738.5 s
and 768.2 s in parallel, including setup, evaluation and transfer. Successful
return markers, parent, trainer and rival identifiers, final hashes and per-run
budgets were checked against the original matched-duel inputs. Recompute the
six-arm intersection and counts from the local reports:

```bash
just relative-report --studies runs/relative-111 runs/relative-112 runs/relative-113 --reference runs/r8-duels-a/out/duels/plan.json --out runs/relative-report
```
