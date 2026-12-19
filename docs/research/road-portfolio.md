# How far could perfect driver selection get us?

[First visits](first-visits.md) · [Research loop](research-loop.md)

A post-hoc **oracle** knows the outcome on each road before choosing who drives.
It is not a usable selector, a learned policy or evidence of new generalisation.
We reused all 77 deterministic JS outcomes for the same seven frozen policies
and 11 development roads. No gradients, additional rollouts or new seeds.
The offline runner verifies the published summary digest, both earlier hashes
and the complete model × road grid before enumerating all 127 nonempty subsets.

| Number of available drivers | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best union / 11 | 4 | 5 | 6 | 6 | 6 | 6 | 6 |
| Subsets tied for best | 1 | 4 | 3 | 9 | 10 | 5 | 1 |

The complementarity screen passed: three policies cover two more layouts than
any individual. Five roads defeat **every** recorded policy. This bound applies
only to selecting a single existing driver for a full race; a new student,
mid-race switch or action vote could have different trajectories.

## Does selection survive omitting one layout?

For each layout, maximize the union over the other ten, **keep every tie**,
then ask whether any member of a tied subset finished the omitted road.
The columns give road counts for all ties succeeding, uniform tie-breaking
(expected count, summing hit fractions), and at least one tie succeeding.
These overlapping folds are descriptive, not independent replications.

| Drivers | All ties | Uniform | Any tie |
|---|---:|---:|---:|
| 1 | 2 | 3.00 | 4 |
| 2 | 1 | 3.04 | 4 |
| 3 | 3 | 4.35 | 6 |

On Mine R04 only 3 of 12 tied triples include the sole successful parent.
The stability gate fails: only three of six solvable omissions succeed under
all ties. Even the uniform column still assumes perfect routing **within**
the selected subset. Do not tune a router on these test labels. Prioritize
new recovery data and evaluate any student on different grouped roads.

## Follow-up: omit an entire theme at selection time

This additional post-hoc diagnostic asks whether a retention-first rule
outperforms total finish count. Select **one of the six children**, not the
parent, using the other themes only. Count ranks by total finishes. Retain
ranks lexicographically by retained parent finishes, then total finishes.
Uniform selects from all six. Average over ties, never using the omitted
outcomes for selection. Group the same eleven forward roads by ID prefix
(China 2, Ice 1, Mine 2, Moonhill 1, Village 3, WKC 2). No additional road
or reverse variant enters. This does not isolate training themes, retrain
models, or certify independent families.

| Rule | Expected finishes / 11 | Equal-theme completion | Worst theme |
|---|---:|---:|---:|
| Uniform | 2.167 | 16.67% | 0% |
| Count | 2.500 | 18.06% | 0% |
| Retain | 2.500 | 18.06% | 0% |

Retain fails to beat Count. Fractional totals are expectations under uniform
tie-breaking, not observed fractional races. Prioritize a broader, grouped
validation panel with a better spread of successful parent trajectories.

Recompute from the original ignored artifacts, using a new output directory:

```bash
just research-queue --replay --study runs/first-visits-b --out runs/portfolio-repeat
```
