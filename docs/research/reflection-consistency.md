# Can a mirror constraint help without replacing real examples?

[Imitation](../learn/imitation.md) · [Replacing demonstrations](mirror-imitation.md) · [Reflected inference](mirror-probe.md)

The previous study replaced half the demonstrations. Here **all original
teacher examples stay in the loss**. Add a second prediction on a reflected
observation for each sampled state. Swap its steering logits back before
comparison. For each of five heads, minimize

```text
KL(teacher || original) + 0.1 × KL(stop_gradient(original) || remapped mirror)
```

Only the reflected prediction receives the consistency term's gradient.
Both predictions use the same parameters. The original observation still
receives the demonstration gradient. This encourages a symmetry, not a new
source of teacher knowledge. The extra forward and backward work means this
is a matched-update study, not a compute-matched comparison.

## Fixed comparison

Use the same six training trajectories, normalization, draws, seeds 281–283,
width 256 and 1,024 Adam updates at 0.0003 as R28. Recreate every original
control tensor and verify its archived scores. Freeze all three new students
before driving. Use one ordinary greedy prediction at inference. Score the
six training roads and the ten R29 development directions using stock kart 0,
JS `6c631c8` and reset 999. Verify rescue counters and replay every finish.
The development roads are outside the training bank but have been inspected.

Require more strict development gains than losses **for every seed**, without
losing any strict training road. Strict means a finish without rescue. Do not
count a new win on a different source as retention.

## Results

**Only seed 282 passed.** The constraint preserved every strict source
finish but did not improve aggregate development coverage. Two gains on
`moonhill_R04` came with losses on two different roads.

| Seed | Source strict /6 | Development strict /10 | Gains | Losses | Fit CPU s, control / student |
|---|---:|---:|---|---|---:|
| 281 | 4 → 4 | 6 → 5 | None | `china_R02_rvs` | 1.23 / 1.58 |
| 282 | 5 → 5 | 5 → 6 | `moonhill_R04` | None | 0.87 / 1.64 |
| 283 | 5 → 5 | 6 → 6 | `moonhill_R04` | `mine_R02` | 0.96 / 1.75 |

The paired fits used 3.06 versus 4.97 CPU seconds summed over seeds, about
62% more for the extra consistency work. These short timings include
optimizer setup and are not hardware benchmarks. Strict totals were 14/18
on the sources and 17/30 on the development panel in both arms. Keep the
original model as the reference. This does not establish a general advantage
on new roads.

All 48 control records were verified from archives. Of the 48 new drives,
34 finished and matched stock replay, nine ended in `noProgress`, four
fell and one got stuck. The study used 207.03 CPU seconds including children.
Local summary SHA256:
`68761e3cc4f4619cf554a166ce2b6118fea6cb3c47c1da1a42ee755a09f8df8e`.

## Reproduce offline

Use the same private inputs as the [R43 run](mirror-imitation.md), one Torch
thread, a single JS worker at a time and a fresh output directory. CPU cap:
450 seconds including children.

```bash
just mirror-imitation --consistency --out runs/reflection-consistency-local
just test tests/test_reflection_consistency.py tests/test_mirror_imitation.py
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
