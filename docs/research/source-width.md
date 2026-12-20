# Does a wider student drive more of its demonstration roads?

[Student fit](gap-fit.md) · [The six trajectories](teacher-disagreement.md) · [Imitation and KL](../learn/imitation.md)

## What is held constant?

Compare 256 and 512 units in each of two hidden layers. Both state actors start
from scratch, with no parent checkpoint. This is **not** a continuation of the
five-source student. Use the same 30,332 labeled decisions in both arms: five
Eight 141 demonstrations plus the Sixteen 151 demonstration on `village_R03`.
Each label comes from its own donor, not a vote. Use the original 82 inputs and
five heads. The two teachers trained on eight and sixteen roads respectively.
All six evaluated roads are training sources for the students.

- Torch seeds 281, 282 and 283. Parameter shapes differ, so shared seeds do not
  imply identical weights. Normalize once from all six trajectories. Only the
  actor is optimized. No simulator feedback is used in training.
- For each pair draw 40 examples per road with replacement, generator seed
  28,000 plus training seed. Give both models the identical index matrix,
  verified by SHA256. Train for 1,024 Adam updates at 0.0003: 245,760 draws
  per model. This matches examples and updates, **not** compute or wall time.
- Freeze all six final weights before any scoring. Report the mean of the six
  road-level five-head KL(teacher || student) values on the full demonstration
  states. Smaller is better. This is a training metric, not a held-out loss.
- Run all models on all six roads from official starts, JS `6c631c8`, kart 0,
  reset 999, greedy closed-loop control. Measure actual rescues and verify
  each finish on stock JS with identical commands, time, progress and outcome.
  A strict finish requires zero rescues. Report `village_R03` separately.

**Gate:** in every pair, the wider student must lower equal-road KL and
finish a strict superset of the narrow student's zero-rescue roads. A tie
or trading a previously completed road for a new one fails. This tests one
training recipe on six known sources, not unseen-road performance or an upper
bound on what a wider model could learn.

## Results

**Wider actors fit the demonstrations better in all three pairs, but only
seed 281 passed the driving gate.** Keep width 256 as the reference.

| Seed | Equal-road KL, 256 → 512 | Strict /6, 256 → 512 | Target joint misses /3,839 | Target outcome, 256 → 512 | Fit CPU s, 256 → 512 |
|---|---:|---:|---:|---|---:|
| 281 | 0.007791 → 0.004983 | 4 → 5 | 1,537 → 1,254 | noProgress → stuck | 1.48 → 1.87 |
| 282 | 0.007914 → 0.005121 | 5 → 5 | 1,574 → 1,265 | noProgress → noProgress | 1.04 → 1.97 |
| 283 | 0.007998 → 0.005025 | 5 → 5 | 1,569 → 1,233 | noProgress → noProgress | 1.08 → 2.01 |

The actor grew from 90,381 to 311,821 parameters. Both arms finished 15/18
standard starts. Strict finishes increased from 14/18 to 15/18 because the
wide 281 actor finished `forest_R05` unaided where the narrow actor needed
assistance. There were no paired strict losses. Neither width finished
`village_R03` (0/3 each). The extra capacity reduced imitation error on this
road but did not solve it. The training distribution, optimizer settings and
number of updates are fixed here, not proven optimal. This does not establish
whether the same width change helps PPO or generalization to new roads.

The 36 starts comprise 30 finishes, five `noProgress` and one `stuck` over
178,819 decisions. All 159,630 finishing commands replayed. The run used
213.20 CPU seconds including training, evaluation and children. The per-fit
measurements include initialization and export; the fixed execution order and
first-use overhead make them unsuitable for a speed benchmark. Summary SHA256:
`3736a4f0be619216d50385b9f42e92301db00aeede281858eef6bf3845bb135c`.

## Reproduce offline

Requires the private [six-trajectory inputs](teacher-disagreement.md#reproduce-offline)
and the prepared JS workspace. One Torch thread and one worker; local CPU
limit 350 seconds including children. Use a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_source_width.py
just source-width --out runs/source-width-local
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
