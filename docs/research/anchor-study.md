# Does replaying parent behavior prevent forgetting?

[Update screen](road-updates.md) · [Priority queue](research-queue.md) · [Research log](../index.md)

## Protocol

Use the compact eight-road parent (`36b5a5e11e98`), the same 16 training roads
and the same exposed 5+11 development panel as the [update screen](road-updates.md).
No new holdout or reserved geometry. Collect a deterministic native race on
Home, Gold R01 and Mechanic R01, **all training roads**, once per seed. Require
all three to finish. Store each pre-action state and the frozen teacher's
log probabilities under its own normalization. Check state and action digests
across the three runs. Both arms start independently from the original parent.

Use native PPO, race curriculum, base LR 0.0001 and entropy coefficient 0.01,
64 rounds × 128 steps × 16 workers × 4 slots = 524,288 decisions per arm,
9,600 separate warm-up decisions, Adam, 512 optimizer steps and paired training
seeds 101, 102 and 103. The reference uses unchanged PPO. Anchor adds this
term before gradient clipping at every optimizer step:

```text
mean over 256 states of sum over five heads KL(parent || student)
```

Sample uniformly with replacement from the concatenated demonstrations using
a separate generator. Longer races contribute more states. The student uses
its current observation normalization, not the teacher's. There is no direct
critic penalty, but the joint gradient clipping and changed trajectories can
affect value learning. The coefficient is 1.0. This adds 131,072 sampled
state presentations per anchored run; PPO decisions and update counts are
matched, not computation or label exposure. No teacher is used at inference.

**Advance only if** every anchor retains all parent development finishes,
adds at least one development completion compared with its paired control,
and still finishes home. Report coverage on the eight added training roads
separately. Do not use a best-home snapshot or pool different drivers' wins.

## Measured: no promotion

| Seed | Arm | Dev / 16 | Gained / lost vs parent | Added training / 8 | Home (s) |
|---|---|---:|---|---:|---:|
| — | Parent | 4 | — | 2 | 109.536 |
| 101 | Control | 7 | 3 / 0 | 2 | 117.520 |
| 101 | Anchor | 5 | 2 / 1 | 1 | 109.712 |
| 102 | Control | 2 | 0 / 2 | 2 | 112.464 |
| 102 | Anchor | 3 | 1 / 2 | 1 | 114.976 |
| 103 | Control | 4 | 2 / 2 | 1 | 114.112 |
| 103 | Anchor | 5 | 3 / 2 | 2 | 113.296 |

Both scored **13/48**. Anchor lost five prior development finishes across
seeds versus four for Control, and finished 4/24 vs 5/24 on the added training
roads. The anchors at seeds 101 and 102 even lost Gold, a demonstration
road. This one coefficient and state distribution did not prevent forgetting.
Control 101 was chosen for a [separate first-drive comparison](fold-drive.md)
after seeing these scores, not as evidence for the regularizer.

All three demonstration collections matched (3,423 + 4,529 + 4,951 states
per seed). All six runs passed the terminal weight and budget checks. Two
parallel wrappers took 823.9 s and 734.1 s including transfer and setup. The
175 JS starts produced 48 replay-verified finishes, 85 `noProgress`, 23
`stuck` and 19 `fell`; all 11 prior parent controls matched. Local report
SHA256 `1478d98a37c6da2b5632293b6e3b57bd70c73070df696ed396340f264871a133`.

## Reproduce

Use fresh paths and pin `6c631c8`. Supply trusted compact initial weights,
the prepared native source roads and the original JS first-visit workspace.
The scorer checks actor and full checkpoint digests, KL step counts, per-road
training budgets and parent replays. It loads only the tensor state dict from
each new run. All final policies use stock kart 0, deterministic feedback and
seed 999. Each JS finish must replay with the same time and full command list.

```bash
for seed in 101 102 103; do
    just anchor-study --init "$GENERALIST" --out "runs/anchor-$seed" --seed "$seed"
done
just score-updates --anchor --init "$GENERALIST" --studies runs/anchor-101 runs/anchor-102 runs/anchor-103 --visits runs/first-visits-b --out runs/anchor-score
```
