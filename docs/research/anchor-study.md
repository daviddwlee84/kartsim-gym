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
