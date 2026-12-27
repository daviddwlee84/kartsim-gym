# Can one step of preview help when commands take effect late?

[Delayed actions](../learn/delay.md) · [Research log](../index.md)

**Synthetic discrete control only.** With one step of preview, the learned
controllers completed 84/100 evaluations. Without preview they completed
0/100. The task ran outside KartSim. These scores describe only the
synthetic lane task.

## Why the bend requires an early choice

Each route starts with lateral error `x = 0` and pending command `p = 0`.
At each step the controller chooses `a` from `0, −1, +1`. With current
curvature `c`, the update is `x′ = x + p − c`, `p′ = a`. The new command
first affects position on the next step. The blind controller sees
`(x, p, c)`; preview adds only the next curvature (zero on the last step).
Neither sees the step number or route ID. If `x′` falls outside `[−1, 1]`,
the episode ends with reward −4. Each safe step earns +1. Success requires staying
inside through step 60.

An earlier design used only curvatures −1, 0 and +1. A unit test wrongly
expected the centering rule `a = −sign(x + p − c)` to leave the lane.
That attempt stopped before training or evaluation.

The revised task uses 20 blocks of three steps each, `(0, b, 0)`. Each
pair shares all 19 ordinary blocks, with `b` drawn from −1, 0 and +1.
At **step 29** one route bends by +2 and its partner by −2. On step 28,
write `y = x + p − c`. Surviving the positive bend requires `y + a ≥ 1`;
surviving the negative bend requires `y + a ≤ −1`. A deterministic blind
policy has the same history on both routes when it must choose. It can
therefore complete **at most one route per pair (50%)**. Preview reveals
the sign in time to choose a different command.

## Equal training steps, shared tests

Route seed 834719 supplied 24 training pairs and 10 test pairs. We kept
pairs together and excluded duplicate, mirrored and reversed routes,
including reversed mirrors. All five seeds used the same split. Each
learner started from zero and ran 90,000 tabular Q-learning steps per
seed (learning rate 0.15, discount 0.95, exploration probability declining
linearly from 0.30 to 0.03). Within a seed, the learners shared route draws
by episode and exploration draws by step. Early exits changed how many
episodes and states each learner visited.

Each frozen policy acted greedily once per test route, resetting between
routes. Means include the step that left the lane. The fixed centering
rule served as a negative control: it completed 0/20 routes in a single
pass, leaving the lane at step 29 every time (mean 29 steps).

| Seed | Blind successes /20 | Preview successes /20 | Blind mean steps | Preview mean steps |
|---|---:|---:|---:|---:|
| 17 | 0 | 20 | 29 | 60 |
| 43 | 0 | 13 | 29 | 49.15 |
| 83 | 0 | 15 | 29 | 52.25 |
| 137 | 0 | 20 | 29 | 60 |
| 211 | 0 | 16 | 13.85 | 53.80 |

Mean episode length was **25.97 steps blind and 55.04 with preview**.
The mean paired success rate rose by 84 percentage points, with gains on
all five seeds. This met the preset threshold of at least 10 points on
average and a positive difference on at least four seeds.

## What the comparison establishes

Preview scored 34 percentage points above the 50% pairwise upper bound.
The pairwise argument alone does not prove that a single memoryless blind
policy table can attain 50% by completing one route in every pair.
The blind learners scored zero, well below that bound: seed 211 failed
before the bend on 18 routes.
Learning quality and state visitation can also affect the gap, so the full
84 points cannot be attributed to information alone.

An independent reviewer recomputed the updates and scores from the recorded
steps without rerunning training or evaluation. The 100 evaluations per
condition reuse ten pairs, local patterns can overlap, and bend timing was
fixed. These results establish neither statistical significance nor transfer
to other timings, environments or KartSim.
