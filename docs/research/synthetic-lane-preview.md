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

## A post hoc bound for one fixed panel of ten route pairs

The 50% bound treats each pair separately. A tighter bound follows when
the same memoryless blind table must handle all ten test pairs above.
In the proof, `u` denotes the action called `a` above and `m` denotes the
block’s middle curvature `b`. This leaves `a` and `b` free as state labels.
At the start of step 29, `z` equals the preceding step’s `y + a`.

One deterministic policy using only the current `(x,p,c)` completes **at most 9 of 20** routes. Attainability of nine is open here. Adding a step counter reset on each route gives an exact maximum of **10/20**; observing the next curvature instead permits **20/20**. These are structural statements about the fixed panel. They give no measured policy scores or predictions for new route sets.

Each route starts at `(x,p)=(0,0)`. With current curvature `c` and action `u` in `{-1,0,1}`, the next state is `(x+p−c,u)`. Completion requires `|x|≤1` after every step, including the last; an exit ends the attempt. Each route has twenty blocks `(0,m,0)`. Within each pair only the tenth middle value differs: `+2` versus `−2`. All other middle values belong to `{-1,0,1}`. The same rule applies throughout, with no route identity, ordering information or carryover between attempts.

**Information at the fork.** Write `z=x+p`. Without preview, the first 28 steps are indistinguishable within a pair, even with a reset counter. At the start of step 29 the positive branch requires `z≥1` and the negative branch requires `z≤−1`. The current action cannot change that step's error. Thus at most one member can finish.

Reset the counter to 1 at the start of each route. Play `(+1,+1,0)` on steps 28–30, respectively, and play the current curvature `c` on every other step. This uses no preview and all actions are legal: only step 29 can have `|c|=2`. Starting at `(0,0)`, each ordinary block has actions `(0,m,0)` and successive states `(0,0), (−m,m), (0,0)`. Both branches therefore start step 28 at the origin and reach `(0,1)` after it. On the positive branch, step 29 gives `(0+1−2,1)=(−1,1)` and step 30 restores `(0,0)`. On the negative branch, step 29 gives `(0+1−(−2),1)=(3,1)`, ending the attempt. All remaining blocks on the positive branch are ordinary, so exactly one route per pair finishes, attaining **10/20**.

With next curvature `q` (zero beyond the end), set `y=z−c`. Choose `sign(q)` if `y=0`, otherwise `−sign(y)`, with `sign(0)=0`. For `h=sign(m)` the actions in each block are `(h,m−h,0)`, giving errors `0,h−m,0` and restoring the initial state. This covers both forks without a clock.

**Why a single memoryless rule cannot tie the counter.** Assume one completion per pair. Every shared prefix must survive, and `z` must be nonzero at each fork. The following seven local constraints suffice. Each row starts at the first block and lists middle values only: `L=−1`, `R=1`, `.=0`, `X=±2`. Rows ending before `X` need only survive the displayed prefix.

```text
A  ...LR.R..X
B  .RRL.LL
C  .R..LRRRRX
D  RRRL
E  .LL
G  LLRL
H  RRRR
```

Use coordinates `(x,z)`, which retain all information in `(x,p)`. Let `F` be a zero-curvature step, sending `(x,z)` to `(z,z+u)`. The initial zero must allow either first turn (D,G), so `F(O)=O` for `O=(0,0)`. Leading dots can therefore be dropped. Before a required zero step the only candidates are

```text
O=(0,0)   a=(0,−1)   b=(−1,0)   c₋=(−1,−1)
          d=(0,+1)   e=(+1,0)   f=(+1,+1).
```

Call `O,b,e` neutral (`z=0`). Directly,

```text
F(b), F(e)  ∈ {O,a,d}
F(a), F(c₋) ∈ {b,c₋,−!}
F(d), F(f)  ∈ {e,f,+!}.
```

Here `±!` denotes `(±1,±2)`. It can precede a nonzero middle value of matching sign, but another zero step fails. We retain such outputs until the next requirement excludes them.

Read words left to right from one middle step to the next. A dot acts by `T=F³`; `R,L` denote the indicated turn followed by two zeros. After the turn the error is `z−m`, and the next zero must be safe. Hence from neutral, `R` yields `F²(b)` or `F²(c₋)` and `L` yields `F²(e)` or `F²(f)`. From `z=1`, `R` yields `F²(O), F²(a)` or `F²(d)`. Negative `z` forbids `R`, positive `z` forbids `L`. In particular `F²(c₋)` is either `F(b)` or a fixed `c₋` when defined; likewise `F²(f)` is `F(e)` or a fixed `f`.

Set `K=L(O)` and `S=R(O)`. A and E force `K` neutral. B and C require that `S` admit `R` and `T²(S)` admit `L`. D and H force the state after `RRR` to be neutral. Equal states at the same curvature always reuse the same action. Split on `F(b)`:

1. **`F(b)=O`.** From neutral, `R` gives `O` or fixed `c₋`, so `S=O`. In A, after `K` the suffix is `R.R..X`. Fixed `c₋` cannot survive `.R`; returning to `O` leaves `O` at `X`.

2. **`F(b)=a`.** From neutral, `R` gives `F(a)`, `a` or fixed `c₋`. To admit another `R` we need `F(a)=b` and `S=b`. D then forces `R(b)=b`. In A, `R(K)=b` gives `T(b)=a`, blocking `R`; fixed `c₋` also blocks it. If `R(K)=a`, then `T(a)=b`, `R(b)=b` and `T²(b)=b` is neutral at `X`.

3. **`F(b)=d`.** From neutral, `R` gives `F(d)`, `d` or fixed `c₋`. The last cannot be `S`. Six zeros after `S` in C exclude `F(d)=+!`. For either remaining choice, if `F(e)=O` and `F(d)=e` or `d→f→e`, both viable outputs `d,F(d)` reach `O` under `T`. A then reaches `O` at `X`, since fixed `c₋` cannot survive `.R`.

    * **`F(d)=f`.** C forces `F(f)=e`: overflow fails during the zeros and fixed `f` blocks `L`. If `F(e)=d`, the three-cycle leaves `T²(S)=S` positive. This leaves `F(e)=a`. Neutrality of `K` forces `F(a)=b` and `K=b`. On `b→d→f→e→a→b`, A requires `R(K)=f` because `T(d)=a` and fixed `c₋` also blocks the next `R`. Now `T(f)=b=K`, so the second `R` again gives `f`, and `T²(f)=e` is neutral at `X`.

    * **`F(d)=e, F(e)=d`.** The two-cycle forces `S=K=e` since `T²(d)=d` blocks `L` and `K` must be neutral. After `RR`, B requires `L` and D requires `R`, so `R(e)` must be neutral, hence `e`. Now `L(e)` can give `e,d` or fixed `f`. The following `.L` in B forces `d` because `T(e)=d` and fixed `f` blocks `L`. But `T(d)=e`, so the next `L` repeats `L(e)=d`, blocking the final `L` in B.

    * **`F(d)=e, F(e)=a`.** Neutrality of `K` forces `F(a)=b`, `K=b`, giving `b→d→e→a→b`. For input `d` or `f`, `R` gives only `O,d,a`. If `S=d`, the second `R` either blocks the third at `a` or leaves `O` or `d`, neither of which can give a neutral third output. Thus `S=e`. G requires `L(b)` to admit `R`, leaving `b` or fixed `f`. If fixed `f`, G requires `R(f)=O` or `a`. In C, `T²(e)=b`, so the four final turns start at `f`: `a` blocks the second and `O` leaves three turns from `O`, ending neutral by D,H. Thus `L(b)=b`. G requires `R(b)` to admit `L`, and A excludes fixed `c₋` via `.R`, leaving `R(b)=e`. In C the four turns now start at `b`. If `R(e)=e`, they end at `e`; fixed `c₋` blocks continuation. If `R(e)=d`, neutrality after three turns from `O` forces `R(d)=O`, giving `e,d,O,e` from `b`. Again `X` is reached neutral.

Every case contradicts a necessary prefix condition. At least one pair therefore loses both members, leaving at most nine completions. The argument allows phase information encoded in `(x,p)`; extra memory, a clock or changing tie decisions fall outside this last bound.

## Moving the sharp turn

This separate batch used new seeds and backgrounds. The proof that a single
memoryless blind table can complete at most 9/20 routes applies only to the
first batch’s fixed test panel. We compare policies within this new batch
and make no comparison of effects between batches.

### Prespecified comparison

For each new seed (307, 401, 503, 601, 709), we trained two policies on 48 synthetic routes with a sharp turn at step 29. Both saw the current curvature; preview also saw the next step’s curvature. We tested each frozen policy on 10 new backgrounds in both turn directions, moving the turn to step 14, 29 or 44 while keeping background and direction matched. Each policy faced 20 routes per position per seed.

The joint criterion required a mean completion-rate gain of at least 10 percentage points (pp) and a strictly positive gain for at least four of five seeds **at every position**. Preview met both thresholds at all three positions. Each seed had equal weight.

| Turn step | Blind completions | Preview completions | Mean gain | Seeds with a gain |
|---|---:|---:|---:|---:|
| 14 (early) | 0/100 | 82/100 | +82 pp | 5/5 |
| 29 (training position) | 0/100 | 87/100 | +87 pp | 5/5 |
| 44 (late) | 0/100 | 80/100 | +80 pp | 5/5 |

### Exploratory analysis after reviewing the results

Each arm had 100 matched triplets, one per seed, background and direction. Preview completed all three routes in 74 triplets, none in 6, and one or two in 20. Blind failed all three in every triplet.

Relative to step 29, moving the turn earlier changed 11 preview successes to failures and 6 failures to successes. Moving it later changed 10 successes to failures and 3 failures to successes. Each comparison used all 100 triplets. Ten triplets flipped in both comparisons, so the 17 early and 13 late flips involved 20 distinct triplets.

Across the **600 learned-policy runs** (300 per arm), all 351 failures (300 blind, 51 preview) occurred on the turn step. The fixed centering baseline failed all 60 separate runs and is excluded from those counts. Completions lasted 60 steps. A later turn therefore lengthened failed runs: preview averaged 56.80 steps late versus 55.97 at step 29 despite completing fewer routes.

The background stays fixed, but moving the turn changes the blocks around it and the number of steps before and after it. We cannot isolate timing from context or establish equivalence across positions. Reusing backgrounds across seeds, directions, positions and policies makes these observations dependent. We make no claims about statistical significance or game performance.
