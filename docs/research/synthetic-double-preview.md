# When does a controller need to see two steps ahead?

[Isolated sharp turns](synthetic-lane-preview.md) · [Delayed actions](../learn/delay.md) · [Research log](../index.md)

**Synthetic delayed steering outside KartSim.** When two sharp turns came in succession, the controller had to prepare **one step before** the sharp-turn block began. With only the next curvature visible, a deterministic controller can complete at most one run in each pair of opposite directions.

Across five training seeds, tabular Q-learning controllers with two steps of preview completed **274/320 runs (85.625%)**. All five exceeded the one-step bound of 50%. The aggregate score was **35.625 percentage points above that bound** and **51.25 points above the learned one-step policies** (110/320, or 34.375%).

## Why two consecutive turns change the decision

Each run starts at lateral error `x=0` with pending command `p=0`. Before choosing a new command `a ∈ {−1,0,1}`, the controller observes `x,p`, current curvature `c`, and next curvature `d`. The two-step controller also sees `e`, the curvature two steps ahead. Missing future values at the end are zero. Neither policy receives a clock, block number, route identity, direction label, or memory from previous runs.

The pending command moves the vehicle now. The new command takes effect on the next step:

`y = x + p − c`, then `(x′, p′) = (y, a)`.

Staying within `|y| ≤ 1` earns +1. Crossing the boundary earns −4 and ends the run immediately, including on the final step. Success requires all 60 steps to be safe.

Each run has 20 three-step blocks. An ordinary block has curvature `(0,m,0)` with `m ∈ {−1,0,1}`. Write `s ∈ {−1,+1}` for the direction of the sharp turn. In the earlier **isolated** case, `(0,2s,0)`, a controller entering at `(0,0)` can wait for the first zero, see `2s` one step ahead, and issue `(s,s,0)` over the block. Its positions are `0,−s,0`.

Here the sharp block is `(0,2s,2s)`. Let `T` denote its first step, `u=x+p` at entry, and `a₁,a₂` the commands issued on its first two steps. The three positions are

`u`, `u + a₁ − 2s`, `u + a₁ + a₂ − 4s`.

Safety on the first and last steps requires `su ≤ 1` and `su+sa₁+sa₂ ≥ 3`. Each summand is at most one. All three must therefore equal one. Conversely, **`u=a₁=a₂=s`** gives positions `s,0,−s`, all safe. This condition is necessary and sufficient to pass the block. The third command matters only if the route continues.

The nonempty ordinary prefix gives the controller a chance to set `u`. Without it, the fixed initial state forces `u=0`, so even knowing the direction in advance cannot save either branch.

## The 50% bound and two analytical checks

Each pair shares the entire ordinary background and sharp-block position. Only the sign `s` changes. At step `T−1`, the one-step controller sees the same history on both branches, including the zero at `T`. Its command fixes `u=y[T−1]+a[T−1]` before the direction becomes visible. The same `u` cannot be both +1 and −1. Any deterministic policy with this information, even one with memory of the current run, can succeed on **at most one branch per pair**. For a randomized policy the same bound holds in expectation by coupling the two branches with the same random draws.

Two fixed rules checked the timing and scoring. Both ran after the learned policies, without supplying training examples.

- **One step, favoring the positive branch:** choose `a=clip(1+d−y,−1,1)`. During ordinary blocks, `y` stays in `{0,1}`, and a following zero sets the next position to 1. Thus `u=1`. The rule passed exactly the positive branch of every pair: **32/64**, attaining the bound.
- **Two steps, preparing the entry:** choose `a=sign(d−y)`, except when `y=d=0` and `|e|=2`, when the command is `sign(e)`. Take `sign(0)=0`. Ordinary blocks return to the origin until the last prefix step, where `e=2s` triggers command `s`. The controller enters at `(0,s)` and issues `s,s,s`. If the route continues, the next zero brings `(−s,s)` back to position zero. The rule completed **64/64**.

## Training and test design

We varied the 19 ordinary blocks and inserted the sharp block at one of four fixed positions, numbered **6, 10, 15 and 20** from one. Position 20 ends the run; the other three require continued control. Each background supplied both directions at every position. All eight variants of a background stayed together. The split excluded duplicates under reversal, sign inversion, or both, checking the ordinary background, its first five entries, and each full route. Shorter fragments could recur.

The training set contained 16 backgrounds (128 routes); the test set contained **eight new backgrounds** (64 routes, 32 pairs). Both sets used the same four positions. Each seed reused the same test panel. Each background thus contributed 40 test runs per observation format across seeds.

Each seed trained two separate zero-initialized tables for 90,000 decisions apiece. The two conditions shared the shuffled route order by episode number and the exploration draws by training step. Early exits could change how many episodes each table encountered. Exploration declined linearly from 0.30 to 0.03, with uniform random actions during exploration. Greedy ties favored 0, then −1, then +1. The learning rate was 0.15 and the discount 0.95. A terminal update used only the immediate reward; a training budget ending mid-run used the actual successor for the final update. All ten tables were frozen before greedy testing. Every test run counted, including early failures.

## Results

| Seed | One-step wins | Two-step wins | Additional wins | Two-step wins on both branches |
|---:|---:|---:|---:|---:|
| 307 | 32/64 | 53/64 | 21 | 21/32 |
| 419 | 0/64 | 64/64 | 64 | 32/32 |
| 523 | 23/64 | 54/64 | 31 | 22/32 |
| 641 | 23/64 | 46/64 | 23 | 14/32 |
| 757 | 32/64 | 57/64 | 25 | 25/32 |
| **Total** | **110/320** | **274/320** | **164** | **114/160** |

The two-step policies succeeded in both directions on 114 seed–pair combinations and in one direction on the other 46. The one-step policies succeeded in one direction on 110 and failed in both on 50. All 640 learned-policy runs reached the preparation step. In these runs, every correctly prepared entry led to a safe crossing and a finish. The entry condition alone does not guarantee those later commands.

| Sharp-block position | 6 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|
| One-step successes / 80 | 28 | 29 | 26 | 27 |
| Two-step successes / 80 | 71 | 67 | 68 | 68 |

The **primary criterion** required at least 192/320 two-step successes (60%) and at least four seeds strictly above 32/64. The result was 274/320, with all five above half. The **secondary criterion** required at least 32 additional successes overall and a positive difference on at least four seeds. The result was +164, with all five differences positive. The primary criterion implies the secondary: one-step policies can score at most 160 in total and 32 per seed. Passing both provides a single line of evidence.

## What the comparison establishes

The two-step score exceeded the one-step information ceiling by **35.625 percentage points**. A larger table restricted to the same one-step observations could never distinguish both branches in time. This is the strongest finding about information availability.

The measured advantage over the **learned** one-step baseline was **51.25 percentage points** (85.625% versus 34.375%). That gap includes the baseline's 15.625-point shortfall from its attainable ceiling. Seed 419 illustrates the distinction: the trained one-step table scored zero while the fixed one-step rule scored 32 on the same panel.

Table capacity and training exposure also differed. The one-step representation allowed 225 keys and visited 93; the two-step representation allowed 1,125 keys and visited 152–153. Across seeds, 27–36 versus 78–115 state–action pairs received only one to five visits. Equal decision budgets left different episode counts and state distributions. These results cannot assign the entire 51.25-point gap to preview alone.

Every test decision used a key previously visited during training: 14,566 one-step decisions and 18,252 two-step decisions. The study tests new combinations of ordinary blocks at familiar sharp-turn positions. It gives no evidence about unseen keys, new turn positions, or KartSim. The shared backgrounds and repeated seeds preclude treating the 320 outcomes per condition as independent trials. The thresholds are descriptive; we make no statistical significance claim.

## Verification status

An independent reviewer reconstructed the 939,770 recorded decisions, including 900,000 training decisions and 39,770 evaluation decisions with the analytical checks. The reconstructed updates, ten final tables with visit counts, and all 22 groups of statistics matched the archived outputs. This was a recomputation from recorded evidence. The reviewer did not rerun the experiment or generate new trajectories. The recorded candidates support the split checks; their sampling origin was not independently redrawn. Unrecorded random draws and unused candidate actions could only be checked for consistency with the prescribed schedule. A separate review verified the authorization for this run, confirmed normal completion from the execution receipts, and found that resource use stayed within the specified limits. The review did not test safeguards under failure conditions.

## When the turn direction became visible

This post hoc analysis examines a learned policy with two-step lookahead on synthetic routes. In all **46 failed runs**, the first observation that revealed the turn direction came too late to reach the required entry position. The vehicle crossed the boundary three steps later.

### Counting pairs and runs

Each pair used the same training seed, route background and turn location, with one run in each direction. Five seeds, eight backgrounds and four locations gave **160 pairs, or 320 runs**. The backgrounds were reused, so these counts describe the recorded runs without assuming independent samples.

| Directions that finished the route | Pairs | Successful runs |
|---|---:|---:|
| Both | 114 | 228 |
| Positive only | 13 | 13 |
| Negative only | 33 | 33 |
| Neither | 0 | 0 |
| **Total** | **160** | **274** |

### Three moments in the recorded sequence

Let `s` be the turn direction (`+1` or `−1`). The turn starts at `T` with curvatures `(0, 2s, 2s)`. A command takes effect one step later. Legal commands are `−1`, `0` and `+1`, and positions from `−1` through `+1` are safe. To stay within bounds through the turn, the entry position `u` and the commands issued at `T` and `T+1` must all equal `s`.

**T−2: One shared command could preserve both options.** Both runs in each pair had identical observations and commands through this step. Let `z` be the position reached at `T−2`. A shared command `b` makes the next position `y = z + b`. To reach `u = s`, the next command must be `s − y`. This is legal for both possible signs only when `y = 0`. Thus `b = −z` was the unique shared command that kept both entries feasible in each pair. The next command could then depend on the observed direction.

**T−1: The direction first appeared.** All 320 runs were still within bounds. In the 46 runs that failed, the position was already `y = −s`. Reaching the required entry would have taken a command of `2s`, outside the legal range. The recorded command was `s`, giving `u = 0`.

**T+2: The boundary crossing occurred.** Those 46 runs remained safe at `T` and `T+1`. All crossed the boundary at `T+2`, three steps after the direction first became visible.

### What the policy could identify

The analysis locates `T−2` retrospectively. The policy had no marker for that step. Its observation key `(x, p, c, d, e)` encoded position, pending command, current curvature and the next two curvatures. All **26/26 seed–key combinations** observed at `T−2` recurred at other steps under the same seed. Across seeds, **13/13 distinct keys** also appeared outside `T−2`. The observation alone could not uniquely identify that step in these records.

For each seed, we counted other decisions whose key matched any key seen at `T−2` under that seed. Counting both runs in full gave **7,011 matches among 17,932 non-target decisions**. Counting each pair’s shared prefix through `T−2` only once gave **4,747 matches among 12,612 non-target decisions**. This removed 5,480 duplicate decisions, including one target decision per pair (160 in total), so the non-target denominator fell by 5,320. Both runs counted separately from `T−1` onward.

These counts describe matches along the recorded trajectories. They do not tell us how many commands would change or what a change would cost in closed-loop operation.

The shared command establishes local entry feasibility. It does not show that changing a command would have saved any complete run or establish what caused the earlier choices.

### Did the command vary with `e` at `T−1`?

Yes, in **160/160 pairs**. Within each pair, the controller used the same frozen table without exploration. The observations shared `(x, p, c, d)` and differed only in `e` (`+2` versus `−2`). In **positive, negative** branch order, the commands were `(+1, −1)` in all 114 pairs where both branches finished, `(0, −1)` in the 13 where only the positive branch finished, and `(+1, 0)` in the 33 where only the negative branch finished. In **all 274 runs** where a legal command could set `u = s`, the controller issued that command.

This post hoc comparison shows that the recorded choices depended on `e`. There were only **16 distinct combinations of seed and observation pair**, each occurring 1–21 times, and **6 distinct observation pairs** across seeds. The 160 comparisons are therefore not independent evidence. No pair received the same command on both branches, so there is no same-command group for a win-rate comparison. These records cannot establish the causal effect of including `e` during training.
