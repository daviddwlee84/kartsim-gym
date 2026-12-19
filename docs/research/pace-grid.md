# Choosing opponents by solo pace

[Scratch policies](scratch-screen.md) · [Racecraft definitions](racecraft-probe.md) · [Matched starts](pass-forks.md)

Use this baseline to check whether a driver gets chances to pass or defend
**before** training it to react to opponents. Matching race times is a cheap
screen. Two drivers can finish seconds apart without meeting in a corner.

## Freeze the field before racing

Start with the six final scratch actors (no parent, 128 updates and 5,242,880
training decisions each). Use the verified, full, unmirrored solo finish on
`village_R01` in the practice kart, not the best training lap or a score
averaged across roads. Home is a training road for both curricula.

Keep Eight 142 fixed. Admit a rival when the absolute time difference is at
most 5% of **the focal time**, using integer milliseconds. For 144.960 s the
inclusive interval is 137.712–152.208 s. Exclude the focal initialization seed
and reserve Single 141 for training only, even if it would pass a pace screen.
Never select again using duel outcomes.

| Actor | Solo seconds | Role |
|---|---:|---|
| Eight 142 | 144.960 | Focal |
| Single 141 | 136.496 | Only initial training rival; also outside the band |
| Single 142 | 140.336 | Excluded: same initialization as focal |
| Eight 141 | 137.776 | Evaluation |
| Single 143 | 139.376 | Evaluation |
| Eight 143 | 143.008 | Evaluation |

Held out means **actor identity** for later training. Eight 141 shares a seed
with the training rival, and both 143 actors share a seed. The three rivals
are not three independent seed replications.

## Run the blind control

With the original, counterpart and paired scratch studies and their matching
solo scores available locally, run `just pace-grid`. Use `just pace-grid --out
runs/pace-grid-repeat` for a fresh output directory. The command checks the
score digests, plans, actors, Home replays and track against the pinned JS
workspace (`6c631c8`). It freezes `plan.json` before racing and writes only
per-seat aggregates to `summary.json`. Only digest-verified flat tensor states
are loaded with `weights_only=True`.

Use one CPU thread, no updates, two stock karts, contact and drafting on.
Run each opponent once in each grid order (six races, 300 s cap per race in
simulation time). Seed 999 identifies the evaluation convention; the official
grid is deterministic. Both actors choose greedy actions from their own solo
state. Only the observer reads peer geometry. A seat swap is not a new seed.

## Read the denominators

Keep both finish times, including retirements, and contact ticks for each
seat. `joint` counts 32 ms decisions while both karts are active; `following`
counts sustained aligned trailing decisions, not drafting bursts. A closing
setup lasts 16 decisions. Score the next 96 only if both karts keep moving
throughout. Count short and interrupted windows separately. A clean window
adds no pair-contact ticks from the first setup sample to the last follow-up.
Use the [probe's pass and retention criteria](racecraft-probe.md) unchanged.

Sum `clean_success` and `clean` separately across seats **within each rival**.
For example, Eight 141 provides 166 following decisions but no clean pass
window. That conversion rate is undefined, unlike the zero successes from two
clean chances against Single 143. Do not pool rivals to fill an empty cell.
Require clean exposure against every rival before comparing tactics. If a role
has no opportunities, design a separate matched-start test rather than dropping
that rival. The blind control cannot establish opponent awareness.

## Blind controls and exposure limits

Both cars finished all six races. The focal actor lost every race, a reversal
of the previous [win ceiling](independent-duels.md). Times alone did not
establish a competitive balance. Pool the two slots only within each rival.

| Rival | Focal wins | Following decisions | Contact ticks | Clean passes | Clean retentions |
|---|---:|---:|---:|---:|---:|
| Eight 141 | 0/2 | 166 | 4 | 0/0 | 0/0 |
| Single 143 | 0/2 | 317 | 76 | 0/2 | 0/0 |
| Eight 143 | 0/2 | 688 | 45 | 0/6 | 3/4 |

The pool fails the all-rivals clean-exposure gate. Keep all rivals; do not
count a zero denominator as a zero rate. A subsequent adapter screen on these
same drivers can measure development behavior, but cannot retroactively make
this baseline satisfy the gate.

## Separate progress-only adapter protocol

Use Eight 142 as the frozen base and Single 141 as the sole frozen training
rival. The matched scratch actors are tensor-only exports. Load with restricted
weights and check SHA256 before wrapping for training. There is no inherited
return variance: use the same unit scale for both arms. Train a 64-unit residual
adapter for 128 rounds of 128 decisions, four epochs (512 optimizer steps),
seeds 161, 162, 163. Change seats at reset. No collision bonus or penalty,
rank reward or explicit passing incentive. Both actors observe only the ego
state in the blind control, and only the learner sees peers in visible training.

Use each final checkpoint without selection. Compare blind, visible and visible
masked at test time on the three fixed opponents and both grids, 54 races total.
The rivals are held out of adapter training, not of research inspection. Eight
141 shares an initialization seed with the training rival, while the two 143
rivals share a seed with each other. Do not claim three independent lineages.
Compare pass and retention only on setups where both cars finished in every
condition; keep all starts in the win and contact denominators. Before crediting
peer information require more two-finisher wins and higher clean pass conversion
than both controls without additional contacts or DNFs. Empty exposures do not
qualify. This is exploratory because the pre-training exposure gate failed.

```bash
just pace-train --init "$EIGHT_142" --trainer "$SINGLE_141" --out runs/pace-train
just pace-score --study runs/pace-train --out runs/pace-score
```

## Diagnostic matched prefixes

Use `just pace-score --forks` with the same study and a different output path.
Begin from the original blind solo pair, not the adapted driver. For each of
six grids select the first three non-overlapping closing setups at most,
regardless of later success or interruption. Record any omitted setups.
Replay both actors through the setup and check packet equality. At the final
setup frame start each of the three trained visible adapters in turn, with
true geometry, presence alone or no peers. Follow each branch for 96 decisions.
Require more clean passes without more contacts than both controls and preserve
the per-rival opportunity counts. These are matched local tests, not race wins.

## Adapter results: perception changed behavior, not wins

The six matched learners used 98,304 total learner decisions. The CPU wrapper
took 486.6 s including transfers. Checkpoint hashes, unchanged base tensors,
trainer identity, optimizer steps and budget were checked before evaluation.
There were 54 full races with no ties or rival DNFs. Four of 18 setups had a
focal DNF in at least one arm. Keep all 18 in the win and contact denominators;
compute following, bursts, passes and retention on the 14 common setups only.

| Arm | Wins / 18 | Focal DNF | Contacts | Following / behind | Bursts | Clean passes | Clean retentions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blind training | 3 | 3 | 215 | 1,459 / 3,691 | 27 | 1/7 | 2/2 |
| Visible | 1 | 1 | 224 | 1,404 / 3,703 | 29 | 0/8 | 0/1 |
| Masked at test | 1 | 0 | 183 | 1,347 / 4,079 | 33 | 0/9 | 0/2 |

Masking the visible policy on the same states changed 5,136 of 77,959 exposed
proposals; the blind control changed 0/78,439. Focal wins by seed 161/162/163
were 0/2/1 blind, 0/0/1 visible, and 0/1/0 masked. The sole visible win came
against Eight 143. The actor reacted to peers, but the promotion gate failed.
These scratch-based duels have different parents, opponents and value scales
from the earlier expert-based studies; do not compare their win rates directly.

### Same-opportunity results

The six grids produced 19 closing setups; the cap retained 11 and omitted eight.
Two grids had none. With three adapter seeds there were 33 paired comparisons,
not 33 independent initial states, and 99 branch simulations. All three modes
made **0/33 clean passes**. Visible, presence and masked incurred 71, 70 and
69 contact ticks respectively and 19, 19 and 21 interrupted windows. None was
short. Retain interrupted opportunities as failures. These tests cannot show a
clean advantage when no actor converts the setup. Consider challenge training
before trying to rank the three input conditions by more raw race wins.
