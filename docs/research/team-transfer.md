# Test whether teammate labels help a frozen driver

[Shared-gauge training](team-learning.md#shared-blue-boost-separate-environment-and-new-pilot) · [Scoring and ties](duel.md#before-2v2-a-tie-is-a-test-case)

Use `just team-transfer` to ask a narrow question: **given the true gap, peer
geometry and boost state, does identifying the teammate in the sorted peer
rows improve team points?** This is a test-time intervention on one driver,
not a comparison between independently trained blind and visible policies.

## Run the fixed panel

Use a prepared offline JS workspace at KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`
with `village_R01`. No downloads, training, checkpoint selection or upstream
refresh are needed. Supply trusted local inputs:

- The frozen home expert, `$EXPERT`
  (SHA256 `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`).
- `radio.pt` and `summary.json` from `runs/team-gauge-r4-{11,21,31}`. Each
  final adapter used 32 rounds of 128 world decisions against the home expert.
  The loader checks the seed, track, pin, shared-gauge format, rounds and
  parent and adapter digests. Do not substitute a gap-only or blind adapter.
- `runs/r2-clean/single.pt` and `runs/r2-clean/eight.pt`. In each race one
  of these greedy policies drives **both** rival seats. The loader rejects
  identical rival actor weights, not just identical checkpoint files.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
just test tests/test_team_transfer.py tests/test_team_learning.py tests/test_team_probe.py
just team-transfer --init "$EXPERT"
```

The default output is `runs/team-transfer/summary.json`. Use a fresh directory
such as `--out runs/team-transfer/repeat` for a repeat. Check `sha256` and
`pin` before comparing runs. `seconds` is elapsed time, not simulated time.

## What is paired?

Run one `TeamRaceEnv` worker, stock karts, two laps, shared gauge, collisions
and slipstream on, catchup off, 300 s limit. The roster never changes. Swap
the actual policies between grids A (focal 0, partner 2) and B (focal 1,
partner 3), rather than rescoring one trajectory. The track and both grids
were seen during training. The opposing policies are new to this matchup;
this is not a held-out track test.

For each of the three adapter seeds, cross both rivals with both grids.
Repeat that panel for each frozen partner:

- `shared`: the same adapter with normal teammate information.
- `expert`: the unadapted home expert on its own state, with no peer input.

That gives **4 pairs per seed per partner, 12 per partner, 24 pairs / 48
races**. Starts are deterministic (`reset(seed=999)` does not randomize the
world). Only three training seeds vary. Do not treat grids, partners, or
individual decisions as independent training replicates.

Each pair runs two complete races from reset. `normal` uses the original
actor context. `masked` zeros only the focal driver's seven sorted teammate
flags. The flag row remains present. Keep the real route gap, gauge, blue
slots, lock, state, geometry, masks, partner inputs and physical roster.
Do not use `context(..., False)`: it also removes the gap and boost channels.
An unchanged policy can react differently after trajectories diverge.

## Results with different partners and rivals

All 24 matched pairs ran (48 races, 117.1 s on one CPU thread). Scores below
sum learner points; a positive change would favor the normal teammate flags.

| Partner | Normal / masked points | Normal better / tied / worse | Changed commands / exposures |
|---|---:|---:|---:|
| Shared adapter | 178 / 188 | 1 / 7 / 4 | 137 / 38,778 |
| Frozen expert | 178 / 190 | 1 / 7 / 4 | 162 / 38,764 |

With the same adapter as partner, normal minus masked score differences by
seed were −4, −2 and −4. With the frozen expert they were −6, −6 and 0.
Three rival timeouts occurred, all in masked races with the expert partner.
Restricting to the 21 pairs with no DNF on either side, normal identification
still cost 14 points and added 167 pair-contact ticks. The adapter reacts to
the flags, but these data do not support a score advantage or intentional
cooperation. Compare the [independent rival and slipstream intervention](traffic-transfer.md).

## Read the output

`rows` contains both races for each `(partner, seed, rival, team)` key.
`points` and `dnf` use candidate–rival order. `finish_ms` and `outcome` use
**grid slot** order. Rank points are 10/8/6/4; DNFs earn zero and have a
null time. Equal points are draws regardless of `snapshot_winner`. `contacts`
counts grid-wide pair-contact ticks, not distinct crashes or responsibility.

In `summary`, compare `all` with `all_finished` for each partner. The latter
requires all four cars to finish **both** races. `clean_mean_ms` averages
the two cars on each side over exactly those pairs. Report both denominators:
conditioning on finish can itself select on the intervention. Never count a
rival timeout as evidence of a deliberate tactic.

`delta_points` and `delta_contacts` are sums of normal minus masked, not win
rates. `better_equal_worse` compares the candidate team's own score across
arms. Mark a negative point difference as an adverse result even if the team
won several races. Check for sign reversals by training seed:

```bash
jq '.rows | group_by(.partner,.seed)[] |
  {partner: .[0].partner, seed: .[0].seed, pairs: length,
   delta: (map(.normal.points[0] - .masked.points[0]) | add),
   complete: (map(select((.normal.dnf + .masked.dnf | add) == 0)) | length)}' \
  runs/team-transfer/summary.json
```

`changes / exposures` answers a different question. Before each normal step
with a live focal driver and a marked teammate, query the same actor again
on the same state with only the flags removed. Count one change if any of
the five greedy command heads changes, not a logit shift or a different
command later in another race. A changed command need not alter physics.
Sensitivity alone does not establish a score benefit, complementary roles
or learned cooperation. Masking can also create unfamiliar inputs, and the
true gap can still reveal identity. Test a count-preserving label permutation
separately before attributing an effect to correct identification alone.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
