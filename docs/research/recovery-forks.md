# Can the same driver escape after contact?

[Home stress pilot](driving-panel.md#home-only-stress-pilot) · [Recovery lesson](../learn/recovery.md) · [Research log](../index.md)

**Yes when the input fault stops in these three cases; no while it continues.**
The frozen eight-track generalist finished all three races when the actuator
returned to normal immediately after wall contact. No one changed its policy,
steered for it or reset its position. The original persistent faults produced
three `noProgress` failures. A fixed clean input sequence also failed all three
after the fault stopped. This is a development diagnostic, not a new finish rate.

## Same history, different continuation

We selected the three [known failures](driving-panel.md), not random trials.
The condition is sticky actions with probability 0.25 for seeds 20402 and
20411, and two decisions (64 ms) of delay for seed 20700. All use stock kart 0,
`village_R01`, two laps from the official start with default simulator assistance,
one strict native worker and deterministic inference. The three undisturbed
reference runs reproduced 109.536 s. They are the same policy, not independent
training seeds. No updates, reward changes, external rescue or new tracks.

| Seed | Original failure (m) | Decisions | Changed commands | Wall cut | Progress at cut (m) | Signed forward km/h |
|---|---:|---:|---:|---:|---:|---:|
| 20402 | 6,037.881 | 3,046 | 551 | 2,895 | 6,037.803 | −116.964 |
| 20411 | 6,037.769 | 3,024 | 524 | 2,874 | 6,037.938 | −110.126 |
| 20700 | 6,030.898 | 3,408 | 2,342 | 3,258 | 6,037.849 | 2.413 |

Branch at the first nonterminal post-step observation with `wall_contact`
and progress ≥6,000 m. The cut counts already applied decisions. Replaying
the generalist's **proposals** through the seeded wrapper restores delayed
commands or sticky-action history. Before switching, require exact agreement of
every applied command, all 82 observation features byte for byte, progress,
timing and outcomes with the original run. Matching the observed state and
history is not an independent comparison of hidden engine memory.

**On** keeps the original fault and queue. **Off** bypasses the wrapper for
every subsequent step, discarding any pending commands. **Expert** hands off
to the home specialist; these are assisted diagnostics. **Tape** starts once
at the nearest clean post-step progress and executes the remaining clean
commands in order. The alignment uses privileged progress once and does not
match pose or speed. All three wall alignments were within 0.8 m. Exhausting
a tape is reported separately; no tape exhausted here.

| Wall cut | Generalist on | Generalist off | Expert on | Expert off | Tape off |
|---|---|---|---|---|---|
| 20402 | DNF | 119.168 s | 116.608 s | 116.272 s | DNF |
| 20411 | DNF | 118.496 s | DNF | DNF | DNF |
| 20700 | DNF | 129.664 s | DNF | 127.952 s | DNF |

Times include the entire disturbed prefix. Every DNF here was `noProgress`.
For generalist off, the first command differing from the failed trajectory
came at offsets 1, 21 and 1 after the cut (zero-based). All twelve alternatives
changed actual commands. On 20411 even an undisturbed expert failed, although
the original driver recovered. A faster time-trial specialist is not necessarily
the right takeover policy.

## Timing sensitivity

Cells show **local passes / whole-race finishes**, each out of the same three
failures. A local pass requires gaining 100 m over the fork position within
375 decisions (12 s), not simply finishing eventually.

| Cut | Generalist on | Generalist off | Expert on | Expert off | Tape off |
|---|---|---|---|---|---|
| First crossing of 5,900 m | 3 / 0 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 0 |
| Wall cut | 0 / 0 | 3 / 3 | 1 / 1 | 2 / 2 | 0 / 0 |
| 32 decisions after wall (1.024 s) | 0 / 0 | 3 / 3 | 1 / 1 | 0 / 0 | 0 / 0 |

The early local metric ends **before** the obstruction. Even the failing tape
passes it. Late expert intervention was not reliable either: on the delay
trajectory, keeping the queue led to a 134.032 s expert finish, while discarding
it led to failure. These cuts share prefixes and sometimes identical suffixes;
they are not nine independent recovery events. The result supports feedback
after release, not an autonomous change of strategy, a remedy for persistent
delay, or the superiority of any new training recipe. A confirmation test needs
fresh seeds, previously unselected incidents and unchanged-fault evaluation.

## Reproduce

Use the [two historical checkpoints](driving-panel.md#reproduce-the-state-panel),
not the shorter matched-budget runs. KartSim `6c631c8`, one CPU thread, 17.61 s
for the three clean references, three failures and 36 branched rollouts in
this run. Supply the trusted local checkpoint paths and a new output directory:

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0 \
  just recovery-forks --expert "$EXPERT" --generalist "$GENERALIST" \
  --out runs/recovery-forks
```

`summary.json` records checkpoint, track and cut-observation hashes, the first
executed difference from the original failure, whether all commands were
identical, and local and terminal outcomes. The runner refuses mismatched
checkpoints, wrong simulator checkout or historical failures that do not replay.

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
