# Two drivers, one simulated race

[Round two](round-two.md) · [Disturbance panel](driving-panel.md) · [Evaluation](../learn/evaluation.md)

**The home expert won all eight conditions. Both drivers finished every time.**
Neither sees rivals. This tests how two time-trial drivers respond to a change in
physics, not whether they know how to defend a position.

## Slot swap and rule switches

Use the [same frozen expert and eight-track generalist](driving-panel.md#reproduce-the-state-panel)
on `village_R01`, two laps, stock kart 0, 16 ms ticks, repeat 2. KartSim
`6c631c8` runs its offline JS race probe with neutral collision balance and
catchup off. No training, network play or manual interventions. The single-car
references were 102.640 s and 109.536 s respectively. Slot 0 is the first
entry in the simulator's lineup. The other driver occupies slot 1.

| Slot 0 | Contact | Slipstream | Expert (s) | Generalist (s) | Kart events per driver | Burst recipient |
|---|---|---|---:|---:|---:|---|
| Expert | Off | Off | 102.640 | 111.840 | 0 | Neither |
| Expert | Off | On | 102.640 | 110.672 | 0 | Generalist |
| Expert | On | Off | 104.608 | 114.736 | 41 | Neither |
| Expert | On | On | 103.824 | 114.736 | 41 | Expert |
| Generalist | Off | Off | 103.168 | 109.536 | 0 | Neither |
| Generalist | Off | On | 103.168 | 109.536 | 0 | Neither |
| Generalist | On | Off | 103.568 | 111.072 | 1 | Neither |
| Generalist | On | On | 103.568 | 124.928 | 1 | Generalist |

Switching contact on changed **both** position traces and times in every
matched comparison. Simulator contact events can span many ticks: 41 is not
necessarily 41 distinct crashes. With the generalist in slot 0 and contact on,
adding slipstream produced one burst, 162 rather than 2 wall events and a
13.856 s slower finish for that driver. We did not isolate which subsequent
steering actions caused this loss. In another grid and rule combination a
burst instead accompanied a faster finish. Do not estimate a general win
probability from eight deterministic settings on one home track.

## Reproduce

```bash
just race-duel --expert "$EXPERT" --generalist "$GENERALIST" --out runs/duel-r2
```

Use trusted local PPO checkpoints and a prepared workspace. The runner
exports temporary drivers, checks the lineup and rules and writes `summary.json`.
All eight settings reproduced on a second pass (outcomes, timing, event counts
and hashes of sampled rounded positions). Repeats are not additional samples.
A tie stays a tie; two non-finishes award no win. Upstream's multi-car mode
is not the faithful solo replay path. It is not a validation of online physics,
team scoring or learned tactics. The pinned `race-probe-check` also passed its
controlled contact, finished-car exclusion and slipstream checks before a
second batch that reproduced the full summary. Next: test a policy with rival
observations against an opponent-blind control.

## Before 2v2: a tie is a test case

**Rule audit, not a team experiment.** The pinned speed-team server assigns
10, 8, 6 and 4 points to the first four finishers. Non-finishers get zero.
The frozen roster determines the team, even if a finisher subsequently leaves.
First and fourth therefore tie second and third, 14–14. The result snapshot
selects team 1 on equal points, but neither team receives the win bonus.
Record the upstream field separately; the research win metric must call this
a draw even after swapping team labels. Otherwise a policy could appear to
improve just by being assigned to team 1.

The server also accumulates shared charge in units of 8,000 per full gauge,
broadcasts the full target and resets the accumulator. Test the threshold,
reset and delivery to both teammates before using it as a training signal.
These checks come from the pinned [team charge](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/server-go/internal/game/lobby/lobby.go#L1969-L1980),
[rank scoring](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/server-go/internal/game/lobby/lobby.go#L2047-L2079)
and [reward tie handling](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/server-go/internal/game/lobby/lobby.go#L2306-L2318).
The two-driver probe does not implement this team contract.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
