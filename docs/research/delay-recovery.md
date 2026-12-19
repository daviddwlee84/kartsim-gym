# Recovery while the input fault persists

[Same-history controls](recovery-forks.md) · [Recovery lesson](../learn/recovery.md) · [Research log](../index.md)

**A feedback wrapper rescued the known 64 ms failure without removing the delay.**
This is not a new learned skill of the frozen PPO. No teacher, reset or prerecorded
commands controlled the live run. The original driver alone still failed.

See [why commands in flight matter](../learn/delay.md) for a worked example.

## What changed?

The [eight-track generalist](driving-panel.md#reproduce-the-state-panel) normally
observes the last command **applied**. With a two-decision delay the next two
commands are already in flight. On wall contact with absolute forward speed
below 20 km/h, `queue` copies the current state, projects only its five input
echoes through the pending proposals, and asks the **same** policy to act
on that copy. All other features remain current. This is not a prediction of
future physics. It assumes a known fixed delay and access to the driver's own
proposal history. The other guards use the same trigger and modify one head.

The known failure branches after 3,258 decisions, at first wall contact beyond
6,000 m. The cut is diagnostic, not part of the controller. All five runs had
identical proposals, executed commands and post-step observation bytes through
the cut (SHA256 `fc5ae5084f4d9d09f1c560b14d0a5d3d14d80bdc428944437b18fed4015796ba`).
The pending flat commands were 13 then 3. Replay rebuilds the queue by feeding
proposals through the delayed actuator; every applied command is checked.

| Continuation after contact | Guard edits | Later wall decisions | Peak gain in 12 s | Result |
|---|---:|---:|---:|---|
| Unmodified | 0 | 14 | 0 m | `noProgress` at 6,030.898 m |
| Queue-aware echo | 2 | 11 | 459.515 m | 131.856 s |
| Hold reverse | 7 | 8 | 465.364 m | 132.992 s |
| Engage drift | 7 | 16 | 0 m | `noProgress` at 6,030.106 m |
| Release steering | 8 | 11 | 555.062 m | 131.280 s |

Edits compare proposals on the same state, not entire trajectories after they
diverge. The first different executed command for `queue` was 41 decisions
past the cut (zero-based offset). The same guard finished in 131.856 s when
enabled from the official start, at the 5,900 m approach or even 32 decisions
after contact. **These are not four independent recoveries.** At the late cut
all three direct action guards failed.

## Continuous operation from the official start

The two queue edits at 64 ms were proposed at zero-based decisions 3297
(flat command 88 → 94) and 3305 (76 → 88). These are logged **outputs**,
not instructions embedded in the controller. In the first edit the booster
head changed; in the second the exceed head changed. Steering stayed the same.

| Fixed delay | Unmodified | Queue-aware | Reverse | Drift | Release steering |
|---|---:|---:|---:|---:|---:|
| 32 ms | 119.520 | 119.520 | 123.200 | 119.520 | 119.168 |
| 64 ms | DNF | 131.856 | 132.992 | DNF | 131.280 |
| 96 ms | 139.056 | 139.056 | 141.008 | 136.992 | DNF |
| 128 ms | 144.352 | 144.352 | 144.352 | 144.352 | 144.352 |
| 160 ms | 164.800 | 164.800 | 159.360 | 164.800 | 154.256 |
| 192 ms | 186.256 | 187.376 | DNF | 188.448 | 195.456 |

Times are seconds. All DNFs were `noProgress`. The original 32/64/96 ms panel
and 64 ms forks reproduced on re-execution. The longer delays were added
**after** seeing those results. `queue` finished 6/6 settings versus 5/6
unmodified but made no edits at 96 or 128 ms and cost 1.120 s at 192 ms.
This is one extra finish, not evidence for a general success probability.

## Reproduce

Use the original generalist checkpoint, not the compact inference export. Its
SHA256 is `21699ee944088bb104d969aa49bb8a8e2eeaa584135759a18b3deb277b3fdbd6`.
The simulator is pinned at `6c631c8`, strict native, one worker, `village_R01`,
stock kart 0 and seed 20700. The thresholds and interventions are exploratory
on a known failure. Repeating a deterministic official start with another
seed does not constitute an independent replication.

```bash
just delay-recovery --generalist "$GENERALIST" --out runs/delay-recovery/reproduction
```

## Transfer with the queue intact

`just delay-recovery --generalist "$GENERALIST" --transfer --out runs/delay-transfer-r4`
uses the frozen historical generalist and the same 20 km/h contact trigger on
all five development layouts and karts 0, 1398 and 83. Each pair uses the
official start and an uninterrupted 64 ms delay (seed 20700). The proposed
and applied actions and full observations agree up to the first change.

| Layout | Original finishes | Queue-aware finishes |
|---|---:|---:|
| `village_R01` | 2/3 | 3/3 |
| `village_R01_rvs` | 0/3 | 0/3 |
| `village_R12` | 0/3 | 0/3 |
| `china_R07` | 2/3 | 2/3 |
| `wkc_R04` | 2/3 | 3/3 |

Beyond the known home case this is **one extra finish in 14 pairs** with
no lost finish. On WKC kart 1398, six edits changed a `noProgress` at
8,221.058 m to a 142.080 s finish. Two pairs had no edits. The six shared
finishes had three ties and three slower queue runs (+0.864, +4.112 and
+3.568 s). The rule is not a universal speed improvement. These are
additional conditions on familiar layouts, not independent training seeds.

## Infer the queue without reading the simulator delay

The `inferred` arm of the same two commands uses `EchoDelay`. It starts
with candidate delays 0–6 decisions. After each step, simulate only the input
echo for each still-possible lag using the recorded **proposals**, and remove
lags inconsistent with the next state's five input fields. The first proposal
is repeated during queue fill, as in the actuator. If the lag is ambiguous or
inconsistent, use the ordinary policy; once unique, lock it for this race.
The controller never reads the actual delay, monitor or actuator queue. Those
are used by the evaluator to simulate and audit the fault. The controller
receives no new privileged state, but it does need exact input echoes.

| Fixed delay | First identified after decision count | Home finish (s) |
|---|---:|---:|
| 32 ms | 3 | 119.520 |
| 64 ms | 4 | 131.856 |
| 96 ms | 5 | 139.056 |
| 128 ms | 6 | 144.352 |
| 160 ms | 7 | 164.800 |
| 192 ms | 7 | 187.376 |

The inferred controller finished 6/6 on the home sweep. In the 15 existing
64 ms transfer cases, every lag was identified after four decisions. Every
proposed action, executed action and resulting trace matched the known-delay
controller; the outcome was again 8/15 rather than the baseline 6/15. These
are **the same conditions**, not extra independent wins. This is exact
system identification under a bounded deterministic delay model, not GRU
learning. Identical repeated actions may never disambiguate lag. The upper
bound itself helps identify a delay of six. Variable delays, lost commands,
noisy echoes and pure camera input are outside this contract.

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
- [13 · Delayed actions](../learn/delay.md)
<!-- related-lessons:end -->
