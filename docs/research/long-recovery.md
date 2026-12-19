# Reproduce the Village R05 long-recovery test

[Donor protocol](donor-recovery.md) · [Recovery](../learn/recovery.md) · [Matched histories](recovery-forks.md)

Can a brief steering release at the first slow wall after +100 m save a race
without losing an existing finish? Use **all nine** effective donor disturbances,
not just the six known failures. The release is an external intervention, not
an autonomous skill learned by PPO.

## Run offline

Use the donor's prepared JS workspace, local KartSim checkout at
`6c631c8ca1c8ad5986823602b1b5da181052a9e4`, Node, installed Torch environment
and archived donor plan and summary. The script checks both input hashes, the
track and the frozen `slow-91` actor (`6df3d4dd8b32`, parent `36b5a5e11e98`)
before loading CPU tensors with `weights_only=True`. Use a fresh output folder.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
just test tests/test_long_recovery.py tests/test_donor_recovery.py -q
just long-recovery --source runs/donor-recovery \
  --actor runs/r9-retry-91/out/study/slow/actor.pt \
  --workspace runs/first-visits-b/workspace --out runs/long-recovery-repeat
```

1. Check the clean JS recording (164.704 s, 5,147 decisions). Use official
   starts, kart 0, seed 999. Force only the steering head for eight decisions
   at each original offset; 100 left was unchanged and stays excluded. Require
   the archived deterministic PPO scores, terminal metrics and finish hashes.
2. Count completed decisions. Mark the first gain of 100 m over release within
   375 decisions. Strictly afterward, record the first nonterminal wall and
   first deficit of at least 100 m against clean at the same decision. Do not
   extend clean beyond its finish or treat terminal auto-reset as a contact.
3. At the first later wall with `abs(forward_speed * 216) < 20` km/h, clear
   steering for the next eight live PPO commands (256 ms), once. Require equal
   actions, observation bytes and progress through the trigger from fresh
   starts. Keep unchanged pulses and non-triggers; match the full race if no
   trigger. Replay every finish on fresh JS and require the complete trace.

## Check a reproduction

Read `summary.json`. The three event columns below are PPO decision counts,
not metres. The pulse column gives the matched cut and changed commands out
of eight. Times are verified seconds; `S` = `stuck`, `N` = `noProgress`, with
terminal progress in metres rounded to two decimals.

| Offset | +100 m | Wall | 100 m behind | Pulse | PPO | Release |
|---|---:|---:|---:|---:|---:|---:|
| 32 L | 90 | 159 | 774 | 618 / 8 | S 2854.14 | 164.032 s |
| 32 R | 91 | 159 | 1914 | 622 / 6 | 174.992 s | N 2865.03 |
| 64 L | 132 | 583 | 4809 | 653 / 4 | 163.728 s | N 2870.52 |
| 64 R | 128 | 148 | 444 | 1373 / 8 | 160.800 s | 178.960 s |
| 100 R | 192 | 394 | 1649 | 697 / 8 | S 2714.97 | N 5680.97 |
| 160 L | 230 | 256 | 1913 | 597 / 8 | N 2864.49 | N 6478.32 |
| 160 R | 227 | 248 | 1914 | 662 / 8 | N 2879.07 | N 2839.49 |
| 240 L | 326 | 599 | 1907 | 1820 / 7 | N 2861.56 | N 6492.43 |
| 240 R | 343 | 617 | 811 | 659 / 8 | N 2051.36 | N 2865.38 |

Expect 19 drives and six replays (99,021 decisions; 47.126 s in the reference
run, one CPU inference thread). Check the two rules frozen in `plan.json`:

- **Diagnosis:** require at least two PPO DNFs with the deficit and a changed,
  prefix-matched pulse. All six qualify; 160 L/R and 240 L first fall behind
  at 2,842–2,863 m. All three PPO finishers also cross the deficit threshold.
  Neither the deficit nor that cluster identifies a unique cause.
- **Benefit:** require a verified rescue and zero lost finishes. Reject the
  default release: 3/9 to 2/9, one rescue, two losses, zero non-triggers and
  zero unchanged pulses. The retained finish costs 18.160 s. Four paired DNFs
  go farther; 160 R loses 39.59 m. At 975.23 and 982.70 m the two 32-offset
  pulses have opposite effects; similar progress is not a matched state.

These correlated runs reuse one exposed development layout and one start.
No training, split change or reserve evaluation. Require a new paired test
preserving existing finishes before adopting any more selective rule.
