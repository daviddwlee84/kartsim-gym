# Does seeing the rival help convert the same passing opportunity?

[Matched duels](matched-duels.md) · [Racecraft counters](racecraft-probe.md) · [Research log](../index.md)

**Measured: no clean pass changed hands.** From identical two-kart prefixes,
visible, presence-only and masked each converted the same 1 of 20 first
setups. Restricting selection to the first historically scored challenge
instead gave the same 2 of 19 in every arm. These are overlapping panels,
not 39 independent opportunities. Neither met the `pass-fork` gate.

## What is matched?

[R8](matched-duels.md) compared whole races. Different drivers could reach
different challenges. Here the **same** visible adapter drives up to the
fork, including in the two ablations. From that point only its peer input
changes. Visible keeps the eight relative features and mask. Presence zeros
the features but leaves the mask intact. Masked clears the mask, so the
encoder sees neither features nor presence. Both drivers act greedily in
closed loop after the fork. The rival still gets its own state, not a replay
of its future commands.

Use the final R8 visible adapters (training seeds 81, 82, 83), both slots
against each of `single-2`, `eight-2`, `single-3`, `eight-3`, and the original
frozen home expert. This is **development** on familiar `village_R01` with
related historical opponents, not held-out transfer. No training, new tracks
or checkpoint selection. One JS worker, two practice karts, collisions and
slipstream on, catchup off, deterministic grid (`reset(seed=999)`). KartSim
`6c631c8ca1c8ad5986823602b1b5da181052a9e4` must match the local checkout,
R8 plan and adapters. SHA256 prefixes in the above order are:

- Adapters: `fa01eef7505f`, `00657d92cb18`, `2b2d2fcdbd08`.
- Rivals: `c288d434a14a`, `19f06ef79752`, `9287f5646340`, `3f4b67b6192e`.
- Expert: `222295679c57`. The training rival is not run here.

Check the full file hashes against the R8 training summaries and plan before
loading with `weights_only=True`. Check the embedded base against the parent.
Recompute every visible race locally and compare its complete result and
behavior row to R8. **24/24 matched**; R8 does not supply step-level traces.
The script flags mismatches and always constructs an entirely local panel,
never substituting historical outcomes or fork indices for local ones.

## Selection and scoring

1. **First setup** is the first run of 16 jointly active observations where
   the driver is 5–20 route metres behind, within 22 m in space, and closes
   at least 1 m from first to last. Each kart must advance at least 0.32 m
   per decision without rescue. This needs no future information. Four races
   had no setup. Of the 20 that did, five had interrupted continuations;
   keep them as failures with their contact costs.
2. **First scored** separately takes the first `scored` pass window in the
   visible [probe](racecraft-probe.md), irrespective of success or contact.
   This conditions on 96 future moving frames under visible. Four of those
   five interruptions had a later scored opportunity; one did not. Thus 15
   forks are shared and four are replacements. Never reselect by branch.
3. Frame `t` precedes command `t`. For setup start `s`, replay both applied
   commands in slot order from reset through `s + 14`. Compare **every**
   observation and info packet for both karts byte for byte, including reset
   and the final setup state `s + 15`. Start the intervention there. The
   next 96 actions produce observations `s + 16` through `s + 111`, exactly
   the original future window (3.072 s). Also require the visible commands
   and packets to reproduce the local continuation. Any mismatch aborts.
4. A clean pass requires both karts moving throughout, a crossover within 2 m
   of route order and 8 m of physical separation, a lead of at least 5 m for
   the last 16 observations, and zero new pair-contact ticks. Cost is the
   cumulative contact delta from the **fork**, not from the beginning of the
   setup. Count the final action. A stall, rescue or short window is a failure,
   not an exclusion. Continue through interruptions while both are active;
   if either retires, keep cost through retirement. All 24 distinct forks ×
   three arms reached 96 steps; all prefix and visible replay checks passed.

**Gate:** more clean conversions and no more contact ticks than **each**
control, both overall and separately against at least two rivals.

## Paired results

Cells use visible / presence / masked. The same denominator applies to every
arm. Interrupted counts are identical across arms; no short windows occurred.

| Selection | Forks | Clean passes | Contact ticks | Interrupted per arm |
|---|---:|---|---|---:|
| First setup | 20 | 1 / 1 / 1 | 2 / 2 / 2 | 5 |
| First scored | 19 | 2 / 2 / 2 | 4 / 4 / 3 | 0 |

Both breakdowns below show **clean passes / opportunities** for any arm.
Seed and rival rows regroup the same forks.

| Group | First setup | First scored |
|---|---:|---:|
| 81 | 0/6 | 0/5 |
| 82 | 1/8 | 2/8 |
| 83 | 0/6 | 0/6 |
| `single-2` | 0/6 | 0/6 |
| `eight-2` | 1/3 | 1/3 |
| `single-3` | 0/5 | 0/5 |
| `eight-3` | 0/6 | 1/5 |

Both conversions came from seed 82, slot 0: `eight-2` at setup start 163
and, only in the first-scored panel, `eight-3` at 1214. The only difference
in contact cost came at seed 81, `single-2`, slot 1, start 2479: one tick
for visible and presence, none for masked. All three failed to pass there.
No rival cleared the gate. The evidence does not support promoting geometry
for conversion. It cannot rule out effects on **creating** opportunities,
later challenges or whole-race wins. Few conversions and shared lineage
also make this a weak test of equivalence. Equal scores need not mean equal
commands. Test opportunity creation separately before crediting it to vision.

## Reproduce

Use a prepared local workspace and the R8 duel directory (plan, seed rows,
visible summaries and final weights), R5 rival files and R2 expert at the
script defaults. Use a fresh ignored output directory. The `just pass-forks`
recipe runs the script; for downloaded artifacts use this isolated invocation
from the trusted child checkout, adding only its scripts directory:

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
just test tests/test_pass_forks.py tests/test_racecraft_probe.py tests/test_matched_duels.py
/usr/bin/time -p uv run --extra torch python -I -c \
  'import runpy,sys; sys.path.insert(0,sys.argv[1]); del sys.argv[1]; runpy.run_module("pass_forks",run_name="__main__")' \
  "$PWD/scripts" --out "$PWD/runs/pass-forks-a"
```

One CPU thread for policy inference; no GPU. The full run took 95.29 s wall,
69.30 s user plus 6.55 s system (**75.85 CPU s** including launcher, under
240 CPU s). The in-process counter before exit was 75.55 CPU s. Raw files stay
under `runs/`: `plan.json`, `controls.json`, `forks.json`, `metrics.json` and
one two-column flat-action array per distinct prefix (23,241 rows in total).
