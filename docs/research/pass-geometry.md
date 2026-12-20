# R22: Can pre-cut geometry identify passes in both slots?

[Passing metric](racecraft-probe.md) · [Natural demonstrations](pass-demonstrations.md) · [Assisted passes](pass-feasibility.md)

**The two-slot control gate passed.** Expert made five clean passes from slot 0
and four from slot 1 on distinct training histories. All 22 matched yields were
negative. The slots reached comparable approaches at different start delays;
this does not isolate a causal slot effect.

## Training-only protocol

[R21](pass-demonstrations.md) found two slot 0 histories by selecting on success.
Here the question is whether an opportunity identifiable **before acting** yields
at least one exact natural positive in each slot, with no clean matched yields.
Do not expand the panel or substitute a different driver if either slot fails.

Use the same frozen Home Expert and Single 141 training rival, deterministic
solo policies from reset on Village R01, two practice karts, JS `PackEnv`,
collisions and slipstream on. No policy updates, evaluation opponents, recorded
histories or other roads. Reset seed 999 does not randomize the grid. Instead,
hold Expert neutral for 1–55 decisions, excluding **all** R21 delays (2, 4, 6,
8, 10, 12, 16, 20, 24, 32, 48 in this range). Run each of the 44 remaining
delays from a fresh reset in both slots. Stop at retirement or 1,296 decisions.

1. Freeze the grid, rule and gate in `plan.json` before driving. Scan post-delay
   16-frame setups through cut 1,200 inclusive. Both karts must be moving, Expert
   5–20 route metres behind, physical distance at most 22 m, closing at least
   1 route metre across the setup.
2. Let `g` be Expert's signed route lead in metres at the cut and `v` the change
   in that lead over the previous 15 intervals divided by 15. Select the **first**
   setup with `g + 81v >= 5` and absolute peer lateral offset at most 8 m. Step
   81 starts the required final 16-frame lead. The lateral bound is a proxy,
   not a prediction of physical distance at the crossing. No future motion,
   contact, slot ID or delay value enters the geometry rule.
3. If no cut qualifies, retain only the first setup, if any, as an excluded
   diagnostic. Freeze all choices and prefix digests in `panel.json` **before
   scoring anything**. Never count two cuts from the same history. Reject
   duplicate selected prefixes, unmatched rows and incomplete controls.
4. Use `pass_forks.score` unchanged. Require 96 moving post-action frames
   (both advance at least 0.32 route metres per step without rescue), at least
   one simultaneous approach within 2 route and 8 physical metres, a lead of
   at least 5 route metres throughout frames 81–96 and no new contact ticks from
   cut to frame 96. An interrupted full horizon is negative, not a short run.
5. For **every** qualifying cut, replay both seats' prefix commands from reset
   twice, checking every packet through the cut. Require exact natural commands,
   packets and score for 96 steps. In the matched yield, neutralize all Expert
   heads from the cut for 96 steps while Single 141 reacts live. A clean yield
   vetoes the gate even if the corresponding natural branch failed.

## What changed between slots?

All 88 histories reached the limit (114,048 scouting decisions). Of the 44
paired delays, nine supplied a setup in both slots but **none** supplied a
qualifying opportunity in both. Each count below represents distinct histories,
not adjacent cuts.

| Expert slot | Histories | With setup | Qualified | Exact clean passes | Natural with contact | Clean yields | Interrupted yields |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 44 | 28 | 12 | 5/12 | 3/12 | 0/12 | 7/12 |
| 1 | 44 | 22 | 10 | 4/10 | 3/10 | 0/10 | 3/10 |

All 22 natural replays matched exactly and were moving throughout. All yields
ran 96 steps, including the ten interrupted negatives. The nine positive
`delay → cut` pairs were:

- Slot 0: 25 → 420, 29 → 428, 30 → 432, 31 → 436, 33 → 455.
- Slot 1: 39 → 429, 43 → 437, 44 → 442, 45 → 444.

The first four positives in each slot line up after shifting the delay by 14
decisions. For example, at +25 versus +39, Expert trailed by 5.97 versus 5.77 m,
closed at 0.68 versus 0.72 m/step and saw the rival at −7.66 versus −7.89 m
laterally. The next three delays in each slot (+26–28 and +40–42) all incurred
contact. These are descriptive patterns, not a fitted shift or a new rule.
The sparse R21 grid did not sample any of these nine delays.

**Limitations.** Among races with setups but no qualifying cut, even the first
setup passed in 3/16 slot 0 and 4/12 slot 1 histories. All 28 excluded first
setups met the projected-lead threshold but missed the lateral bound. These
were not replayed as controls. The screen finds examples, not all passes;
there is no same-delay estimate of conversion between slots. Different delays
are deterministic interventions on one grid, not independent random draws.
Neutral yield is a weak control. This clears a training-only prerequisite for
a separate matched substitution study, not a driver ranking or evidence of
transfer to evaluation rivals.

## Reproduce

Use the prepared offline Home workspace at KartSim
`6c631c8ca1c8ad5986823602b1b5da181052a9e4` and a fresh output directory.
The script checks the cached checkout and the following SHA256 digests:

- Home Expert, `runs/r2-state-a-send/init.pt`:
  `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`.
- Single 141, `runs/r17-challenge-a-send/trainer.pt`:
  `76be72ecc5db9417afec9e0d12045b34ea7deeee149d5ec75322a4160d945f2c`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export KARTSIM_GYM_MLFLOW=0 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
just test -p no:cacheprovider tests/test_pass_geometry.py
/usr/bin/time -p just pass-geometry --out runs/pass-geometry
```

Check the plan hash in the panel and the panel and `tape-NN.json` hashes in
`summary.json`. The tapes hold both seats' natural actions through `cut + 96`.
No summary means no gate decision. Budget: under 160 CPU seconds, one inference
thread and one JS worker, each process capped at 70 CPU seconds plus separate
headroom for setup and launch. Measured **52.05 CPU seconds** including launch
(48.43 user + 3.62 system), 62.41 seconds elapsed. The four targeted tests
passed. All 50 tape hashes and lengths matched. Panel SHA256:
`88055c7d95500bb951025524e1ed4fce2568a4fc5fcfe3cd3486bd9c121058d5`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
