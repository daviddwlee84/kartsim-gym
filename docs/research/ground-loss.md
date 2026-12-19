# Running the wheel-contact diagnostic

[Center-ray warning](fall-warning.md) · [Source scale](source-scale.md) · [Research queue](research-queue.md)

Use `just ground-loss` to check the timing of the existing center-ray warning
against wheel contact, without changing actions or simulator sources. This is
an offline replay tool, not a controller or an intervention test.

## Prerequisites and command

Use the prepared `6c631c8` JS client, its local Node and esbuild installation,
the screened development workspace and baseline, the original scale pair and
the corresponding hard-draw archive. Run from the child checkout. The command
has no track, policy or draw selector: it uses the final Sixteen scratch actor
(training seed 152), the single development direction with archived finishes
in that arm and all eight original stochastic draws. It does not train, change
the split, download resources or evaluate additional layouts.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test -q tests/test_ground_loss.py
just ground-loss --out runs/ground-loss-local
# Optional: aggregate an already aligned run without rechecking JS physics.
just ground-loss --aligned runs/ground-loss-local --out runs/ground-loss-recount
```

Use a fresh ignored output directory each time. Keep the plan, bundle, input
links and results private. Allow one worker and at most 180 CPU seconds,
including child processes. The internal checks use CPU time after child exit;
they are not a scheduler-enforced limit. Do not score a partial run.

## Reading the output

- The control must reproduce outcome, elapsed finish time (if any), decision
  count and terminal progress. Also require the archived action digest and
  complete action sequence for finishes. Failed races have no archived action
  stream. The second replay checks the reconstructed stream, not an independent
  recording of the original failed race.
- Compare reset, every decision and the final observation with JS KRL1 using
  float32 observations, progress, outcome and the physics clock. Sample
  `wheels.grounded` after each 16 ms physics tick, including the first tick of
  a held action. The warning and jump hint do not define support.
- Count only transitions from observed contact. `first_loss_tick` includes
  ordinary jumps. A return to contact closes a `landed` interval; a forced
  reset is not a landing. Count an uninterrupted loss ending at a low-height
  rescue (pre-reset body y below −5, the pinned engine threshold) or persisting
  to `fell`. `loss_tick` is the first unsupported tick of the first such event,
  not necessarily the final one. Other resets stay unclassified. An unsupported
  finish is censored; an unlocated `fell` has no `loss_tick`.
- `lead_ms` uses the earliest grounded pre-action warning strictly before that
  onset within 750 ms. `any_lead_ms` also allows earlier unsupported states.
  A null lead means no qualifying warning. `first_after_ms` includes a warning
  at onset. `to_terminal_ms` measures the remaining time, not warning lead.
- Divide `false_alerts` by `scored_alerts` for the fraction of supported warning
  decisions without a classified fall onset in the next 750 ms. Exclude incomplete
  horizons and resets. Consecutive warnings are correlated; this is not a
  false-positive rate over all negative frames. `warned_landings` counts
  returning intervals with a preceding grounded warning, not distinct alarms.
- For a same-direction non-fall comparison, use each rescue-free finisher's
  first crossing of the median pre-departure progress of located `fell` runs
  (maximum overshoot 5 m). If none are located, skip this comparison. Test
  the same strictly preceding window. Progress does not match lateral position,
  speed or actions. The crossing is retrospective and not an online trigger.
- When resets are unclassified, `false_alerts` is null, not evidence of zero
  true warnings. The post-hoc `exploratory` comparison instead takes the last
  loss leading to a reset on the final `fell` decision and compares all finishers
  at the median approach progress of those events. Finishers may have rescues.
  Neither the terminal reset nor a crossing establishes a physical fall label.
  `--aligned` reuses stored leads and checks archived draw consistency; it
  cannot revalidate wheel samples or apply new tick-level definitions.

A single selected training seed cannot establish cross-seed warning quality,
a safe response time, an irreversible departure or an effect of braking.

## Pilot result: ground truth for departure remains unresolved

The eight China R09 runs from Sixteen 152 reproduced their terminal controls.
The independent JS replay matched all 68,811 decision observations, progress,
clock and terminal records. The tick-level contact measure recorded 129 airborne
intervals ending in landings, including 44 with a grounded center alert in the
preceding 750 ms. An alert can precede an ordinary jump.

None of the 20 rescues met the low-height reset definition. The five `fell`
endings therefore do not supply five known physical departure timestamps. No
primary same-progress comparison or false-alert rate can be computed. Zero
classified events is **not** proof of zero falls.

In a separate retrospective proxy check, two of five last reset-associated
losses had preceding alerts (736 ms in each). At the corresponding median
approach progress the three finishers also all had alerts (736 ms). The
finishers themselves had rescues. Do not promote this rule: neither specificity
nor generalization across training seeds was established. The [executed reset branches](reset-cause.md) later identified eight rail returns and twelve reset-surface events. All five `fell` outcomes in this pilot came from the rescue limit, not a directly measured fall onset.
