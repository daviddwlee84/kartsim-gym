# Does changing Exceed once change later acceleration?

[Evaluation](../learn/evaluation.md) · [Target-only swap](rival-late-attribution.md) · [Approach screen](rival-fresh-approaches.md)

**R108 · 2026-12-27 · Single-case gate passed.** Reversing the executed
Exceed bit at offset 46 switched acceleration at 49 in both directions.
Exceed on gained 2.873 m over the 96 decisions starting at the edit.
The focal kart made no contact under either choice.

## Controls first

Use only the R107 positive case: `wkc_R04`, five practice karts, focal Set
seed 41 in slot 4, selected rival 2, Eight 142 opponents, reset 999,
JS `6c631c8`, collisions and slipstream on, catchup off. The R106 trigger
was decision 503. Normal and Lift retain their original rival behavior,
including the Lift substitution at offsets 0–15. No training, new layouts,
upstream refresh or changes to the default policy.

Before running either edit, reproduce both baselines against R106 through
offset 95 (commands, frames, pair ticks, approach hashes and rival logs)
and the exact R107 factual scores at 46. Within each background match all
observation and info packets up to the edit, previous commands and pair
ticks. Reverse only the focal Exceed bit for one decision (32 ms), leaving
the four other heads and all opponents live. Execute all policy proposals
from 47 onward. Verify the applied bit in the next observation. Require
acceleration at 49 to take the opposite background's original choice on
both edits without truncation. The outcome gate concerns the command,
independent of the direction of progress.

## How the difference propagated

Within each background, comparing the factual and edited runs gives the
same sequence of differences. The table groups runs by the executed bit.
Offsets refer to the pre-action observation and the command it generated.

| Offset | Differing focal inputs | Exceed off at 46 | Exceed on at 46 |
|---|---|---|---|
| 46 | None within each background | Exceed off | Exceed on |
| 47 | Only `prev_exceed` | Drift off | Drift on |
| 48 | Only `prev_drift` | Left, Exceed off | Straight, Exceed on |
| 49 | Speed, steering, rays, previous commands and peers, among others | Neutral | Forward |

At 47, flipping only `prev_exceed` in a separate score query reconstructed
the other run's entire logit vector exactly in both directions. The drift
on-minus-off margin went from −0.3990 to +0.3744 under Normal and from
−0.3999 to +0.3735 under Lift when ordered by the applied bit. These
queries were never driven. The observed `exceed_active` remained zero at
46–49. The first route difference was at 49, only 0.000061 m apart.
The 82 focal features and peer rows showed no earlier within-background
difference outside the previous-command fields. Hidden simulator variables
were not compared.

Across backgrounds, runs with the same executed bit at 46 had identical
focal commands and 82-feature states at every logged decision through 141.
This equality does not extend to the entire field or all policy logits.
Within each background the focal command differed on 76 of 96 decisions
starting at 46, including the forced command itself.

## Distance, contact and rescue

Progress is signed route metres from the start of each window. The two
windows overlap. The original window contains 46 decisions before the edit;
the second begins with the edit and includes 95 subsequent live decisions.

| Background | Exceed live → edited | Acceleration at 49 | Original 0–95 (m) | Edited minus live | From edit 46–141 (m) | Edited minus live |
|---|---|---|---:|---:|---:|---:|
| Normal | Off → On | Neutral → Forward | 51.445 → 53.556 | +2.110 | 133.224 → 136.098 | +2.873 |
| Lift | On → Off | Forward → Neutral | 53.556 → 51.445 | −2.110 | 136.098 → 133.224 | −2.873 |

All four continuations completed both windows. No focal contact with the
selected rival or a third kart, no field rescues and no retirements occurred.
Other karts accounted for 26 field pair-ticks over 0–95 and one over 46–141
in each run. Differences are computed before rounding.

## Limits and next check

The command edit caused the subsequent change in this deterministic case.
The next drift choice is reproducible from the command echo alone. The
later distance difference cannot be assigned exclusively to acceleration,
steering, drift, an actual Exceed boost or the input echo: multiple later
actions and observations diverged. Absence of focal contact in all arms
precludes an avoidance claim. This selected case provides no estimate of
general performance, finishing rank or intent.

Next cross the executed bit at 46 with the observed `prev_exceed` bit at
47 only. Restore factual observation handling immediately afterward. Test
whether drift at 47 and acceleration at 49 follow the echo on both rival
backgrounds when execution is held fixed. This is a diagnostic of mediation;
independent approaches are needed to assess generality.

## Reproduce locally

Requires the [R107 inputs](rival-late-attribution.md#reproduce-locally),
`runs/rival-late-attribution-r107` plan, summary and `wkc_R04-5-eight-4.json`.
Use a fresh output directory.

```bash
just rival-exceed-fork --archive "$ARCHIVE" --out runs/rival-exceed-fork-r108
just test tests/test_rival_exceed_fork.py
```

Four runs of 645 world decisions including prefixes, 6.28 CPU seconds
including children (60 s cap), 4.32 s elapsed. Summary SHA256 with timing:
`261c5b62c4dc2eeb8a5bab15bb202a355678348a3d881372bccd6cc76d67fbac`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
