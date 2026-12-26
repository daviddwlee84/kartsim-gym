# Does the executed Exceed bit or its observation drive the next choice?

[Evaluation](../learn/evaluation.md) · [R108 command fork](rival-exceed-fork.md) · [Target-only attribution](rival-late-attribution.md)

**R111 · 2026-12-27 · Single-case gate passed.** On this approach, drift
at 47 and acceleration at 49 followed the value read by the policy at 47.
Holding the read value fixed, changing the executed bit at 46 produced no
measured difference in the trajectories of the five karts.

## Fixed comparison

The runner required this rules digest before starting (SHA256):
`6747808cbf33b2374af91019d0a7ce7fed238e1e177e37eb1f606d5317032ec6`.
Use only the known R108 approach at decision 503 on `wkc_R04`: five
practice karts, Set seed 41 in slot 4, Eight 142 opponents, selected
rival 2, reset 999, pinned JS `6c631c8`. Collision and slipstream on,
catchup off. Normal and Lift retain the original rival conditions.
No new screening, training, tuning, simulator update or reserved layouts.

Cross the executed Exceed bit **E** at offset 46 with the policy's
`prev_exceed` input **O** at 47. First reproduce all four E=O runs against
the complete R108 records, including commands, observations, scores,
history hashes and pair ticks. Then run the four E≠O cells. Score a
private copy of the focal observation with only that field replaced.
Keep the raw simulator packet intact and execute the policy's full choice.
From 48 onward use the unmodified current observation. Other drivers always
receive their own native inputs. Require drift at 47 and acceleration at
49 to follow O on both backgrounds for both E values, with no truncation.

## Observed choices and progress

Normal and Lift produced the same table. These are two backgrounds of
one approach. The overlapping windows report signed route metres. Off
and on denote the Exceed command, independent of boost activation.

| E executed | O read | Drift 47 | Acceleration 49 | 0–95 (m) | 46–141 (m) |
|---:|---:|---|---|---:|---:|
| 0 | 0 | Off | Neutral | 51.445 | 133.224 |
| 0 | 1 | On | Forward | 53.556 | 136.098 |
| 1 | 0 | Off | Neutral | 51.445 | 133.224 |
| 1 | 1 | On | Forward | 53.556 | 136.098 |

At fixed E, changing O from 0 to 1 increased measured progress by 2.110 m
in the original window and 2.873 m in the 96 decisions starting at 46.
At fixed O the E contrast was zero on both windows. All eight runs finished
the observation period with all seats active. No focal kart contact with
the target or other karts and no rescues occurred. Other cars registered
26 field pair-ticks over 0–95 and one over 46–141 in each run.

## Input and physics checks

At each decision boundary a temporary observer recorded position, linear
and angular velocity and the forward, right and up axes for every seat.
Compare exact numeric values through the final frame at 142. Raw packet
hashes include the native observation and info for every seat. Every
executed focal command was decoded and checked against the relevant scores
or the single execution override. Native `prev_exceed` always matched the
preceding executed command, even when the private input differed.

- **Fixed E:** packets and measured bodies matched through pre-action 47.
  Only the focal policy's copied input changed. The first different raw
  observation appeared at 48; measured body and route differences began at
  49. The signed drift margin at 47 moved from −0.3990 to +0.3744 under
  Normal and −0.3999 to +0.3735 under Lift.
- **Fixed O:** raw packets differed only at 47. The focal difference was
  `prev_exceed` (feature 31). The supplied policy input and scores matched,
  all joint commands from 47 onward matched, and all recorded bodies,
  frames and contact ticks matched within each rival background.

This separates the executed bit from its immediate observation for this
case. It cannot establish equality of hidden simulator memory or of motion
between sampled boundaries. The later progress contrast includes all
downstream policy changes. It cannot be assigned to drift, acceleration or
a physical boost alone. Zero focal contacts do not test collision avoidance.
These eight runs provide no estimate of prevalence or transfer. R110 remains
separate and unchanged.

## Reproduce locally

Requires [the R108 inputs](rival-exceed-fork.md#reproduce-locally) and its
original plan, summary and four records. Use a fresh output folder. The
first command freezes the plan only; the second verifies it before driving.

```bash
OUT=runs/rival-exceed-echo-local
just rival-exceed-echo --archive "$ARCHIVE" --out "$OUT"
just rival-exceed-echo --archive "$ARCHIVE" --out "$OUT" --digest 6747808cbf33b2374af91019d0a7ce7fed238e1e177e37eb1f606d5317032ec6
just test tests/test_rival_exceed_echo.py
```

5,160 world decisions including prefixes; 8.09 CPU seconds including
children (60 s cap), 6.34 s elapsed. Summary SHA256 including timing:
`13f87b3e0f5f2fe42f860e5374863eaf2adad0d33549c9c8145d1863e131e1c9`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
