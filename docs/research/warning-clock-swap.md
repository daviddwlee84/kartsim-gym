# Did matching each driver to its own alert matter?

[Recovery](../learn/recovery.md) · [Live warning](rescue-warning.md) · [Timing sensitivity](assisted-timing.md)

**Five other assignments matched the live warning's two rescue-free finishes.**
None did better, but the original assignment was not uniquely best. This
fails the timing-specificity test. It does not show that timing never matters.

## Exchange the clocks, not the drivers

R83 produced four early alerts on the two China development roads. Replay
the four Live controls and apply each of the four recorded clocks to every
start. Keep the frozen R15 Sixteen and R28 Student drivers, practice kart 0,
official reset 999, JS `6c631c8` and the 16-decision acceleration-only Back
pulse. No classifier refitting, new roads or controller tuning. The four
original assignments must reproduce R83's warning tapes and terminal records.

Score every assignment that uses each clock exactly once. Require the original
assignment to beat **all 23 alternatives** on rescue-free finishes after a real
edit and release to the policy. This is a retrospective control for R83's
observed clocks. The 24 assignments reuse the same 16 intervention races;
they are not independent samples or new races.

## All combinations

Columns give the zero-based start decision. Bold marks each driver's original
clock. Times in seconds are rescue-free finishes. `Assisted` means a finish
with at least one automatic rescue. Every branch changed 16 commands and
returned control.

| Driver and road | 150 | 28 | 38 | 33 |
|---|---:|---:|---:|---:|
| Sixteen 152 · `china_R01` | **166.656** | 166.096 | fell | fell |
| Sixteen 153 · `china_R09` | Assisted | **Assisted** | noProgress | noProgress |
| Student 281 · `china_R09` | noProgress | 285.120 | **275.888** | noProgress |
| Student 282 · `china_R09` | noProgress | fell | fell | **Assisted** |

Six assignments produced two strict finishes, twelve produced one, and six
produced none. Neither of the two remaining drivers converted with any clock.
The original assignment beats 18 alternatives and ties five.

A separate post-run comparison uses decision 28 **four times**, outside the
one-to-one test. It also converted both target drivers, but Student 282 fell
instead of finishing with assistance. Counting just the successes hides the
regression. Neither this fixed opening nor the learned warning is a default
controller. A stronger test needs fresh starts and a trigger that distinguishes
hazardous approaches from ordinary openings.

## Which starts needed their own clock?

Of the five alternatives tied on strict finishes, only the swap of the first
two clocks kept all four finishes. One kept three and three kept two. In the
nine one-to-one assignments where nobody kept their own clock, the best
result was one strict finish and two finishes overall. Sixteen 152 and
Student 281 could each convert without their own clock, but both needed 28
to do so. Only one could have it.

Allowing reuse changes how often each clock is applied. In table order,
`(28, 150, 28, 33)` and `(28, 28, 28, 33)` are the only ways to keep both
conversions and all four finishes while moving both winners off their own
clocks. Student 282 needed 33 to finish. If everyone must switch, the best
is `(28, 150, 28, x)` with `x` equal to 150, 28 or 38: two strict finishes
and three overall. Fixed 28 reaches those counts but leaves Sixteen 153 on
its own clock. These post hoc choices reuse the same 16 branches. They give
no rule for selecting a clock on a new start and leave the original test
unchanged. Comparing different clock frequencies cannot isolate the value
of matching a clock to a driver.

All 16 pulses ended by decision 165. The earliest [R83 target window](rescue-warning.md#first-alerts-versus-the-original-control-clock)
opened at 3,426. On the two converted starts, changing only the fixed
threshold cannot put the first alert 88–104 decisions before the first Live
rescue. Keep the same Live scores and trigger on the first consecutive pair
from reset: a threshold at or below 0.5 fires too early, while one above
0.5 exceeds both window peaks (0.247 and 0.395).

## Reproduce offline

Use the R83 archive and private inputs. All 20 races matched stock replay
over 137,085 decisions. Cost: 102.15 CPU seconds including children (300 s
limit), 74.34 s elapsed. Summary SHA256:
`2024f32de5e6d2aedaeca506b817b85bff3623f0d81f8a0457f782c03a5c67b1`.

```bash
just warning-clock-swap --out runs/warning-clock-swap-local
just test tests/test_warning_clock_swap.py tests/test_rescue_warning.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
