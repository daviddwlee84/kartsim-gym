# Can an assisted finish become a rescue-free demonstration?

[Recovery](../learn/recovery.md) · [Nine-driver gaps](coverage-complement.md) · [Third teacher](third-teacher-value.md)

**Yes, on two of five directions with oracle timing.** A short Back input
followed by the original driver produced rescue-free finishes on `china_R01`
and `china_R09`. This is a demonstration search, not an autonomous trigger:
the intervention time comes from the future rescue of a separate control run.

## Fixed panel and operation

[R69](coverage-complement.md) identified 23 development directions where none
of nine drivers finished without automatic rescue. On five of those, at least
one driver finished with assistance. R81 takes **all ten** such finishes, not
the 18 directions with no finish at all. Verify all 531 source endpoints and
match the original commands, terminal records and rescue counts for six PPO
and four Student controls. Use the frozen R15 Eight and Sixteen and R28
Student weights recorded in the original studies, JS `6c631c8`, kart 0,
official start and reset 999. No training or sealed evaluation.

For each original Live race let `t` be the first zero-based rescue tick.
Start at decision `max(0, floor(t / 2) - 96)`, about 3.072 seconds before
the event. Run Neutral and Back separately. Override acceleration alone for
16 decisions (512 ms), keeping the other four heads from the same current
observation. Check the entire prefix and hand full control back to the same
model. Count a conversion only after a direct command change, at least one
subsequent live decision and a full finish with zero automatic rescues.
Require the same arm to convert at least two distinct directions.

## All 30 races

| Arm | Finishes | Rescue-free | Falls | Rescue events | Direct edits |
|---|---:|---:|---:|---:|---:|
| Live | 10/10 | 0 | 0 | 16 | — |
| Neutral | 8/10 | 1 | 2 | 16 | 158 |
| Back | 7/10 | 2 | 3 | 17 | 160 |

All 20 interventions changed a command and returned control. The table below
shows rescue counts for finishes; `fell` means no finish. Decisions start at
zero. The two China directions are distinct directions in the same theme.

| Driver | Direction | Cut | Live | Neutral | Back |
|---|---|---:|---:|---:|---:|
| Eight 151 | `ice_R03` | 2,964 | 2 | 2 | fell |
| Eight 153 | `ice_R03` | 2,888 | 2 | 2 | 2 |
| Sixteen 152 | `china_R01` | 4,215 | 1 | **0** | **0** |
| Sixteen 152 | `gold_R03` | 340 | 2 | fell | fell |
| Sixteen 153 | `china_R09` | 3,434 | 1 | 1 | 1 |
| Sixteen 153 | `mine_R06` | 4,586 | 1 | 1 | 1 |
| Student 281 | `china_R09` | 7,199 | 1 | 1 | **0** |
| Student 282 | `china_R09` | 7,198 | 2 | fell | fell |
| Student 282 | `ice_R03` | 3,033 | 2 | 2 | 2 |
| Student 283 | `ice_R03` | 3,105 | 2 | 2 | 2 |

Sixteen 152 finished `china_R01` in 165.328 s with Neutral and 165.936 s
with Back, versus an assisted 164.960 s. Student 281 finished `china_R09`
in 278.048 s with Back versus an assisted 279.424 s. The other Student
on that road fell under both interventions despite a cut only one decision
away. Two successful arms at the same start are not independent replications.

**Decision:** keep the successful tapes as local demonstration candidates.
Test timing sensitivity before trying to infer a trigger from observations.
Do not install Back as a general rule: three assisted finishes became falls,
and total rescue events increased. The original nine drivers' strict results
are unchanged.

## Reproduce offline

Use the verified R69 source archives, frozen actors and prepared workspace.
The 30 stock replays matched all 195,124 decisions. The study used 141.31 CPU
seconds including children (420 s limit), 104.08 s elapsed. Summary SHA256:
`43ae724b8c3227e780dc0fa0c5002e42cc1df0e9edc2301bb824efc07583ed06`.

```bash
just assisted-conversion --out runs/assisted-conversion-local
just test tests/test_assisted_conversion.py tests/test_ice_approach.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
