# Do the two Back demonstrations tolerate a timing shift?

[Recovery](../learn/recovery.md) · [Original search](assisted-conversion.md)

**Only one of two did at all three tested times.** Sixteen 152 on `china_R01`
finished without rescue when the pulse started 256 ms earlier or later.
Student 281 on `china_R09` still finished when the intervention came later,
but needed an automatic rescue.

## Keep the original starts

R82 repeats all ten [R81](assisted-conversion.md) assisted starts on the same
five development directions, not just the two successes. Use the same frozen
R15 PPO and R28 Student drivers, JS `6c631c8`, practice kart 0, official start
and reset 999. Reproduce Live and the original Back branch, including their
tape hashes, trigger prefix, rescue history and terminal result. No training,
new driver selection or reserved roads.

Use the first Live rescue decision minus 96 as the center. Shift the start by
−8 or +8 decisions (−256 or +256 ms). Keep the 16-decision acceleration-only
Back command and return control to the original policy. Timing is still an
oracle: a live driver cannot know its future rescue. Both original Back winners
must change a command, resume driving and finish rescue-free at each timing.
A different successful model on the same road cannot substitute.

## Measured outcomes

| Timing | Starts | Finished | Rescue-free | Fell | Rescue events |
|---|---:|---:|---:|---:|---:|
| Live | 10 | 10 | 0 | 0 | 16 |
| Early | 10 | 8 | 2 | 2 | 16 |
| Center | 10 | 7 | 2 | 3 | 17 |
| Late | 10 | 8 | 1 | 2 | 17 |

Every intervention changed a command and returned control. No additional
start converted. Times below are seconds; asterisks mark assisted finishes.

| Original winner | Center decision | Live | Early | Center | Late |
|---|---:|---:|---:|---:|---:|
| Sixteen 152 · `china_R01` | 4,215 | 164.960\* | 165.296 | 165.936 | 164.864 |
| Student 281 · `china_R09` | 7,199 | 279.424\* | 279.200 | 278.048 | 279.136\* |

The late Student run was 0.064 s faster than its early run but had a rescue
at tick 14,653. A time-only comparison would reward the wrong branch. The
three successful Sixteen timings are samples from one start, not proof that
every intervening time works or that other drivers can do it. Keep the two
original demonstrations for diagnosis, but do not promote the timing rule.
The next test should use only observations available before each command.

## Reproduce offline

Use the R81 archive and its local inputs. All 40 races matched stock replay
over 261,657 decisions. Cost: 184.44 CPU seconds including children (480 s
limit), 135.92 s elapsed. Summary SHA256:
`115c5ece83bba03e99133b64b4f3b318bdf23ab8814f27d85819423b9fa626aa`.

```bash
just assisted-timing --out runs/assisted-timing-local
just test tests/test_assisted_timing.py tests/test_assisted_conversion.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
