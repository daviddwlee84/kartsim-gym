# Does practising after a kart impact improve recovery?

[Recovery](../learn/recovery.md) · [Original eight-driver races](pack-mixed-grid.md) · [Later impacts](impact-orders.md)

## Train on one traffic order

Start from the R38 peer-visible seed-11 adapter on the frozen Home Expert.
Use the eight original Visible races for training. Each driver rotates through
every starting slot. Reproduce the recorded prefix, including route, contacts,
rescues, boost counters, clock and active seats. Change only when the focal
driver starts collecting new PPO experience:

- **Contact:** immediately after its first kart impact, at completed decisions
  11, 7, 11, 8, 12, 8, 12 and 27 in slot order.
- **Fixed:** after 256 completed decisions in the same recording.

For each seed (491–493), start both arms with identical weights. Sample
96 live focal commands per slot, keeping the seven other command streams
fixed. Their trajectories can change. Train only the residual network on
the focal driver's progress reward scaled by the parent return scale. Use
Adam at 0.0001, four PPO epochs per window, eight windows per model: 768
active samples and 32 optimizer updates. Bootstrap at the final state of
each window without carrying advantages into the next race.

This compares two ways of choosing training windows, not a randomized
collision treatment. The groups differ in starting speed, location and
traffic. Fixed is not a no-contact control: the original slot 3 recording
included a focal impact in its fixed window. Both training arms use a live
policy after the cut, so actual training contacts can differ from the tape.

## Test on two separate orders

Freeze all six adapters before opening the R44 race records. Check for
reused tape hashes, retain all 16 starts and reproduce the first eligible
later impact from the original study. These are previously inspected
development events on the same `village_R01` road, with the same roster,
stock kart 0, JS `6c631c8`, reset 999, collisions and slipstream on and
catchup off. This is not an unseen-road test.

Reproduce the unchanged **Parent** commands and score from the cut, then
compare greedy Contact and Fixed from exactly that prefix. Replay each
student branch and compare the packet history, commands and scores. Measure
route gain and focal impact counts over 96 decisions (3.072 s), excluding
the triggering hit. Missing triggers are not ties. A rescue or retirement
in either student branch disqualifies that comparison and prevents a pass.

For every seed and order separately, Contact must gain more often than it
loses against **both** Fixed and Parent without increasing summed focal
impacts against either. Reusing an event across seeds does not create three
independent impacts. No short-window result proves an eventual finish.

## Results

**One of six seed–order comparisons passed. No seed passed on both orders.**
Contact gained distance more often than it lost against Fixed in two
comparisons, but only one of those also beat Parent. Keep the unchanged
parent as the reference. The evidence does not support switching to this
training recipe.

The first 96 decisions after the training cuts registered 115, 92 and 129
focal impacts for Contact (seeds 491–493) versus one per fit for Fixed.
These are impact counts, not distinct crashes. The training windows were
different, but the evaluation prefixes were identical across policies.

Each triplet below counts **farther / shorter / tied** route progress for
Contact. Impacts are summed over the eligible windows in that row.

| Order | Seed | Contact vs Fixed | Contact vs Parent | Impacts Contact / Fixed / Parent | Passed |
|---|---:|---:|---:|---:|---|
| 3 | 491 | 3 / 2 / 2 | 2 / 1 / 4 | 24 / 32 / 24 | Yes |
| 3 | 492 | 3 / 0 / 4 | 2 / 2 / 3 | 24 / 24 / 24 | No |
| 3 | 493 | 1 / 2 / 4 | 1 / 4 / 2 | 24 / 24 / 24 | No |
| 5 | 491 | 0 / 1 / 4 | 0 / 1 / 4 | 1 / 1 / 1 | No |
| 5 | 492 | 1 / 1 / 3 | 0 / 2 / 3 | 1 / 1 / 1 | No |
| 5 | 493 | 0 / 1 / 4 | 1 / 0 / 4 | 1 / 1 / 1 | No |

Of 16 starts, seven in order 3 and five in order 5 triggered. Four were
misses. No tested branch was disqualified by a rescue or retirement. All
72 student branches replayed exactly. The 36 comparisons per baseline reuse
**12 distinct events**, not 36 independent impacts. The only impact-count
reduction versus Fixed came from order 3, seed 491, slot 0 (14 → 6).
Contact never reduced the impact count relative to Parent.

### How much did the small gains matter?

The registered rule counts every positive difference. Against Parent the
only passing row had gains of 2.347 m and **0.00171 m**, one loss of 0.948 m
and four ties. Treating changes of at most 1 cm as ties would leave one win
and one loss. This is a post-hoc sensitivity check, not a new pass rule.

| Tie tolerance | Contact vs Fixed | Contact vs Parent |
|---|---:|---:|
| Exact (registered) | 8 / 7 / 21 | 6 / 10 / 20 |
| At most 1 cm | 5 / 5 / 26 | 3 / 10 / 23 |
| At most 10 cm | 4 / 5 / 27 | 3 / 8 / 25 |

The study used 153.87 CPU seconds including children. Local summary SHA256:
`517b98e60e4e09e241d2c47d17a5dfcd4f001c5d346c2397c80b612732304ad2`.

## Reproduce offline

Requires the private R38 resumed grid and R44 resumed orders, original
controllers and prepared Home workspace. Use one Torch thread, one JS worker
at a time and a new directory. CPU cap: 480 seconds including children.

```bash
just contact-rehearsal --out runs/contact-rehearsal-local
just test tests/test_contact_rehearsal.py tests/test_impact_orders.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
