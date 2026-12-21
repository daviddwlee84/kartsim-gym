# Does the driver react when a rival lifts off the throttle?

[Evaluation](../learn/evaluation.md) · [Presence control](grid-presence.md) · [Matched openings](grid-visibility.md)

**No pre-impact command change appeared in any of the 13 approaches where
the rival slowed in both conditions.** Three starts did show a later change,
but the focal kart or the selected rival had already registered an impact.

## Select an approach without looking at the response

Keep all 16 [R79 Set starts](set-grid-transfer.md), rotating the seed-41
four-seat adapter through every starting slot at three, five and eight karts.
Use its original frozen Home expert as the other live drivers. Keep
`village_R01`, JS `6c631c8`, stock practice karts, reset 999, collisions and
slipstream enabled and catchup disabled. No new training, opponents or roads.

After 128 unchanged decisions, find the first pre-action observation with a
rival 4–15 m ahead, within 2.5 m laterally and 1.5 m vertically, closing at
least 0.5 m/s along the focal kart's forward axis. Try nearest rows first.
Since the encoder has no rival IDs, identify the other seat by the unique
reciprocal 3D distance within 1 mm, skipping ambiguous matches. Use this
identity only in the experiment. A start without a match is a miss.

## Four branches from one state

- **Visible:** the original Set driver and unmodified rivals.
- **Visible + lift:** for 16 decisions (512 ms) replace only the designated
  rival's Forward acceleration proposals with Neutral. All drivers stay live.
- **Presence:** from the cut onward zero the focal kart's peer measurements,
  retaining the validity mask and peer count as in [R92](grid-presence.md).
- **Presence + lift:** apply both changes.

Match the visible replay to R79 and check the common prefix and selected
approach in each branch. Verify every new race with command replay. In each
visibility mode, the first command change caused by lift must be confined
to the designated rival. An unchanged lift must reproduce the unmodified race.

## What counts as a response?

Compare lift to normal **within each visibility mode**. Count the first focal
command difference after the rival's first edit but before the end of the
16-decision window, while both karts remain active and neither has a new
impact or rescue in either branch. This is not a steering-direction test.

For spacing, require both karts active through the window in all four runs,
actual throttle edits and lower mean rival forward speed during the window
in both lift conditions. For each mode measure the change caused by lift in
mean signed route gap (rival minus focal, offsets 1–16). Subtract the Presence
change from the Visible change. Positive means greater relative separation
along the route, not necessarily a safer physical distance. Spacing can include
post-impact frames; only the response test excludes them.

At each size require a qualifying Visible-only response, positive mean gap
interaction, no more focal impacts or field contact ticks and no lost strict
seat finishes under Visible + lift versus Presence + lift. Contacts and
retention cover all matched races, not only eligible spacing windows.

## Results

| Karts | Matches / starts | Slowed in both | Visible-only responses | Mean gap interaction (m) | Focal impacts V / P | Field contacts V / P |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 2/3 | 2 | 0 | 0 | 96 / 121 | 190 / 269 |
| 5 | 5/5 | 4 | 0 | 0 | 396 / 450 | 994 / 1,029 |
| 8 | 7/8 | 7 | 0 | −0.000011 | 739 / 795 | 3,014 / 3,007 |

V / P compares Visible + lift with Presence + lift. No size passed. There
were no throttle no-ops. Three-kart slot 1 and eight-kart slot 5 had no
eligible approach. Five-kart slot 1 had an edit but no mean speed change,
so it is not one of the 13 slowing cases. Among matched races, 87/87 seats
finished without rescue in Visible + lift versus 86/87 in Presence + lift.
These are interacting seats, not independent trials.

In both visibility modes, all 13 slowing cases had at least 11 subsequent
decisions available before impact. Ten had all 15. A retrospective audit
found three focal command differences within the window in each mode. The
first new impact was already recorded at the observation used for the
changed command or one decision earlier. Offsets are from the lift decision.

| Karts | Focal slot | First impact offset | First different command offset |
|---|---:|---:|---:|
| 3 | 2 | 12 | 12 |
| 5 | 3 | 12 | 13 |
| 8 | 3 | 13 | 13 |

The same timing in Presence is consistent with responding to changes in the
kart's own motion. This does not establish learned following or prove the
network ignored its inputs. Test whether the scores changed without crossing
a greedy action boundary before further tactical claims.

Rechecked all 16 R79 Set races. All 42 new branches matched replay. The
study used 265.86 CPU seconds including children (740 s limit), 269.27 s
elapsed. Local summary SHA256:
`3388992f16f138ff487ea5eefa60ab42e477105e946b7a94204ef15df81b854d`.

## Reproduce offline

Use the R79/R89/R91/R92 archives, verified weights and prepared JS workspace.

```bash
just grid-rival-lift --out runs/grid-rival-lift-local
just test tests/test_grid_rival_lift.py tests/test_grid_visibility.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
