# Can a short reverse maneuver clear the Ice stall?

[Recovery](../learn/recovery.md) · [Section 3 stalls](ice-section-stall.md) · [First stalls](ice-stall-trace.md)

**None of the 27 interventions cleared the registered escape threshold or
finished the race.** All changed commands. Even the largest forward gain before
a first rescue was only 4.325 m, far short of the required 30 m. A later
1,394 m gain in one branch occurred only after automatic assistance.

## One confirmed stall, three maneuvers

Reuse the nine frozen Eight, Sixteen and Student drivers and the nine
`ice_I01_rvs` histories from R71 and R72. Use official starts, reset 999,
stock kart 0 and JS `6c631c8`. The section and cuts were selected on this
known development road. This is an external intervention, not a learned
recovery policy or an independent road test.

Start at the **confirmation** of each driver's first section 3 stall, not
its onset. Verify that the confirmation can be recovered from the prefix
alone. Reproduce the unmodified driver's commands, progress and rescue steps.
Match each intervention's command, observation and progress history through
the cut, including any earlier rescue. Replay every run on stock JS.

For 16 decisions request reverse, then for 16 request forward. Use no drift,
booster or exceed during the 32 decisions (1.024 s). Keep steering neutral
throughout, steer left then right, or steer right then left. Return control
to the same driver on live observations and run until termination.

Count a local escape only if **every** progress sample at offsets 97–112
from the cut is at least 30 m beyond the cut and there has been no rescue
from reset through that window. This is the final 16 decisions of the first
80 after handback. A short window receives no escape credit. Require the
same maneuver to add escapes for at least two seeds in each family without
paired losses. Count strict full finishes separately. Do not combine the
best action for each driver.

## Results

| Arm | Starts | Complete unassisted windows | Best minimum gain in those windows | Escapes | Terminal outcomes |
|---|---:|---:|---:|---:|---|
| Unmodified | 9 | 8 | 4.010 m | 0 | 9 `noProgress` |
| Straight | 9 | 7 | 4.052 m | 0 | 8 `noProgress`, 1 `stuck` |
| Left then right | 9 | 8 | 3.581 m | 0 | 9 `noProgress` |
| Right then left | 9 | 8 | 4.141 m | 0 | 8 `noProgress`, 1 `fell` |

Sixteen 151 had already used a rescue before the cut in every arm. Eight
153's straight branch ended after 109 decisions, three short of the common
boundary. The remaining 23 intervention windows were complete and unassisted.
At the end of the reverse phase all 27 interventions had lost route progress
relative to the cut (0.448–2.704 m). A decrease in route progress does not
measure physical clearance from a wall.

### Why a long continuation was not an escape

For Sixteen 153, right then left started at decision 200. At the last
complete observation before its first rescue (decision 330), the largest
gain so far was **0.244 m**. The first rescue occurred on physics tick 661;
the first gain of at least 30 m came at decision 396. The kart eventually
reached 1,394.440 m beyond the cut, used three rescues in all and ended in
`fell`. Neither the local escape nor the full finish criterion was met.
This result rules out these three maneuvers at these cuts, not every way of
recovering or changing the approach.

## Reproduce offline

Requires the private R71 trajectories, R72 audit, original frozen checkpoints
and prepared workspace. Use a fresh directory. The 36 stock replays covered
13,416 decisions. One Torch thread and one JS worker at a time used 83.07
CPU seconds including children (240 s cap; 56.79 s elapsed). Local summary
SHA256: `041a4cb21542c93a8cee9635a72d192c0f8371b38739a89212d054296f8ba9ba`.

```bash
just ice-stall-escape --out runs/ice-stall-escape-local
just test tests/test_ice_stall_escape.py tests/test_ice_section_stall.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
