# Does seeing a closing rival help preserve a lead?

[Evaluation](../learn/evaluation.md) · [Following as the trailing driver](transfer-following.md) · [Shared racing](pack.md)

## Watch the leader instead of the follower

Start the frozen Eight 142 base opposite Single 141, the training opponent
for the [R17 adapters](challenge-training.md). Use both slots and 16 signed
start delays from −31 through +29 in steps of four decisions. Negative values
hold the rival, positive values hold the focal driver. Only the delayed driver
receives neutral inputs during that interval. JS `6c631c8`, `village_R01`,
practice kart 0, reset 999, collisions and slipstream on, catchup off.

Take only the first qualifying approach within 512 decisions. Look back 16
decisions after both releases. The focal kart must stay ahead, the gap must
shrink by at least 2 route metres, and the lead at the cut must be 5–20 m
with 3D distance at most 22 m. Both drivers must advance at least 0.32 m
per decision with no rescue increment and no new contact in the lookback.
No result after the cut enters selection.

Replay the exact commands and verify the full packet history before each
branch. Compare peer visibility on and off for the same adapter weights,
seeds 161–163. The rival keeps reacting to its live observation. Require
the leader to stay ahead for 96 decisions and lead by at least 5 m over the
last 16. A clean hold also requires no new contact, rescue increment or
slow decision by either kart. Re-run each branch and check commands, packet
digest and score. Require more clean holds without more aggregate contacts
in **each** slot. These are paired histories, not independent drivers.

## Single 141: no qualifying approaches

All 32 distinct histories ran the full 512 decisions. Neither slot produced
a trigger (0/16 each), so there were **zero paired windows**, not 32 lost
leads. There is no visibility comparison to interpret here. The run took
12.03 CPU seconds including children. Local summary SHA256:
`f81735fffe355068130f60e1466e1653fa67c23332637a010f0ba5b9eefb68df`.

## Home Expert: 17 approaches, no lead held

Replace only the opponent with the faster Home Expert and freeze the same
selection rules again. Of 32 starts, 17 distinct histories triggered at
215–396 decisions. The remaining 15 were misses. Three adapter seeds per
history gave 51 pairs. Every branch replayed exactly.

| Slot | Starts | Triggers | Pairs | Different commands | Interrupted V / M | Clean holds V / M |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 8 | 24 | 14 | 8 / 7 | 0 / 0 |
| 1 | 16 | 9 | 27 | 15 | 7 / 8 | 0 / 0 |

V / M means Visible / Masked. Command differences count pairs with at
least one different command grid. No continuation had a new contact tick.
Even ignoring interruptions, **neither mode held a lead in any window**.
The Expert ended 37.46–69.67 m ahead across the two modes. This does not
isolate tactical skill from the pace difference. A better next opponent
would be closer in solo pace, chosen before testing any defence outcomes.

The Expert run took 41.64 CPU seconds. A separate 30.39 CPU-second repeat
reproduced all starts, paired commands, packet digests and scores. The first
Expert summary SHA256 was
`b5ce51f77ab400c275bdbe8799a6bf5e82f6176e29f53a9987df7689cbb44144`.

## Closest faster scratch driver: no qualifying approaches

A separate R42 test chose a rival by verified solo pace **before** looking
at the new histories. Exclude the focal Eight 142 and its training opponent
Single 141. Among faster scratch candidates choose the smallest time gap.
Eight 143 ran 143.008 s versus 144.960 s for Eight 142, a difference of
1.952 s. No trigger occurred in either slot over all 32 starts, each of which
ran for 512 decisions. Matching whole-race pace does not ensure that a rival
closes quickly in a short opening window. Do not infer a defensive win.

The run used 12.58 CPU seconds including children. It requires the six
local actor and score archives from the [mixed grid](pack-mixed-grid.md).
Summary SHA256:
`e7b186030953ae02c6f9a80a16c17042e50d5c6166a338e063e363ab53b3acbb`.

## Reproduce offline

Requires the R17 adapters, the frozen Eight 142 and Single 141 exports,
the prepared Home workspace and, for the second study, the original Home
Expert checkpoint. All studies freeze the plan before driving and cap CPU
at 240 seconds per run including children. Use fresh directories.

```bash
just lead-defence --out runs/lead-defence-local
just lead-defence --expert --out runs/lead-defence-expert-local
just lead-defence --pace-matched --out runs/lead-defence-pace-local
just test tests/test_lead_defence.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
