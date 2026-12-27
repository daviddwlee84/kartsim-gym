# Can a live road ray replace the fixed approach distance?

[Recovery](../learn/recovery.md) · [Acceleration control](ice-approach.md) · [Common scoring clock](ice-approach-timing.md)

**The live trigger retained the one local clearance from the fixed-distance
control.** Eight 151 cleared on time without rescue, but later fell. None of
the other eight drivers cleared unassisted on time. No driver finished, so
this is not a general recovery strategy.

## Trigger from current observations

Keep the same nine frozen `ice_I01_rvs` starts as R75: Eight and Sixteen
151–153 and Student 281–283, stock JS `6c631c8`, official start, kart 0 and
reset 999. Compare unmodified Live, the original Back pulse at 140 m, and
Ray. All three arms use the same underlying policy for each driver.

Ray triggers on the second consecutive pre-action observation satisfying
all of these conditions:

- Forward speed is at least 40 m/s. Convert the normalized input by multiplying by 60.
- The center ray has a positive distance below its 80 m cap, no drop flag,
  and a gap no larger than one second of travel at the current forward speed.
- `wall_contact` and `airborne` are both zero.

The ray is a straight-line clearance signal, not a prediction of the path
through a turn. A saturated reading is not an obstacle at 80 m. The trigger
uses neither route progress nor a track ID, model ID or decision schedule.
It fires at most once. For 16 decisions (512 ms), force only the acceleration
head to Back; the other four heads continue to use the current observation.
Then return all five heads to the same driver. This is a hand-coded rule,
not a learned braking policy.

For a separate look at [center-ray timing before the first wall flag](center-ray-timing.md),
see the offline comparison of two village PPO runs. Neither used the override.

## Keep the original scoring clock

Verify all 18 Live and fixed Back controls against their prior records.
Reconstruct each first signal from the unmodified Live observations. Check
the prefix through the cut, compare same-state proposals with applied inputs,
and replay every tape including failures. A local clearance still requires
at least 224 m throughout offsets 97–112 from the **Live 140 m crossing**,
with no rescue from reset through the window. The scorer knows the route;
the Ray trigger does not. A pulse ending after the window starts is late
and cannot supply a gain.

Require at least two changed clearance gains over Live in each family and
no lost fixed Back clearance. Keep non-triggers, no-ops, late, short and
assisted cases. Report strict full-race finishes separately.

## Results

| Arm | Changed starts | Direct edits | On-time unassisted clearance | Rescue events over full races | Terminal outcomes |
|---|---:|---:|---:|---:|---|
| Live | — | — | 0/9 | 1 | 9 `noProgress` |
| Fixed Back | 9/9 | 104 | 1/9 | 9 | 6 `noProgress`, 3 `fell` |
| Ray | 9/9 | 140 | 1/9 | 6 | 7 `noProgress`, 2 `fell` |

| Driver | Live 140 m decision | Ray decision | Progress at trigger (m) | Window minimum (m) | Direct edits |
|---|---:|---:|---:|---:|---:|
| Eight 151 | 171 | 174 | 146.388 | 278.521 | 16 |
| Eight 152 | 86 | 81 | 130.724 | 194.165 | 14 |
| Eight 153 | 86 | 70 | 107.004 | 192.571 | 16 |
| Sixteen 151 | 269 | 269 | 140.784 | 186.031 | 16 |
| Sixteen 152 | 85 | 80 | 129.242 | 194.022 | 16 |
| Sixteen 153 | 143 | 127 | 106.591 | 194.219 | 16 |
| Student 281 | 86 | 25 | 17.285 | 189.156 | 15 |
| Student 282 | 86 | 82 | 133.178 | 188.265 | 16 |
| Student 283 | 87 | 25 | 17.285 | 189.929 | 15 |

Every Ray branch triggered and changed an input. No window was short or
late. Sixteen 151 had already used a rescue before the trigger. Eight 151
crossed 224 m at decision 235, four decisions earlier than fixed Back. It
reached 1,588.697 m before its first rescue, then used three rescues and fell.
The gain is on the same driver and start as R74, not a second independent
success. Student 281 and 283 spent their only intervention at 17.285 m,
well before the studied bottleneck. A trigger without a progress input is
not necessarily useful on another approach or another road.

## Verification and retry

The first attempt rejected a fractional `airborne` value. The simulator
combines normalized height above ground with a jump hint; this field is
continuous in [0, 1], not a binary sensor. The corrected validator accepts
that range while the trigger still requires exactly zero. This conservative
proxy does not establish wheel contact. The original plan and Eight 151
signal history matched the retry byte for byte. The partial attempt was
retained and is not counted as another sample.

The successful retry replayed 27 races over 15,304 decisions. Cost: 65.23
CPU seconds including children (240 s cap; 45.71 s elapsed), excluding the
incomplete attempt. No new training or sealed roads were used. Local summary
SHA256: `a4e27a4d8024b9fd1032830ad4c22c17a42d865549318381d5ae630c150ee333`.

```bash
just live-approach --out runs/live-approach-local
just test tests/test_live_approach.py tests/test_ice_approach_timing.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
