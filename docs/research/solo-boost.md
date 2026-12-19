# Can a solo time trial have a blue team gauge?

[Research log](../index.md) · [Shared team boost](team-learning.md) · [AI board rules](ai-board.md)

**Yes, under the team-nitro setting at standard speed.** One kart can fill
its own team gauge and convert ordinary nitro. This is not the default
personal-nitro setting, and it needs no teammate or lobby. The blue gauge is
also distinct from the second stage of a dual booster.

## Which setting does what?

- The pinned [time-trial options](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/ui/ranking-ready-window.ts#L235-L249)
  distinguish standard speed (`7`) from unlimited (`4`) and personal (`个人赛`)
  from team (`组队赛`) nitro. In the single-car simulator these correspond to
  `EnvConfig(race_speed=7, race_booster=0)` and `race_booster=1` at the same speed.
- Under standard team rules the [time-trial vehicle](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/timeattack/race-asset-builder.ts#L285-L290)
  has neither direct conversion nor external gauge delivery. Its own drift
  charge moves a [local meter](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/driving/team-gauge.ts#L50-L85)
  toward a queued target. A full meter upgrades existing slots and temporarily
  locks them. It does not create an extra nitro from nothing. The
  [time-trial HUD](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/timeattack/race-hud.ts#L160-L164)
  receives the gauge fraction. The standard 82 features do not expose it directly.
- At unlimited speed with team nitro the vehicle takes a **direct conversion**
  path. The [tachometer](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/driving/tachometer.ts#L54-L64)
  suppresses the gauge in unlimited mode. This is a code-path check, not one
  of the measured races below.
- `TeamRaceEnv` instead collects charge from several vehicles and delivers
  targets to teammates. The separate [AI board](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/FINGERING_STANDARD.md#L130-L143)
  forces personal nitro at standard speed. A solo team-nitro finish does not
  qualify as a board result under the same physics. No live site was tested.

## Same drivers, different solo rules

On KartSim `6c631c8`, JS official start, `village_R01`, two laps, kart 0,
standard speed, seed 999 and default automatic assistance, run the frozen
[home expert and historical eight-track driver](driving-panel.md) once each
per rule. No updates, opponent, policy override or manual rescue. JS playback
and fresh strict native inference reproduced the full action sequence and time
for each run. Each controller still chose its own actions under the new rule.

| Driver | Nitro | Time (s) | Decisions | Meter fills | Blue activations | Ticks with blue stock |
|---|---|---:|---:|---:|---:|---:|
| Expert | Personal | 102.640 | 3,208 | 0 | 0 | 0 |
| Expert | Team | 105.600 | 3,300 | 15 | 21 | 4,254 |
| Generalist | Personal | 109.536 | 3,423 | 0 | 0 | 0 |
| Generalist | Team | 113.024 | 3,532 | 14 | 14 | 2,028 |

An instrumented JS replay counted full-meter notifications, ticks with at
least one converted slot and entries into [team booster state 4](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/driving/booster-state.ts#L66-L80).
A fill can convert more than one slot or none. Both team runs showed nonzero
gauge travel, slot locks and actual use; neither used direct conversion. This
is stronger evidence than inferring blue nitro from a time difference alone.
The team runs were 2.960 and 3.488 s slower. These two frozen drivers trained
under personal rules cannot establish which rules allow the best specialist.

## Reproduce

Use a prepared workspace and trusted local PPO files. The generalist is a
compact copy of the eight-track model; the SHA256 values identify these
specific files, not arbitrary exports of the same weights.

- Expert: `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`
- Generalist: `36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`

```bash
just solo-boost --expert "$EXPERT" --generalist "$GENERALIST" --out runs/solo-boost/verified --native
```

Use a fresh output directory. Omit `--native` for JS only. The report and
four action files remain local. Each event probe uses the installed simulator
in a temporary bundle and checks the replay length and race clock. Repeats
are consistency checks, not additional independent trials.

<!-- related-lessons:begin -->
## Related lessons

- [01 · The RL loop](../learn/fundamentals.md)
<!-- related-lessons:end -->
