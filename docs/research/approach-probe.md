# Does a short slowdown clear Village R13?

[First stalls](stall-trace.md) · [Research priorities](research-queue.md)

**No, not at this location and duration.** We reused all seven drivers from
[first visits](first-visits.md), not just the four whose earlier stalls clustered.
These are 21 JS starts on a known development road, not 21 independent seeds.
Pin `6c631c8`, stock kart 0, seed 999, official start. No training or external
reset. The seven unmodified terminal rows had to match the earlier panel.

Freeze the protocol before this diagnostic. At the first crossing of 440 m,
retain live feedback but replace the throttle head for the next 12 decisions
(384 ms) with brake/back (primary) or neutral (secondary). Then resume all
five policy heads. Match every pre-intervention observation, applied command
and progress through the crossing. Measure signed forward speed at pulse end
and peak progress over the entire race. Crossing 615 m is a local indicator,
not a finish. These thresholds were informed by the earlier development data.

| Control | Slower at pulse end | Median paired change (km/h) | Reached 615 m | Finished |
|---|---:|---:|---:|---:|
| Unmodified | — | — | 3/7 | 0/7 |
| Lift | 5/7 | −30.00 | 1/7 | 0/7 |
| Brake | 6/7 | −40.52 | 0/7 | 0/7 |

All 14 interventions changed commands at all 12 decisions. Every run ended
in `noProgress`. No previously blocked driver gained a crossing. The three
unmodified drivers that cleared the threshold reached roughly 5,951, 5,950
and 1,439 m. Later commands respond to the modified trajectory; this is not
a pure speed intervention. Reject this fixed pulse, not all braking strategies.

```bash
just approach-probe --init "$GENERALIST" --studies runs/start-61 runs/start-62 runs/start-63 --visits runs/first-visits-b --out runs/approach
```
