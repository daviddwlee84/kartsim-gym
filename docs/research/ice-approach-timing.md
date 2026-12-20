# Does the Ice approach maneuver work a little earlier or later?

[Recovery](../learn/recovery.md) · [Original approach test](ice-approach.md) · [Section 3 stalls](ice-section-stall.md)

**Eight 151 cleared on time at 130 m and 140 m, but not at 150 m.** The
150 m branch did cross 224 m without rescue, near the end of the scoring
window. No other driver cleared on time without assistance at either new
cut. None of the 36 runs finished the race.

## One scoring clock per driver

R74 found one on-time clearance with `back` at 140 m. R75 tests the same
16-decision (512 ms) input at the first crossing of 130 m or 150 m, without
choosing a new duration or steering command. Only the acceleration head is
forced. The original policy chooses the other four heads on every live
observation and resumes full control after the pulse.

Use the same nine frozen drivers on `ice_I01_rvs`: Eight and Sixteen seeds
151–153 and Student seeds 281–283. Reproduce all nine unmodified Live runs
and all nine 140 m Back runs from R74. Verify the control prefix through each
branch's own cut and replay every tape on stock JS `6c631c8`, official start,
kart 0, reset 999. This is a known development road, not a blind test.

For each driver, let `c` be the original Live decision at 140 m. Every branch
must be at or beyond 224 m at **all 16 observations from `c + 97` through
`c + 112`**, without a rescue from reset through the window. Starting later
does not extend the deadline. The test requires both neighbors to retain
Eight 151's clearance and each to gain at least two changed clearances per
family over Live, without losses. No-op, assisted and short starts remain in
the inventory. A strict full finish is a separate endpoint.

## Eight 151: crossing versus sustained clearance

The Live clock was decision 171, so all four branches were scored at
decisions 268–283. The two new interventions began six decisions (192 ms)
either side of the original cut.

| Arm | Cut | First observation at 224 m or beyond | Window minimum | Peak before first rescue | Outcome |
|---|---:|---:|---:|---:|---|
| Live | — | — | 192.255 m | 194.377 m | `noProgress` |
| Back at 130 m | 165 | 231 | 261.866 m | 609.432 m | `noProgress` |
| Back at 140 m | 171 | 239 | 270.643 m | 1,588.697 m | `fell` |
| Back at 150 m | 177 | 282 | 209.622 m | 609.002 m | `noProgress` |

The late branch reached the threshold at decision 282, **14 decisions after
the window began**. It did not meet the sustained criterion. Neither new
branch used a rescue. Both ultimately stopped near 609 m of peak progress.
The central branch reached much farther before its first rescue, but later
used three rescues and fell. This is one driver's sensitivity to timing,
not independent replication across drivers.

## All scheduled starts

| Arm | Starts | Direct changes | On-time unassisted clearance | Rescue events over full races | Terminal outcomes |
|---|---:|---:|---:|---:|---|
| Live | 9 | — | 0 | 1 | 9 `noProgress` |
| Back at 130 m | 9 | 142 | 1 | 3 | 7 `noProgress`, 1 `stuck`, 1 `fell` |
| Back at 140 m | 9 | 104 | 1 | 9 | 6 `noProgress`, 3 `fell` |
| Back at 150 m | 9 | 48 | 0 | 1 | 8 `noProgress`, 1 `stuck` |

All windows were complete and every intervention changed at least one
command. Direct changes compare the applied acceleration with the same-state
proposal. The fixed pulse therefore changed different numbers of choices at
different distances. Sixteen 151 already had a rescue before every cut. Its
130 m branch reached a window minimum of 281.228 m but did not qualify.
Neither neighbor met the cross-family rule. The original 140 m result is a
reproduced control, not a second gain.

## Reproduce offline

Requires the private R74 archive and the frozen inputs of the preceding Ice
studies. Use a fresh output directory. All 36 runs matched stock replay over
17,917 decisions. One Torch thread and one JS worker at a time used 84.50 CPU
seconds including children (240 s limit; 58.03 s elapsed). Local summary
SHA256: `60dc588b63e1dfd82a387dfadea83d4a0e133fa5ebc84f8c2e5bf95ae8bc3c4f`.

```bash
just ice-approach-timing --out runs/ice-approach-timing-local
just test tests/test_ice_approach_timing.py tests/test_ice_approach.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
