# Does the wall flag itself change how a student drives?

[Recovery](../learn/recovery.md) · [Immediate versus delayed control](transfer-wall-response.md) · [Development roads](width-transfer.md)

R64 held the whole command for 256 ms. That prevented the driver from
responding to *any* change, including speed, heading and road geometry.
Here both drivers act immediately. Only the `wall_contact` input differs
at the moment of intervention.

## Mask one input, not the action

Keep all 30 R64 starts: frozen R28 width-256 students 281–283, ten R29
development directions, stock kart 0, official start, reset 999 and JS
`6c631c8`. There is no new training or teacher assistance. These directions
were outside student training but are already known to the researchers.

1. Reproduce the original Live race, including its first wall flag, command
   digest, rescue history and terminal result. Reuse the R64 eligibility rule,
   **including** the start where holding the previous command was a no-op.
2. In Masked, watch the unmodified observations for the first wall flag.
   Starting at that decision, zero only `wall_contact` before inference for
   eight decisions. A clear frame consumes a step too. Restore the original
   input after 256 ms and never rearm. All 81 other inputs remain live.
3. On each flagged frame in the window, compare the masked and unmasked
   greedy commands on the **same current state**. Execute only the masked
   command. Verify the full prefix through the cut and the first divergence.
   Later differences between the two race tapes can reflect different states,
   so they are not additional direct effects of the flag.
4. Replay all races on stock JS, including failures. When the mask never
   changes a choice, require the complete tape and terminal result to match.

## Decision rule

Retain missed triggers, earlier rescues, short windows and no-ops in the
inventory. For each seed require at least four changed pairs, more Live-only
than Masked-only strict finishes and no more Live rescue events on those
pairs. All three seeds must pass. A strict finish uses no automatic rescue.
The changed subsets can differ from R64; compare the same starts before
attributing a difference to the input rather than the command hold.

A null result would not rule out collision feedback from other features.
Changing one observed value also need not correspond to a physically
possible state. This tests dependence on a particular input, not awareness
of an accident or the ability to drive an independently sealed road.

## Results: two strict finishes depended on the flag

**Only seed 281 passed the full gate.** The mask changed a command in 22 of
28 eligible branches. Across those 22 pairs, Live finished strictly 12 times
and Masked 10 times. Both Live-only finishes became `noProgress` when the
flag was hidden. No Masked-only strict finish appeared. Live also had one
more rescue event overall on changed pairs, so the finish advantage is not
evidence of uniformly safer driving.

| Seed | Changed | No-op | No flag | Strict Live / Masked on changed pairs | Rescue events Live / Masked | Gate |
|---|---:|---:|---:|---:|---:|---|
| 281 | 8 | 2 | 0 | 5 / 4 | 5 / 6 | Pass |
| 282 | 6 | 3 | 1 | 3 / 2 | 5 / 3 | Fail: more Live rescues |
| 283 | 8 | 1 | 1 | 4 / 4 | 3 / 3 | Fail: tied finishes |

All 30 Live records matched R64. The two `wkc_R06` starts without a flag
were retained but had no Masked branch. No window was short or already
assisted at the cut. All six no-ops reproduced the entire Live tape. Counting
all 28 eligible starts, including no-ops, Live finished strictly in 15/28
versus 13/28 for Masked. The 22 changed pairs included 13 Live finishes and
10 Masked finishes when assisted finishes were also counted.

### One flagged observation per window

In each Masked branch the flag was true only at the cut during the eight
observations. Thus all 22 direct command changes occurred at the first
flag, before the paired states diverged. The changed heads were drift (12),
exceed (7), steer (4), accel (3) and booster (1). Five commands changed two
heads. These counts compare proposals on the same state, not later tape
differences. They describe the observed Masked trajectories, not the
number of physical impacts.

### Compare the same starts with R64

These are the four starts whose strict status changed under at least one
intervention. Held repeats the previous command; Masked keeps control live.
The action column shows only differences at the first flag, Live → Masked.

| Seed / direction | Cut | Live | Held | Masked | Changed head |
|---|---:|---|---|---|---|
| 281 / `wkc_R06` | 4,259 | 167.632 s, strict | `noProgress` | 167.632 s, strict | None |
| 281 / `mine_R02` | 459 | 147.408 s, strict | 158.144 s, two rescues | `noProgress` | `drift` 1 → 0 |
| 281 / `moonhill_R04` | 575 | `noProgress` | 147.904 s, strict | `noProgress` | None |
| 282 / `china_R02_rvs` | 350 | 204.768 s, strict | `noProgress` | `noProgress` | `accel` 1 → 0 |

On the 22 starts where **both** interventions changed commands, strict
counts were 12 Live, 10 Held and 10 Masked. On `wkc_R06` and `moonhill_R04`,
holding the whole command changed the result while removing the flag did
not. The flag therefore does not explain every effect of delaying control.
These are the same drivers and starts as R64, not an independent replication.

All 58 runs matched stock replay across 194,037 decisions. The run used
227.22 CPU seconds including children (168.53 s elapsed). Local summary SHA256:
`2984f47408a0ccfb2fc6c7c1dfe102d4a60d8d21aa1b6506d25bf71b442f3ec3`.

## Reproduce offline

Requires the private R64 archive, R28 students, R29 records and prepared JS
workspaces. Use one Torch thread, one JS worker at a time and a fresh output
directory. The limit is 420 CPU seconds including children.

```bash
just wall-flag-ablation --out runs/wall-flag-ablation-local
just test tests/test_wall_flag_ablation.py tests/test_transfer_wall_response.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
