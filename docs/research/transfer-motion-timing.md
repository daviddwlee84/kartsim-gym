# R33: Does contact or crossing precede low progress?

[R31 geometry](transfer-lead.md) · [R32 first flags](transfer-interruptions.md) · [Original transfer gate](same-base-transfer.md)

## Frozen replay protocol

`just transfer-motion-timing` freezes this registration before simulation.
The two digests identify the original private summary files, not these pages.

```json
{
  "r31_sha256": "e4813b98438f2fd266bce5743c3e8c2a44c1c8c3cc904de6da1daa4a19c6b68a",
  "r32_sha256": "b1fdb34857a25847ff7e5b794b48bdc138e39e46840790c84e33f4351a2a69ae",
  "starts": 192, "setups": 60, "pairs": 180,
  "engine": "js", "workers": 1, "budget_cpu_s": 700,
  "process_cap_s": 320, "setup_children_cap_s": 10,
  "horizon": 96, "decision_ms": 32,
  "contact": "first positive increment of the race contact counter",
  "crossing": "first absolute route gap <= 2 m with 3D distance <= 8 m",
  "low": "first individual route delta < 0.32 m for either kart",
  "order": "first post-cut decisions; retain ties, absent events and interrupted branches"
}
```

Use the prepared offline Home workspace (`village_R01`, KartSim `6c631c8ca1c8`,
reset 999, collisions and slipstream on). No remote HEAD check, new split,
training or new starts. Keep the R22 Eight 142 base, R17 adapters trained
against Single 141 (161–163), both slots and all original odd delays −31 to
+31 against Eight 141, Single 143 and Eight 143. Compare Visible to the same
adapter with the peer mask zeroed. Pair by rival, slot, prefix and seed.

Verify both reports and their linked archives, including all six cells and
the original clean gate. Require all 60 prefix hashes, base controls and
byte-matched packets through the cut, all 180 pairs, all 360 scores and exact
R31 diagnostics including first interruption steps, flags and deltas. Check
contiguous decision clocks, contact increments, geometry and motion against
the replay. Any discrepancy or unavailable timing makes the timing gate
**unmet** for the whole panel. Never recover times from window totals.

Use the cut as baseline only. Observe steps 1–96 even after an interruption.
A rescue change still interrupts but is not itself low progress. Retain
simultaneous driver flags. Order the first three event types within each
branch only after verification. Count full orders and each pairwise relation
(before, same decision, after, either alone or neither), overall and per
rival/slot and mode; also describe interrupted branches and held leads.
Missing means not observed in this window, not a late event.

A clean pass still needs crossing, a lead of at least 5 m throughout 81–96,
uninterrupted motion and zero new contact ticks. Visible must have strictly
more clean passes and no more contact ticks in **every** cell. Timing cannot
change this gate or establish causation.

## Replay and regression fixture

**Timing verified; the transfer gate still fails.** Of 192 original starts,
132 had no setup. All 60 restored prefixes and base controls, 180 pairs and
360 branch scores and first-interruption records matched. The 34,560 post-cut
decisions had contiguous clocks. No rescues occurred, so the first low-progress
decisions also match the first interruptions, including R32's one Visible
two-driver tie. The pairs share 60 approaches; they are not independent starts.

In **93 of 116 Visible** and **93 of 118 Masked** interrupted branches there
was no new contact anywhere in the window. Contact came strictly before low
progress in only **9 / 10** branches (Visible / Masked). It came later in
14 / 15. No contact and low-progress firsts shared a decision. So a contact
counter alone would miss most of these interruptions. This does not rule out
pre-cut effects, identify the cause of low progress or show that masking helped.

Among interrupted held leads (6 / 6), crossing came before low progress in
2 / 2, after in 2 / 2 and never in 2 / 2. Only one of those twelve branches
had new contact, in Masked **after** low progress and crossing. Among all
9 / 8 held leads the clean count remains 1 / 0; Eight 143 slot 0 still has
7 / 6 contact ticks, vetoing the only clean gain. **Zero of six cells passed.**
Keep the original gate. Crossing here is proximity, not necessarily an overtake.

### First decisions by rival and slot

C = contact, X = crossing, L = low progress. Each row compares A vs B and
partitions all N branches per mode, including interruptions. Entries are
Visible / Masked. A tie means the same 32 ms decision, not physical simultaneity.
The 37 / 39 branches with contact account for 63 / 65 contact ticks.

| Rival slot | A vs B | N | A before B | Tie | A after B | A only | B only | Neither |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| eight-141 0 | C vs L | 36 | 0 / 0 | 0 / 0 | 1 / 1 | 5 / 6 | 11 / 12 | 19 / 17 |
| eight-141 0 | X vs L | 36 | 3 / 4 | 0 / 0 | 0 / 1 | 9 / 9 | 9 / 8 | 15 / 14 |
| eight-141 0 | C vs X | 36 | 0 / 0 | 0 / 0 | 6 / 7 | 0 / 0 | 6 / 7 | 24 / 22 |
| eight-141 1 | C vs L | 27 | 1 / 1 | 0 / 0 | 4 / 4 | 0 / 0 | 22 / 22 | 0 / 0 |
| eight-141 1 | X vs L | 27 | 1 / 1 | 0 / 0 | 11 / 10 | 0 / 0 | 15 / 16 | 0 / 0 |
| eight-141 1 | C vs X | 27 | 0 / 0 | 1 / 0 | 4 / 5 | 0 / 0 | 7 / 6 | 15 / 16 |
| single-143 0 | C vs L | 27 | 4 / 4 | 0 / 0 | 2 / 2 | 0 / 0 | 15 / 15 | 6 / 6 |
| single-143 0 | X vs L | 27 | 8 / 8 | 0 / 0 | 1 / 2 | 0 / 0 | 12 / 11 | 6 / 6 |
| single-143 0 | C vs X | 27 | 0 / 0 | 0 / 0 | 6 / 6 | 0 / 0 | 3 / 4 | 18 / 17 |
| single-143 1 | C vs L | 39 | 3 / 3 | 0 / 0 | 0 / 0 | 2 / 2 | 27 / 27 | 7 / 7 |
| single-143 1 | X vs L | 39 | 4 / 4 | 0 / 0 | 0 / 0 | 3 / 3 | 26 / 26 | 6 / 6 |
| single-143 1 | C vs X | 39 | 0 / 0 | 0 / 0 | 5 / 5 | 0 / 0 | 2 / 2 | 32 / 32 |
| eight-143 0 | C vs L | 36 | 0 / 0 | 0 / 0 | 2 / 2 | 5 / 4 | 13 / 13 | 16 / 17 |
| eight-143 0 | X vs L | 36 | 2 / 3 | 0 / 0 | 4 / 4 | 8 / 8 | 9 / 8 | 13 / 13 |
| eight-143 0 | C vs X | 36 | 1 / 1 | 1 / 0 | 5 / 5 | 0 / 0 | 7 / 9 | 22 / 21 |
| eight-143 1 | C vs L | 15 | 1 / 2 | 0 / 0 | 5 / 6 | 2 / 2 | 5 / 4 | 2 / 1 |
| eight-143 1 | X vs L | 15 | 1 / 2 | 0 / 0 | 7 / 7 | 3 / 3 | 3 / 3 | 1 / 0 |
| eight-143 1 | C vs X | 15 | 0 / 0 | 0 / 0 | 8 / 10 | 0 / 0 | 3 / 2 | 4 / 3 |
| Total | C vs L | 180 | 9 / 10 | 0 / 0 | 14 / 15 | 14 / 14 | 93 / 93 | 50 / 48 |
| Total | X vs L | 180 | 19 / 22 | 0 / 0 | 23 / 24 | 23 / 23 | 74 / 72 | 41 / 39 |
| Total | C vs X | 180 | 1 / 1 | 2 / 0 | 34 / 38 | 0 / 0 | 28 / 30 | 115 / 111 |

### Joint order

Only the events shown occurred. `=` retains ties. These are all nonempty
categories across both modes; the counts sum to 180 in each mode.

| First decisions | Visible | Masked |
|---|---:|---:|
| None | 41 | 39 |
| L | 74 | 72 |
| X | 9 | 9 |
| X then L | 7 | 9 |
| L then X | 12 | 12 |
| X then C | 13 | 13 |
| C then X | 1 | 1 |
| X then L then C | 3 | 3 |
| X then C then L | 8 | 10 |
| L then X then C | 10 | 12 |
| C=X then L | 1 | 0 |
| L then C=X | 1 | 0 |

One local JS worker; 496.09 CPU seconds measured by the script, including
320.74 across setup children and worker combined. The full recipe used
496.64 CPU seconds (461.47 user, 35.17 system), 603.52 s elapsed. Private
summary SHA256: `884d34ee1f0f641b06eac4b488fd44459f2b720d332277f16fd26bc37d76e587`.
CPU times vary between runs.

## Reproduce offline

Use the original `runs/transfer-lead`, `runs/transfer-interruptions` and
`runs/r22-same-transfer` archives, R31's R14 actors, R17 challenge inputs
and adapters, and a prepared pinned workspace. The run creates a fresh
`runs/transfer-motion-timing` directory; use `--out` with a new suffix for a
repeat. The summary binds the plan and raw replay by SHA256. The local test
reads the default archive and recomputes the timing tables without a simulator.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
export KARTSIM_GYM_MLFLOW=0 PYTHONDONTWRITEBYTECODE=1 UV_NO_CACHE=1 NODE_DISABLE_COMPILE_CACHE=1
/usr/bin/time -p just transfer-motion-timing
just test tests/test_transfer_motion_timing.py tests/test_transfer_interruptions.py \
  tests/test_transfer_lead.py tests/test_pass_interruptions.py -p no:cacheprovider -ra
```

`transfer_interruptions.recount` checks R31 against R22 before the R32
comparison. `same_base_passes.restore` reproduces the base control.
`pass_interruptions.replay` checks the original packets and scores while a
read-only wrapper records the cut and each subsequent `PackEnv` observation.
The wrapper takes distances from the true peer coordinates in both modes,
not from a policy's masked input. Deltas use the original float32 arithmetic.
Each decision spans two 16 ms physics ticks; the counter can rise by two,
but the two ticks cannot be ordered against the end-of-decision geometry.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
