# R31: Measuring a held lead separately from a crossing

[Transfer design](same-base-transfer.md) · [Contact audit](peer-contact-tail.md) · [Training-rival comparison](pass-spacing.md)

## Replay contract

`just transfer-lead` reads this registration before opening the simulator.
The R22 transfer archive records clean passes, not the two geometry flags.
A miss cannot tell us which condition failed.

```json
{
  "r22_sha256": "f490435e6db2abf7034290d7982de31620cae4e8ac2c8c6cdf38c28706e8fee5",
  "starts": 192, "setups": 60, "pairs": 180,
  "budget_cpu_s": 700, "process_cap_s": 320, "setup_children_cap_s": 10,
  "engine": "js", "workers": 1,
  "crossing": "any step 1-96 with absolute route gap <= 2 m and distance <= 8 m",
  "held_lead": "ego route lead >= 5 m at every step 81-96",
  "gate": "strictly more visible clean passes and no more contact ticks in every rival/slot cell"
}
```

Use the pinned offline Home workspace (`village_R01`, KartSim `6c631c8ca1c8`),
collisions and slipstream on, reset seed 999. Keep the R22 Eight 142 base,
R17 visible adapters (seeds 161–163, trained against Single 141), and transfer
rivals Eight 141, Single 143 and Eight 143. Compare each adapter against itself
with its peer mask zeroed. No training, new layouts or new split.

Retain both grid slots and the 32 odd delays from −31 to +31. Restore only the
archived first closing setups through step 2400; count the other starts as
no setup, not failed passes. Require every prefix hash, base control and both
96-step scores per pair (status, clean pass, contact ticks and length) before
publishing any geometry. Abort on missing evidence or a mismatch.

Count crossing and held lead independently, **including interrupted windows**.
Keep the original motion rule: either kart advancing less than 0.32 m in a
step or changing its rescue counter interrupts the window. A clean pass needs
both geometry conditions, uninterrupted motion and zero new contact ticks.
Also count uninterrupted contact-free leads without crossing, descriptively.
Pair by rival, slot, prefix and adapter seed; compare overall and in each of
six cells. A pooled difference cannot override the gate.

## Replay regression fixture

All 60 prefix hashes and base controls matched. Both scores matched in every
one of 180 pairs (360 branches); 132 starts had no setup. The local archive
test checks the following counts against the ledger. Entries are Visible / Masked.

| Rival | Slot | Starts | Pairs | Crossing | Held lead | Interrupted | Contact ticks | Clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eight-141 | 0 | 32 | 36 | 12 / 14 | 4 / 5 | 12 / 13 | 6 / 7 | 0 / 0 |
| eight-141 | 1 | 32 | 27 | 12 / 11 | 1 / 1 | 27 / 27 | 18 / 18 | 0 / 0 |
| single-143 | 0 | 32 | 27 | 9 / 10 | 0 / 0 | 21 / 21 | 7 / 7 | 0 / 0 |
| single-143 | 1 | 32 | 39 | 7 / 7 | 0 / 0 | 30 / 30 | 5 / 5 | 0 / 0 |
| eight-143 | 0 | 32 | 36 | 14 / 15 | 2 / 1 | 15 / 15 | 7 / 6 | 1 / 0 |
| eight-143 | 1 | 32 | 15 | 11 / 12 | 2 / 1 | 11 / 12 | 20 / 22 | 0 / 0 |
| Total | – | 192 | 180 | 65 / 69 | 9 / 8 | 116 / 118 | 63 / 65 | 1 / 0 |

Seven pairs held a lead in both modes, two only in Visible, one only in
Masked and 170 in neither. Six leads per mode occurred during interrupted
windows. Crossing counts in the same paired order were 63, 2, 6 and 109;
42 Visible and 46 Masked crossings were interrupted. Neither mode had an
uninterrupted contact-free held lead without a crossing.

**No cell passed.** On the only clean pass (Eight 143, slot 0, delay −13,
seed 161), Visible crossed and held the lead; Masked did neither. Both kept
moving without contact. The extra Visible contact tick elsewhere in that cell
vetoed the gain. Keep the transfer decision negative.

One JS worker used 409.52 CPU seconds including 267.35 in children as measured
by the script. The whole recipe used 410.05 CPU seconds (492.10 s elapsed).
Reference summary SHA256:
`e4813b98438f2fd266bce5743c3e8c2a44c1c8c3cc904de6da1daa4a19c6b68a`.

## Scope of the comparison

The 180 pairs share 60 approaches, not 180 independent starts. Each adapter
acts from the same restored cut; later motion, proximity and contact are
outcomes, not matching variables. A crossing is a proximity test, not proof
of a change of order. A held lead can reflect a slowing rival. Neither measure
alone shows a safe pass, a race win or generalization beyond these Home rivals.
The [interruption study](pass-interruptions.md) used the training rival;
none of its flags substitute for missing transfer observations.

## Reproduce locally

Requires `runs/r22-same-transfer`, the R14 counterpart and paired actors,
the R17 challenge inputs and adapters, and an already prepared Home workspace.
The cached checkout must match the pin; the offline run does not query remote
HEAD. `peer_contact_tail.archive` calls `same_base_transfer.recount` to verify
the nested plans, panels, controls and seed grids. `same_base_passes.restore`
recreates the base approach; `pass_interruptions.replay` checks each packet
through the cut and both original scores. `pass_spacing.compare` counts the
observed flags only after all rivals pass verification.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
export KARTSIM_GYM_MLFLOW=0 PYTHONDONTWRITEBYTECODE=1 UV_NO_CACHE=1 NODE_DISABLE_COMPILE_CACHE=1
just transfer-lead
just test tests/test_transfer_lead.py tests/test_pass_interruptions.py \
  tests/test_pass_spacing.py tests/test_peer_contact_tail.py \
  tests/test_same_base_transfer.py tests/test_handoff_control.py -p no:cacheprovider -ra
```

The recipe requires a fresh output directory (`runs/transfer-lead` by default).
`summary.json` binds `plan.json` and the instrumented `replay.json` by SHA256.
The local archive test rechecks every saved branch against R22, then recomputes
the paired totals and cell decisions without starting a simulator.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
