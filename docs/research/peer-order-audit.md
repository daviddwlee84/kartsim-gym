# Does peer order change the first command after impact?

**R60b passed: reversing the seven peer rows changed 0 of 12 greedy commands.**
Both traffic orders passed separately. Four of the 16 starts had no eligible
impact and remain misses, not agreements.

## Method

Reuse the [R44 traffic orders](impact-orders.md) and the [R45 Visible control](contact-peer-control.md).
These are the same eight starting slots per order on `village_R01`, not new
samples. Use JS `6c631c8`, kart 0, reset 999, collisions and slipstream on,
catchup off. Keep the seed-11 Visible adapter (`e534350c3372`) and its frozen
solo parent (`222295679c57`). No training, new scenarios or reserved roads.

Check the archived plans, track, roster weights and tapes by SHA256. Select the
first focal impact after decision 400 preceded by 32 impact-free decisions,
with all eight drivers still active 96 decisions later. Replay the R44 Visible
commands and capture the focal observation immediately after the hit, before
command `cut`. Verify the packet history and 96-step outcome against R45
Visible, which reproduced R44 with zero command changes. R45's saved command
tape is **Masked**, so the reference command comes from R44 at `cut`.

Require the adapter's nearest-first greedy command to match that reference.
Query the same adapter again with peer rows and presence bits in reverse order,
leaving the focal state and peer set intact. Never drive the reversed command.
The gate requires identical choices on all five action heads at every matched
cut in **both** orders. The 96 steps verify history, not 96 test observations.

## Paired data

Flat command IDs are in the listed slot order. Each ID was the same in both queries.

| Traffic order | Matched slots | Visible and reversed IDs | Missed slots | Changed |
|---:|---|---|---|---:|
| 3 | 0, 2, 3, 4, 5, 6, 7 | 59, 23, 59, 23, 50, 32, 67 | 1 | 0/7 |
| 5 | 0, 1, 3, 4, 7 | 22, 41, 59, 41, 58 | 2, 5, 6 | 0/5 |

The adapter flattens ordered rows. Different logits can still pick the same
command. All seven peers were present, so this test cannot establish invariance
under padding, other permutations or later decisions. R45 found command
changes over full windows when peers were hidden. Reordering visible peers
at one instant tests a different question. No tactical gain follows.

## Reproduce offline

Use the prepared Home workspace, R38 mixed-grid plan and frozen roster, R44
resumed archive and R45 archive. Choose a fresh output directory. One JS
worker and one Torch thread used 19.75 CPU seconds including children (180 s
cap); the full command took 20.15 s wall time. Local summary SHA256:
`afb8ae935b3838f8ab27bbfc595b4a5f268d752869352704b8a3f87a74f464b7`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export TMPDIR="$PWD/runs/r22-tmp"
just test tests/test_peer_order_audit.py
just peer-order-audit --out runs/peer-order-audit-r60
just test tests/test_peer_order_audit.py tests/test_contact_peer_control.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
