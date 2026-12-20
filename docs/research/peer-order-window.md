# Does peer order matter after the first command?

**Yes. Reversing peer rows changed a greedy command in 10 of 12 windows.**
All 12 first decisions reproduced [R60b](peer-order-audit.md), but neither
traffic order met the R61b requirement of zero differences over all 96 decisions.
The earliest difference came three decisions after the first query.

## Hold the history fixed

Reuse the [R44 starts](impact-orders.md) and [R45 Visible histories](contact-peer-control.md)
on `village_R01` (JS `6c631c8`, kart 0, reset 999, collisions and slipstream on,
catchup off). Keep the seed-11 adapter `e534350c3372` and frozen solo parent
`222295679c57`. No training, new starts or reserved roads. Order 3 slot 1 and
order 5 slots 2, 5 and 6 remain misses, not agreements.

Verify the R60b summary and plan, reselect each R44 cut and replay only the
original eight-driver commands. At offsets 0–95 from the first observation
after impact, query the focal adapter twice on the same state: nearest-first,
then with all seven peer rows and their presence masks reversed. Check every
original command against the R44 tape, both offset-zero commands against R60b,
and the packet history and outcome against R45 Visible. The R45 saved tape is
Masked, not the reference. Never execute the reversed query's command.

## Matched windows

Count a decision once if any action head differs. Head columns count decisions
where that head differs. Each changed command happened to differ in one head.
Offsets are zero-based; a dash means the two queries always agreed.

| Order | Slot | First offset | Changed / 96 | Steer | Accel | Drift | Booster | Exceed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0 | 12 | 7 | 2 | 0 | 0 | 2 | 3 |
| 3 | 2 | 4 | 3 | 2 | 0 | 0 | 1 | 0 |
| 3 | 3 | 11 | 4 | 0 | 0 | 0 | 2 | 2 |
| 3 | 4 | 25 | 1 | 0 | 0 | 0 | 1 | 0 |
| 3 | 5 | 65 | 1 | 0 | 0 | 0 | 1 | 0 |
| 3 | 6 | 30 | 5 | 1 | 0 | 0 | 4 | 0 |
| 3 | 7 | 3 | 6 | 1 | 0 | 0 | 5 | 0 |
| 5 | 0 | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 5 | 1 | 77 | 2 | 0 | 0 | 0 | 1 | 1 |
| 5 | 3 | 7 | 7 | 2 | 0 | 2 | 1 | 2 |
| 5 | 4 | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 5 | 7 | 9 | 4 | 2 | 0 | 0 | 1 | 1 |

| Order | Windows with a change | Changed decisions | Steer | Accel | Drift | Booster | Exceed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 7/7 | 27/672 | 6 | 0 | 0 | 16 | 5 |
| 5 | 3/5 | 13/480 | 4 | 0 | 2 | 3 | 4 |
| Both | 10/12 | 40/1,152 | 10 | 0 | 2 | 19 | 9 |

The 1,152 decisions are repeated observations within 12 histories, not
independent starts. The first command alone missed every difference. This
falsifies command invariance for this adapter and reversal, but says nothing
about whether executing a different command would improve a race.

## Reproduce offline

Use the prepared Home workspace, frozen R38 roster and plan, R44 resumed
archive, R45 archive and R60b summary `afb8ae935b38`. Use a fresh output path.
One Torch thread and one JS worker used 16.41 CPU seconds including children
(180 s cap); the full command took 15.69 s wall time. Local summary SHA256:
`bb8abc1477995a909091efbef9eddbd1ca0630be375f9513ea4c35137c3bc107`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export TMPDIR="$PWD/runs/r22-tmp"
just test tests/test_peer_order_window.py
just peer-order-window --out runs/peer-order-window-r61
just test tests/test_peer_order_window.py tests/test_peer_order_audit.py tests/test_contact_peer_control.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
