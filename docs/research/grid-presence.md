# Does the driver need rival measurements or just their presence?

[Evaluation](../learn/evaluation.md) · [Visibility control](grid-visibility.md) · [Order metric](grid-position-change.md)

**The five-kart advantage over fully masked inputs did not survive a
presence-only comparison.** The focal driver gained cleanly six times with
full information, once with the mask cleared, and seven times with the
mask retained but rival measurements zeroed. These are the same five starts,
not three independent experiments.

## Separate two kinds of information

R92 keeps the [R91](grid-visibility.md) protocol, all 16 matched slots,
the frozen seed-41 Deep Sets adapter, live copies of the same Home expert,
JS `6c631c8`, `village_R01`, practice kart, reset 999, collisions and
slipstream on, catchup off. No new training. Reproduce each Visible race
and give both arms the same opening 128 decisions (4.096 s). Then modify
only the focal driver's peer inputs:

- **Visible:** ordinary opponent measurements and mask.
- **Presence:** keep the true mask but replace all eight measurements in
  each row with zeros. The network sees the count and a sum of identical
  embeddings of zero rows. This is an artificial input, not a separately
  trained count-only model. The R92 archive identifies this control as
  `masked` with `hidden_field=peers` and `keep_mask=true`.
- **Masked (R91):** clear the mask, which hides both measurements and count.
  This archived comparison is descriptive only.

Replay all new branches. Verify that only the focal command differs at the
first divergence (decisions 134–324). Keep the [same event definition](grid-position-change.md):
only the first reversal per rival after the cut, holding a 5 m gap for 16
active decisions on each side, without kart impacts or rescue for either
driver throughout the window. This measures route order, not intent.

## Full measurements versus presence only

Every slash below separates **Visible / Presence**. Contacts are counted
after the cut. The final column compares clean gain counts by starting slot.

| Karts | Clean gains | Clean losses | Focal impacts | Field contacts | More / fewer / equal gains with Visible |
|---|---:|---:|---:|---:|---:|
| 3 | 0 / 0 | 1 / 0 | 26 / 148 | 58 / 200 | 0 / 0 / 3 |
| 5 | 6 / 7 | 0 / 1 | 327 / 178 | 659 / 533 | 2 / 2 / 1 |
| 8 | 7 / 8 | 7 / 8 | 396 / 529 | 2,636 / 2,456 | 1 / 2 / 5 |
| Total | 13 / 15 | 8 / 9 | 749 / 855 | 3,353 / 3,189 | 3 / 4 / 9 |

Require more improved than regressed slots, no more clean losses, focal
impacts or field contacts, and no lost strict seat finishes at each size.
No size passed. Both arms retained 97/98 rescue-free seat finishes. With the
focal driver in slot 3 on the eight-kart grid, Visible required a rescue for
rival 1 while Presence timed out rival 7. The equal totals hide different
outcomes. All focal drivers finished strictly.

This does not establish that rival measurements are useless. The trained
policy was not designed for either ablation. The comparison shows why
full visibility versus a blank mask cannot by itself establish tactical
use of geometry. A useful next control would vary a rival's behavior after
a common approach and check the focal response before contact.

## Reproduce offline

Use the private R79/R89/R91 archives and the frozen weights. There were
53,497 visible and 59,138 presence-only world decisions. Cost: 135.99 CPU
seconds including children (520 s limit), 133.80 s elapsed. Summary SHA256:
`70e5d2db19037766d26890a6daeaf2668778cd36b880d6362290637bfaa49ad8`.

```bash
just grid-presence --out runs/grid-presence-local
just test tests/test_grid_visibility.py tests/test_grid_position_change.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
