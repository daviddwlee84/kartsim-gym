# Can steering at first contact recover a full race?

[Recovery](../learn/recovery.md) · [Paired wall controls](wall-counterfactual.md) · [Short-term advantage](wall-advantage.md)

**Right converted all three Student starts on `village_R14` to rescue-free
finishes. No other direction converted.** Left also worked for seed 282
on that same road. The action library therefore supplied four demonstrations
on one direction, short of the registered requirement of two directions.

## Keep the same contact states

Reuse all 54 [R85](wall-counterfactual.md) Live and Back pairs on 18 exposed
development directions where none of nine frozen drivers previously finished.
Keep the R28 width-256 Students (281–283), JS `6c631c8`, practice kart 0,
official starts and reset 999. No new training or sealed roads.

On the first pre-action `wall_contact` flag, force only steering to Left or
Right for eight decisions (256 ms), once per race. The other four heads come
from the original model on each current state. Then return full control.
The trigger uses neither a road ID nor a scheduled time. Check the original
commands, progress and rescue events before the change, the observation at
contact, the proposals and stock replay. A conversion needs an actual edit,
at least one subsequent live decision and a finish without automatic rescue.

## One road, three different contacts

| Seed | First contact decision | Progress (m) | Live / Back | Left | Right | Live decisions after Right |
|---|---:|---:|---|---|---:|---:|
| 281 | 619 | 898.308 | both noProgress | noProgress | 201.920 s | 5,683 |
| 282 | 1,349 | 2,021.672 | both noProgress | 210.960 s | 205.392 s | 5,062 |
| 283 | 1,921 | 2,807.294 | both stuck | stuck | 205.824 s | 4,503 |

Right changed 8, 8 and 6 commands respectively. Left changed 5 on seed
282 and was a no-op for 281 and 283. All four finishes were rescue-free.
Different contact distances do not turn these starts into independent roads.

## All scheduled starts

| Arm | Starts | Finished | noProgress | Fell | Stuck | Rescue events |
|---|---:|---:|---:|---:|---:|---:|
| Live (R85) | 54 | 0 | 35 | 12 | 7 | 52 |
| Back (R85) | 54 | 0 | 31 | 16 | 7 | 56 |
| Left | 54 | 1 | 34 | 11 | 8 | 46 |
| Right | 54 | 3 | 33 | 15 | 3 | 56 |

Both new arms returned control on every start. Left made 245 direct edits;
18 no-ops, one short window and six assisted windows left 29 comparable
pairs. Right made 306 edits; seven no-ops, two short and six assisted windows
left 39. The counts classify windows, not mutually independent races.

## Why the short-term label can miss a recovery

Average progress relative to Live at offsets 81–96 after contact, requiring
a changed command and full unassisted window. Only 23 starts across nine
directions qualified for all three interventions. On that common subset:

| Action or hindsight choice | Mean gain (m) | Positive starts |
|---|---:|---:|
| Back | −21.135 | 3 |
| Left | −17.326 | 9 |
| Right | −1.479 | 10 |
| Best of Live and Back | +1.745 | 3 |
| Best of all four | +3.181 | 15 |

The last two rows use future outcomes. They are ceilings, not policies.
Consider the individual Right comparisons on `village_R14`: seed 281 lost
6.13 m locally but finished, seed 282 gained 2.20 m and finished, and seed
283 finished while Live stopped after just 81 more decisions, leaving no
96-decision comparison. A positive local-gain filter would retain just one
of the three Right successes.

## How many starts could any of the four choices save?

Even choosing among Live, Back, Left and Right after seeing the outcomes
would give **3/54** rescue-free finishes. Left's one success was already
among Right's three on `village_R14`. On the other 51 starts, **no arm
finished**, even allowing rescues.

On **at least 43 of those 51 starts**, no rescue had occurred before the
command at the first wall flag. The [steering gain records](contact-direction-transfer.md#what-the-selector-could-learn)
give 22 starts with both labels, six with Left alone and 15 with Right alone.
Either label requires Live to reach the end of the window without a rescue
since reset. All four runs shared the rescue history before the command.
The eight starts with neither label need not have had an earlier rescue.

Within those 43, **at least 22** reached 96 decisions from contact without
rescue in all four runs. Of the 23 starts eligible for all three interventions
above, at most one could be on `village_R14`: Left made no edit for seeds
281 and 283. Completing that window still did not guarantee a finish. These
counts reuse the same starts and bound only the four recorded choices at
that contact. Other maneuvers and timings remain untested here.

**Decision:** keep the demonstrations, not a default right-turn rule. Test
retention on previously successful roads before considering deployment and
report early terminations explicitly when training a selector. This experiment
measures a hand-written response to wall contact, not learned correction,
kart-to-kart recovery or driving on unseen roads.

## Reproduce offline

Requires the verified R85 inputs and prepared development roads. All 108 new
races matched stock replay over 195,646 decisions. Cost: 306.55 CPU seconds
including children (560 s limit), 210.37 s elapsed. Local summary SHA256:
`1fa0f1d982fba4e0f68c1ecbafccb98f44e9c3fd0817a8a99a486c67c9d6cbdb`.

```bash
just wall-steering --out runs/wall-steering-local
just test tests/test_wall_steering.py tests/test_wall_counterfactual.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
