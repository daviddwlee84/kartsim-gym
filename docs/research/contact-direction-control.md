# R98: Does steering left save starts that Right and Live both lose?

[Recovery](../learn/recovery.md) · [R88 retention](steering-retention.md) · [R95 abstention](first-contact-abstention.md)

**Left retained 43/48 clean finishes and converted 1/3 failures.** It avoided
all three Right losses but lost five different starts. Only Right worked on
two starts; none required Left. Keep Live as the default. Neither fixed pulse
preserves every clean finish, and no selector was tested.

## What changes at contact?

Keep all 51 [R88](steering-retention.md) official starts: frozen R28 width-256
Students 281–283 on 16 development directions where all three finished cleanly,
plus their three original `village_R14` failures. Use JS `6c631c8`, practice
kart 0, reset 999, deterministic inference and the same checkpoints. No training,
new split or sealed evaluation.

Compare uninterrupted **Live** with **Right** and **Left**. At the first
pre-action `wall_contact`, the pulse sets only steering for eight decisions
(256 ms), once. The other four heads still respond to the current observation.
The Student then controls every head again. No direction ID, seed or timestamp
enters the rule. The archived contact index is a check, not the trigger.

A **strict** finish requires `finished` with no rescue events. Count losses on
the 48 clean starts separately from conversions on the other three. A conversion
requires a real edit, handoff and strict finish. Because Live already covers
all 48 and Right covers the three failures, a Left-only strict finish is
impossible here. The open question is which Right losses Left avoids, and what
it loses elsewhere.

## Which starts changed strict status?

Counts include all 51 starts. Both pulses missed the same 12. A no-op means
that the pulse triggered but not one of the eight commands changed.

| Arm | Clean strict | Clean losses | Conversions | Total strict | Changed starts | No-ops | Direct edits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Live | 48/48 | 0 | 0/3 | 48/51 | — | — | — |
| Right | 45/48 | 3 | 3/3 | 48/51 | 29 | 10 | 209 |
| Left | 43/48 | 5 | 1/3 | 44/51 | 32 | 7 | 194 |

Every split outcome is below. Times are seconds; failures show the terminal
reason. The remaining 40 starts finished strictly in all three arms.

| Direction | Seed | First decision | Live | Right | Left | Left edits |
|---|---:|---:|---:|---:|---:|---:|
| `village_R14` | 281 | 619 | noProgress | 201.920 | noProgress | 0 |
| `village_R14` | 282 | 1349 | noProgress | 205.392 | 210.960 | 5 |
| `village_R14` | 283 | 1921 | stuck | 205.824 | stuck | 0 |
| `beach_R04` | 283 | 1929 | 68.560 | noProgress | 68.032 | 8 |
| `china_R02` | 282 | 354 | 202.736 | noProgress | 204.176 | 1 |
| `china_R02_rvs` | 281 | 713 | 202.736 | noProgress | 202.736 | 0 |
| `beach_R03` | 281 | 423 | 127.136 | 126.128 | stuck | 4 |
| `china_R02_rvs` | 282 | 350 | 204.768 | 208.416 | noProgress | 1 |
| `china_R02_rvs` | 283 | 563 | 205.344 | 205.344 | noProgress | 8 |
| `fairy_R03` | 282 | 2604 | 182.048 | 182.048 | noProgress | 8 |
| `wkc_R03` | 281 | 546 | 167.744 | 167.744 | noProgress | 8 |

On `china_R02_rvs`, Left avoided seed 281's Right loss **without changing
anything**. It lost the other two seeds on that same direction. A road label
would miss this distinction. Ten of the 32 changed Left starts had an unchanged
first command; first-command agreement alone does not establish a no-op.

## Hindsight is not a selector

| Exact set of strict arms | Clean | Original failures | All |
|---|---:|---:|---:|
| None | 0 | 0 | 0 |
| Live only | 0 | 0 | 0 |
| Right only | 0 | 2 | 2 |
| Left only | 0 | 0 | 0 |
| Live and Right only | 5 | 0 | 5 |
| Live and Left only | 3 | 0 | 3 |
| Right and Left only | 0 | 1 | 1 |
| All three | 40 | 0 | 40 |

Choosing **after** seeing outcomes gives Live + Left 49/51, Live + Right
51/51, Right + Left 51/51 and all three 51/51. The Right + Left ceiling comes
from disjoint losses, not a demonstrated ability to predict the safer turn.
Left adds no strict coverage to Live + Right. Do not expand the action set on
this evidence. Any prospective selector must still retain 48/48 and convert
3/3 using only information available at the decision.

## What can the first steering proposal distinguish?

At the 39 contacts, both arms start from the same proposal. It cannot
already be both Left and Right, so the no-ops are disjoint. That leaves
39 − 7 − 10 = 22 starts where **both** pulses changed commands. Matching
the split outcomes above to the [Right edit markers](steering-retention.md#paired-finish-times)
gives these strict finishes for the two pulses, regardless of Live:

| Starts | Both | Left only | Right only | Neither |
|---|---:|---:|---:|---:|
| All 51 | 41 | 3 | 7 | 0 |
| Both changed (22) | 18 | 2 | 2 | 0 |

Consider the 27 fixed rules that map each first proposal (left, right or
other) to Live, eight decisions of Left or eight of Right. Decide once at
contact, using no other information. Keep Live if there is no contact.

Three Left no-ops prove the same first proposal: left. Only Right saved
`village_R14` seeds 281 and 283, yet Right lost `china_R02_rvs` seed 281.
Sending left proposals to Right therefore costs at least one clean finish.
Any other choice misses both recoveries. Only `village_R14` seed 282 can
still convert in that case. This bounds each rule at **50/51** overall and
**at most one conversion with zero losses**. Neither bound is shown to be
attainable. The eight-decision edit counts are evidence available afterward.

## Verification

Reuse the 102 stock-replayed R88 controls after checking their plan, scores,
command tapes, wall flags and rescue counters. For 12 starts without contact,
Left is exactly Live. Drive all 39 contacts anew, including no-ops. Check the
command prefix, contact flags, first proposal and steering-only changes against
Live and the on-policy proposals. Reject rescue events before divergence.
A no-op must match the entire Live tape, flags and result. Replay every new tape
on unmodified JS, including failures, matching commands, outcome, time and
progress. Rescue ticks come from the instrumented run, not the stock engine.

All 39 new races matched stock replay across 178,616 decisions (50,603
before contact). All reached handoff and none had a rescue. The independent
archive test rechecked every start and recomputed the strict sets from the
saved records. Cost excluding the reused controls and tests: 160.72 CPU seconds
including children (360 s cap), 126.81 s elapsed.

SHA-256 for this run (the summary includes measured times):

- R88 input: `d1d8400a187fdd3ca93ed959a13c46bca6d03a22860282a87d5c754c2907e726`
- Plan: `9cd2a71a8e1ed519fa804c2e6b347f38d88e6b4534a731c88ec42d6b9da1fb0d`
- Counters: `e4089f7b31148ea55fba25e2a855dfe0280cac9e5737578ffa1f8ed800f032ca`
- Summary: `a3915599909e42c7a5638d070a70bced6d367a2d676446ca6b6171b5f069e5e3`

## Reproduce offline

Requires the private R88 archive and counter bundle, R28 checkpoints and
prepared stock workspace. Use a fresh output directory, one JS process at a
time and one Torch thread. The archive test runs only where the matching local
archive exists.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 TMPDIR="$PWD/runs/r22-tmp" KARTSIM_GYM_MLFLOW=0
just test tests/test_contact_direction_control.py
just contact-direction-control --out runs/contact-direction-control-r98
just test tests/test_contact_direction_control.py::test_r98_archive
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
