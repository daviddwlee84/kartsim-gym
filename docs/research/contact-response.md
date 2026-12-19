# Does the frozen driver correct after wall contact?

[Recovery forks](recovery-forks.md) · [Adaptive delay](adaptive-delay.md) · [Research log](../index.md)

**Yes, relative to staying on a clean tape. Not necessarily in the first second.**
With 64 ms of delay still active and no guard, the frozen PPO gained 100 m within
12 s in **6/7** matched cases and finished **5/7**. Replaying the same driver's
undelayed inputs from the corresponding point gave **2/7** and **0/7**. Replacing
only the first 32 proposals then restoring PPO gave **6/7** and **5/7** again,
but exchanged one finish for another.

## What changed at the fork

Before driving, fix the nine development pairs below, official starts, seed
`20700`. Use the first nonterminal observation with `wall_contact` and absolute
forward speed below 20 km/h, not the first scrape. The cut counts completed
32 ms decisions. The live arm is the uninterrupted deterministic eight-track
PPO. No retraining, estimator, forecast input or rescue policy.

For each cut, record a separate zero-delay race by the same PPO on the same
road and kart. All seven donors finished. Match the nearest nonterminal
post-step route progress once (earliest tie; largest absolute mismatch 0.825 m).
Submit the **next** clean command and advance one per decision without
rematching or consulting new states. Clean means undelayed, not collision-free.
The additional **pulse** control uses this tape for just 1.024 s, then resumes
PPO on current observations. It tests the initial response separately because a
long open-loop tape can drift off course even without a collision.

Both controls replay the live **proposals** through contact, retaining the two
pending commands. The actuator plays `u[max(0, i - 2)]` throughout, including
when PPO resumes. All 14 prefix SHA-256 comparisons matched (proposals, applied
commands, observation bytes); step metadata also matched. In every fork the
first new proposal differed, but the first different **applied** input was at
zero-based offset 2. No no-ops or exhausted tapes. For example, on
`village_R01` / 83, live first applied 67 (left with drift) versus 21 (straight
without drift) after the queue drained.

## Paired outcomes

Cells show peak route gain in metres over the next 375 decisions or until
termination, then finish time in seconds or DNF reason. Gain includes the cut
as a zero floor; +100 m is independent of finishing. `Δ` counts changed applied
commands versus full tape over the shared part of that window. `N` = `noProgress`,
`S` = `stuck`. A dash means no eligible contact, not a failed recovery.

| Road | Kart | Cut | Δ | Live | Full tape | Pulse |
|---|---:|---:|---:|---:|---:|---:|
| village_R01 | 0 | 3258 | 146 | 0.0 / N | 0.0 / N | 0.0 / N |
| village_R01 | 1398 | 1938 | 357 | 675.0 / 128.720 | 125.9 / N | 539.2 / 127.728 |
| village_R01 | 83 | 2355 | 146 | 454.1 / 156.032 | 0.2 / N | 414.3 / 154.480 |
| china_R07 | 0 | 1400 | 305 | 484.8 / 149.008 | 113.0 / S | 557.1 / N |
| china_R07 | 1398 | 1801 | 359 | 633.0 / 148.928 | 50.9 / N | 426.9 / 148.336 |
| china_R07 | 83 | — | — | — / N | — | — |
| wkc_R04 | 0 | 1417 | 139 | 582.1 / 144.592 | 11.6 / S | 432.5 / 149.392 |
| wkc_R04 | 1398 | 3069 | 119 | 645.3 / N | 75.3 / S | 615.1 / 140.464 |
| wkc_R04 | 83 | — | — | — / 165.760 | — | — |

Live finished **6/9** overall. Both unpaired runs touched walls but never met
the slow-contact criterion. On `village_R01` / 0 even changed commands failed
to produce forward progress beyond the cut. The pulse lost `china_R07` / 0 but
saved `wkc_R04` / 1398; it never flipped the local threshold. These forks test
continued feedback versus specific substitutes, not whether the wall bit alone
caused a correction. Progress matching does not match pose, speed or heading.
One deterministic development panel is not a generalization estimate.

## Does the wall bit itself help?

A post-hoc fourth branch hides only `wall_contact` in a copy of each observation
after the cut. It leaves the other 81 inputs, actual physics and pending queue
intact. All original rows reproduced, and all seven additional prefix hashes
matched. Every branch eventually changed an applied command; five first
proposals changed immediately. On home kart 0 the first proposal change came
23 decisions later, and on China kart 0 it took 508 decisions. A late change
may reflect another contact, not necessarily the one that triggered the fork.

The masked driver passed the short threshold in 6/7 and finished **6/7**,
including WKC kart 1398 in 139.952 s where live failed. The five shared
finishes were not uniformly faster. Feedback helps relative to fixed playback,
but this experiment does not show a benefit from that bit alone. We do not
recommend globally deleting the signal from a training or evaluation schema.

## Reproduce

Prepared native workspace, one worker, no downloads or remote HEAD check;
15.5 s for nine live runs, seven donors and 14 continuations. Local KartSim pin
`6c631c8ca1c8ad5986823602b1b5da181052a9e4`; `runs/r3-inputs/eight.pt` SHA-256
`36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`.

```sh
OMP_NUM_THREADS=1 UV_NO_SYNC=1 UV_OFFLINE=1 just contact-response
OMP_NUM_THREADS=1 UV_NO_SYNC=1 UV_OFFLINE=1 just test tests/test_contact_response.py
```

`runs/contact-response/protocol.json` records the panel and track hashes before
racing; `summary.json` includes individual prefix hashes, offsets and scores.
Use a fresh `--out` directory for a repeat; existing results are not overwritten.

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
