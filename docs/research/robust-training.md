# Is the problem the reward or the practice?

[Research log](../index.md) · [Recovery forks](recovery-forks.md) · [Reward units](../learn/rewards.md)

A driver can escape a wall once a control fault ends and still fail while it
persists. Raising a penalty cannot teach a rare recovery if the driver never
practises it. Cross the two interventions rather than changing them together.

## Fixed-budget design

Use the [historical eight-track parent](driving-panel.md#reproduce-the-state-panel)
and the same eight layouts, native engine, seed 1, 16 rounds × 8 workers ×
8 envs × 128 steps = **131,072 decisions per arm**. Use `race` stages.
The contact-duration cost stays at −0.02 raw per decision. Only the extra
cost per km/h lost on impact changes. This is separate from doubling the
terminal stall penalty in the [previous pilot](recovery-experiments.md).

| Arm | Repeat the last applied action | Raw wall-speed cost per km/h |
|---|---:|---:|
| Control | Never | −0.015 |
| Sticky | 25% | −0.015 |
| Wall | Never | −0.030 |
| Both | 25% | −0.030 |

The action sampled by PPO and its log probability stay together. The simulator
receives the possibly delayed action. Clear actuator history on every slot's
reset. Record proposed and applied action digests and actual changes. A draw
that repeats an identical command is not a new intervention.

```bash
just robust-ppo --init "$GENERALIST" --out runs/robust-1 --seed 1 --rounds 16
```

Evaluate the frozen parent and `last.pt` of every arm on clean official starts,
16 new sticky streams (31400–31415) and one deterministic 64 ms delay on
`village_R01`. Report failures and paired times. Require higher sticky completion
without a clean loss, then replicate before promoting. Do not pool the delay case
with random streams. The first run used the compact generalist SHA256
`36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`.
Each arm logged 16,384 decisions on each of eight tracks. All four final
checkpoint digests matched the report.

| Arm | Clean s | Sticky finishes | Sticky median s | 64 ms delay s |
|---|---:|---:|---:|---:|
| Initial | 109.536 | 16/16 | 114.376 | DNF |
| Control | 113.168 | 16/16 | 113.864 | 132.784 |
| Sticky | 110.624 | 16/16 | 113.176 | DNF |
| Wall | 110.416 | 16/16 | 114.616 | 126.304 |
| Both | 111.824 | 16/16 | 113.904 | 135.440 |

Sticky and Both changed 28,952 and 28,826 proposals respectively. Completion
was already at ceiling in these sticky streams, not evidence of an improvement.
The wall arm was fastest with delay but control also recovered. This one seed
cannot isolate a reliable learning benefit. The [queue intervention](delay-recovery.md)
uses no weight update and answers a different question.

## Independent vehicle axis

`just compare-tracks --study karts --init "$GENERALIST" --out runs/karts-1 --rounds 16 --seed 1`
uses 24 workers with four environments each and 256-step rollouts in both arms:
393,216 additional decisions per arm. On each of eight tracks use three
practice-kart workers, or one each for 0, 1398 and 83. Compare final weights
on home, stock kart and track tasks. Karts 1398 and 83 become **training**
karts in the mixed arm. Success there is not zero-shot vehicle transfer.

### Stock-kart pilot result

On seed 1 the practice-only and mixed arms each finished 16/17 official home
races and 9/9 on **each** of 1398 and 83. The parent finished all 17 home
races and both kart panels. The mixed arm did not improve kart coverage.

| Policy | Home deterministic s | China R07 | WKC R04 | Both Village tests | All development |
|---|---:|---:|---:|---:|---:|
| Parent | 109.536 | 9/9 | 9/9 | 0/18 | 18/36 |
| Practice only | 110.288 | 8/9 | 9/9 | 0/18 | 17/36 |
| Mixed karts | 111.552 | 8/9 | 6/9 | 0/18 | 14/36 |

Colab CPU, 888.5 s including setup and evaluation. Both final checkpoint
hashes and training totals matched the lineage. With a ceiling on both kart
panels, one training seed and a shared starting policy, this is a negative
pilot, not evidence that kart diversity always harms generalisation.

<!-- related-lessons:begin -->
## Related lessons

- [03 · Reward shaping](../learn/rewards.md)
<!-- related-lessons:end -->
