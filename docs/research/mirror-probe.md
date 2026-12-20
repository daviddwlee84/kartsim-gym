# Can the driver benefit from a mirror image of its sensors?

[Grouped first drives](fold-drive.md) · [Recovery test](donor-recovery.md) · [Research priorities](research-queue.md)

**On the exposed 59 directions, both policies gained finishes.** The same
recipe gave mixed results on the earlier roads. This is a development
regression test, not another first visit, a new training seed or a solution
to [reverse driving directions](direction-gap.md).

## What is reflected?

Evaluate one frozen actor twice per decision. In the second input negate the
lateral speed, yaw rate, roll, steering, drift direction, slip angle, previous
steering and the right components of all five gate centers and normals. Reverse
each bank of eleven road rays separately. Apply the existing normalizer after
reflection. Exchange left and right logits (preserve both and neutral), average
the two logit vectors equally and take the greedy action per head. A tied
argmax still favors the lower index. There is no route ID, checkpoint switch,
simulator modification, change of travel direction or access to future states.
The extra inference costs a second actor forward pass. This heuristic imposes
left/right consistency on scores; it does not prove exact physical symmetry.

## Coverage

First compare the original parent to its own [frozen reference](fold-drive.md).
After seeing that result, apply the unchanged rule to the previously selected
Control 101 continuation. Keep the original five folds, 51 groups and all 59
directions. Stock 0, JS `6c631c8`, seed 999, official starts and default assists.

| Driver | Finishes | Gained / lost | Equal group mean | Weakest fold | Reverse |
|---|---:|---:|---:|---:|---:|
| Parent | 14/59 | — | 26.14% | 18.18% | 0/7 |
| Parent + mirror | 17/59 | 5 / 2 | 32.03% | 27.27% | 0/7 |
| Control 101 | 14/59 | — | 26.14% | 18.18% | 0/7 |
| Control 101 + mirror | 19/59 | 9 / 4 | 33.66% | 22.22% | 0/7 |

The primary parent screen passed: more finishes without lower minimum fold
coverage. But the first fold declined from 45.45% to 27.27% and the worst
individual group still scored zero. The 59 roads were already exposed and
the two models share a parent. Do not treat their improvements as independent.

On the [previous 25-road panel](anchor-study.md), the parent went from 4 to
8 of 16 development finishes, without losing a previously solved road. Control
101 went from 7 to 5 (one gain, three losses). Both retained 2/8 added-source
finishes. Home slowed from 109.536 to 116.448 s and 117.520 to 123.056 s,
respectively. All finishes from the 168 new starts replayed exactly. Original
references were reused, not added to the count of new starts.

## Does the newly solved Village R05 survive a disturbance?

The mirrored parent reproduced a 162.096 s clean run twice. Reuse the same
five steering offsets × two sides as [the donor test](donor-recovery.md).
Two overrides made no change. All eight effective feedback branches gained
100 m within 12 s, but only right at decision 160 finished. Fixed playback
finished 0/8. Prefixes matched within each pair; different models do not have
identical histories or identical no-op sets. The mirrored policy fails the
both-sides recovery gate. Do not replace the default driver.

## Did the improvement transfer to fixed latency?

Run the parent with and without the same reflection rule on the five legacy
development roads × three karts. Use native seed 20700, a continuous monotonic
actuator, no latency estimator or takeover, and verify every finish via the
complete applied action sequence in JS. First test 0 and 64 ms, then test
32 and 96 ms separately without changing the rule. Across 120 starts, 65
finishes reproduced. Counts below are original / reflected, out of five each.

| Delay | Practice | 1398 | 83 | Total / 15 |
|---|---:|---:|---:|---:|
| 0 ms | 3 / 3 | 3 / 3 | 3 / 3 | 9 / 9 |
| 64 ms | 2 / 3 | 2 / 3 | 2 / 3 | 6 / 9 |
| 32 ms | 2 / 3 | 2 / 3 | 3 / 3 | 7 / 9 |
| 96 ms | 3 / 3 | 1 / 3 | 3 / 3 | 7 / 9 |

The original and reflected drivers finished **20/45 and 27/45** delayed
starts respectively. All seven additional finishes restored previously
solved clean cases. Neither solved R01 reverse or R12. These are a small
fixed-lag panel, not random jitter, independent seeds or evidence that the
actor inferred its own delay.

## What if the same collision has already happened?

Reproduce all seven [low-speed contact histories](contact-response.md) with
64 ms delay still active. Switch from normal to reflected inference only
after the identical cut; keep both pending commands and verify the recorded
baseline, prefix hashes and queue. The 12-second +100 m criterion rose from
6/7 to 7/7; full finishes rose from 5/7 to 6/7. Home kart 0 and WKC 1398
were rescued (135.648 and 138.864 s), but China 1398 lost its finish. These
are native diagnostic forks with an externally specified switch, **not** the
from-start races above and not a learned recovery switch.

```bash
just mirror-transfer --init "$GENERALIST" --out runs/reflection-lag
just mirror-transfer --init "$GENERALIST" --followup --out runs/reflection-lag-more
just mirror-transfer --init "$GENERALIST" --reference runs/contact-response-v2/summary.json --out runs/reflection-forks
```

## Do the gains survive changes in latency?

No. Keep both frozen actors, grids, karts and the same strictly native drive
and JS replay checks. The first schedule changes 32 → 96 → 32 ms at decision
indices 421 and 1493; the second changes 64 → 128 → 64 ms at 613 and 1709.
The first went from 7/15 to 8/15, the second from 9/15 to 7/15. There were
two gains and three losses (all losses on home). All 31 finishes replayed.
Keep all 30 starts per controller: 10/3/17 original and 5/9/16 reflected
starts experienced zero/one/two switches before termination. Exposure differs
because drivers can fail early. Do not credit every paired difference to a
switch, or promote reflection as a general latency solution.

```bash
just mirror-transfer --init "$GENERALIST" --variable --out runs/reflection-switches
```

## Reproduce locally

Use trusted compact parent and tensor-only Control 101 weights, the original
screen, version-two reference rows and rehearsal report. Use fresh outputs.

```bash
probe() { just mirror-probe --init "$GENERALIST" --baseline runs/fold-drive-a --screened runs/fold-screen-a "$@"; }
probe --out runs/reflected
probe --candidate "$CONTROL_101" --out runs/reflected-child
probe --prior runs/r10-score --out runs/reflected-old
probe --candidate "$CONTROL_101" --prior runs/r10-score --out runs/reflected-child-old
probe --recovery runs/reflected-old --out runs/reflected-recovery
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
