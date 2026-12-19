# Does seeing the rival help when training and testing both use 1v1?

[Racecraft measurements](racecraft-probe.md) · [Shared PPO](pack.md) · [Research log](../index.md)

**Protocol.** A four-seat adapter did not consistently win more 1v1 races with
peer geometry than with presence alone. Does training in a duel rather than a
pack change the result? This paired experiment tests rival awareness within
1v1 training. It is not a causal comparison of grid size with the earlier
four-seat study, which used a different training budget and opponent mix.

Freeze the original home expert and train only a residual actor and critic
against the frozen [seed-1 single-track continuation](round-two.md#seed-1-final-checkpoints).
Start the learner in slot 1 and alternate on each reset when the learner retires.
The reward is 0.05 times signed route metres gained, divided by the parent's
return standard deviation (12.9448 here), with no explicit win, drafting or
blocking reward. Both arms see their own 82 features. One sees relative peer
features and presence; the other sees zeros for both. Use 128 rounds × 128
world steps per arm and seed, four update epochs per round, Adam learning rate
0.0003 and seed pairs 81, 82 and 83. The frozen rival contributes no PPO samples.

```bash
just matched-duels --init "$EXPERT" --trainer single-1.pt --rivals runs/rivals --out runs/duels
```

Use trusted local weight files. The rival directory holds `single-2.pt`,
`eight-2.pt`, `single-3.pt` and `eight-3.pt` from the [earlier paired runs](road-diversity.md).
Refuse duplicate actor parameters even under different filenames. All four
opponents are excluded from this training but have been observed in other
studies. They share lineage with the training rival. These are **development**
conditions on `village_R01`, kart 0, contact and drafting on, catchup off.

## Decision rule

Reload both final weights. Swap grids for each rival. Compare blind training,
visible training and the same visible policy with peer features masked only
at test time. Count wins only with both finishers and keep every scheduled
race in the denominator. Report ties, both drivers' DNFs, contacts and wins
by seed and rival. On the shared subset with all cars finishing in all arms,
report [following and sustained challenges](racecraft-probe.md#reading-the-counters)
with their own opportunity counts. Do not infer tactics from a raw burst count.

Require more two-finisher wins than **both** controls for each training seed,
without more DNFs or contact ticks, before promoting the visible recipe. A
benefit confined to one rival is insufficient. This is a demanding development
screen, not a claim about general cooperation or all possible opponents.

## R8 measured result: no promotion

**Visible won 18/24, one more than either control, but recorded more contact
than blind in every seed.** It lost to both controls on wins in seed 81.
Only against `single-3` did it win more than both controls across seeds.
No seed cleared the full decision rule.

### What ran

The JS run used KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`.
SHA256 prefixes for the parent and trainer were `222295679c57` and
`6641c1ffc1b8`; the four evaluation rivals in command-input order above were
`c288d434a14a`, `19f06ef79752`, `9287f5646340` and `3f4b67b6192e`.
All six inputs matched the plan, and all six distinct final checkpoint files
matched their respective training summaries. The batch command took 1,079 s
on an eight-CPU VM without a GPU.

Each training log contains 128 rounds of 128 learner decisions, **16,384
samples and 512 optimizer steps** per fit. Five fits logged five finishes in
six starts; visible 81 logged four in five. The budget includes partial races.
Alternating starts did not balance exposure: slot 0 contributed only
6,536–6,640 samples per fit. Training contact ticks were 204/263, 154/223 and
220/319 (blind/visible, seeds 81–83), separate from evaluation below.

Evaluation used greedy actions and deterministic starts (`reset(seed=999)`;
the grid ignores the seed). Group by `arm`, not `mode`: **blind** runs in
`visible` mode but its encoder always zeros the peer context. **Masked** uses
the visible checkpoint with the mask cleared at inference, not a third fit.
Full versus masked inputs changed the greedy command on 0/77,804 blind,
3,415/77,643 visible and 3,423/77,590 masked jointly active decisions. These
are comparisons on each arm's own trajectory, not counts of commands executed
with the other input. This intervention removes presence as well as geometry.

### Paired outcomes

All 72 races had two finishers (zero driver or rival DNFs). The only tie was
masked, seed 82, `single-3`, slot 1; it counts as a start, not a win. All 24
seed/rival/slot combinations therefore qualify for behavior in all arms.
Each cell lists **blind · visible · masked**. Seed and rival rows regroup the
same races. Contacts count pair-contact ticks, not distinct crashes. Following
counts qualifying decisions over moving decisions 3–20 m behind; passes and
retentions count successes over scored windows.

| Group (starts per arm) | Wins | Contact ticks | Following / behind | Passes / challenges | Retentions / threats |
|---|---|---|---|---|---|
| 81 (8) | 6 · 4 · 8 | 397 · 514 · 505 | 670/4765 · 514/4207 · 453/3012 | 0/28 · 1/18 · 2/14 | 8/11 · 17/26 · 20/31 |
| 82 (8) | 6 · 7 · 5 | 466 · 648 · 480 | 497/2892 · 679/4760 · 343/2427 | 2/11 · 3/22 · 1/10 | 15/22 · 25/36 · 27/36 |
| 83 (8) | 5 · 7 · 4 | 469 · 488 · 549 | 351/3277 · 353/3692 · 368/3217 | 0/18 · 2/17 · 0/14 | 16/22 · 11/13 · 21/27 |
| single-2 (6) | 2 · 2 · 4 | 503 · 751 · 622 | 562/4398 · 554/4489 · 277/2051 | 0/27 · 1/19 · 0/10 | 9/14 · 9/17 · 17/28 |
| eight-2 (6) | 6 · 5 · 6 | 186 · 185 · 173 | 53/1012 · 174/2080 · 117/847 | 0/7 · 1/10 · 1/1 | 8/11 · 11/15 · 14/14 |
| single-3 (6) | 3 · 5 · 3 | 324 · 231 · 324 | 670/4137 · 494/3464 · 754/4911 | 1/18 · 1/17 · 1/23 | 12/17 · 9/14 · 14/23 |
| eight-3 (6) | 6 · 6 · 4 | 319 · 483 · 415 | 233/1387 · 324/2626 · 16/847 | 1/5 · 3/11 · 1/4 | 10/13 · 24/29 · 23/29 |
| All (24) | 17 · 18 · 17 | 1332 · 1650 · 1534 | 1518/10934 · 1546/12659 · 1164/8656 | 2/57 · 6/57 · 3/38 | 39/55 · 53/75 · 68/94 |

The joint count equals the first finisher's time rounded **up** to 32 ms:
34 races ended joint exposure halfway through a decision (16 ms physics tick).
Wins use the recorded finish times, not rounded decision counts. Interrupted
or short windows were excluded: 14+2 · 23+3 · 16+0 challenges and
25+2 · 29+2 · 29+1 threats. Among contact-free windows, passes were
2/51 · 5/49 · 3/30 and retentions 39/48 · 52/60 · 66/83.

**Next check.** Visible spent more decisions following than blind but a smaller
share of its time behind (12.2% vs 13.9%). Three of its six passes came against
`eight-3`, where blind already won 6/6. Matched grids do not guarantee matched
challenges: policies create different opportunities, and windows within a race
are correlated. Before more training, branch identical pre-challenge states
into visible, presence-only and masked continuations of the same policy. Check
whether clean passes improve without extra contact across seeds and rivals.
This familiar track and related opponents cannot establish Generalist transfer.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
