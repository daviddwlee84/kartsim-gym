# Replay search: can an earlier drift beat the driver?

[Learning map](../learn/index.md) · Before this: [Actions and policies](fundamentals.md) · [A bend from entry to exit](../guide/first-race.md)

Watch a kart clip the outside wall on the last bend. What if the driver had pressed drift a fraction earlier? You can test that idea without teaching the driver anything. Record the race, change the input and race again. The interesting question is what to do **after** the edit.

## Who steers out of the bend?

A **closed-loop policy** reads the latest observation to choose its next action. It can notice that the kart is now pointing too far inside. An **open-loop replay** simply reads the next action from a list. Even a deterministic policy differs from its own recording: give it a different observation and it may choose differently.

A tool-assisted speedrun (TAS) optimises the input list. KartSim's search starts with one race and tries small, discrete changes called *mutations*. For example, move the start of a drift, change steering for a short window or insert a booster tap. Each candidate runs from the official start because this simulator interface can't restore a snapshot at the bend.

With `--tail open`, search keeps the old inputs after the edit. They're cheap to reuse but may steer the new line into a wall. With `--tail policy`, a checkpoint takes over after the edit. Search records its new decisions too. Either way, the output is a list of inputs, not updated policy weights.

## Try it: score three edits on paper

**Illustration.** Each digit below is one 32 ms decision; `1` means drift held. Change `00011100` to `01111100`. The press moves two decisions (64 ms) earlier, but release stays put. Does that save 64 ms?

Suppose the original finishes in 100.000 s. Compare each candidate independently against it:

1. The earlier drift finishes in 100.000 s but is farther along at the near-finish comparison point.
2. A steering change finishes in 99.984 s.
3. A booster tap puts the kart well ahead halfway through, but it never finishes.

The [search implementation](https://github.com/daviddwlee84/kartsim-gym/blob/main/src/kartsim_gym/search.py) accepts the first on a progress tie-break and the second on time. Only the second saves a clock tick (16 ms). The third cannot replace a finish. This is why counting accepted edits overstates the number of time gains.

## Verify the time, then price the improvement

**Measured:** the [record search on `village_R01`](../index.md) took a 102.640 s policy race to 101.984 s in 45 minutes with a policy tail. Another 15 minutes with an open tail saved one more tick: 101.968 s. The two stages started from different races, so this isn't a fair test of which tail is better.

Search replays `actions.json` in a fresh JS server. Check both `replay.reproduced` and `best_outcome` in `summary.json`: a failure can reproduce too. For a fair gain, replay the original under the same rules. The [proposed comparison](../research/transfer.md) also fixes the number of candidates, including abandoned attempts.

That hour bought 0.672 s on one recording. If your goal is a camera driver that can correct a mistake, spend the next hour testing [recovery](recovery.md) or collecting [DAgger labels](dagger.md). For another example of separating trajectory discovery from learning robust behaviour, see [Ecoffet et al., Go-Explore](https://arxiv.org/abs/1901.10995).

**Case study:** [Can visual memory reproduce an entire action sequence without a playback cursor?](../research/camera-finish.md)

**Measured example:** [How soon does a replay diverge after a kart change?](../research/reverse-driving.md)

**Inspect the evidence:** Which of the [verified runs](../research/records.md) can you ask to steer again after a mistake?

**Submitting a record:** the [AI board](../research/ai-board.md) ranks a sequence of commands, not a policy.

Before submitting, [check the local input receipt](../research/board-browser.md) without opening a browser.

**Next:** [Use a tree to combine edits](mcts.md). See the [paired stock-kart study](../research/tape-tree.md) before crediting reward shaping.
