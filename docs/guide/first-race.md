# How to read your first KartRider race

In a **speed time attack**, one kart races the clock. The goal is to finish
all the laps in the shortest time, not to reach the highest speed. When you
compare drivers, check how often each one finishes before comparing times.

## Follow one right-hand bend

The PC controls are `↑` to accelerate, `↓` to brake or reverse, and `←` or
`→` to steer. Imagine the driver holding `↑` and `→`, then tapping `Shift`
to request a drift.

Watch where the kart points and where it travels. If it moves sideways
relative to its nose, it's **sliding**. To tell whether a **drift** actually
started, check the simulator's `drifting` flag. Neither sideways motion nor a
`Shift` tap alone proves it. The driver can steer left during the right drift
to straighten the nose. Taiwanese players call this **反胎**.

A single bend can give the driver two different ways to accelerate:

- **集氣 and 開氣:** Sliding during a drift can fill the nitro gauge (集氣).
  Filling it can earn a booster to save for later. Using `Ctrl` to spend that
  booster (開氣) gives sustained acceleration.
- **小噴 (Mini boost):** Releasing and pressing `↑` again near the end of the
  drift can trigger a short burst without spending a stored booster. Count it
  when the burst starts, not when the driver presses the key.

On equipped karts, `Space` requests **Exceed**, which uses a separate gauge.
The [technique glossary](../techniques.md) shows more Taiwanese names and
what evidence each replay label needs.

## Who chose the next input?

**Reinforcement learning (RL)** trains a driver through trial and reward.
The resulting driver, called a *policy*, uses current observations to choose
its next action. A **track specialist** can be an RL driver too: it has
practised one particular course. To test whether it can drive unfamiliar
roads, look for results on tracks it never trained on.

**Tool-assisted speedrun (TAS) search** edits a sequence of inputs to find a
faster run. Playing back the saved sequence follows the same instructions
even if the kart gets knocked off course.

For example, on Village Highway the RL driver finished in **102.640 s**.
Search found a sequence that replayed in **101.968 s**. The sequence saved
**0.672 s**. To see whether the driver can correct a steering mistake, look
instead at the recovery tests in the [research log](../index.md).

<!-- related-lessons:begin -->
## Related lessons

- [01 · The RL loop](../learn/fundamentals.md)
- [04 · Evaluation](../learn/evaluation.md)
- [12 · TAS and search](../learn/search.md)
<!-- related-lessons:end -->
