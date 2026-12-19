"""Causal teacher intervention for DAgger collection only, never evaluation."""

from collections import deque
from math import isfinite


class Takeover:
    """Use one scheduler per environment and reset it at each episode boundary.

    Pilot heuristics for 32 ms decisions: leave the first 32 actions to the
    student and require at least 5 m of forward progress relative to spawn.
    Below 45 km/h throughout, trigger on <6 m net gain over 24 intervals, or
    <3 m over 8 intervals if a wall was touched in the last 12 observations.
    Reverse counts as low speed. Contact alone never requests assistance.

    Each burst takes 24 actions (including the trigger), clipped to the remaining
    episode budget, followed by 48 student actions. Counters describe the state
    *after* each call; assisted_steps counts requests, not verified executions.
    """

    BURST_STEPS = 24
    COOLDOWN_STEPS = 48
    STALL_STEPS = 24
    WALL_STALL_STEPS = 8

    def __init__(self, *, max_assisted_steps: int = 96) -> None:
        if type(max_assisted_steps) is not int or max_assisted_steps < 0:
            raise ValueError("max_assisted_steps must be a nonnegative integer")
        self.max_assisted_steps = max_assisted_steps
        self.reset()

    def reset(self) -> None:
        """Clear motion history, timers and budget usage for a new episode."""
        self.steps = self.assisted_steps = self.bursts = 0
        self.burst_remaining = self.cooldown_remaining = 0
        self._spawn_m: float | None = None
        self._moved = False
        self._wall_until = 0
        self._slow: deque[float] = deque(maxlen=self.STALL_STEPS + 1)

    def _stalled(self, intervals: int, min_gain_m: float) -> bool:
        return (
            len(self._slow) > intervals and self._slow[-1] - self._slow[-intervals - 1] < min_gain_m
        )

    def request(self, *, progress_m: float, forward_kmh: float, wall: bool) -> bool:
        """Call once before each action with current cumulative progress and signed speed."""
        if not isfinite(progress_m) or not isfinite(forward_kmh):
            raise ValueError("progress_m and forward_kmh must be finite")
        self.steps += 1
        if self._spawn_m is None:
            self._spawn_m = progress_m
        if progress_m - self._spawn_m >= 5:
            self._moved = True
        if wall and self._moved:
            self._wall_until = self.steps + 11
        if self._moved and forward_kmh < 45:
            self._slow.append(progress_m)
        else:
            self._slow.clear()

        if self.cooldown_remaining:
            self.cooldown_remaining -= 1
            return False
        if not self.burst_remaining:
            budget = self.max_assisted_steps - self.assisted_steps
            if self.steps <= 32 or budget <= 0:
                return False
            wall_stall = self.steps <= self._wall_until and self._stalled(self.WALL_STALL_STEPS, 3)
            if not wall_stall and not self._stalled(self.STALL_STEPS, 6):
                return False
            self.bursts += 1
            self.burst_remaining = min(self.BURST_STEPS, budget)

        self.assisted_steps += 1
        self.burst_remaining -= 1
        if not self.burst_remaining:
            self.cooldown_remaining = self.COOLDOWN_STEPS
        return True
