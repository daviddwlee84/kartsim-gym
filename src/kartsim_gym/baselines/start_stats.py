"""Optional, per-stage counters for raw SAME_STEP training transitions."""

from dataclasses import dataclass

import numpy as np

from kartsim_gym import observation, protocol

_START = observation.index("race_start")


@dataclass
class Counts:
    ended: int = 0
    truncated: int = 0
    unfinished: int = 0
    steps: int = 0


class StartStats:
    """Create after the last explicit reset, retain across rollouts, snapshot at stage end.

    Use raw reset observations and raw SAME_STEP next observations before transforms.
    Supply None when untrusted: a transformed binary flag cannot be distinguished.
    Feed every learning step exactly once, with a stable vector slot order.
    """

    def __init__(self, slots: int, raw_reset: np.ndarray | None):
        if (
            isinstance(slots, (bool, np.timedelta64))
            or not isinstance(slots, (int, np.integer))
            or slots < 1
        ):
            raise ValueError("slots must be a positive integer")
        self._counts = {key: Counts() for key in ("official", "practice", "unknown")}
        self._active = [False] * slots
        self._labels = [self._label(raw_reset, i) for i in range(slots)]

    def _label(self, obs, i):
        if obs is None or obs.shape != (len(self._active), protocol.OBS_DIM):
            return "unknown"
        if np.ma.isMaskedArray(obs) and np.ma.getmaskarray(obs)[i, _START]:
            return "unknown"
        return {1: "official", 0: "practice"}.get(obs[i, _START], "unknown")

    def step(self, terminated: np.ndarray, truncated: np.ndarray, raw_next: np.ndarray | None):
        shape = (len(self._active),)
        for name, flags in (("terminated", terminated), ("truncated", truncated)):
            if (
                not isinstance(flags, np.ndarray)
                or np.ma.isMaskedArray(flags)
                or flags.dtype != np.bool_
                or flags.shape != shape
            ):
                raise ValueError(f"{name} must be a boolean ndarray of shape {shape}")
        # KRL1 has one done code per slot (1 or 2); it cannot encode both.
        if (terminated & truncated).any():
            raise ValueError("expected mutually exclusive termination flags per slot")
        # Resolve every reset before committing any slot; live observations are not resets.
        resets = {
            i: self._label(raw_next, i) for i in map(int, np.flatnonzero(terminated | truncated))
        }
        for i, label in enumerate(self._labels):
            counts = self._counts[label]
            counts.steps += 1
            if not self._active[i]:
                counts.unfinished += 1
                self._active[i] = True
            if i in resets:
                counts.ended += 1
                counts.truncated += int(truncated[i])
                counts.unfinished -= 1
                self._active[i] = False
                self._labels[i] = resets[i]

    def snapshot(self) -> dict[str, Counts]:
        return {key: Counts(**vars(counts)) for key, counts in self._counts.items()}
