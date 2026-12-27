"""Score first signals on the same unchanged drives (docs/research/center-ray-timing.md).

Supply one row per planned drive. The caller verifies the endpoint and the first
signal from each rule, without using future observations or retrying an early alert.
Use the first flag step, the last observed step of a complete flag-free run, or
unknown (e.g. rescue before a flag). Reset is step 0. None means known silence;
"missing" means the signal record is unavailable. No provenance or benefit is inferred.

    >>> result = score([Run("flag", 33, 1, 0), Run("clear", 64, 60, 0)])
    >>> result.hits.rates, result.false_alarms.rates
    ((1.0, 0.0), (1.0, 1.0))
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

Signal = int | None | Literal["missing"]


class Run(NamedTuple):
    endpoint: Literal["flag", "clear", "unknown"]
    step: int | None
    candidate: Signal
    baseline: Signal


@dataclass
class Pairs:
    """Four cells keyed by (candidate yes, baseline yes), plus incomplete pairs."""

    candidate: Counter[str] = field(default_factory=Counter)
    baseline: Counter[str] = field(default_factory=Counter)
    cells: Counter[tuple[bool, bool]] = field(default_factory=Counter)
    incomplete: int = 0

    @property
    def denominator(self) -> int:
        return self.cells.total() + self.incomplete

    @property
    def rates(self) -> tuple[float | None, float | None]:
        """Keep the common denominator. A missing signal leaves that rule's rate unknown."""
        n = self.denominator

        def rate(counts: Counter[str]) -> float | None:
            if not n or counts["missing"]:
                return None
            return (counts["hit"] + counts["false_alarm"]) / n

        return rate(self.candidate), rate(self.baseline)


@dataclass
class Result:
    hits: Pairs = field(default_factory=Pairs)
    false_alarms: Pairs = field(default_factory=Pairs)
    unknown: int = 0


def _label(run: Run, signal: Signal) -> str:
    if type(signal) is str and signal == "missing":
        return "missing"
    if signal is not None and (type(signal) is not int or signal < 0):
        raise ValueError("expected a nonnegative signal step, None or 'missing'")
    if run.step is None:
        return "unknown"
    if run.endpoint == "clear":
        if signal is not None and signal > run.step:
            raise ValueError("signal after the end of the run")
        return "silent" if signal is None else "false_alarm"
    if signal is None or signal >= run.step:
        return "absent"
    lead = run.step - signal
    return "late" if lead < 16 else "hit" if lead <= 32 else "early"


def score(runs: Iterable[Run]) -> Result:
    """Count hits on flagged runs and false alarms on complete flag-free runs."""
    result = Result()
    for run in runs:
        if run.endpoint == "unknown":
            if run.step is not None:
                raise ValueError("unknown endpoint requires step=None")
        elif run.endpoint not in ("flag", "clear") or type(run.step) is not int or run.step < 1:
            raise ValueError("expected a flag or clear endpoint with a positive step")
        a, b = _label(run, run.candidate), _label(run, run.baseline)
        if run.endpoint == "unknown":
            result.unknown += 1
            continue
        pairs = result.hits if run.endpoint == "flag" else result.false_alarms
        pairs.candidate[a] += 1
        pairs.baseline[b] += 1
        if "missing" in (a, b):
            pairs.incomplete += 1
        else:
            yes = "hit" if run.endpoint == "flag" else "false_alarm"
            pairs.cells[a == yes, b == yes] += 1
    return result
