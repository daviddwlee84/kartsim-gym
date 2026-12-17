"""TAS-style search: improve a timed race's action sequence by local mutation.

The starting point is a policy's deterministic race (``evaluate --actions``): one flat
action id per 32 ms decision. A *candidate* is that sequence with one window of
decisions changed. It is raced from the official start. It replaces the incumbent when it
finishes sooner, or finishes in the same tick and is further along a few decisions before
the line. An unfinished race never beats a finished one.

What the env server offers, and what that implies (KartSim pin 6c631c8):

* Neither ``env-server.ts`` nor the native ``server.cpp`` can snapshot, restore or start
  from a saved state. Its commands are reset-all, step-all, telemetry and quit. So every
  candidate is a full race from the start. The prefix it shares with the incumbent is
  simulated again every time.
* An ``eval``-mode server with ``N`` races starts every race at the official start, also
  after the auto-reset that follows a finish. Each race takes its own action stream, and
  races in one process do not affect each other. Checked: N = 8 / 32 / 64 native, N = 8 JS,
  every slot bit-identical to the one-race timed race. So ``N`` candidates run as ``N``
  envs of one process, and ``K`` processes run in parallel, all stepped in lockstep by one
  Python driver.
* A race cannot be stopped on its own. A process's *wave* of ``N`` candidates ends when
  every one is resolved: finished, failed, or *abandoned*. Then reset-all starts the next
  wave. A candidate is abandoned when it cannot win: more decisions than the incumbent
  without finishing; behind the incumbent's progress at the same decision by ``margin``
  metres, ``grace`` decisions after its window; or back in the incumbent's exact
  observation (hashed) twice in a row, which in open loop means the same race. Smaller
  waves end sooner, at more Python overhead per decision.
* The native engine is byte-identical to JS and about 3x faster (search: 14.8 vs 5.1
  candidates/s per process), so the search runs on it. The result is still verified with
  ``kartsim-gym replay``, which runs JS.

Why local search, and not CMA-ES or cross-entropy: the decision variables are discrete
(5 heads, 3208 decisions on village_R01). The objective moves in whole 16 ms ticks and is
flat almost everywhere: most changes give exactly the same time, the rest are mostly
worse. Any low-dimensional continuous parameterisation (for example drift timing offsets)
has to be rounded back to decisions, and has the same plateaus. CMA-ES would spend its
population estimating a covariance on a surface that is mostly flat. A (1+lambda)
local search with tick-level operators uses the same evaluations directly: shift a key
edge (drift start/end, a steering change, a booster press) by 1-3 decisions; re-sample one
head over a short window; insert or remove a booster or exceed tap; or re-sample a whole
decision. Acceptance is greedy, with the sub-tick tie-break above, so a run of 16 ms
plateaus can still move.

Two tails decide what follows the changed window:

* ``open``: the incumbent's own later decisions, open loop. The race is changed only at
  the window, but later keys may no longer fit the new line.
* ``policy``: the checkpoint's deterministic policy drives from the window's end (needs
  the checkpoint). The decisions it takes are recorded, so the result is again a plain
  action sequence that replays open loop. An accepted change early in the race replaces
  any accepted change after it with the policy's driving. Windows are therefore drawn
  mostly from a *cursor* segment that moves from the start to the finish, as a TAS
  author works: a segment is left after ``patience`` candidates without improvement.

The search is deterministic for a seed and an evaluation budget (a time budget stops at
a wall-clock-dependent point). It records best time against candidate evaluations,
wall-clock seconds and simulated decisions.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from kartsim_gym import actions as action_ids
from kartsim_gym.backend import Engine
from kartsim_gym.protocol import OUTCOMES

log = logging.getLogger(__name__)

Tail = Literal["open", "policy"]
FlatPolicy = Callable[[NDArray[np.float32]], NDArray[np.uint8]]
"""``obs[n, 82] -> flat action ids [n]``."""

OPS = ("shift", "resample", "pulse", "flip")
OP_WEIGHTS = (0.4, 0.3, 0.15, 0.15)
HEAD_WEIGHTS = (0.35, 0.15, 0.25, 0.15, 0.10)
"""steer, accel, drift, booster, exceed: how often an operator picks each head."""
STOPPED = ("abandoned", "converged")
"""Outcomes of a candidate the evaluator stopped because it could not win."""
TIE_BACK = 3
"""The tie-break compares progress this many decisions before the incumbent's finish."""


# ---- results and acceptance (pure) ---------------------------------------------------------


@dataclass
class Result:
    """One race of a candidate."""

    outcome: str
    """An env-server outcome, or ``abandoned`` / ``converged`` (stopped early: cannot win)."""
    race_ms: float | None
    progress: float
    decisions: int
    actions: NDArray[np.uint8] = field(repr=False)
    """The decisions actually driven (policy tail included)."""
    trace: NDArray[np.float32] = field(repr=False)
    """Progress (m) after every decision."""
    hashes: NDArray[np.uint64] | None = field(default=None, repr=False)
    """Observation hash after every decision (for convergence checks)."""

    @property
    def finished(self) -> bool:
        return self.outcome == "finished" and self.race_ms is not None

    @property
    def seconds(self) -> float | None:
        return None if self.race_ms is None or not self.finished else self.race_ms / 1000.0


def improves(candidate: Result, incumbent: Result) -> bool:
    """Strictly better: faster finish; same finish tick but further ahead just before it;
    or, both unfinished, more progress. A race stopped early (abandoned, converged) never wins."""
    if candidate.outcome in STOPPED:
        return False
    if candidate.finished != incumbent.finished:
        return candidate.finished
    if not candidate.finished:
        return candidate.progress > incumbent.progress
    assert candidate.race_ms is not None and incumbent.race_ms is not None
    if candidate.race_ms != incumbent.race_ms:
        return candidate.race_ms < incumbent.race_ms
    ref = incumbent.decisions - TIE_BACK
    if ref < 0 or ref >= len(candidate.trace) or ref >= len(incumbent.trace):
        return False
    return bool(candidate.trace[ref] > incumbent.trace[ref])


# ---- mutations (pure) --------------------------------------------------------------------------


@dataclass(frozen=True)
class Mutation:
    op: str
    start: int
    """First changed decision."""
    length: int
    head: int
    """Changed head (-1: all of them)."""

    @property
    def end(self) -> int:
        return self.start + self.length


class Mutator:
    """Seeded mutation operators over a ``[D, 5]`` head-choice array."""

    def __init__(self, seed: int, ops: Sequence[str] = OPS, weights: Sequence[float] = OP_WEIGHTS):
        self.rng = np.random.default_rng(seed)
        self.ops = tuple(ops)
        w = np.asarray(weights, dtype=float)
        self.weights = w / w.sum()

    def _head(self) -> int:
        return int(self.rng.choice(5, p=HEAD_WEIGHTS))

    def _length(self, longest: int = 8) -> int:
        return int(min(longest, self.rng.geometric(0.35)))

    def mutate(
        self, heads: NDArray[np.int64], lo: int = 0, hi: int | None = None, tries: int = 16
    ) -> tuple[NDArray[np.int64], Mutation]:
        """A changed copy of ``heads`` whose first change lies in ``[lo, hi)``."""
        n = len(heads)
        hi = n if hi is None else min(hi, n)
        lo = max(0, min(lo, hi - 1))
        for _ in range(tries):
            op = str(self.rng.choice(self.ops, p=self.weights))
            out, mutation = getattr(self, f"_{op}")(heads, lo, hi)
            if mutation is not None and not np.array_equal(out, heads):
                return out, mutation
        out, mutation = self._flip(heads, lo, hi)
        assert mutation is not None
        return out, mutation

    def _resample(self, heads, lo, hi):
        h, start, length = self._head(), int(self.rng.integers(lo, hi)), self._length()
        end = min(len(heads), start + length)
        current = int(heads[start, h])
        choices = [v for v in range(action_ids.HEADS[h]) if v != current]
        out = heads.copy()
        out[start:end, h] = int(self.rng.choice(choices))
        return out, Mutation("resample", start, end - start, h)

    def _shift(self, heads, lo, hi):
        """Move one edge of a head (where its value changes) by 1-3 decisions."""
        h = self._head()
        column = heads[:, h]
        edges = np.nonzero(column[1:] != column[:-1])[0] + 1
        edges = edges[(edges >= lo) & (edges < hi)]
        if not len(edges):
            return heads, None
        edge = int(self.rng.choice(edges))
        delta = int(self.rng.choice([-3, -2, -1, 1, 2, 3]))
        out = heads.copy()
        if delta > 0:  # the old value lasts longer
            end = min(len(heads), edge + delta)
            out[edge:end, h] = column[edge - 1]
            return out, Mutation("shift", edge, end - edge, h)
        start = max(0, edge + delta)  # the new value starts earlier
        out[start:edge, h] = column[edge]
        return out, Mutation("shift", start, edge - start, h)

    def _pulse(self, heads, lo, hi):
        """Insert a 1-2 decision booster or exceed tap, or remove one held run of it."""
        h = 3 if self.rng.random() < 0.7 else 4
        start = int(self.rng.integers(lo, hi))
        out = heads.copy()
        if heads[start, h] == 1:  # remove the run that covers ``start``
            a = start
            while a > 0 and heads[a - 1, h] == 1:
                a -= 1
            b = start
            while b < len(heads) and heads[b, h] == 1:
                b += 1
            out[a:b, h] = 0
            return out, Mutation("pulse", a, b - a, h)
        end = min(len(heads), start + int(self.rng.integers(1, 3)))
        out[start:end, h] = 1
        return out, Mutation("pulse", start, end - start, h)

    def _flip(self, heads, lo, hi):
        """Re-sample every head of 1-2 decisions."""
        start = int(self.rng.integers(lo, hi))
        end = min(len(heads), start + int(self.rng.integers(1, 3)))
        out = heads.copy()
        for h, size in enumerate(action_ids.HEADS):
            out[start:end, h] = self.rng.integers(0, size, end - start)
        return out, Mutation("flip", start, end - start, -1)


# ---- candidates and evaluators --------------------------------------------------------------


@dataclass
class Candidate:
    actions: NDArray[np.uint8] = field(repr=False)
    """Scripted decisions (open loop up to ``policy_from``)."""
    mutation: Mutation | None
    reference: Result | None = field(default=None, repr=False)
    """The incumbent it must beat (abandonment bounds); None: race to the end."""
    policy_from: int | None = None
    """Decision from which the policy drives; None: open loop throughout."""
    guard: int = 0
    """No progress-based abandonment before this decision."""
    index: int = 0


class Evaluator(Protocol):
    """Races candidates. ``wants()`` is how many it can take now (a whole wave or 0)."""

    def wants(self) -> int: ...

    def submit(self, candidates: Sequence[Candidate]) -> None: ...

    def advance(self) -> list[tuple[Candidate, Result]]:
        """Simulate a little; return the candidates resolved meanwhile."""
        ...

    @property
    def busy(self) -> bool: ...

    @property
    def decisions(self) -> int:
        """Decisions simulated so far, over every race slot (wasted ones included)."""
        ...


_HASH = np.random.default_rng(0x5EA2C4).integers(1, 2**62, size=82, dtype=np.uint64) | np.uint64(1)


def obs_hash(obs: NDArray[np.float32]) -> NDArray[np.uint64]:
    """A cheap exact-equality fingerprint of each observation row."""
    bits = np.ascontiguousarray(obs, dtype=np.float32).view(np.uint32).astype(np.uint64)
    with np.errstate(over="ignore"):
        return (bits * _HASH[: bits.shape[-1]]).sum(axis=-1, dtype=np.uint64)


class _Wave:
    """One env-server process and the candidates it is racing."""

    def __init__(self, proc: Any):
        self.proc = proc
        self.n = int(proc.num_envs)
        self.candidates: list[Candidate | None] = []
        self.k = 0

    @property
    def busy(self) -> bool:
        return bool(self.candidates)

    def load(self, candidates: Sequence[Candidate], limit: int) -> None:
        n, self.k = self.n, 0
        self.candidates = list(candidates) + [None] * (n - len(candidates))
        refs = [c.reference for c in candidates if c.reference is not None]
        # Only a finished incumbent bounds the race: an unfinished one is beaten by going further.
        bound = (
            limit
            if any(not r.finished for r in refs)
            else max([r.decisions + 1 for r in refs] + [0])
        )
        bound = bound or limit
        self.length = min(limit, max(bound, max(len(c.actions) for c in candidates)))
        self.script = np.full((n, self.length), action_ids.FORWARD, np.uint8)
        self.taken = np.zeros((n, self.length), np.uint8)
        self.trace = np.zeros((n, self.length), np.float32)
        self.hashes = np.zeros((n, self.length), np.uint64)
        self.policy_from = np.full(n, self.length + 1)
        self.guard = np.full(n, self.length + 1)
        self.limit = np.full(n, self.length)
        self.ref_trace = np.full((n, self.length), -np.inf, np.float32)
        self.ref_hash = np.zeros((n, self.length), np.uint64)
        self.has_hash = np.zeros(n, bool)
        self.same = np.zeros(n, np.int64)
        self.active = np.zeros(n, bool)
        for i, c in enumerate(candidates):
            m = min(len(c.actions), self.length)
            self.script[i, :m] = c.actions[:m]
            self.active[i] = True
            if c.policy_from is not None:
                self.policy_from[i] = c.policy_from
            if c.reference is not None:
                ref = c.reference
                if ref.finished:
                    self.limit[i] = min(self.length, ref.decisions)
                self.guard[i] = c.guard
                m = min(len(ref.trace), self.length)
                self.ref_trace[i, :m] = ref.trace[:m]
                if ref.hashes is not None:
                    self.ref_hash[i, :m] = ref.hashes[:m]
                    self.has_hash[i] = True
        self.obs = self.proc.reset()


class SimEvaluator:
    """``workers`` eval-mode env servers with ``envs`` races each, stepped in lockstep."""

    def __init__(
        self,
        procs: Sequence[Any],
        *,
        policy: FlatPolicy | None = None,
        margin: float = 5.0,
        limit: int = 9375,
    ):
        self.waves = [_Wave(p) for p in procs]
        self.policy = policy
        self.margin = float(margin)
        self.limit = int(limit)
        self._decisions = 0

    @property
    def decisions(self) -> int:
        return self._decisions

    @property
    def busy(self) -> bool:
        return any(w.busy for w in self.waves)

    def wants(self) -> int:
        idle = [w for w in self.waves if not w.busy]
        return idle[0].n if idle else 0

    def submit(self, candidates: Sequence[Candidate]) -> None:
        if any(c.policy_from is not None for c in candidates) and self.policy is None:
            raise ValueError("a policy tail needs a policy")
        wave = next(w for w in self.waves if not w.busy)
        if not 0 < len(candidates) <= wave.n:
            raise ValueError(f"a wave takes 1..{wave.n} candidates, got {len(candidates)}")
        wave.load(candidates, self.limit)

    def advance(self) -> list[tuple[Candidate, Result]]:
        busy = [w for w in self.waves if w.busy]
        if not busy:
            return []
        actions = {}
        for w in busy:
            a = w.script[:, w.k].copy()
            driven = w.active & (w.k >= w.policy_from)
            if driven.any():
                actions[id(w)] = (a, driven)
            else:
                actions[id(w)] = (a, None)
        need = [(w, d) for w in busy for a, d in [actions[id(w)]] if d is not None]
        if need:
            assert self.policy is not None
            obs = np.concatenate([w.obs[d] for w, d in need])
            flat = np.asarray(self.policy(obs), dtype=np.uint8).reshape(-1)
            at = 0
            for w, d in need:
                count = int(d.sum())
                actions[id(w)][0][d] = flat[at : at + count]
                at += count
        for w in busy:
            w.proc.step_async(actions[id(w)][0])
        resolved: list[tuple[Candidate, Result]] = []
        for w in busy:
            block = w.proc.step_wait()
            self._decisions += w.n
            k = w.k
            w.taken[:, k] = actions[id(w)][0]
            w.trace[:, k] = block.progress
            w.hashes[:, k] = obs_hash(block.obs)
            w.obs = block.obs
            for i in np.nonzero(w.active)[0]:
                outcome = None
                if block.done[i]:
                    outcome = OUTCOMES[int(block.outcome[i])]
                elif k + 1 >= w.limit[i]:
                    outcome = "abandoned"
                elif k >= w.guard[i]:
                    if block.progress[i] < w.ref_trace[i, k] - self.margin:
                        outcome = "abandoned"
                    elif w.has_hash[i] and w.hashes[i, k] == w.ref_hash[i, k]:
                        w.same[i] += 1
                        if w.same[i] >= 2:
                            outcome = "converged"
                    else:
                        w.same[i] = 0
                if outcome is None:
                    continue
                w.active[i] = False
                cand = w.candidates[i]
                assert cand is not None
                finished = outcome == "finished"
                resolved.append(
                    (
                        cand,
                        Result(
                            outcome,
                            float(block.race_ms[i]) if finished else None,
                            float(block.progress[i]),
                            k + 1,
                            w.taken[i, : k + 1].copy(),
                            w.trace[i, : k + 1].copy(),
                            w.hashes[i, : k + 1].copy(),
                        ),
                    )
                )
            w.k += 1
            if not w.active.any():
                w.candidates = []
        return resolved


# ---- the search ------------------------------------------------------------------------------------


@dataclass
class SearchConfig:
    tail: Tail = "open"
    seed: int = 0
    budget_evals: int = 1000
    budget_seconds: float = 600.0
    grace: int = 30
    """Decisions after a window before a candidate may be abandoned for falling behind."""
    span: int = 200
    """Decisions in the cursor segment windows are drawn from."""
    patience: int = 1500
    """Candidates without improvement before the cursor moves on."""
    uniform: float = 0.2
    """Share of windows drawn anywhere in the race instead of the cursor segment."""
    progress_every: float = 10.0
    """Seconds between progress rows when nothing improves."""


@dataclass
class Step:
    """One row of the progress curve."""

    evals: int
    wall_s: float
    decisions: int
    best_s: float | None
    best_progress: float
    improved: bool
    op: str = ""
    start: int = -1
    length: int = 0
    head: int = -1
    cursor: int = 0


CSV_FIELDS = (
    "evals",
    "wall_s",
    "decisions",
    "best_s",
    "best_progress",
    "improved",
    "op",
    "start",
    "length",
    "head",
    "cursor",
)


@dataclass
class Outcome:
    initial: Result
    best: Result
    curve: list[Step]
    evals: int
    wall_s: float
    decisions: int
    accepted: int
    outcomes: dict[str, int]
    ops: dict[str, dict[str, int]]
    history: list[Result] = field(default_factory=list, repr=False)
    """Every accepted incumbent, oldest first (``initial`` first)."""


def baseline(evaluator: Evaluator, actions: NDArray[np.uint8]) -> Result:
    """Race ``actions`` open loop to the end, no abandonment (the starting incumbent)."""
    evaluator.submit([Candidate(np.asarray(actions, np.uint8), None)])
    while True:
        done = evaluator.advance()
        if done:
            while evaluator.busy:
                evaluator.advance()
            return done[0][1]


class LocalSearch:
    def __init__(self, evaluator: Evaluator, initial: Result, config: SearchConfig):
        self.evaluator, self.config = evaluator, config
        self.best = initial
        self.mutator = Mutator(config.seed)
        self.cursor = 0
        self.since = 0
        self.history = [initial]

    def _window(self) -> tuple[int, int]:
        d = self.best.decisions
        if self.mutator.rng.random() < self.config.uniform:
            return 0, d
        return self.cursor, min(d, self.cursor + self.config.span)

    def _candidate(self, index: int) -> Candidate:
        base = action_ids.decode_many(self.best.actions[: self.best.decisions])
        lo, hi = self._window()
        heads, mutation = self.mutator.mutate(base, lo, hi)
        flat = action_ids.encode(heads)
        policy_from = mutation.end if self.config.tail == "policy" else None
        if policy_from is not None:
            flat = flat[:policy_from]
        return Candidate(
            flat,
            mutation,
            reference=self.best,
            policy_from=policy_from,
            guard=mutation.end + self.config.grace,
            index=index,
        )

    def _step(self, evals: int, started: float, improved: bool, m: Mutation | None) -> Step:
        return Step(
            evals,
            round(time.time() - started, 3),
            self.evaluator.decisions,
            self.best.seconds,
            round(self.best.progress, 3),
            improved,
            m.op if m else "",
            m.start if m else -1,
            m.length if m else 0,
            m.head if m else -1,
            self.cursor,
        )

    def run(self, on_step: Callable[[Step], None] | None = None) -> Outcome:
        cfg, ev = self.config, self.evaluator
        started = time.time()
        submitted = evals = accepted = 0
        outcomes: dict[str, int] = {}
        ops = {op: {"tried": 0, "accepted": 0} for op in OPS}
        curve = [self._step(0, started, False, None)]
        last_row = time.time()
        if on_step:
            on_step(curve[-1])

        def out_of_time() -> bool:
            return time.time() - started >= cfg.budget_seconds

        while True:
            while submitted < cfg.budget_evals and not out_of_time() and (n := ev.wants()):
                n = min(n, cfg.budget_evals - submitted)
                ev.submit([self._candidate(submitted + i) for i in range(n)])
                submitted += n
            if not ev.busy:
                break
            if out_of_time():
                break  # in-flight candidates are dropped
            for cand, result in ev.advance():
                evals += 1
                outcomes[result.outcome] = outcomes.get(result.outcome, 0) + 1
                m = cand.mutation
                if m is not None:
                    ops[m.op]["tried"] += 1
                if improves(result, self.best):
                    self.best = result
                    self.history.append(result)
                    accepted += 1
                    self.since = 0
                    if m is not None:
                        ops[m.op]["accepted"] += 1
                    curve.append(self._step(evals, started, True, m))
                    log.info(
                        "eval %d: %s s (%s %s..%s head %s)",
                        evals,
                        result.seconds,
                        m.op if m else "",
                        m.start if m else "",
                        m.end if m else "",
                        m.head if m else "",
                    )
                    if on_step:
                        on_step(curve[-1])
                else:
                    self.since += 1
                    if self.since >= cfg.patience:
                        self.since = 0
                        self.cursor += cfg.span // 2
                        if self.cursor >= self.best.decisions:
                            self.cursor = 0
                if time.time() - last_row >= cfg.progress_every:
                    last_row = time.time()
                    curve.append(self._step(evals, started, False, None))
                    if on_step:
                        on_step(curve[-1])
        curve.append(self._step(evals, started, False, None))
        if on_step:
            on_step(curve[-1])
        return Outcome(
            initial=self.history[0],
            best=self.best,
            curve=curve,
            evals=evals,
            wall_s=round(time.time() - started, 3),
            decisions=ev.decisions,
            accepted=accepted,
            outcomes=outcomes,
            ops=ops,
            history=self.history,
        )


class CurveWriter:
    """Appends progress rows to a CSV as they come (a long run can be watched)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="") as handle:
            csv.writer(handle).writerow(CSV_FIELDS)

    def __call__(self, step: Step) -> None:
        with self.path.open("a", newline="") as handle:
            csv.writer(handle).writerow([getattr(step, f) for f in CSV_FIELDS])


def flat_policy(policy: Callable[[NDArray[np.float32]], NDArray[np.int64]]) -> FlatPolicy:
    """Wrap a head-choice policy (``evaluate.Policy``) into flat ids."""

    def run(obs: NDArray[np.float32]) -> NDArray[np.uint8]:
        choice = np.asarray(policy(obs)).reshape(len(obs), -1)
        return action_ids.encode(choice)

    return run


def iter_rows(path: Path) -> Iterator[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        yield from csv.DictReader(handle)


# ---- a whole run: processes, outputs, verification ---------------------------------------------


def write_actions(result: Result, path: Path, *, track: str, config: Any, extra: dict) -> Path:
    """``result`` as a ``kartsim-gym-actions-v1`` file (``kartsim-gym replay`` reads it)."""
    import dataclasses
    import json

    payload = {
        "format": "kartsim-gym-actions-v1",
        "track": track,
        "repeat": config.repeat,
        "config": dataclasses.asdict(config),
        "outcome": result.outcome,
        "seconds": result.seconds,
        "actions": [int(a) for a in result.actions[: result.decisions]],
        "search": extra,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload), "utf-8")
    return Path(path)


def run(
    *,
    workspace: Any,
    track: str,
    actions: NDArray[np.uint8],
    config: Any,
    search: SearchConfig,
    out: Path,
    engine: Engine = "js",
    workers: int = 4,
    envs_per_worker: int = 16,
    margin: float = 5.0,
    policy: FlatPolicy | None = None,
    on_step: Callable[[Step], None] | None = None,
) -> tuple[Outcome, list[Any]]:
    """Start ``workers`` eval-mode servers, race the start sequence, search, close them.

    Returns the outcome and the processes' manifest records."""
    from kartsim_gym import manifest as run_manifest
    from kartsim_gym.backend import KRL1Process
    from kartsim_gym.evaluate import EVAL_SEED

    procs: list[Any] = []
    try:
        for _ in range(workers):
            procs.append(
                KRL1Process(
                    workspace,
                    track,
                    envs_per_worker,
                    EVAL_SEED,
                    config,
                    mode="eval",
                    engine=engine,
                    log_dir=Path(out) / "logs",
                )
            )
        records = [run_manifest.describe_process(p) for p in procs]
        evaluator = SimEvaluator(procs, policy=policy, margin=margin, limit=config.eval_steps())
        initial = baseline(evaluator, actions)
        outcome = LocalSearch(evaluator, initial, search).run(on_step)
    finally:
        for p in procs:
            p.close()
    return outcome, records


def _fingering(best: Path, history: list[Result], out: Path, ws: Any, write: Callable) -> dict:
    """Export ``best`` as fingering under the AI 榜 rule; if its time changes there, also find
    the newest accepted sequence whose time survives the rule (at most 20 tries)."""
    from kartsim_gym import fingering

    def one(actions: Path, target: Path) -> dict:
        summary = fingering.export_actions(actions, target, ws).summary()
        code, text, _ = fingering.check(target, ws.upstream)
        summary["check"] = {"exit_code": code, "text": text}
        if summary["state"] == "finished":
            summary["replay"] = fingering.replay(target, ws)
        return summary

    recorded = json.loads(best.read_text("utf-8"))["seconds"]
    result = one(best, out / "fingering.json")
    result["survives_ai_rule"] = result["race_s"] == recorded
    if not result["survives_ai_rule"]:
        for index, earlier in list(enumerate(history))[::-1][1:21]:
            path = write(earlier, out / "ai-rule" / f"accepted-{index:04d}.json")
            tried = one(path, out / "ai-rule" / f"accepted-{index:04d}-fingering.json")
            if tried["race_s"] == earlier.seconds and tried["check"]["exit_code"] == 0:
                result["best_surviving"] = tried | {"accepted_index": index, "actions": str(path)}
                break
    return result


def cli(command: Any) -> int:
    """``kartsim-gym search`` (``command`` is the CLI dataclass)."""
    import dataclasses

    from kartsim_gym import manifest as run_manifest
    from kartsim_gym import runtime
    from kartsim_gym.config import EnvConfig
    from kartsim_gym.evaluate import EVAL_SEED, race, replay

    started = time.time()
    if command.actions is None and command.checkpoint is None:
        print("give --actions or --checkpoint", file=__import__("sys").stderr)
        return 2
    tail = command.tail if command.tail != "auto" else ("policy" if command.checkpoint else "open")
    if tail == "policy" and not command.checkpoint:
        print("--tail policy needs --checkpoint", file=__import__("sys").stderr)
        return 2
    out = Path(command.out)
    out.mkdir(parents=True, exist_ok=True)
    track, config = command.track, EnvConfig()
    if command.actions is not None:
        payload = json.loads(Path(command.actions).read_text("utf-8"))
        track, config = payload["track"], EnvConfig(**payload["config"])
        start = np.asarray(payload["actions"], np.uint8)
    ws = runtime.workspace((track,))
    policy = checkpoint = None
    if command.checkpoint:
        import torch

        from kartsim_gym.baselines import ppo
        from kartsim_gym.cli.commands import _resolve_checkpoint

        torch.set_num_threads(1)
        checkpoint = _resolve_checkpoint(command.checkpoint)
        net, _ = ppo.load(checkpoint)
        head_policy = net.as_policy(True)
        policy = flat_policy(head_policy)
        if command.actions is None:
            first = race(head_policy, ws, track, config, engine=command.engine)
            start = np.asarray(first.actions, np.uint8)
    settings = SearchConfig(
        tail=tail,
        seed=command.seed,
        budget_evals=command.budget_evals,
        budget_seconds=command.budget_seconds,
        grace=command.grace,
        span=command.span,
        patience=command.patience,
    )
    outcome, processes = run(
        workspace=ws,
        track=track,
        actions=start,
        config=config,
        search=settings,
        out=out,
        engine=command.engine,
        workers=command.workers,
        envs_per_worker=command.envs_per_worker,
        margin=command.margin,
        policy=policy,
        on_step=CurveWriter(out / "progress.csv"),
    )

    def write(result: Result, path: Path) -> Path:
        return write_actions(
            result, path, track=track, config=config, extra={"seed": command.seed, "tail": tail}
        )

    initial_path = write(outcome.initial, out / "initial-actions.json")
    best_path = write(outcome.best, out / "actions.json")
    verified = replay(best_path, ws)  # the JS engine, from a fresh one-race server
    reproduced = (
        verified.outcome == outcome.best.outcome and verified.seconds == outcome.best.seconds
    )
    rate = outcome.evals / max(outcome.wall_s, 1e-9)
    summary: dict[str, Any] = {
        "track": track,
        "engine": command.engine,
        "tail": tail,
        "workers": command.workers,
        "envs_per_worker": command.envs_per_worker,
        "seed": command.seed,
        "initial_s": outcome.initial.seconds,
        "best_s": outcome.best.seconds,
        "gain_s": None
        if outcome.best.seconds is None or outcome.initial.seconds is None
        else round(outcome.initial.seconds - outcome.best.seconds, 3),
        "best_outcome": outcome.best.outcome,
        "evals": outcome.evals,
        "accepted": outcome.accepted,
        "wall_s": outcome.wall_s,
        "decisions": outcome.decisions,
        "evals_per_s": round(rate, 2),
        "decisions_per_s": round(outcome.decisions / max(outcome.wall_s, 1e-9)),
        "full_race_equivalents": round(outcome.decisions / max(1, outcome.initial.decisions), 1),
        "outcomes": outcome.outcomes,
        "operators": outcome.ops,
        "actions": str(best_path),
        "initial_actions": str(initial_path),
        "progress_csv": str(out / "progress.csv"),
        "replay": {
            "engine": verified.engine,
            "outcome": verified.outcome,
            "seconds": verified.seconds,
            "reproduced": reproduced,
        },
    }
    if checkpoint is not None:
        summary["checkpoint"] = str(checkpoint)
    code = 0 if reproduced else 4
    if command.fingering and outcome.best.finished:
        summary["fingering"] = _fingering(best_path, outcome.history, out, ws, write)
        code = code or (0 if summary["fingering"]["check"]["exit_code"] == 0 else 4)
    throughput = run_manifest.Throughput()
    throughput.env_steps = outcome.decisions // max(1, command.envs_per_worker)
    throughput.decisions = outcome.decisions
    throughput.physics_ticks = outcome.decisions * config.repeat
    laps = config.laps or int(ws.track_info(track)["laps"])
    record = run_manifest.collect(
        "search",
        workspace=ws,
        track=track,
        args=command,
        seeds={"search": command.seed, "eval": EVAL_SEED},
        envs=[
            run_manifest.env_record(
                label="search",
                track=track,
                config=config,
                mode="eval",
                engine_requested=command.engine,
                engine_fallback=False,
                workers=command.workers,
                envs_per_worker=command.envs_per_worker,
                laps=laps,
                processes=processes,
            )
        ],
        extra={
            "search": dataclasses.asdict(settings),
            "checkpoint": None
            if checkpoint is None
            else {"spec": command.checkpoint, "sha256": run_manifest.file_sha256(checkpoint)},
        },
    )
    record["totals"] = throughput.totals(time.time() - started) | {"evals": outcome.evals}
    record["results"] = summary
    summary["manifest"] = str(run_manifest.write(out / run_manifest.FILENAME, record))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return code
