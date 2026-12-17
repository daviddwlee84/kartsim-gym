"""The search without a simulator: mutation operators, acceptance, determinism (fake evaluator)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from kartsim_gym import actions as action_ids
from kartsim_gym import search
from kartsim_gym.search import Candidate, LocalSearch, Mutator, Result, SearchConfig, improves


def _result(outcome="finished", race_ms=100_000.0, progress=7000.0, decisions=100, trace=None):
    trace = np.linspace(0, progress, decisions, dtype=np.float32) if trace is None else trace
    return Result(outcome, race_ms, progress, decisions, np.zeros(decisions, np.uint8), trace)


def test_finished_beats_unfinished_and_faster_beats_slower() -> None:
    fast, slow = _result(race_ms=99_984.0), _result(race_ms=100_000.0)
    dnf = _result("noProgress", None, 9000.0)
    assert improves(fast, slow) and not improves(slow, fast)
    assert improves(slow, dnf) and not improves(dnf, slow)
    assert improves(_result("stuck", None, 10.0), _result("stuck", None, 5.0))
    assert not improves(slow, slow)
    assert not improves(_result("abandoned", None, 9500.0), dnf)
    assert not improves(_result("converged", None, 9500.0), dnf)


def test_same_tick_tie_break_is_progress_before_the_line() -> None:
    base = _result()
    ahead_trace = base.trace.copy()
    ahead_trace[base.decisions - search.TIE_BACK] += 0.5
    ahead = _result(trace=ahead_trace)
    assert improves(ahead, base) and not improves(base, ahead)


@pytest.fixture
def heads() -> np.ndarray:
    rng = np.random.default_rng(3)
    return np.stack([rng.integers(0, size, 400) for size in action_ids.HEADS], axis=1)


@pytest.mark.parametrize("op", search.OPS)
def test_each_operator_changes_only_its_window(op: str, heads: np.ndarray) -> None:
    mutator = Mutator(7, ops=(op,), weights=(1.0,))
    for _ in range(50):
        out, m = mutator.mutate(heads, 100, 200)
        changed = np.nonzero((out != heads).any(axis=1))[0]
        assert len(changed), m
        assert m.start <= changed.min() and changed.max() < m.end, m
        assert 97 <= m.start < 200  # a shift may start up to 3 decisions before its edge
        assert (out >= 0).all() and (out < np.array(action_ids.HEADS)).all()
        if m.head >= 0:
            other = [h for h in range(5) if h != m.head]
            assert (out[:, other] == heads[:, other]).all()


def test_shift_moves_an_edge(heads: np.ndarray) -> None:
    flat = np.zeros((50, 5), np.int64)
    flat[:, 1] = 1
    flat[20:, 2] = 1  # drift starts at decision 20
    mutator = Mutator(0, ops=("shift",), weights=(1.0,))
    out, m = mutator.mutate(flat, 0, 50)
    if m.op == "shift":
        start = int(np.argmax(out[:, 2]))
        assert start != 20 and abs(start - 20) <= 3


def test_mutator_is_seeded(heads: np.ndarray) -> None:
    a, b, c = Mutator(5), Mutator(5), Mutator(6)
    first = [a.mutate(heads)[1] for _ in range(20)]
    assert first == [b.mutate(heads)[1] for _ in range(20)]
    assert first != [c.mutate(heads)[1] for _ in range(20)]


class FakeEvaluator:
    """Score = matches with a hidden target sequence: 16 ms faster per matching decision."""

    def __init__(self, target: np.ndarray, slots: int = 4):
        self.target, self.slots = target, slots
        self.pending: list[Candidate] = []
        self._decisions = 0

    def wants(self) -> int:
        return 0 if self.pending else self.slots

    def submit(self, candidates: Sequence[Candidate]) -> None:
        self.pending = list(candidates)

    @property
    def busy(self) -> bool:
        return bool(self.pending)

    @property
    def decisions(self) -> int:
        return self._decisions

    def race(self, actions: np.ndarray) -> Result:
        n = len(self.target)
        a = np.full(n, action_ids.FORWARD, np.uint8)
        a[: min(n, len(actions))] = actions[:n]
        matches = np.cumsum(a == self.target).astype(np.float32)
        self._decisions += n
        return Result("finished", 100_000.0 - 16 * float(matches[-1]), 7000.0, n, a, matches)

    def advance(self):
        done, self.pending = [(c, self.race(c.actions)) for c in self.pending], []
        return done


def _search(seed: int, evals: int = 400):
    rng = np.random.default_rng(1)
    target = rng.integers(0, 96, 120).astype(np.uint8)
    ev = FakeEvaluator(target)
    initial = ev.race(np.full(120, action_ids.FORWARD, np.uint8))
    config = SearchConfig(seed=seed, budget_evals=evals, budget_seconds=60, span=40, patience=30)
    return initial, LocalSearch(ev, initial, config).run()


def test_search_improves_monotonically_and_counts() -> None:
    initial, out = _search(0)
    assert out.evals == 400 and out.best.race_ms < initial.race_ms
    times = [s.best_s for s in out.curve]
    assert times == sorted(times, reverse=True)
    assert out.accepted == len(out.history) - 1 == sum(s.improved for s in out.curve)
    assert sum(op["tried"] for op in out.ops.values()) == out.evals


def test_search_is_deterministic_for_a_seed() -> None:
    _, a = _search(11)
    _, b = _search(11)
    _, c = _search(12)
    assert np.array_equal(a.best.actions, b.best.actions) and a.best.race_ms == b.best.race_ms
    assert [(s.evals, s.best_s, s.op, s.start) for s in a.curve if s.improved] == [
        (s.evals, s.best_s, s.op, s.start) for s in b.curve if s.improved
    ]
    assert not np.array_equal(a.best.actions, c.best.actions)


def test_policy_tail_candidates_stop_at_the_window() -> None:
    initial, _ = _search(0, evals=1)
    ls = LocalSearch(FakeEvaluator(initial.actions), initial, SearchConfig(tail="policy"))
    cand = ls._candidate(0)
    assert cand.mutation is not None and cand.policy_from == cand.mutation.end
    assert len(cand.actions) == cand.mutation.end
    assert cand.guard == cand.mutation.end + ls.config.grace


def test_curve_writer(tmp_path) -> None:
    _, out = _search(0, evals=50)
    writer = search.CurveWriter(tmp_path / "p.csv")
    for step in out.curve:
        writer(step)
    rows = list(search.iter_rows(tmp_path / "p.csv"))
    assert len(rows) == len(out.curve) and set(rows[0]) == set(search.CSV_FIELDS)


def test_obs_hash_is_exact_equality() -> None:
    obs = np.random.default_rng(0).normal(size=(3, 82)).astype(np.float32)
    twin = obs.copy()
    twin[2, 5] = np.nextafter(twin[2, 5], np.float32(np.inf))
    h, t = search.obs_hash(obs), search.obs_hash(twin)
    assert h[0] == t[0] and h[1] == t[1] and h[2] != t[2]


def test_scripted_driver_carries_the_actions_and_race_fields() -> None:
    import dataclasses

    from kartsim_gym import fingering
    from kartsim_gym.config import EnvConfig

    payload = {
        "track": "village_R01",
        "config": dataclasses.asdict(EnvConfig()),
        "seconds": 101.968,
        "actions": [3, 4, 22],
    }
    driver = fingering.scripted_driver(payload, track_name="Village", laps=2)
    assert driver["actions"] == [3, 4, 22] and driver["repeat"] == 2 and driver["tickMs"] == 16
    assert driver["track"] == "village_R01" and driver["laps"] == 2 and driver["obsDim"] == 82
    assert driver["speedVersion"] == "国服" and driver["finishDriftGuard"] is False
