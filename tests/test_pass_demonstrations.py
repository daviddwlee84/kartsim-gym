"""Exercise R21 selection and packet checks without simulator data or weights."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_demonstrations

    return pass_demonstrations


def drive(state):
    return np.ones((len(state), 5), dtype=np.int64)


class Race:
    """Slot zero closes by one metre per decision until it leads by six."""

    def reset(self, seed):
        self.step_id = 0
        self.gap = -21
        return self.observe()

    def observe(self):
        obs = {
            "active": np.ones(2, bool),
            "state": np.zeros((2, 82)),
            "peers": np.zeros((2, 1, 8)),
        }
        info = {
            "route_m": np.array([self.step_id + self.gap, self.step_id]),
            "rescues": np.zeros(2),
            "contacts": 0,
        }
        return obs, info

    def step(self, command):
        self.step_id += 1
        self.gap = min(6, self.gap + (1 if command[0].any() else -1))
        obs, info = self.observe()
        return obs, None, None, None, info


@pytest.fixture
def demo(study, monkeypatch):
    monkeypatch.setattr(study, "LIMIT", 113)
    history, source = study.scout(Race(), drive, drive, 0, 0)
    (case,) = study.select([history])
    return source, case


def test_contact_and_motion_stop_at_decision_96(study, demo):
    from dataclasses import replace

    source, case = demo
    assert case["cut"] == 16 and case["steps"] == 96
    assert not list(study.windows(source.frames, 2))
    (short,) = study.windows(source.frames[:112], 0)
    assert short["steps"] == 95 and short["status"] == "short" and not short["clean_pass"]
    for t in (113, 112):
        source.frames[t] = replace(source.frames[t], contacts=1)
        (window,) = study.windows(source.frames, 0)
        assert window["clean_pass"] is (t == 113)


def test_exact_replay_and_live_yield(study, demo):
    source, case = demo
    row = study.replay(case, source, drive, drive)
    assert row["natural"]["clean_pass"]
    assert row["yield"]["status"] == "interrupted"
    assert not row["yield"]["clean_pass"]


@pytest.mark.parametrize("index", [0, 7, 16, 17, 112])
def test_packet_mismatch_aborts(study, demo, index):
    source, case = demo
    source.packets[index] += b"!"
    with pytest.raises(RuntimeError, match="mismatch"):
        study.replay(case, source, drive, drive)


def test_command_mismatch_aborts_even_if_packet_matches(study, demo):
    source, case = demo
    source.commands[16][1] = 0
    with pytest.raises(RuntimeError, match="continuation mismatch"):
        study.replay(case, source, drive, drive)


def test_first_clean_per_history_cap_and_yield_veto(study, monkeypatch):
    monkeypatch.setattr(study, "DELAYS", (-4, 0, 4))
    success = {"status": "scored", "clean_pass": True, "contacts": 0, "steps": 96}
    failure = {**success, "clean_pass": False}
    grid = [
        {
            "slot": slot,
            "delay": delay,
            "windows": [{"cut": 30, **failure}, {"cut": 31, **success}, {"cut": 32, **success}],
        }
        for delay, slot in product(study.DELAYS, study.SLOTS)
    ]
    rows = [{"case": c, "natural": success, "yield": failure} for c in study.select(grid)]
    assert [r["case"]["delay"] for r in rows] == [-4, -4, 0, 0]
    assert all(r["case"]["cut"] == 31 for r in rows)
    assert study.summarize(grid, rows)["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(grid[:-1], rows)
    with pytest.raises(ValueError, match="unmatched"):
        study.summarize(grid, rows[1:])
    rows[0]["yield"] = success
    assert not study.summarize(grid, rows)["pass"]
    rows[0]["yield"] = {**failure, "status": "short", "steps": 95}
    with pytest.raises(ValueError, match="incomplete yield"):
        study.summarize(grid, rows)
    for h in grid[::2]:
        h["windows"] = []
    assert not study.summarize(grid, rows[1::2])["pass"]
