"""Synthetic R22 races; no workspace, checkpoints or prior panels needed."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_geometry

    return pass_geometry


def test_new_training_grid(study):
    assert len(set(study.DELAYS)) == len(study.DELAYS) == 44
    assert set(study.DELAYS).isdisjoint(study.PREVIOUS)
    assert study.SLOTS == (0, 1)
    assert (study.HOLD, study.HORIZON, study.LEAD_AT) == (16, 96, 81)


def test_only_past_geometry_and_first_qualifying_cut(study, monkeypatch):
    from racecraft_probe import Frame

    frames = [Frame(-18 + t / 4, 12, 8, 0, 1, 0, True) for t in range(25)]
    frames[16] = replace(frames[16], right=8.01)
    rejected = study.select(frames[:17], 1)
    assert rejected["cut"] == 16 and not rejected["eligible"]
    chosen = study.select(frames, 1)
    assert chosen["cut"] == 17 and chosen["eligible"]
    assert chosen["closing_m_per_step"] == 0.25 and chosen["projected_gap_m"] == 6.5
    assert study.select(frames[:18], 1) == chosen
    assert study.select(frames[:18], 3) is None
    monkeypatch.setattr(study, "LAST_CUT", 16)
    assert study.select(frames, 1) == rejected
    slow = [replace(f, gap=-18 + t / 8) for t, f in enumerate(frames[:16])]
    assert not study.geometry(slow)["eligible"]
    slow[5] = replace(slow[5], moving=False)
    assert study.geometry(slow) is None


class Race:
    def reset(self, seed):
        self.t, self.gap = 0, -18
        return self.observe()

    def observe(self):
        obs = {
            "active": np.ones(2, bool),
            "state": np.zeros((2, 82)),
            "peers": np.zeros((2, 1, 8)),
        }
        return obs, {
            "route_m": np.array([self.t + self.gap, self.t]),
            "rescues": np.zeros(2),
            "contacts": 0,
        }

    def step(self, command):
        self.t += 1
        self.gap = min(6, self.gap + (0.5 if command[0].any() else -1))
        obs, info = self.observe()
        return obs, None, None, None, info


def drive(state):
    return np.ones((len(state), 5), dtype=np.int64)


def test_scout_never_scores_and_replay_checks_last_packet(study, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(study, "LAST_CUT", 17)
        m.setattr(study, "score", lambda *_: pytest.fail("premature scoring"))
        history, source = study.scout(Race(), drive, drive, 1, 0)
    assert history["case"]["cut"] == 17
    row = study.evaluate(history, source, drive, drive)
    assert row["natural"]["clean_pass"] and not row["yield"]["clean_pass"]
    assert row["natural"]["steps"] == row["yield"]["steps"] == 96
    source.packets[113] += b"!"
    with pytest.raises(RuntimeError, match="continuation mismatch"):
        study.evaluate(history, source, drive, drive)


def test_gate_requires_distinct_positive_histories_and_all_controls(study, monkeypatch):
    monkeypatch.setattr(study, "DELAYS", (1, 3))
    histories = [
        {"delay": d, "slot": s, "case": {"eligible": d == 1}, "prefix_sha256": f"{d}-{s}"}
        for d, s in product(study.DELAYS, study.SLOTS)
    ]
    clean = {"steps": 96, "status": "scored", "contacts": 0, "clean_pass": True}
    miss = {**clean, "clean_pass": False}
    rows = [{"history": h, "natural": clean} for h in histories]
    for row in rows[:2]:
        row["yield"] = miss
    assert study.summarize(histories, rows)["pass"]
    rows[1]["natural"] = miss
    result = study.summarize(histories, rows)
    assert not result["pass"] and result["coverage"][1]["excluded_clean"] == 1
    rows[1]["natural"] = rows[1]["yield"] = clean
    assert not study.summarize(histories, rows)["pass"]
    rows[1]["yield"] = {**miss, "steps": 95, "status": "short"}
    with pytest.raises(ValueError, match="incomplete yield"):
        study.summarize(histories, rows)
    del rows[1]["yield"]
    with pytest.raises(ValueError, match="unmatched"):
        study.summarize(histories, rows)
    with pytest.raises(ValueError, match="panel"):
        study.summarize(histories, rows + rows[:1])
    with pytest.raises(ValueError, match="grid"):
        study.summarize(histories[1:], rows[1:])
    histories[1]["prefix_sha256"] = histories[0]["prefix_sha256"]
    with pytest.raises(ValueError, match="duplicate"):
        study.summarize(histories, rows)
