"""Exercise training-only selection and paired scoring without checkpoint or simulator access."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import calibrate_passes

    return calibrate_passes


def drive(state):
    return np.ones((len(state), 5), dtype=np.int64)


@pytest.mark.parametrize("slot", [0, 1])
def test_signed_holds_and_yield(study, slot):
    obs = {"state": np.zeros((2, 82))}
    for delay, stopped in ((-4, 1 - slot), (4, slot)):
        pair = study.delayed(obs, drive, drive, slot, delay, 3)
        assert not pair[stopped].any() and pair[1 - stopped].all()
        assert study.delayed(obs, drive, drive, slot, delay, 4).all()
    assert study.delayed(obs, drive, drive, slot, 0, 0).all()
    np.testing.assert_array_equal(study.neutral(obs["state"][:1]), np.zeros((1, 5)))


class Closing:
    """Deterministic closing gap, first eligible setup starts at frame one."""

    def observation(self):
        obs = {
            "active": np.ones(2, dtype=bool),
            "state": np.zeros((2, 82)),
            "peers": np.zeros((2, 1, 7)),
        }
        info = {
            "route_m": np.array([1.25 * self.t, self.t + 15]),
            "rescues": np.zeros(2),
            "contacts": 0,
        }
        return obs, info

    def reset(self, seed):
        assert seed == 999
        self.t = 0
        return self.observation()

    def step(self, commands):
        self.t += 1
        obs, info = self.observation()
        return obs, None, None, None, info


def test_last_setup_gets_full_horizon_and_prefix_check(study, monkeypatch):
    monkeypatch.setattr(study, "LIMIT", 17)
    history, source = study.scout(Closing(), drive, drive, 0, 0)
    assert history["included"] == [1] and history["tail_steps"] == 95
    row = study.compare(source, 1, drive, drive, drive)
    assert all(row[name]["steps"] == 96 for name in study.ARMS)
    source.packets[10] = b"modified"
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        study.compare(source, 1, drive, drive, drive)


def test_digest_checked_before_load(study, tmp_path):
    bad = tmp_path / "wrong.pt"
    bad.write_bytes(b"wrong export")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        study.exported(bad, study.TRAINER)


@pytest.fixture
def panel(study):
    histories = [
        {"hold": h, "slot": s, "included": [100] if h == 0 else [], "omitted": []}
        for h, s in product(study.HOLDS, study.SLOTS)
    ]
    miss = {"status": "scored", "clean_pass": False, "steps": 96, "contacts": 0}
    rows = [
        {
            "hold": 0,
            "slot": s,
            "start": 100,
            "original": {**miss, "status": "interrupted", "contacts": 2},
            "expert": {**miss, "clean_pass": True},
            "yield": {**miss, "status": "short", "steps": 95},
        }
        for s in study.SLOTS
    ]
    return histories, rows


def test_gate_requires_both_slots_strict_gain_and_no_trivial_pass(study, panel):
    histories, rows = panel
    stats = study.summarize(histories, rows)
    assert stats["pass"] and stats["no_setup"] == 16 and stats["n"] == 2
    assert stats["arms"]["original"]["interrupted"] == stats["arms"]["yield"]["short"] == 2
    assert stats["arms"]["original"]["contacts"] == 4
    rows[0]["expert"]["clean_pass"] = False
    assert not study.summarize(histories, rows)["pass"]
    rows[0]["expert"]["clean_pass"] = True
    rows[1]["yield"] = rows[1]["expert"]
    assert not study.summarize(histories, rows)["pass"]
    for row in rows:
        row["yield"] = row["original"]
        row["original"] = row["expert"]
    assert not study.summarize(histories, rows)["pass"]


def test_reject_incomplete_grid_cap_violations_and_bad_outcomes(study, panel):
    histories, rows = panel
    with pytest.raises(ValueError, match="grid"):
        study.summarize(histories[:-1], rows)
    for bad in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="fork"):
            study.summarize(histories, bad)
    histories[0]["omitted"] = [100]
    with pytest.raises(ValueError, match="cap"):
        study.summarize(histories, rows)
    histories[0]["omitted"] = []
    rows[0]["expert"]["contacts"] = 1
    with pytest.raises(ValueError, match="outcome"):
        study.summarize(histories, rows)
