"""Validate the same-base opportunity inventory and paired decision rule."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import same_base_passes

    return same_base_passes


def test_grid_includes_misses_and_excludes_training_delays(study):
    assert not set(study.DELAYS).intersection(study.HOLDS)
    grid = [{"slot": s, "delay": d, "cut": None} for s, d in product(study.SLOTS, study.DELAYS)]
    assert len(grid) == 64 and study.validate(grid) == []
    with pytest.raises(ValueError, match="incomplete"):
        study.validate(grid[:-1])
    grid[0].update(cut=46, prefix_sha256="a")
    assert study.validate(grid) == [grid[0]]
    grid[1].update(cut=46, prefix_sha256="a")
    with pytest.raises(ValueError, match="duplicated"):
        study.validate(grid)
    grid[1].update(cut=43, prefix_sha256="b")
    with pytest.raises(ValueError, match="invalid"):
        study.validate(grid)


@pytest.mark.parametrize("delay", [-3, 3])
def test_scout_does_not_wait_for_a_prettier_setup(study, monkeypatch, delay):
    obs = {"active": np.array([True, True])}
    race = SimpleNamespace(frames=[None] * 16, packets=[b"prefix"])
    calls = []
    race.reset = lambda seed: (obs, None)
    race.step = lambda action: (obs,)
    monkeypatch.setattr(study, "RecordedRace", lambda env, slot: race)
    monkeypatch.setattr(study, "delayed", lambda *args: calls.append(args[-1]))
    monkeypatch.setattr(study, "geometry", lambda frames: {"eligible": False})
    result, _ = study.scout(None, None, None, 0, delay)
    assert result["cut"] == len(calls) == abs(delay) + study.HOLD - 1
    assert not result["geometry"]["eligible"]


def test_no_opportunities_does_not_imply_advantage(study):
    result = study.summarize([], [])
    assert not result["pass"]
    assert [r["n"] for r in result["slots"]] == [0, 0]
