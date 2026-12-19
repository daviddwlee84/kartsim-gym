from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def grid(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pace_grid

    return pace_grid


def test_inclusive_focal_band_and_disjoint_roles(grid):
    actors = {
        "eight-142": {"seed": 142, "home_ms": 100000},
        "single-142": {"seed": 142, "home_ms": 100000},
        "single-141": {"seed": 141, "home_ms": 100000},
        "eight-141": {"seed": 141, "home_ms": 95000},
        "single-143": {"seed": 143, "home_ms": 105000},
        "eight-143": {"seed": 143, "home_ms": 94999},
    }
    assert grid.select(actors) == {
        "eight-142": "focal",
        "single-142": "same-seed",
        "single-141": "train-only",
        "eight-141": "held-out",
        "single-143": "held-out",
        "eight-143": "outside-band",
    }
    actors["eight-143"]["home_ms"] = 105001
    assert grid.select(actors)["eight-143"] == "outside-band"


def test_reject_changed_bytes(grid, tmp_path):
    path = tmp_path / "actor.pt"
    path.write_bytes(b"original")
    digest = grid.file_sha256(path)
    assert grid.checked(path, digest) == b"original"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        grid.checked(path, digest)


def test_clean_requires_scored_and_contact_free(grid, monkeypatch):
    events = [
        {"status": "short"},
        {"status": "interrupted"},
        {"status": "scored", "clean": False, "success": True},
        {"status": "scored", "clean": True, "success": False},
    ]
    monkeypatch.setattr(grid, "measure", lambda _: {"pass": events, "retain": []})
    result = grid.exposure([])
    assert result["pass"] == {
        "short": 1,
        "interrupted": 1,
        "scored": 2,
        "clean": 1,
        "clean_success": 0,
    }
    assert result["retain"]["clean"] == 0


@pytest.mark.parametrize("slot", [0, 1])
def test_seat_swap_and_retirement(grid, slot):
    class Race:
        def reset(self, seed):
            assert seed == 999
            self.obs = {
                "active": np.ones(2, dtype=bool),
                "peers": np.zeros((2, 1, 8)),
                "state": np.array([[1], [2]]),
            }
            return self.obs, {"route_m": np.zeros(2), "contacts": 0}

        def step(self, actions):
            assert actions[slot, 0] == slot + 1
            assert actions[1 - slot, 0] == 0
            info = {
                "finished": [True, False],
                "race_ms": [1000, 0],
                "contacts": 1,
                "slipstream_bursts": [2, 0],
            }
            return {**self.obs, "active": np.zeros(2, dtype=bool)}, None, None, None, info

    def focal(state):
        assert state.shape == (1, 1)
        return np.repeat(state, 5, axis=1)

    result = grid.duel(Race(), focal, lambda state: np.zeros((1, 5)), slot)
    assert result["ms"]["driver"] == (None if slot else 1000)
    assert result["winner"] == ("rival" if slot else "driver")
    assert not result["joint_finish"]
    assert result["joint"] == 1
