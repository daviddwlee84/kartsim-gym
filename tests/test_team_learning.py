"""Tests of the paired team-radio pilot without a simulator checkout."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def team(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import team_learning

    return team_learning


def test_context_is_not_nearest_peer_identity(team):
    obs = {
        "state": np.zeros((4, 82), np.float32),
        "peers": np.ones((4, 7, 8), np.float32),
        "mask": np.ones((4, 7), bool),
        "active": np.ones(4, bool),
    }
    info = {"route_m": [10, 100, 40, 85]}
    full = team.context(obs, info, (1, 3), True)
    assert full["peers"].shape == (2, 8, 8)
    assert full["peers"][:, -1, 0].tolist() == [-0.5, 0.5]
    assert full["mask"][:, -1].all()
    assert not full["peers"][:, -1, 1:].any()
    blind = team.context(obs, info, (1, 3), False)
    assert not blind["mask"][:, -1].any()
    assert not blind["peers"][:, -1].any()
    np.testing.assert_array_equal(full["peers"][:, :-1], blind["peers"][:, :-1])
    assert obs["peers"].shape == (4, 7, 8)
    obs["active"][3] = False
    retired = team.context(obs, info, (1, 3), True)
    assert not retired["mask"][:, -1].any()
    assert not retired["peers"][:, -1].any()


def test_team_points_are_incremental_and_retired_slots_do_not_learn(team):
    raw = np.array([1.0, 5.0, -0.5, 9.0])
    slots = (0, 2)
    active = team.torch.tensor([True, True])
    assert team.shared_reward(raw, slots, 0, 10, active).tolist() == [10.25, 10.25]
    raw[0] = 0
    active[0] = False
    assert team.shared_reward(raw, slots, 10, 10, active).tolist() == [0, -0.25]
    assert team.shared_reward(raw, slots, 10, 14, active).tolist() == [0, 3.75]


def test_partial_standings_do_not_use_future_finish_times(team):
    info = {"race_ms": [15, 14, 16, 3], "finished": [True, False, False, False], "contacts": 8}
    result = team.standings(info, (0, 2))
    assert result["points"] == [10, 0]
    assert result["finish_ms"] == [15, None, None, None]
    info["finished"] = [True] * 4
    result = team.standings(info, (0, 2))
    assert result["points"] == [10, 18]


def test_full_team_observation_can_be_masked(team):
    obs = {
        "active": np.ones(4, bool),
        "mask": np.ones((4, 7), bool),
        "peers": np.zeros((4, 7, 8)),
        "teammates": np.eye(4, 7, dtype=bool),
        "team_gauge": np.arange(4) / 4,
        "blue_slots": np.arange(4),
        "blue_locked": np.ones(4, bool),
    }
    info = {"route_m": np.arange(4)}
    visible = team.context(obs, info, (0, 2), True)
    assert visible["peers"].shape == (2, 10, 8)
    assert visible["peers"][1, -2, :7].tolist() == obs["teammates"][2].tolist()
    assert visible["peers"][1, -1, :3].tolist() == [0.5, 2, 1]
    masked = team.context(obs, info, (0, 2), False)
    assert not masked["peers"][:, -3:].any()
    assert not masked["mask"][:, -3:].any()
