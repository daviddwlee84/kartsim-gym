"""Frozen transfer controls without a workspace or training data."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def transfer(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import team_transfer

    return team_transfer


def observation():
    flags = np.zeros((4, 7), bool)
    flags[np.arange(4), [2, 1, 0, 2]] = True
    return {
        "state": np.zeros((4, 82), np.float32),
        "active": np.ones(4, bool),
        "peers": np.ones((4, 7, 8), np.float32),
        "mask": np.tile(np.arange(7) < 3, (4, 1)),
        "teammates": flags,
        "team_gauge": np.arange(4) / 4,
        "blue_slots": np.arange(4) % 2,
        "blue_locked": np.ones(4, bool),
    }


def test_only_focal_sorted_flag_changes(transfer):
    obs = observation()
    info = {"route_m": [0, 40, 30, 10]}
    own = transfer.context(obs, info, (1, 3), True)
    expected = {key: value.copy() for key, value in own.items()}
    assert expected["peers"][0, -2, 1] == 1
    expected["peers"][0, -2, 1] = 0
    expected["teammates"][0, 1] = False
    transfer.mask_focal(own)
    for key, value in expected.items():
        np.testing.assert_array_equal(own[key], value)
    assert obs["teammates"][1, 1]


class FakeEnv:
    def reset(self, seed):
        self.commands = []
        self.obs = observation()
        self.info = {
            "route_m": np.arange(4),
            "race_ms": [10, 20, 30, 40],
            "finished": np.array([True, True, False, True]),
            "outcome": np.array(["finished", "finished", "timeout", "finished"]),
            "contacts": 7,
        }
        return self.obs, self.info

    def step(self, commands):
        self.commands.append(commands.copy())
        # First the partner leaves, then the focal driver, then both opponents.
        self.obs["active"][:] = [True, len(self.commands) == 1, True, False]
        self.obs["teammates"][[1, 3]] = False
        if len(self.commands) == 3:
            self.obs["active"][:] = False
        return self.obs, None, None, None, self.info


class FlagDriver:
    def greedy(self, own):
        picks = np.zeros((2, 5), dtype=int)
        picks[:, 0] = own["peers"][:, -2].any(axis=1)
        return picks


def fixed(steer):
    return lambda states: np.tile([steer, 0, 0, 0, 0], (len(states), 1))


@pytest.mark.parametrize("swap", [False, True])
def test_race_routes_commands_and_counts_only_live_exposures(transfer, swap):
    env = FakeEnv()
    args = env, FlagDriver(), fixed(2), fixed(3) if swap else None, (1, 3)
    normal = transfer.race(*args, masked=False)
    assert (normal["changes"], normal["exposures"]) == (1, 1)
    assert env.commands[0][:, 0].tolist() == [2, 1, 2, 3 if swap else 1]
    assert env.commands[1][:, 0].tolist() == [2, 0, 2, 0]
    assert env.commands[2][:, 0].tolist() == [2, 0, 2, 0]
    assert normal["points"] == [14, 10]
    assert normal["dnf"] == [0, 1]
    assert normal["finish_ms"] == [10, 20, None, 40]
    masked = transfer.race(*args, masked=True)
    assert env.commands[0][:, 0].tolist() == [2, 0, 2, 3 if swap else 1]
    assert "changes" not in masked


def test_clean_subset_excludes_whole_pair_and_follows_grid(transfer):
    normal = {
        "points": [18, 10],
        "finish_ms": [40, 10, 30, 20],
        "dnf": [0, 0],
        "contacts": 5,
        "changes": 1,
        "exposures": 10,
    }
    masked = {**normal, "points": [10, 18], "finish_ms": [10, 40, 20, 30], "contacts": 6}
    clean = {"team": (1, 3), "normal": normal, "masked": masked}
    timeout = {**normal, "dnf": [0, 1], "finish_ms": [None, 10, 30, 20], "points": [18, 6]}
    incomplete = {**clean, "masked": timeout}
    result = transfer.summarize([clean, incomplete])
    assert result["all"]["better_equal_worse"] == [1, 1, 0]
    assert result["all"]["pairs"] == 2
    assert result["all_finished"]["pairs"] == 1
    assert result["all_finished"]["delta_contacts"] == -1
    assert result["all_finished"]["exposures"] == 10
    assert result["normal"]["clean_mean_ms"] == [15, 35]
    assert result["masked"]["clean_mean_ms"] == [35, 15]
    assert result["masked"]["dnf"] == [0, 1]
    assert transfer.summarize([incomplete])["normal"]["clean_mean_ms"] == [None, None]
