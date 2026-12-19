"""Controlled recovery probes, without a policy file or simulator."""

from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions
from kartsim_gym.evaluate import Race


@pytest.fixture
def probe(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery

    return recovery


@pytest.mark.parametrize("wall,expected", [(None, []), (2, [18])])
def test_one_rescue_only_after_wall(probe, monkeypatch, wall, expected):
    commands = []

    def step(proc, command):
        if command != "start":
            commands.append(command)
        n = len(commands)
        obs = [0.0] * 82
        obs[probe.WALL] = float(n == wall)
        return {
            "steps": n,
            "obs": obs,
            "done": n == 30,
            "outcome": 4,
            "lap": 1,
            "section": 0,
            "progress": n,
            "rescues": 0,
        }

    monkeypatch.setattr(probe, "exchange", step)
    probe.official(None, lambda obs: np.array([[0, 1, 0, 0, 0]]), "rescue")
    assert [i for i, c in enumerate(commands) if c == "rescue"] == expected


def test_paired_inputs(probe, monkeypatch):
    drives = []

    def fake(policy, ws, track, engine):
        if not drives:
            taken = [actions.FORWARD] * 100
        else:
            taken = []
            for _ in range(100):
                a = policy(None)
                taken.append(int(a[0]) if a.ndim == 1 else int(actions.encode(a)[0]))
        drives.append(taken)
        return Race("finished", 3.2, 150, 100, actions=taken)

    monkeypatch.setattr(probe, "race", fake)
    result = probe.steering_trials(None, lambda obs: np.array([[0, 2, 0, 0, 0]]), "test")
    assert len(result["trials"]) == 10
    for i, trial in enumerate(result["trials"]):
        start = trial["percent"]
        replay, feedback = drives[1 + i * 2 : 3 + i * 2]
        assert trial["changed"] == 8
        assert replay[: start + 8] == feedback[: start + 8]
        assert replay[start + 8] != feedback[start + 8]
        assert all(actions.decode(a)[1:] == (1, 0, 0, 0) for a in replay[start : start + 8])


def test_clearance_uses_first_episode_and_terminal_contact(probe) -> None:
    from types import SimpleNamespace

    from section_study import measure

    zero = np.zeros((3, 82), dtype=np.float32)
    terminal = zero.copy()
    terminal[0, probe.WALL] = 1
    blocks = iter(
        [
            SimpleNamespace(
                obs=zero,
                final_obs=terminal,
                done=np.array([1, 0, 0]),
                outcome=np.array([4, 0, 0]),
                progress=np.array([42, 110, 0]),
            ),
            SimpleNamespace(
                obs=zero,
                final_obs=zero,
                done=np.array([0, 0, 1]),
                outcome=np.array([0, 0, 1]),
                progress=np.array([120, 150, 5]),
            ),
        ]
    )
    proc = SimpleNamespace(reset=lambda: zero, step=lambda a: next(blocks))
    assert measure(proc, lambda obs: np.zeros((3, 5), dtype=int)) == {
        "starts": 3,
        "clear": 2,
        "wall": 1,
        "clear_after_wall": 0,
        "clear_without_wall": 2,
    }


def test_assist_window(probe) -> None:
    from recovery_assist import drive

    class Fake:
        def __init__(self):
            self.actions = []

        def reset(self, seed):
            return np.zeros(82), {}

        def step(self, action):
            self.actions.append(action)
            n = len(self.actions)
            obs = np.zeros(82)
            obs[probe.WALL] = int(n == 2)
            return (
                obs,
                0,
                n == 100,
                False,
                {"progress": n, "finished": False, "outcome": "noProgress"},
            )

    env = Fake()
    result, prefix = drive(env, lambda obs: np.array([[1, 1, 0, 0, 0]]), True)
    assert result["trigger"] == {"step": 18, "progress_m": 18}
    assert len(prefix) == 18
    assert [action[0] for action in env.actions] == [1] * 18 + [0] * 64 + [1] * 18
    assert result["max_gain_12s_m"] == 82
