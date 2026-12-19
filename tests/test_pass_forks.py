"""Matched pass opportunities and boundary checks without a JS workspace."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def forks(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_forks

    return pass_forks


def challenge(forks):
    from racecraft_probe import Frame

    def frame(gap):
        return Frame(gap, -gap, 0, 0, 1, 7, True)

    setup = [frame(g) for g in np.linspace(-12, -8, forks.HOLD).tolist()]
    return setup + [frame(0)] + [frame(6)] * (forks.HORIZON - 1)


def test_first_setup_does_not_depend_on_continuation(forks):
    frames = challenge(forks)
    assert forks.opportunities(frames[: forks.HOLD]) == {"first_setup": 0}
    loss = [*frames[: forks.HOLD], *([frames[0]] * forks.HORIZON)]
    both = {"first_setup": 0, "first_scored": 0}
    assert forks.opportunities(frames) == forks.opportunities(loss + frames) == both
    loss[-1] = replace(loss[-1], moving=False)
    assert forks.opportunities(loss + frames) == {"first_setup": 0, "first_scored": len(loss)}
    assert forks.score(loss, 0, 9) == {
        "status": "interrupted",
        "clean_pass": False,
        "contacts": 2,
        "steps": 96,
    }
    assert forks.score(frames[:-1], 0, 7)["status"] == "short"
    assert not forks.score(frames[:-1], 0, 7)["clean_pass"]


def test_contact_is_a_delta_from_last_setup_frame(forks):
    frames = challenge(forks)
    frames[0] = replace(frames[0], contacts=5)
    assert forks.score(frames, 0, 7)["clean_pass"]
    frames[-1] = replace(frames[-1], contacts=8)
    assert not forks.score(frames, 0, 8)["clean_pass"]
    assert forks.score(frames, 0, 8)["contacts"] == 1


def test_only_focal_policy_input_changes(forks):
    obs = {"state": np.ones((2, 82)), "mask": np.ones((2, 1), bool), "peers": np.ones((2, 1, 8))}
    views = []

    def greedy(view):
        views.append(view)
        return np.ones((1, 5), int)

    def opponent(state):
        assert state is obs["state"]
        return np.zeros((2, 5), int)

    for mode in forks.MODES:
        result = forks.commands_for(obs, SimpleNamespace(greedy=greedy), opponent, 1, mode)
        assert not result[0].any() and result[1].all()
    assert [(v["peers"].any(), v["mask"].any()) for v in views] == [
        (True, True),
        (False, True),
        (True, False),
    ]
    assert obs["mask"].all() and obs["peers"].all()


def test_prefix_checks_rival_state_before_policy_call(forks):
    obs = {"active": np.ones(2, bool), "peers": np.zeros((2, 1, 8)), "state": np.zeros((2, 82))}
    info = {"route_m": np.zeros(2), "rescues": np.zeros(2), "contacts": 0}
    command = np.arange(10).reshape(2, 5) % 2

    def step(pair):
        np.testing.assert_array_equal(pair, command)
        state = obs["state"].copy()
        state[1, 0] = 1e-9
        return {**obs, "state": state}, None, None, None, info

    env = SimpleNamespace(reset=lambda seed: (obs, info), step=step)
    source = forks.RecordedRace(env, 0)
    source.commands = [command]
    source.packets = [forks.packet(obs, info)] * 2
    with pytest.raises(RuntimeError, match="prefix mismatch at 1"):
        forks.branch(source, 0, None, None, "presence")


def test_gate_requires_two_rivals_and_keeps_failure_cost(forks):
    def outcome(clean, cost=0):
        return {"clean_pass": clean, "contacts": cost, "status": "scored" if clean else "short"}

    rows = [
        {
            "seed": 81,
            "rival": rival,
            "slot": 0,
            "panels": ["first_setup"],
            "arms": {
                "visible": outcome(True),
                "presence": outcome(False),
                "masked": outcome(False),
            },
        }
        for rival in forks.RIVALS[:2]
    ]
    assert not forks.summarize(rows[:1], "first_setup")["gate"]
    assert forks.summarize(rows, "first_setup")["gate"]
    rows[1]["arms"]["visible"] = outcome(False, 3)
    stats = forks.summarize(rows, "first_setup")
    assert not stats["gate"]
    assert stats["all"]["n"] == 2
    assert stats["all"]["visible"]["short"] == 1
    assert stats["all"]["visible"]["contacts"] == 3
    with pytest.raises(ValueError, match="duplicate"):
        forks.summarize(rows * 2, "first_setup")
