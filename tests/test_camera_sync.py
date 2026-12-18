"""The diagnostic side channel must reject stale, skipped and invalid packets."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def sync(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import camera_sync

    return camera_sync


def test_camera_timing(sync):
    pose = {
        "episode": 1,
        "tickMs": 16,
        "nowMs": 1032,
        "position": [1, 2, 3],
        "forward": [0, 0, 1],
        "right": [1, 0, 0],
    }
    obs = np.zeros(82, dtype=np.float32)
    state = {"pose": pose, "steps": 1, "obs": obs.tolist(), "done": False}
    assert sync.validate(state, obs, 1, 1, 1000, False) == 1032
    for episode, step in [(2, 1), (1, 2)]:
        with pytest.raises(ValueError, match="stale"):
            sync.validate(state, obs, episode, step, 1000, False)
    with pytest.raises(ValueError, match="clock"):
        sync.validate(state, obs, 1, 1, 1016, False)
    with pytest.raises(ValueError, match="mismatch"):
        sync.validate(state, obs + 1, 1, 1, 1000, False)
    state["done"] = True
    assert sync.validate(state, obs, 1, 1, 1016, True) == 1032
    pose["position"][0] = np.nan
    with pytest.raises(ValueError, match="pose"):
        sync.validate(state, obs, 1, 1, 1016, True)


@pytest.mark.kartsim
def test_camera_two_resets(sync, workspace, capsys):
    sync.check()
    assert capsys.readouterr().out.count('"terminal": true') == 2
