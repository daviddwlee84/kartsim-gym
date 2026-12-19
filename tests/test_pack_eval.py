"""Checks for matched opponent masking and checkpoint provenance."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def runner(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pack_eval

    return pack_eval


def test_requires_frozen_parent(runner, tmp_path):
    torch = runner.torch
    model = runner.PackPolicy(runner.ppo.Policy(), (7, 8))
    path = tmp_path / "policy.pt"
    torch.save(
        {
            "schema": "pack-ppo-v1",
            "pin": runner.KARTSIM_COMMIT,
            "parent_sha256": "abc",
            "peer_shape": (7, 8),
            "blind": False,
            "model": model.state_dict(),
        },
        path,
    )
    with pytest.raises(ValueError, match="incompatible"):
        runner.load_adapter(path, model.base, "wrong", (7, 8))
    with pytest.raises(ValueError, match="base weights"):
        runner.load_adapter(path, runner.ppo.Policy(), "abc", (7, 8))
    assert not runner.load_adapter(path, model.base, "abc", (7, 8)).training


@pytest.mark.parametrize("mode,choice", [("masked", 0), ("visible", 1)])
def test_count_visibility_not_wins(runner, mode, choice):
    class Driver:
        def greedy(self, obs):
            return np.full((1, 5), int(obs["mask"].any()))

    class World:
        def reset(self, seed):
            self.obs = {
                "state": np.zeros((2, 82)),
                "active": np.ones(2, dtype=bool),
                "mask": np.ones((2, 1), dtype=bool),
            }
            self.step_index = 0
            return self.obs, {"route_m": [0, 0]}

        def step(self, actions):
            assert np.all(actions[1] == choice) if self.step_index == 0 else not actions[1].any()
            self.obs["active"][1 - self.step_index] = False
            self.step_index += 1
            return (
                self.obs,
                None,
                None,
                None,
                {
                    "race_ms": [64, 0],
                    "finished": [True, False],
                    "contacts": 1,
                    "slipstream_bursts": [0, 0],
                    "progress": [100, 22],
                },
            )

    result = runner.play(World(), Driver(), lambda x: np.zeros((2, 5), int), 1, mode)
    assert result["winner"] == "rival" and result["ms"]["driver"] is None
    assert result["visible_decisions"] == result["mask_changes"] == 1


def test_sustained_changes_exclude_brief_crossings(runner):
    gaps = [-5] * 16 + [6] * 15 + [4] + [7] * 16 + [0] * 6 + [-6] * 16
    assert runner.lead_changes(gaps) == {"gained": 1, "lost": 1}
    assert runner.lead_changes([8] * 20 + [-7] * 15) == {"gained": 0, "lost": 0}
