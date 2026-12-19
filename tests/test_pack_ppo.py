"""Exercise the shared learner independently of the JS race backend."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pack_ppo

    return pack_ppo


def observation(active):
    n = len(active)
    return {
        "state": np.zeros((n, 82), np.float32),
        "peers": np.ones((n, 7, 3), np.float32),
        "mask": np.ones((n, 7), bool),
        "active": active.copy(),
    }


def test_solo_parity_and_mask(pilot):
    torch = pilot.torch
    base = pilot.ppo.Policy()
    model = pilot.PackPolicy(base, (7, 3))
    obs = observation(np.ones(8, bool))
    state = torch.from_numpy(obs["state"])
    solo, _, values = base.act(state, deterministic=True)
    np.testing.assert_array_equal(model.greedy(obs), solo.numpy())
    logits, actual = model(model.encode(obs))
    assert torch.equal(logits, base.actor(base.norm(state))) and torch.equal(values, actual)
    obs["mask"][0] = False
    obs["peers"][0] = np.nan
    encoded = model.encode(obs)
    assert torch.isfinite(encoded).all() and encoded[0, 82:].count_nonzero() == 0
    assert encoded[1, 82:].count_nonzero() == 28
    model.blind = True
    assert model.encode(obs)[:, 82:].count_nonzero() == 0
    obs["active"][2] = False
    assert not model.greedy(obs)[2].any()


def test_gae_is_per_slot_and_stops_at_retirement(pilot):
    torch = pilot.torch
    # Slot 0 finishes immediately. Slot 1 times out on step two with final value 4.
    rewards = torch.tensor([[1.0, 2], [99.0, 3], [12.0, 20]])
    values = torch.zeros_like(rewards)
    active = torch.tensor([[True, True], [False, True], [True, True]])
    ended = torch.tensor([[True, False], [False, True], [False, False]])
    bootstrap = torch.tensor([[0.0, 0], [0.0, 4], [1.0, 0]])
    adv = pilot.advantages(rewards, values, bootstrap, active, ended)
    timeout = 3 + 4 * pilot.GAMMA
    assert adv[:, 0].tolist() == pytest.approx([1, 0, 12 + pilot.GAMMA])
    assert adv[:, 1].tolist() == pytest.approx(
        [2 + pilot.GAMMA * pilot.LAMBDA * timeout, timeout, 20]
    )


class Pack:
    def __init__(self, *, track, racers, collisions, slipstream):
        assert track == "village_R01" and racers == 8 and collisions and slipstream

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def reset(self, seed):
        self.step_count = 0
        self.active = np.ones(8, bool)
        return observation(self.active), {}

    def step(self, choice):
        assert choice.shape == (8, 5) and not choice[~self.active].any()
        self.step_count += 1
        self.active[0] = False
        if self.step_count == 3:
            self.active[:] = False
        finished = np.arange(8) == 0  # Remains set after retirement.
        info = {"finished": finished, "progress": np.arange(8), "contacts": self.step_count}
        reward = np.arange(8, dtype=np.float32)
        if self.step_count > 1:
            reward[0] = np.nan  # Retired padding must never enter a gradient.
        return observation(self.active), reward, finished, ~self.active & ~finished, info


@pytest.mark.parametrize("blind", [False, True])
def test_shared_update_and_reload(pilot, tmp_path, monkeypatch, blind):
    monkeypatch.setitem(sys.modules, "kartsim_gym.pack_env", SimpleNamespace(PackEnv=Pack))
    torch = pilot.torch
    base = pilot.ppo.Policy()
    init, out = tmp_path / "init.pt", tmp_path / "result"
    torch.save({"policy": base.state_dict()}, init)
    pilot.train(init, out, rollout=2, rounds=2, blind=blind, epochs=2)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["active_decisions"] == 30 and summary["world_steps"] == 4
    assert summary["training"][0]["samples_per_slot"] == [1] + [2] * 7
    assert summary["updates"] == 4 and summary["training_finishes"] == 2
    assert summary["contacts"] == 4 and summary["race_starts"] == 2
    assert all(np.isfinite(row["loss"]) and row["grad_norm"] > 0 for row in summary["training"])
    saved = torch.load(out / "last.pt", weights_only=True)
    restored = pilot.PackPolicy(pilot.ppo.Policy(), saved["peer_shape"], saved["blind"])
    restored.load_state_dict(saved["model"])
    assert restored.blind == blind and restored.adapter[-1].weight[:-1].count_nonzero() > 0
    for key, original in base.state_dict().items():
        assert torch.equal(restored.base.state_dict()[key], original)


def test_frozen_seats_rotate_and_do_not_contribute(pilot, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "kartsim_gym.pack_env", SimpleNamespace(PackEnv=Pack))
    init = tmp_path / "parent.pt"
    pilot.torch.save({"policy": pilot.ppo.Policy().state_dict()}, init)
    summary = pilot.train(init, tmp_path / "run", rounds=2, rollout=3, opponents=(init,))
    first, second = summary["training"]
    assert first["samples_per_slot"] == [0] + [3] * 7
    assert second["samples_per_slot"] == [1, 0] + [3] * 6
    assert summary["training_finishes"] == 1
    assert summary["active_decisions"] == 40
    with pytest.raises(ValueError, match="learner"):
        pilot.learner_mask(2, 2, 0)


def test_invalid_budget_rejected_before_loading(pilot, tmp_path):
    with pytest.raises(ValueError, match="racers"):
        pilot.train(tmp_path, tmp_path, racers=9)
