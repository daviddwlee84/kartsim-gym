"""One clock for the entire grid; do not silently turn this into solo rollout slots."""

import os
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PEER_DIM, PackEnv, _command


@pytest.mark.parametrize("racers", [0, 9, 1.5, True])
def test_reject_bad_pack_size(racers):
    with pytest.raises(ValueError, match="racers"):
        PackEnv(racers=racers)


def test_pack_command():
    assert _command([[3, 2, 1, 1, 1], [0, 1, 0, 0, 0]], 2) == "95 3"
    for action in (np.ones((2, 5)), [[1, 2, 0, 0, 0]], [[4, 0, 0, 0, 0]] * 2):
        with pytest.raises(ValueError):
            _command(action, 2)


@pytest.mark.kartsim
@pytest.mark.parametrize("size", [2, 8])
def test_shared_grid(workspace, size):
    choices = np.tile([0, 1, 0, 0, 0], (size, 1))
    with PackEnv(workspace=workspace, racers=size, max_steps=32) as env:
        with pytest.raises(RuntimeError, match="reset"):
            env.step(choices)
        initial, info = env.reset(seed=1)
        np.testing.assert_array_equal(info["progress"], np.zeros(size))
        assert info["contacts"] == info["sim_time_ms"] == 0
        assert initial["state"].shape == (size, 82)
        assert initial["peers"].shape == (size, 7, PEER_DIM)
        assert initial["peers"].dtype == initial["state"].dtype == np.float32
        assert initial["mask"].dtype == initial["active"].dtype == np.bool_
        assert initial["active"].all()
        assert initial["mask"][:, : size - 1].all()
        assert not initial["mask"][:, size - 1 :].any()
        assert not initial["peers"][~initial["mask"]].any()
        distances = np.linalg.norm(initial["peers"][:, : size - 1, :3], axis=2)
        assert (distances > 0).all() and (np.diff(distances) >= -1e-6).all()
        assert np.allclose(initial["peers"][initial["mask"]][:, 3:6], 0, atol=1e-3)
        with pytest.raises(ValueError):
            env.step(choices[:-1])
        total = np.zeros(size)
        for i in range(32):
            obs, reward, term, trunc, info = env.step(choices)
            assert info["sim_time_ms"] == (i + 1) * 32
            assert not term.any() and (trunc == (i == 31)).all()
            assert (obs["active"] == (i < 31)).all()
            total += reward
        assert (info["progress"] > 0).all()
        np.testing.assert_allclose(total, info["progress"] * 0.05, atol=1e-5)
        with pytest.raises(RuntimeError, match="reset"):
            env.step(choices)
        replay, _ = env.reset(seed=1)
        for k, values in initial.items():
            np.testing.assert_array_equal(values, replay[k])
        # Only the last driver accelerates: all others must see it move.
        choices[:-1, 1] = 0
        for _ in range(8):
            obs, _, _, _, _ = env.step(choices)
        assert (np.linalg.norm(obs["peers"][:-1, :, 3:6], axis=2).max(axis=1) > 0.01).all()
    env.close()


@pytest.mark.kartsim
@pytest.mark.parametrize("interactions", [False, True])
def test_shared_policy_with_contacts(workspace, interactions):
    path = os.environ.get("KARTSIM_GYM_PARITY_CHECKPOINT")
    expected = "222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786"
    if not path or file_sha256(Path(path)) != expected:
        pytest.skip("needs the compact local home expert")
    torch = pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    actor = ppo.load(path)[0].eval().as_policy(deterministic=True)
    with PackEnv(
        workspace=workspace, racers=8, collisions=interactions, slipstream=interactions
    ) as env:
        obs, _ = env.reset(seed=1)
        retired = False
        while obs["active"].any():
            active = obs["active"]
            obs, reward, term, trunc, info = env.step(actor(obs["state"]))
            assert not reward[~active].any()
            assert not obs["mask"][term].any()
            assert np.array_equal(obs["active"], ~(term | trunc))
            if term.any() and obs["active"].any():
                retired = True
                assert (obs["mask"][obs["active"]].sum(1) == obs["active"].sum() - 1).all()
        assert retired and info["finished"].any()
        if interactions:
            assert info["contacts"] > 0 and info["kart_impacts"].sum() > 0
        else:
            assert info["contacts"] == 0 and not info["kart_impacts"].any()
            assert not info["slipstream_bursts"].any()
            assert info["race_ms"][0] == 102640
        print(info)
