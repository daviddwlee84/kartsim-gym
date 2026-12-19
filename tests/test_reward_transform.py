"""The experimental training callback must not change the unshaped simulator."""

import json

import numpy as np
import pytest


@pytest.fixture
def trainer():
    pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo

    return ppo


@pytest.mark.parametrize("value", [0, [1], [0, np.nan], [np.inf, 0]])
def test_invalid_transform(trainer, value):
    with pytest.raises(ValueError, match="finite value"):
        trainer._training_rewards(lambda *_: value, np.zeros(2), None, None, {}, None)


def test_protect_original_reward(trainer):
    raw = np.array([2.5, -3.0])

    def penalty(reward, *_):
        reward[1] -= 3
        return reward

    result = trainer._training_rewards(penalty, raw, None, None, {}, None)
    np.testing.assert_array_equal(raw, [2.5, -3])
    np.testing.assert_array_equal(result, [2.5, -6])


@pytest.mark.kartsim
def test_identity_matches_default(trainer, workspace, tmp_path):
    calls = []

    def identity(reward, terminated, truncated, info, next_obs):
        calls.append(len(reward))
        return reward

    states = []
    for name, transform in [("default", None), ("identity", identity)]:
        args = trainer.Args(
            out=tmp_path / name,
            chain="base",
            rounds=1,
            num_workers=1,
            envs_per_worker=2,
            rollout=8,
            epochs=1,
            minibatch=16,
            threads=1,
        )
        trainer.train(args, reward_transform=transform)
        meta = json.loads((args.out / "manifest.json").read_text())
        assert ("reward_transform" in meta) == (transform is not None)
        states.append(trainer.load(args.out / "last.pt")[1]["policy"])
    assert calls == [2] * 8
    assert states[0].keys() == states[1].keys()
    for key, value in states[0].items():
        assert trainer.torch.equal(value, states[1][key]), key
