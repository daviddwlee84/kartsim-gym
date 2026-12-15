"""VectorEnv semantics against a fake env server (no KartSim needed)."""

from __future__ import annotations

import numpy as np
import pytest

from kartsim_gym import protocol, vector_env
from kartsim_gym.vector_env import KartSimVectorEnv


class FakeProcess:
    """Each race ends after ``3 + race index`` steps; obs[0] counts steps."""

    def __init__(self, workspace, track, num_envs, seed, config, **_):
        self.num_envs, self.seed, self.engine, self.laps, self.lap_length = (
            num_envs,
            seed,
            "js",
            2,
            100.0,
        )
        self.t = np.zeros(num_envs)
        self.sent: list[np.ndarray] = []

    def reset(self):
        self.t[:] = 0
        return np.zeros((self.num_envs, protocol.OBS_DIM), np.float32)

    def step_async(self, actions):
        self.sent.append(np.array(actions))

    def step_wait(self):
        self.t += 1
        limit = 3 + np.arange(self.num_envs)
        ended = self.t >= limit
        final = np.zeros((self.num_envs, protocol.OBS_DIM), np.float32)
        final[:, 0] = self.t
        done = np.where(ended, np.where(np.arange(self.num_envs) % 2 == 0, 1, 2), 0)
        self.t[ended] = 0
        obs = np.zeros_like(final)
        obs[:, 0] = self.t
        return protocol.StepBlock(
            obs=obs,
            final_obs=final,
            reward=np.ones(self.num_envs, np.float32),
            done=done.astype(np.int8),
            outcome=np.where(done == 1, 1, np.where(done == 2, 5, 0)).astype(np.int8),
            progress=np.full(self.num_envs, 50, np.float32),
            steps=self.t.astype(np.int32),
            race_ms=np.full(self.num_envs, 1234.0, np.float32),
        )

    def telemetry(self):
        return {}

    def close(self):
        pass


@pytest.fixture
def env(monkeypatch) -> KartSimVectorEnv:
    monkeypatch.setattr(vector_env, "KRL1Process", FakeProcess)
    return KartSimVectorEnv("t", num_workers=2, envs_per_worker=2, workspace=object())  # type: ignore[arg-type]


def test_shapes_and_seeds(env: KartSimVectorEnv) -> None:
    obs, info = env.reset(seed=5)
    assert obs.shape == (4, protocol.OBS_DIM) and info == {}
    assert [w.seed for w in env.workers] == [500, 501]
    assert env.action_space.shape == (4, 5)


def test_same_step_autoreset(env: KartSimVectorEnv) -> None:
    env.reset(seed=0)
    for _ in range(3):
        obs, _, terminated, truncated, info = env.step(np.zeros((4, 5), np.int64))
    # race 0 (worker 0) ended at step 3: terminated; its final obs is in infos
    assert terminated.tolist() == [True, False, True, False]
    assert not truncated.any()
    assert info["_final_obs"].tolist() == [True, False, True, False]
    assert info["final_obs"][0, 0] == 3 and obs[0, 0] == 0
    assert info["episode"]["r"][0] == 3 and info["episode"]["l"][0] == 3
    assert bool(info["episode"]["finished"][0])
    obs, _, terminated, truncated, info = env.step(np.zeros((4, 5), np.int64))
    assert truncated.tolist() == [False, True, False, True]
    assert info["episode"]["outcome"][1] == "truncated"


def test_actions_are_encoded_per_worker(env: KartSimVectorEnv) -> None:
    env.reset()
    env.step(np.array([[0, 1, 0, 0, 0]] * 4))
    assert env.workers[0].sent[-1].tolist() == [3, 3]


def test_discrete_mode(monkeypatch) -> None:
    monkeypatch.setattr(vector_env, "KRL1Process", FakeProcess)
    env = KartSimVectorEnv("t", envs_per_worker=3, action_mode="discrete", workspace=object())  # type: ignore[arg-type]
    env.reset()
    env.step(np.array([1, 2, 95]))
    assert env.workers[0].sent[-1].tolist() == [1, 2, 95]
    with pytest.raises(ValueError):
        env.step(np.array([1, 2, 96]))


def test_step_before_reset(env: KartSimVectorEnv) -> None:
    with pytest.raises(RuntimeError):
        env.step(np.zeros((4, 5), np.int64))
