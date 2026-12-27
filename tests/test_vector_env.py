"""VectorEnv semantics against a fake env server (no KartSim needed)."""

from __future__ import annotations

from contextlib import closing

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


@pytest.mark.parametrize(
    "change,expected_adv,expected_ret",
    [
        ("base", [[1.5, 0.25], [2, -3], [-6, -15]], [[2.5, 2.25], [4, 1], [4, 5]]),
        ("reset_a", [[1.5, 0.25], [2, -3], [-10, -15]], [[2.5, 2.25], [4, 1], [4, 5]]),
        ("reset_b", [[1.5, 0.25], [2, -3], [-6, -19]], [[2.5, 2.25], [4, 1], [4, 5]]),
        ("last_reset", [[1.5, 0.25], [2, -3], [-6, -15]], [[2.5, 2.25], [4, 1], [4, 5]]),
        ("cut_final", [[2, 0.25], [4, -3], [-6, -15]], [[3, 2.25], [6, 1], [4, 5]]),
        ("term_final", [[1.5, 0.25], [2, -3], [-6, -15]], [[2.5, 2.25], [4, 1], [4, 5]]),
        ("last_final", [[1.5, 0.25], [2, -3], [-6, -13]], [[2.5, 2.25], [4, 1], [4, 7]]),
        ("no_cut", [[0.75, 0.25], [-1, -3], [-6, -19]], [[1.75, 2.25], [1, 1], [4, 1]]),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_ppo_autoreset_targets(monkeypatch, change, expected_adv, expected_ret):
    """Hand-computed targets before minibatch advantage normalization."""
    torch = pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo

    def observations(values):
        obs = np.zeros((2, protocol.OBS_DIM), np.float32)
        obs[:, 0] = values
        return obs

    cut = 1 if change == "no_cut" else 2
    # Each row: done codes, next observations (reset if done), final observations.
    transitions = iter(
        [
            ((0, 0), (2, 4), (0, 0)),
            (
                (cut, 1),
                (14 if change == "reset_a" else 10, 24 if change == "reset_b" else 20),
                (10 if change == "cut_final" else 6, 16 if change == "term_final" else 12),
            ),
            (
                (0, cut),
                (6, 34 if change == "last_reset" else 30),
                (0, 12 if change == "last_final" else 8),
            ),
        ]
    )

    class ScriptedProcess(FakeProcess):
        def reset(self):
            return observations((1, 2))

        def step_wait(self):
            codes, following, final = next(transitions)
            done = np.array(codes, dtype=np.int8)
            self.t += 1
            steps = self.t.astype(np.int32)
            self.t[done != 0] = 0
            return protocol.StepBlock(
                obs=observations(following),
                final_obs=observations(final),
                reward=np.ones(2, np.float32),
                done=done,
                outcome=np.array([0, 1, 5], np.int8)[done],
                progress=np.zeros(2, np.float32),
                steps=steps,
                race_ms=(steps * 32).astype(np.float32),
            )

    class FirstColumn:
        @staticmethod
        @torch.no_grad()
        def value(obs):
            return obs[:, 0]

    monkeypatch.setattr(vector_env, "KRL1Process", ScriptedProcess)
    args = ppo.Args(gamma=0.5, lam=0.5)
    # Keep unit rewards exactly 1 after scaling and conversion to float32.
    state = {"ret_count": 10**9, "ret_var": 1.0}
    acc = np.zeros(2, np.float64)
    rewards, dones, values = (torch.empty(3, 2) for _ in range(3))
    scripted = KartSimVectorEnv("t", num_workers=1, envs_per_worker=2, workspace=object())  # type: ignore[arg-type]
    with closing(scripted) as env:
        obs = torch.from_numpy(env.reset(seed=0)[0])
        for t in range(3):
            values[t] = FirstColumn.value(obs)
            following, reward, term, trunc, info = env.step(np.zeros((2, 5), np.int64))
            rewards[t], done, acc = ppo._rollout_reward(
                FirstColumn, args, state, acc, reward, term, trunc, info
            )
            acc[done] = 0
            dones[t] = torch.from_numpy(done.astype(np.float32))
            obs = torch.from_numpy(following)
    adv, ret = ppo._rollout_targets(FirstColumn, args, obs, rewards, dones, values)
    torch.testing.assert_close(adv, torch.tensor(expected_adv, dtype=torch.float32), rtol=0, atol=0)
    torch.testing.assert_close(ret, torch.tensor(expected_ret, dtype=torch.float32), rtol=0, atol=0)
