"""Block-mixing and pre-action alignment checks without simulator or checkpoints."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def followup(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return import_module("dagger_followup")


class Episode:
    def __init__(self):
        self.starts = 0
        self.actions = []

    def reset(self, seed):
        self.starts += 1
        self.i = 0
        return self.obs()

    def obs(self):
        return np.full((2, 3, 3), self.starts * 10 + self.i, dtype=np.uint8), {
            "decision_id": self.i,
            "sim_time_ms": self.i * 32,
        }

    def teacher_state(self):
        assert self.i < 9
        return np.full(82, self.starts * 10 + self.i, dtype=np.float32)

    def step(self, choice):
        self.actions.append(int(choice[0]))
        self.i += 1
        frame, info = self.obs()
        if self.i == 9:
            info.update(outcome="stuck", sim_time_ms=self.i * 32 - 16)
        return frame, 0.0, self.i == 9, False, info


class Expert:
    def norm(self, state):
        return state

    def actor(self, state):
        return state[:, :13]  # Ties give greedy steering zero.

    def act(self, state, deterministic):
        assert not deterministic
        return (state.new_ones((1, 5)),)


def test_temporal_contract_and_budget(monkeypatch, followup):
    histories = []

    def policy(path):
        history = []
        histories.append(history)

        def act(frame):
            history.append(int(frame[0, 0, 0]))
            return np.full(5, 2)

        return act

    monkeypatch.setattr(followup, "student_policy", policy)
    monkeypatch.setattr(followup, "PREFIX", (4, 5))
    monkeypatch.setattr(followup, "TEACHER_BLOCK", 1)
    monkeypatch.setattr(followup, "STEPS", 15)
    env = Episode()
    (x, y, idx), rows = followup.collect(env, Expert(), None, block=2, seed=601)
    assert histories == [list(range(10, 19)), list(range(20, 26))]
    assert env.actions == [1, 1, 1, 1, 2, 2, 0, 2, 2, 1, 1, 1, 1, 2, 2]
    assert [r["outcome"] for r in rows] == ["stuck", "budget_cut"]
    assert [r["student_steps"] for r in rows] == [4, 2]
    assert [r["teacher_block_steps"] for r in rows] == [1, 0]
    targets = [14, 15, 16, 17, 18, 24, 25]
    assert y[:, 0].tolist() == targets
    assert x[idx][:, :, 0, 0, 0].tolist() == [list(range(t - 3, t + 1)) for t in targets]


@pytest.mark.parametrize("key", ["decision_id", "sim_time_ms"])
def test_misalignment_rejected_before_step(monkeypatch, followup, key):
    env = Episode()
    frame, info = env.reset(seed=1)
    info[key] += 1
    monkeypatch.setattr(env, "reset", lambda seed: (frame, info))
    monkeypatch.setattr(followup, "student_policy", lambda path: None)
    with pytest.raises(RuntimeError, match="misaligned"):
        followup.collect(env, Expert(), None, block=2, seed=601)
    assert not env.actions


def test_only_steering_gets_three_votes(followup):
    torch = followup.torch
    pred = torch.zeros(2, 13, requires_grad=True)
    target = torch.zeros_like(pred)
    target[:, 0] = 1
    ordinary = followup.distillation_loss(pred, target)
    weighted = followup.steering_loss(pred, target)
    torch.testing.assert_close(weighted, ordinary * (15 / 7))
    target[:, 0] = 0
    target[:, 4] = 1
    ordinary = followup.distillation_loss(pred, target)
    weighted = followup.steering_loss(pred, target)
    torch.testing.assert_close(weighted, ordinary * (5 / 7))
    weighted.backward()
    assert torch.isfinite(pred.grad).all()
