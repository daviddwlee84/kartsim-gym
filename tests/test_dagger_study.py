"""Validate DAgger timing and matched budgets without starting the simulator."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import dagger_study

    return dagger_study


class TwoStep:
    def __init__(self):
        self.actions = []

    def obs(self):
        return np.full((2, 3, 3), self.i, np.uint8), {
            "decision_id": self.i,
            "sim_time_ms": 32 * self.i,
            "outcome": "noProgress",
        }

    def reset(self, seed):
        self.i = 0
        return self.obs()

    def teacher_state(self):
        return np.full(82, 10 + self.i, np.float32)

    def step(self, action):
        self.actions.append(int(action[0]))
        self.i += 1
        frame, info = self.obs()
        return frame, 0.0, self.i == 2, False, info


class Teacher:
    def actor(self, state):
        return state[:, :13]

    def norm(self, state):
        return state

    def act(self, state, deterministic):
        assert not deterministic
        return (state.new_ones((1, 5)),)


@pytest.mark.parametrize("beta", [1.0, 0.5, 0.0])
def test_preaction_labels_and_exact_budget(monkeypatch, study, tmp_path, beta):
    starts = []

    def student(path):
        frames = []
        starts.append(frames)

        def act(frame):
            frames.append(int(frame[0, 0, 0]))
            return np.zeros(5, dtype=int)

        return act

    monkeypatch.setattr(study, "student_policy", student)
    env = TwoStep()
    rows = study.gather(env, Teacher(), None, tmp_path, "case", beta=beta, budget=5, seed=7)
    assert [r["decisions"] for r in rows] == [2, 2, 1]
    assert [r["outcome"] for r in rows] == ["noProgress", "noProgress", "budget_cut"]
    assert starts == ([] if beta == 1 else [[0, 1], [0, 1], [0]])
    assert sum(r["student_steps"] for r in rows) == env.actions.count(0)
    assert env.actions == (np.random.default_rng(7).random(5) < beta).astype(int).tolist()
    for row in rows:
        with np.load(tmp_path / row["file"], allow_pickle=False) as example:
            assert set(example.files) == {"camera_rgb", "logits"}
            x = example["camera_rgb"][:, 0, 0, 0]
            np.testing.assert_array_equal(x, np.arange(row["decisions"]))
            np.testing.assert_array_equal(example["logits"][:, 0], x + 10)


@pytest.mark.parametrize("seed", [71, 72, 73])
def test_no_validation_overlap(study, tmp_path, seed):
    (tmp_path / "dataset.json").write_text('{"races":[{"split":"validation","seed":74}]}')
    with pytest.raises(ValueError, match="overlaps validation"):
        study.study(tmp_path, tmp_path, tmp_path / "out", tmp_path / "work", seed=seed)
    assert not (tmp_path / "work").exists()


def test_reject_missing_cuda_before_collection(study, monkeypatch, tmp_path):
    monkeypatch.setattr(study.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no GPU"):
        study.study(tmp_path, tmp_path, tmp_path / "out", tmp_path / "work", device="cuda")
    assert not list(tmp_path.iterdir())
