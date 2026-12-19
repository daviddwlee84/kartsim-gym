"""Check temporal alignment and post-intervention feedback without a simulator."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kartsim_gym import KARTSIM_COMMIT, actions, observation
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import action_history

    return action_history


def test_strict_shift_padding_and_no_future_leakage(study):
    torch = study.torch
    executed = torch.zeros((7, 5), dtype=torch.long)
    executed[:, 0] = torch.arange(7) % 4
    past = study.past_actions(executed)
    assert past.shape == (7, 4, 13)
    assert not past[0].any() and not past[1, :-1].any()
    assert past[1, -1].nonzero().flatten().tolist() == [0, 4, 7, 9, 11]
    assert past[6, :, :4].argmax(-1).tolist() == [2, 3, 0, 1]
    executed[3:, 1:] = 1
    changed = study.past_actions(executed)
    assert torch.equal(past[:4], changed[:4])
    assert not torch.equal(past[4], changed[4])


def test_prepare_uses_executed_not_teacher_argmax_and_resets(study, tmp_path):
    shape = (27, 48, 3)
    rows = []
    for i in (1, 2):
        path = tmp_path / f"race-{i}.npz"
        state = np.full((2, OBS_DIM), np.nan, np.float32)
        state[:, observation.index("forward_speed")] = [-i, i]
        np.savez(
            path,
            state=state,
            camera_rgb=np.zeros((2, *shape), np.uint8),
            logits=np.zeros((2, 13), np.float32),
            actions=np.array([[i, 1, 0, 0, 0], [3, 0, 1, 1, 1]], np.int64),
        )
        rows.append(
            {"file": path.name, "split": "train", "decisions": 2, "sha256": file_sha256(path)}
        )
    base = study.Student("camera_rgb", 4).eval()
    samples = study.prepare(tmp_path, rows, "train", base, shape)
    assert not samples.past[::2].any()
    assert samples.past[1::2, -1, :4].argmax(-1).tolist() == [1, 2]
    assert samples.speed[1::2].tolist() == [[-1, -1, -1, 1], [-2, -2, -2, 2]]
    models = [study.ActionResidual(4, flag) for flag in (False, True)]
    for model in models:
        assert study.torch.equal(samples.predict(model, slice(None)), samples.camera)
    assert study.train(models, samples, epochs=2, seed=1) == 2
    assert all(p.grad is None for p in base.parameters())
    assert all(model.projection.weight.any() for model in models)


@pytest.mark.parametrize("use_actions", [True, False])
def test_rollout_remembers_forced_choices_not_proposals(study, monkeypatch, use_actions):
    shape = (27, 48, 3)
    executed = []

    class Camera:
        def __init__(self, track, width, height, auto_setup):
            assert (width, height, auto_setup) == (48, 27, False)
            self.workspace = SimpleNamespace(upstream=SimpleNamespace(commit=KARTSIM_COMMIT))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def reset(self, seed):
            assert seed == 999
            executed.clear()
            return np.zeros(shape, np.uint8), {}

        def forward_speed(self):
            return len(executed) - 2.0

        def step(self, choice):
            executed.append(choice.copy())
            info = {"outcome": "noProgress", "progress": 1.0, "finished": False}
            return np.full(shape, len(executed), np.uint8), 0, False, len(executed) == 113, info

    class Policy:
        def __call__(self, camera, speed, past):
            n = len(executed)
            idx = [max(0, i) for i in range(n - 3, n + 1)]
            assert camera[0, :, 0, 0, 0].tolist() == idx
            assert speed.tolist() == [[v - 2 for v in idx]]
            if use_actions:
                expected = study.torch.zeros(1, 4, 13)
                if n:
                    commands = study.torch.from_numpy(np.stack(executed[-4:]))
                    expected[0, -len(commands) :] = study.encode_actions(commands)
                assert study.torch.equal(past, expected)
            else:
                assert past is None
            logits = study.torch.zeros(1, sum(actions.HEADS))
            logits[0, 1] = 1.0  # Always propose left; forcing left is a no-op.
            return logits

    monkeypatch.setattr(study, "SpeedCameraEnv", Camera)
    model = Policy()
    model.use_actions = use_actions
    for steer in (2, 1, 0):
        result = study.rollout("test", lambda frames: frames, model, shape, steer)
        assert [a[0] for a in executed] == [1] * 100 + [steer or 1] * 8 + [1] * 5
        assert result["forced"] == (8 if steer else 0)
        assert result["changed"] == (8 if steer == 2 else 0)
        assert result["noop"] == (8 if steer == 1 else 0)
