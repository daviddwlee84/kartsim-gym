"""Matched training and independent closed-loop input checks without KartSim."""

import json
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
    import vision_ablation

    return vision_ablation


def dataset(folder, shape):
    rows = []
    for i, split in enumerate(("train", "train", "validation")):
        values = np.arange(3 * i, 3 * i + 3, dtype=np.uint8)
        frames = np.broadcast_to(values[:, None, None, None], (3, *shape))
        state = np.full((3, OBS_DIM), np.nan, dtype=np.float32)
        state[:, observation.index("forward_speed")] = values.astype(np.float32) - 2
        logits = np.zeros((3, sum(actions.HEADS)), dtype=np.float32)
        logits[:, 0] = values
        path = folder / f"race-{i}.npz"
        np.savez(path, camera_rgb=frames, logits=logits, state=state)
        rows.append(
            {"file": path.name, "split": split, "decisions": 3, "sha256": file_sha256(path)}
        )
    meta = {
        "schema": "aligned-teacher-v1",
        "pin": KARTSIM_COMMIT,
        "checkout": KARTSIM_COMMIT,
        "teacher_sha256": "1" * 64,
        "track": "test",
        "races": rows,
    }
    (folder / "dataset.json").write_text(json.dumps(meta))
    return rows


@pytest.mark.parametrize("shape", [(27, 48, 3), (54, 96, 3)])
def test_matched_training_and_validation(study, tmp_path, monkeypatch, shape):
    dataset(tmp_path, shape)
    monkeypatch.setattr(study, "BATCH", 4)
    batches = {v: [] for v in study.VARIANTS}
    forward = study.VisionVariant.forward

    def record(self, frames, speed=None):
        pixels = frames[:, :, 0, 0, 0].float()
        if self.variant == "speed":
            assert study.torch.equal(speed, pixels - 2)
        else:
            assert speed is None
        if self.training:
            batches[self.variant].append(pixels.tolist())
        else:
            assert pixels.tolist() == [[6, 6, 6, 6], [6, 6, 6, 7], [6, 6, 7, 8]]
        return forward(self, frames, speed)

    def rollout(track, model, saved_shape, steer):
        assert not model.training and saved_shape == shape
        return steer

    monkeypatch.setattr(study.VisionVariant, "forward", record)
    monkeypatch.setattr(study, "rollout", rollout)
    out = tmp_path / "out"
    study.compare(tmp_path, out, epochs=2, seed=7)
    report = json.loads((out / "summary.json").read_text())
    assert report["train_samples"] == 6 and report["validation_samples"] == 3
    assert batches["camera"] == batches["speed"] == batches["gru"]
    expected = [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 2], [3, 3, 3, 3], [3, 3, 3, 4], [3, 3, 4, 5]]
    for a, b in ((0, 1), (2, 3)):
        assert sorted(batches["camera"][a] + batches["camera"][b]) == expected
    for name in study.VARIANTS:
        result = report["results"][name]
        assert result["updates"] == 4
        assert result["sha256"] == file_sha256(out / f"{name}.pt")
        assert set(result["validation"]) == {"kl", "exact", "by_head"}
        assert result["races"] == {"none": 0, "left": 1, "right": 2}


def test_reject_duplicate_and_changed_races(study, tmp_path):
    rows = dataset(tmp_path, (27, 48, 3))
    path = tmp_path / "dataset.json"
    meta = json.loads(path.read_text())
    meta["races"][-1]["sha256"] = rows[0]["sha256"]
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="distinct"):
        study.compare(tmp_path, tmp_path / "out")
    with pytest.raises(ValueError, match="invalid dataset file"):
        study.load_split(tmp_path, meta["races"], "validation")


@pytest.mark.parametrize("variant", ["camera", "speed", "gru"])
def test_rollout_inputs_and_steering(study, monkeypatch, variant):
    shape = (54, 96, 3)
    races = []

    class Camera:
        def __init__(self, track, width, height, auto_setup):
            assert (height, width, auto_setup) == (*shape[:2], False)
            assert (type(self) is Hybrid) == (variant == "speed")
            self.workspace = SimpleNamespace(upstream=SimpleNamespace(commit=KARTSIM_COMMIT))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def reset(self, seed):
            assert seed == 999
            races.append([])
            return np.zeros(shape, np.uint8), {}

        def step(self, action):
            races[-1].append(int(action[0]))
            n = len(races[-1])
            info = {"outcome": "noProgress", "finished": False, "progress": 10.0}
            return np.full(shape, n, np.uint8), 0, False, n == 109, info

    class Hybrid(Camera):
        def forward_speed(self):
            return float(len(races[-1]) - 2)

    class Policy:
        history = 4
        variant: str

        def __call__(self, frames, speed=None):
            n = len(races[-1])
            window = [max(0, n - i) for i in (3, 2, 1, 0)]
            assert frames[0, :, 0, 0, 0].tolist() == window
            if variant == "speed":
                assert speed is not None
                assert speed.tolist() == [[v - 2 for v in window]]
            else:
                assert speed is None
            return study.torch.zeros(1, sum(actions.HEADS))

    monkeypatch.setattr(study, "CameraRGBEnv", Camera)
    monkeypatch.setattr(study, "SpeedCameraEnv", Hybrid)
    model = Policy()
    model.variant = variant
    for steer in (0, 1, 2):
        result = study.rollout("test", model, shape, steer)
        assert races[-1] == [0] * 100 + [steer] * 8 + [0]
        assert result["forced"] == result["changed"] == (8 if steer else 0)
        assert result["seconds"] is None
    assert len(races) == 3
