"""Pre-action alignment, mode isolation, split boundaries and deployment parity."""

from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import KartSimEnv
from kartsim_gym.camera_rgb import CameraRGBEnv, TeacherCameraEnv
from kartsim_gym.manifest import file_sha256


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import distill

    return distill


def test_history_never_crosses_reset_or_sees_future(pilot):
    assert pilot.windows([2, 3], 3).tolist() == [
        [0, 0, 0],
        [0, 0, 1],
        [2, 2, 2],
        [2, 2, 3],
        [2, 3, 4],
    ]
    with pytest.raises(ValueError):
        pilot.windows([2, 0], 4)


@pytest.mark.parametrize("mode", ["state", "sensor_rgb", "camera_rgb"])
def test_train_and_reload(tmp_path, pilot, mode):
    rows = []
    for index, split in enumerate(["train", "validation"]):
        path = tmp_path / f"{split}.npz"
        state = np.zeros((4, 82), np.float32)
        state[:, 0] = index + 1
        np.savez(
            path,
            state=state,
            camera_rgb=np.full((4, 27, 48, 3), index, np.uint8),
            logits=np.zeros((4, 13), np.float32),
        )
        rows.append(
            {"split": split, "file": path.name, "decisions": 4, "sha256": file_sha256(path)}
        )
    checkpoint = tmp_path / "student.pt"
    result = pilot.train(tmp_path, rows, mode, 4, 1, 3, 1, checkpoint)
    assert result["updates"] == 2 and result["sha256"] == file_sha256(checkpoint)
    assert result["majority"]["exact"] == 1.0
    saved = pilot.torch.load(checkpoint, weights_only=True)
    if mode == "state":
        assert saved["stats"][0][0].item() == 1
    else:
        assert saved["stats"] is None
    frames, _, _ = pilot.load_split(tmp_path, rows, "validation", mode, 4)
    pred = pilot.student_policy(checkpoint)(frames[0].numpy())
    assert pred.shape == (5,)
    rows[0]["sha256"] = "bad"
    with pytest.raises(ValueError, match="invalid dataset file"):
        pilot.load_split(tmp_path, rows, "train", mode, 4)


@pytest.mark.kartsim
def test_teacher_packet_matches_js_without_changing_image(workspace):
    with (
        TeacherCameraEnv(workspace=workspace, width=32, height=18) as capture,
        CameraRGBEnv(workspace=workspace, width=32, height=18) as plain,
        KartSimEnv(workspace=workspace, mode="eval") as state,
    ):
        assert not hasattr(plain, "teacher_state")
        with pytest.raises(RuntimeError):
            capture.teacher_state()
        first, _ = capture.reset(seed=71)
        np.testing.assert_array_equal(first, plain.reset(seed=71)[0])
        np.testing.assert_array_equal(capture.teacher_state(), state.reset(seed=71)[0])
        for decision, steer in enumerate([0, 1, 0, 2] * 4, 1):
            choice = [steer, 1, 0, 0, 0]
            frame, *rest = capture.step(choice)
            image, *expected = plain.step(choice)
            np.testing.assert_array_equal(frame, image)
            assert rest == expected and rest[-1]["decision_id"] == decision
            np.testing.assert_array_equal(capture.teacher_state(), state.step(choice)[0])
    with pytest.raises(RuntimeError):
        capture.teacher_state()
