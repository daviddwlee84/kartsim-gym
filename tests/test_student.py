"""Simulator-free checks for action-logit distillation."""

from __future__ import annotations

import math
from io import BytesIO

import pytest

from kartsim_gym.actions import HEADS

torch = pytest.importorskip("torch")

from kartsim_gym.baselines.student import Student, distillation_loss, greedy  # noqa: E402


@pytest.mark.parametrize(
    "mode, shape",
    [("state", (82,)), ("sensor_rgb", (48, 48, 3)), ("camera_rgb", (27, 48, 3))],
)
def test_single_example_and_checkpoint(mode, shape):
    model = Student(mode)
    if mode == "state":
        x = torch.randn(1, 4, *shape)
    else:
        x = torch.randint(256, (1, 4, *shape), dtype=torch.uint8)
    logits = model(x)
    assert logits.shape == (1, sum(HEADS))
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    checkpoint = BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = Student(mode)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(restored(x), logits)


def test_state_history_preserves_normalised_features():
    model = Student("state", history=2)
    frames = torch.randn(3, 2, 82)
    expected = torch.cat([frames[:, 0], frames[:, 1]], dim=1)
    torch.testing.assert_close(model(frames), model.net(expected))
    with pytest.raises(ValueError):
        model(frames[:, :1])


def test_rgb_history_stacks_channels_and_scales_pixels():
    model = Student("camera_rgb", history=2)
    frames = torch.randint(256, (3, 2, 31, 52, 3), dtype=torch.uint8)
    expected = torch.cat([frames[:, 0], frames[:, 1]], dim=-1).movedim(-1, 1) / 255
    torch.testing.assert_close(model(frames), model.net(expected))
    with pytest.raises(ValueError):
        model(frames[:, :1])


def test_invalid_configuration():
    with pytest.raises(ValueError, match="mode"):
        Student("depth")
    with pytest.raises(ValueError, match="history"):
        Student("state", history=0)


def test_distillation_averages_forward_kl_over_heads_and_examples():
    student = torch.zeros(2, 13, dtype=torch.float64, requires_grad=True)
    teacher = torch.zeros_like(student)
    # Only two of the ten distributions differ from the uniform student.
    teacher[0, 0] = math.log(3)  # steering: (1/2, 1/6, 1/6, 1/6)
    teacher[1, -1] = math.log(3)  # exceed: (1/4, 3/4)
    teacher.requires_grad_()
    steering = 0.5 * math.log(2) + 0.5 * math.log(2 / 3)
    exceed = 0.25 * math.log(0.5) + 0.75 * math.log(1.5)
    loss = distillation_loss(student, teacher)
    assert loss.ndim == 0
    assert loss.item() == pytest.approx((steering + exceed) / 10)
    loss.backward()
    assert teacher.grad is None
    assert student.grad is not None
    assert student.grad[0, 0].item() == pytest.approx((0.25 - 0.5) / 10)
    assert student.grad[1, -1].item() == pytest.approx((0.5 - 0.75) / 10)


def test_distillation_rejects_unmatched_examples():
    with pytest.raises(ValueError):
        distillation_loss(torch.zeros(2, 13), torch.zeros(1, 13))


def test_greedy_uses_local_indices_and_first_choice_on_ties():
    logits = torch.zeros(2, 13)
    logits[0, [3, 5, 8, 9, 12]] = 1
    choices = greedy(logits)
    assert choices.dtype == torch.long
    assert choices.tolist() == [[3, 1, 1, 0, 1], [0, 0, 0, 0, 0]]
