"""Small, simulator-free tests for the camera student comparison."""

from __future__ import annotations

from io import BytesIO

import pytest

from kartsim_gym.protocol import OBS_DIM

torch = pytest.importorskip("torch")

from kartsim_gym.baselines.student import Student, distillation_loss  # noqa: E402
from kartsim_gym.baselines.vision_variants import VisionVariant  # noqa: E402


@pytest.mark.parametrize("variant", ["camera", "speed", "gru"])
@pytest.mark.parametrize("height, width", [(27, 48), (54, 96)])
def test_single_window_and_checkpoint(variant, height, width):
    model = VisionVariant(variant)
    frames = torch.randint(256, (1, 4, height, width, 3), dtype=torch.uint8)
    speed = torch.randn(1, 4) if variant == "speed" else None
    logits = model(frames, speed)
    assert logits.shape == (1, 13)
    assert torch.isfinite(logits).all()
    distillation_loss(logits, torch.randn_like(logits)).backward()
    assert all(p.grad is not None for p in model.parameters())

    checkpoint = BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = VisionVariant(variant)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(restored(frames, speed), logits)


def test_camera_loads_unmodified_student_weights():
    student = Student("camera_rgb", history=2)
    model = VisionVariant("camera", history=2)
    model.load_state_dict(student.state_dict())
    frames = torch.randint(256, (2, 2, 27, 48, 3), dtype=torch.uint8)
    torch.testing.assert_close(model(frames), student(frames), rtol=0, atol=0)


@pytest.mark.parametrize("history", [1, 4])
def test_hybrid_starts_from_same_seed_camera_projection(history):
    torch.manual_seed(42)
    camera = VisionVariant("camera", history)
    torch.manual_seed(42)
    hybrid = VisionVariant("speed", history)
    projection = camera.net[-1]
    assert torch.equal(hybrid.head.weight[:, :-history], projection.weight)
    assert torch.equal(hybrid.head.bias, projection.bias)
    assert torch.count_nonzero(hybrid.head.weight[:, -history:]) == 0

    frames = torch.randint(256, (2, history, 27, 48, 3), dtype=torch.uint8)
    speed = torch.linspace(-1, 1, 2 * history).reshape(2, history)
    torch.testing.assert_close(hybrid(frames, speed), camera(frames))


def test_hybrid_loads_legacy_linear_head():
    encoder = Student("camera_rgb", history=2).net[:-1]
    legacy = torch.nn.ModuleDict({"net": encoder, "head": torch.nn.Linear(64 + 2, 13)})
    model = VisionVariant("speed", history=2)
    model.load_state_dict(legacy.state_dict())
    assert torch.equal(model.head.weight, legacy["head"].weight)
    assert torch.equal(model.head.bias, legacy["head"].bias)


def test_hybrid_learns_signed_speed_from_zero():
    model = VisionVariant("speed", history=2)
    frames = torch.zeros(1, 2, 27, 48, 3, dtype=torch.uint8)
    speed = torch.tensor([[0.25, -0.5]])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    logits = model(frames, speed)
    torch.testing.assert_close(logits, model(frames, -speed))
    teacher = logits.detach().clone()
    teacher[:, 0] += 1
    distillation_loss(logits, teacher).backward()
    grad = model.head.weight.grad
    assert grad is not None
    assert (grad[:, -2:].abs().sum(dim=0) > 0).all()
    optimizer.step()
    assert not torch.allclose(model(frames, speed), model(frames, -speed))


def test_hybrid_rejects_extra_state():
    model = VisionVariant("speed", history=2)
    frames = torch.zeros(1, 2, 27, 48, 3, dtype=torch.uint8)
    speed = torch.tensor([[0.25, -0.5]])
    for invalid in (
        None,
        speed[0],
        speed[:, :1],
        speed.expand(2, 2),
        speed.unsqueeze(-1),
        torch.zeros(1, 2, OBS_DIM),
        speed.long(),
    ):
        with pytest.raises(ValueError, match="speed"):
            model(frames, invalid)


@pytest.mark.parametrize("variant", ["camera", "gru"])
def test_camera_only_models_reject_speed(variant):
    with pytest.raises(ValueError, match="speed"):
        VisionVariant(variant)(torch.zeros(1, 4, 27, 48, 3, dtype=torch.uint8), torch.zeros(1, 4))


def test_gru_uses_ordered_history_but_not_other_windows():
    model = VisionVariant("gru")
    frames = torch.randint(256, (2, 4, 27, 48, 3), dtype=torch.uint8)
    together = model(frames)
    assert together.shape == (2, 13)
    # Keep the current frame fixed, permuting only earlier frames.
    assert not torch.allclose(together, model(frames[:, [2, 1, 0, 3]]))
    torch.testing.assert_close(model(frames), together)
    for i in range(2):
        torch.testing.assert_close(model(frames[i : i + 1]), together[i : i + 1])


@pytest.mark.parametrize("variant", ["camera", "speed", "gru"])
def test_invalid_windows(variant):
    with pytest.raises(ValueError, match="history"):
        VisionVariant(variant, history=0)
    model = VisionVariant(variant)
    frames = torch.zeros(1, 4, 27, 48, 3, dtype=torch.uint8)
    for invalid in (frames.float(), frames[:, :3], frames[..., :1], frames[..., 0]):
        speed = torch.zeros(invalid.shape[:2]) if variant == "speed" else None
        with pytest.raises(ValueError, match="uint8"):
            model(invalid, speed)


def test_unknown_variant():
    with pytest.raises(ValueError, match="variant"):
        VisionVariant("state")
