"""State, causality and episode boundaries for the long-memory camera pilot."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from kartsim_gym.baselines.long_memory import (  # noqa: E402
    FRAME_SHAPE,
    LongMemoryStudent,
    MemoryPolicy,
)
from kartsim_gym.baselines.student import Student, greedy  # noqa: E402


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return LongMemoryStudent(Student("camera_rgb", 1))


def frames(n):
    return torch.randint(256, (n, *FRAME_SHAPE), dtype=torch.uint8)


@torch.no_grad()
def test_chunking_and_future_frames_do_not_change_predictions(model):
    race = frames(103)
    full, state = model(race)
    prefix, hidden = model(race[:96])
    suffix, final = model(race[96:], hidden)
    torch.testing.assert_close(torch.cat([prefix, suffix]), full)
    torch.testing.assert_close(final, state)
    race[96:] = 0
    torch.testing.assert_close(model(race)[0][:96], prefix)


@torch.no_grad()
def test_history_before_identical_96_frame_suffix_still_matters(model):
    race = torch.zeros(128, *FRAME_SHAPE, dtype=torch.uint8)
    before = model(race)[0][-1]
    race[:32] = 255
    after = model(race)[0][-1]
    assert not torch.allclose(before, after)


@torch.no_grad()
def test_online_carry_episode_reset_and_scrub(model):
    race = frames(8)
    expected, state = model(race)
    policy = MemoryPolicy(model)
    scrubbed = MemoryPolicy(model, scrub=True)
    for frame, action in zip(race, greedy(expected), strict=True):
        assert policy(frame.numpy()).tolist() == action.tolist()
        fresh = greedy(model(frame[None])[0])[0]
        assert scrubbed(frame.numpy()).tolist() == fresh.tolist()
        assert scrubbed.hidden is None
    torch.testing.assert_close(policy.hidden, state)
    policy.reset()
    assert policy.hidden is None
    policy(race[0].numpy())
    torch.testing.assert_close(policy.hidden, model(race[:1])[1])


def test_training_detaches_but_does_not_reset_until_next_race(monkeypatch, model):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import long_memory

    states = []

    def observe(module, args, output):
        states.append((args[1], output[1].detach()))

    model.gru.register_forward_hook(observe)
    races = [(model.encode(frames(n)), torch.randn(n, 13)) for n in (99, 97)]
    assert long_memory.train(model, races, epochs=2) == 8
    for i, (initial, _) in enumerate(states):
        if i % 2 == 0:
            assert initial is None
        else:
            assert not initial.requires_grad
            torch.testing.assert_close(initial, states[i - 1][1])
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.gru.weight_hh_l0.grad is not None


def test_rejects_temporal_backbone_and_non_camera_inputs(model):
    with pytest.raises(ValueError, match="single-frame"):
        LongMemoryStudent(Student("camera_rgb", 4))
    with pytest.raises(ValueError, match="uint8"):
        model(torch.randn(4, 82))
