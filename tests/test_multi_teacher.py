"""Test offline teacher targets without a simulator or checkpoints."""

from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import multi_teacher

    return multi_teacher


@pytest.mark.parametrize("weight", [0, 0.25, 0.5, 1])
def test_mixture_is_per_head_probability_pool(study, weight):
    torch = study.torch
    a = torch.arange(sum(actions.HEADS), dtype=torch.float32)[None]
    b = -3 * a
    mixed = study.mix_logits(a, b, weight).exp()
    for x, y, p in zip(*(t.split(actions.HEADS, -1) for t in (a, b, mixed)), strict=True):
        torch.testing.assert_close(p.sum(-1), torch.ones(1))
        torch.testing.assert_close(p, (1 - weight) * x.softmax(-1) + weight * y.softmax(-1))


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan")])
def test_invalid_weight(study, weight):
    a = study.torch.zeros(1, sum(actions.HEADS))
    with pytest.raises(ValueError, match="weight"):
        study.mix_logits(a, a, weight)


class FakeTeacher:
    def __init__(self, sign):
        self.sign = sign

    def norm(self, states):
        return self.sign * states

    def actor(self, states):
        return states[:, : sum(actions.HEADS)]


def test_relabel_checks_alignment_and_preserves_validation(study, tmp_path):
    states = np.zeros((2, OBS_DIM), dtype=np.float32)
    states[0, [1, 5]] = 3  # Two heads disagree, but only on the first decision.
    logits = states[:, : sum(actions.HEADS)].copy()
    frames = np.zeros((2, 27, 48, 3), dtype=np.uint8)
    work = tmp_path / "scratch"
    work.mkdir()
    rows = []
    for i, split in enumerate(("train", "validation")):
        path = tmp_path / f"demo-{i}.npz"
        np.savez(path, state=states, camera_rgb=frames + i, logits=logits)
        rows.append(
            {"file": path.name, "sha256": file_sha256(path), "split": split, "decisions": 2}
        )
    mixed, error, rates = study.relabel(tmp_path, rows, work, FakeTeacher(1), FakeTeacher(-1), 0.5)
    assert error == 0
    assert rates["train"]["fraction"] == 0.5
    assert rates["train"]["by_head"]["steer"] == rates["train"]["by_head"]["accel"] == 0.5
    assert rates["train"]["by_head"]["drift"] == 0
    for i, row in enumerate(mixed):
        with np.load(work / row["file"], allow_pickle=False) as race:
            np.testing.assert_array_equal(race["camera_rgb"], frames + i)
            assert np.array_equal(race["logits"], logits) == (row["split"] == "validation")
    with pytest.raises(ValueError, match="specialist logits"):
        study.relabel(tmp_path, rows, work, FakeTeacher(-1), FakeTeacher(1), 0.5)
