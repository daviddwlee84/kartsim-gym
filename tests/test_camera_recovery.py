"""Offline checks for paired Home training collection; no simulator or checkpoint needed."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def cr(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import camera_recovery

    return camera_recovery


class Toy:
    """Steering persists, so the opposite override changes exactly one live proposal."""

    episode = 0
    counter = 5
    length = 14
    outcome = "finished"
    glitch = None

    def reset(self, *, seed):
        assert seed == 2221
        self.episode += 1
        self.i, self.steer = 0, 2
        return self.packet()

    def packet(self):
        i = self.i
        frame = np.array([i, self.steer, int(self.glitch == (self.episode, i))], dtype=np.uint8)
        return frame, {
            "decision_id": i,
            "sim_time_ms": 32 * i,
            "progress": i,
            "race_time": 0.032 * i,
            "counter": self.counter if i >= 6 else 5,
        }

    def teacher_state(self):
        return np.array([self.i, self.steer], dtype=np.float32)

    def step(self, action):
        self.i += 1
        self.steer = int(action[0])
        frame, info = self.packet()
        done = self.i == self.length
        if done:
            info.update(outcome=self.outcome, finished=self.outcome == "finished")
        return frame, 0, done, False, info


@pytest.fixture
def paired(cr, tmp_path):
    def actor(x):
        logits = x.new_zeros(1, sum(cr.actions.HEADS))
        logits[0, int(x[0, 1])] = 1
        logits[0, 5] = x[0, 0] + 1
        return logits

    model = SimpleNamespace(norm=lambda x: x, actor=actor)
    env = Toy()
    clean = cr.race(env, model, tmp_path)

    def trial(side="left"):
        return cr.race(env, model, tmp_path, clean=clean, start=3, side=side)

    return env, trial


def test_disjoint_training_only(cr):
    assert cr.TRACK == "village_R01" and cr.WINDOW == 8
    assert cr.GRID == ((288, "left"), (288, "right"), (336, "left"), (336, "right"))
    assert all(abs(i - j) >= 8 for i, _ in cr.GRID for j in cr.EXCLUDED)
    with pytest.raises(ValueError, match="directory"):
        cr.run(Path("runs/unrelated"))


def test_reject_wrong_digest_before_deserialization(cr, tmp_path, monkeypatch):
    checkpoint = tmp_path / "wrong.pt"
    checkpoint.write_bytes(b"not a checkpoint")
    monkeypatch.setattr(cr.torch, "load", lambda *a, **kw: pytest.fail("unexpected load"))
    with pytest.raises(ValueError, match="digest"):
        cr.expert(checkpoint)


def test_collect_live_suffix_only(paired, tmp_path):
    env, trial = paired
    row = trial()
    assert env.episode == 4 and row["replay"] and row["matched_pre_actions"] == 4
    assert row["forced"] == 8 and row["changed"] == 1 and not row["no_op"]
    assert row["rescues"] == 0 and row["targets"] == row["continuation"] == 3
    tape = np.load(tmp_path / row["tape"], allow_pickle=False)
    np.testing.assert_array_equal(tape[:, 0], [2] * 3 + [1] * 11)
    assert (tape[:, 1] == 1).all()
    with np.load(tmp_path / row["file"], allow_pickle=False) as data:
        for key in ("decision_id", "camera_rgb", "state"):
            np.testing.assert_array_equal(data[key].reshape(3, -1)[:, 0], [11, 12, 13])
        np.testing.assert_array_equal(data["logits"][:, 5], [12, 13, 14])
        np.testing.assert_array_equal(data["actions"], tape[11:])


@pytest.mark.parametrize(
    ("side", "counter", "outcome", "length", "expected"),
    [
        ("right", 5, "finished", 14, 0),
        ("left", 6, "finished", 14, 1),
        ("left", None, "finished", 14, None),
        ("left", 5, "stuck", 14, 0),
        ("left", 5, "finished", 10, 0),
        ("left", 5, "finished", 11, 0),
    ],
)
def test_not_training_targets(paired, tmp_path, side, counter, outcome, length, expected):
    env, trial = paired
    env.counter, env.outcome, env.length = counter, outcome, length
    row = trial(side)
    assert row["rescues"] == expected and row["no_op"] == (side == "right")
    assert row["replay"] and not row["eligible"] and not row["targets"]
    assert not list(tmp_path.glob("*.npz"))


@pytest.mark.parametrize(
    ("glitch", "message"),
    [((3, 3), "clean prefix"), ((4, 12), "replay packet"), ((4, 14), "terminal replay")],
)
def test_mismatch_fails_closed(paired, tmp_path, glitch, message):
    env, trial = paired
    env.glitch = glitch
    with pytest.raises(ValueError, match=message):
        trial()
    assert not list(tmp_path.glob("*.npz"))


def test_invalid_counter(cr):
    for counts in ([0, 1, 0], [0, False], [0, -1]):
        with pytest.raises(ValueError, match="counter"):
            cr.rescue_count(counts)
