"""Offline checks for the paired R25 clean rehearsal experiment."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import camera_retention

    return camera_retention


def test_wrong_parent_fails_before_deserialization(study, monkeypatch, tmp_path):
    path = tmp_path / "wrong.pt"
    path.write_bytes(b"not M1")
    monkeypatch.setattr(study.pilot, "M1", path)
    monkeypatch.setattr(study.torch, "load", lambda *a, **kw: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="digest"):
        study.inputs()
    with pytest.raises(ValueError, match="directory"):
        study.run(tmp_path)


def test_clean_demo_rejects_wrong_action_and_horizon(study, monkeypatch, tmp_path):
    class Teacher:
        def norm(self, state):
            return state

        def actor(self, state):
            return study.torch.zeros((1, 13))

    class Env:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def reset(self, *, seed):
            return None, {"decision_id": 0, "sim_time_ms": 0, "counter": 0}

        def teacher_state(self):
            return np.zeros(82, dtype=np.float32)

        def step(self, action):
            return None, 0, True, False, {"counter": 0}

    monkeypatch.setattr(study.collection, "expert", lambda path: Teacher())
    monkeypatch.setattr(study.collection, "Camera", lambda *a, **kw: Env())
    monkeypatch.setattr(study.pilot, "DATA", tmp_path)
    tape = np.zeros((4, 5), dtype=np.int64)
    path = tmp_path / "clean.npy"
    for action, error in ((1, "disagrees"), (0, "terminal")):
        tape[0, 0] = action
        np.save(path, tape)
        expected = {
            "tape": path.name,
            "tape_sha256": study.file_sha256(path),
            "decisions": 4,
            "strict": True,
        }
        with pytest.raises(ValueError, match=error):
            study.clean_demo(None, None, expected, tmp_path)


def test_paired_draws_and_split(study):
    c = study.collection
    prior = (*c.EXCLUDED, *(i for i, _ in c.GRID), study.pilot.OFFSET)
    assert (study.OFFSET, study.WINDOW, study.HORIZON) == (216, 8, 9375)
    assert all(abs(study.OFFSET - offset) >= 8 for offset in prior)
    assert study.SEEDS == (2501, 2502)
    hashes = set()
    for seed in study.SEEDS:
        draws = study.paired_draws(seed, 8853, 3205)
        recovery, mixed = draws["recovery"], draws["mixed"]
        assert recovery.shape == mixed.shape == (32, 32)
        assert recovery.min() >= 0 and recovery.max() < 8853
        assert recovery[:, :16].equal(mixed[:, :16])
        assert mixed[:, 16:].min() >= 8853 and mixed[:, 16:].max() < 8853 + 3205
        assert mixed.equal(study.paired_draws(seed, 8853, 3205)["mixed"])
        hashes.add(study.array_sha256(recovery.numpy()))
    assert len(hashes) == 2


def test_clean_uses_complete_histories_and_all_five_labels(study):
    rgb = np.zeros((5, 27, 48, 3), dtype=np.uint8)
    logits = np.zeros((5, 13), dtype=np.float32)
    tape = np.zeros((5, 5), dtype=np.int64)
    assert study.clean_windows(rgb, logits, tape)[2].tolist() == [[0, 1, 2, 3], [1, 2, 3, 4]]
    for bad in (rgb[:-1], rgb.astype(np.float32)):
        with pytest.raises(ValueError, match="labels"):
            study.clean_windows(bad, logits, tape)
    for value in (1, np.nan):
        logits[-1, -1] = value
        with pytest.raises(ValueError, match="labels"):
            study.clean_windows(rgb, logits, tape)


class Camera:
    length = 13

    def reset(self, *, seed):
        assert seed == 999
        self.i, self.steer = 0, 2
        return self.packet()

    def packet(self):
        return np.array([self.steer], dtype=np.uint8), {
            "decision_id": self.i,
            "sim_time_ms": 32 * self.i,
            "counter": 5 + int(self.i >= 3),
            "progress": self.i,
            "race_time": self.i * 0.032,
        }

    def step(self, action):
        self.i += 1
        self.steer = int(action[0])
        assert action[1:].tolist() == [1, 0, 1, 0]
        frame, info = self.packet()
        done = self.i == self.length
        if done:
            info.update(outcome="stuck", finished=False, sim_time_ms=32 * self.i - 16)
        return frame, 0, done, False, info


def test_live_changes_no_op_and_partial(study, monkeypatch):
    monkeypatch.setattr(study, "OFFSET", 2)
    env = Camera()

    def act(frame):
        return np.array([int(frame[0]), 1, 0, 1, 0])

    clean, prefix, _ = study.drive(env, act, "clean")
    assert clean["rescues"] == 1 and not clean["no_op"]
    left, _, _ = study.drive(env, act, "left", (clean, prefix))
    assert left["changed"] == 1 and left["effective"]
    right, _, _ = study.drive(env, act, "right", (clean, prefix))
    assert right["no_op"] and not right["effective"]
    with pytest.raises(ValueError, match="no-op"):
        study.drive(env, act, "right", ({**clean, "rescues": 0}, prefix))
    with pytest.raises(ValueError, match="prefix"):
        study.drive(env, act, "left", (clean, prefix[:-1]))
    env.length = 5
    partial, _, _ = study.drive(env, act, "left", (clean, prefix))
    assert partial["forced"] == 3 and not partial["no_op"] and not partial["effective"]
    monkeypatch.setattr(study, "HORIZON", 4)
    with pytest.raises(ValueError, match="terminal"):
        study.drive(env, act, "clean")


def test_strict_retention_and_same_effective_gain(study):
    success = {"outcome": "finished", "replay": True, "rescues": 0, "effective": True}
    failure = dict(success, outcome="stuck", replay=None)
    panel = {
        name: {"clean": success.copy(), "left": failure.copy(), "right": failure.copy()}
        for name in ("m1", "recovery-2501", "mixed-2501", "recovery-2502", "mixed-2502")
    }
    panel["mixed-2501"]["left"] = success.copy()
    panel["mixed-2502"]["right"] = success.copy()
    assert not study.gate(panel)["passed"]
    panel["mixed-2502"]["left"] = success.copy()
    assert study.gate(panel) == {"retained": True, "gain_sides": ["left"], "passed": True}
    for key, value in (("rescues", None), ("rescues", 1), ("replay", False), ("effective", False)):
        panel["mixed-2502"]["left"][key] = value
        assert not study.gate(panel)["passed"]
        panel["mixed-2502"]["left"][key] = success[key]
    panel["recovery-2501"]["left"]["effective"] = False
    assert not study.gate(panel)["passed"]
    panel["recovery-2501"]["left"] = success.copy()
    assert not study.gate(panel)["passed"]
    panel["recovery-2501"]["left"] = failure.copy()
    panel["mixed-2501"]["clean"]["rescues"] = 1
    assert not study.gate(panel)["retained"] and not study.gate(panel)["passed"]
