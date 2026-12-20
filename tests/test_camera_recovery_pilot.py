"""Offline R25 checks; no assets, training or live simulator required."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import camera_recovery_pilot

    return camera_recovery_pilot


def test_fixed_split_and_complete_histories(pilot):
    from camera_recovery import EXCLUDED, GRID

    assert (pilot.SEEDS, pilot.OFFSET, pilot.WINDOW) == ((2501, 2502), 264, 8)
    assert all(abs(i - pilot.OFFSET) >= 8 for i in (*EXCLUDED, *(t for t, _ in GRID)))
    assert pilot.complete_windows([4, 2, 5]).tolist() == [
        [0, 1, 2, 3],
        [6, 7, 8, 9],
        [7, 8, 9, 10],
    ]


def test_wrong_digest_precedes_load(pilot, monkeypatch, tmp_path):
    path = tmp_path / "wrong.pt"
    path.write_bytes(b"not weights")
    monkeypatch.setattr(pilot, "M1", path)
    monkeypatch.setattr(pilot.torch, "load", lambda *a, **kw: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="digest"):
        pilot.run()
    with pytest.raises(ValueError, match="directory"):
        pilot.run(tmp_path)


def test_require_contiguous_release_and_live_labels(pilot):
    tape = np.zeros((16, 5), dtype=np.int64)
    row = {"start": 4, "decisions": 16, "targets": 4}
    data = {
        "camera_rgb": np.zeros((4, 27, 48, 3), dtype=np.uint8),
        "logits": np.zeros((4, 13), dtype=np.float32),
        "actions": tape[12:].copy(),
        "decision_id": np.arange(12, 16),
    }
    pilot.episode(data, tape, row)
    for key in ("decision_id", "actions", "logits"):
        invalid = data[key].copy()
        invalid.flat[-1] += 1
        with pytest.raises(ValueError, match="misaligned"):
            pilot.episode({**data, key: invalid}, tape, row)


class FakeCamera:
    length = 14

    def reset(self, *, seed):
        assert seed == 999
        self.i, self.steer = 0, 2
        return self.packet()

    def packet(self):
        return np.array([self.steer], dtype=np.uint8), {
            "decision_id": self.i,
            "sim_time_ms": 32 * self.i,
            "counter": 7 + int(self.i > 4),
            "progress": self.i,
            "race_time": self.i * 0.032,
        }

    def step(self, action):
        self.i += 1
        self.steer = int(action[0])
        assert action[1:].tolist() == [1, 1, 0, 0]
        frame, info = self.packet()
        done = self.i == self.length
        if done:
            info.update(outcome="stuck", finished=False)
        return frame, 0, done, False, info


def test_live_policy_not_clean_tape_and_incomplete_windows(pilot, monkeypatch):
    monkeypatch.setattr(pilot, "OFFSET", 3)
    env = FakeCamera()

    def act(frame):
        return np.array([int(frame[0]), 1, 1, 0, 0])

    clean, prefix, _ = pilot.drive(env, act, "clean")
    assert not clean["no_op"] and clean["rescues"] == 1
    left, _, _ = pilot.drive(env, act, "left", prefix)
    assert left["changed"] == 1 and left["effective"] and left["outcome"] == "stuck"
    right, _, _ = pilot.drive(env, act, "right", prefix)
    assert right["no_op"] and not right["effective"]
    env.length = 6
    partial, _, _ = pilot.drive(env, act, "left", prefix)
    assert partial["forced"] == 3 and not partial["no_op"] and not partial["effective"]
    with pytest.raises(ValueError, match="prefix"):
        pilot.drive(env, act, "left", prefix[:-1])


def test_gate_needs_common_effect_and_strict_clean(pilot):
    success = {"outcome": "finished", "rescues": 0, "replay": True, "effective": True}
    panel = {
        name: {side: success.copy() for side in ("clean", "left", "right")}
        for name in ("m1", "2501", "2502")
    }
    assert not pilot.gate(panel)
    panel["m1"]["left"].update(outcome="stuck", replay=None)
    assert pilot.gate(panel)
    for key, value in (("effective", False), ("rescues", 1), ("rescues", None), ("replay", False)):
        panel["2502"]["left"][key] = value
        assert not pilot.gate(panel)
        panel["2502"]["left"][key] = success[key]
    panel["2501"]["clean"].update(outcome="stuck", replay=None)
    assert not pilot.gate(panel)
