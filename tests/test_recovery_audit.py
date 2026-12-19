"""Matched handoff checks with synthetic packets, no workspace or checkpoints."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions, observation


@pytest.fixture
def audit(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery_audit

    return recovery_audit


def test_no_wall_and_late_failure(audit):
    rows = [audit.Decision(b"", b"", 1, False, 0, 0, 0)] * 140
    failure = {"outcome": "noProgress", "progress": 4}
    assert audit.candidates(rows, failure, True) == {108: ["late_stall"]}
    assert not audit.candidates(rows[:-1], failure, True)
    assert not audit.candidates(rows, {**failure, "progress": 4.01}, True)
    rows[108] = replace(rows[108], wall=True)
    assert audit.candidates(rows, failure, True) == {
        108: ["first_wall", "late_stall"],
        124: ["wall_plus_16"],
    }
    assert not audit.candidates(rows, {**failure, "outcome": "finished"}, False)
    assert audit.candidates(rows[:119], failure, True) == {108: ["first_wall"]}


@pytest.mark.parametrize(
    ("outcome", "success"),
    [
        ("truncated", None),
        (None, None),
        ("noProgress", False),
        ("stuck", False),
        ("finished", True),
    ],
)
def test_early_end(audit, outcome, success):
    packets = [
        {"sim_time_ms": 128, "progress": 500},
        {"sim_time_ms": 144, "progress": 501, "outcome": outcome},
    ]
    result = audit.window(packets, 0)
    assert result["success"] is success
    assert result["exposure_ms"] == 16
    assert result["steps"] == 1
    packets[-1]["progress"] = 600
    assert audit.window(packets, 0)["success"] is True


def test_window_boundary_and_pairs(audit):
    packets = [{"sim_time_ms": 32 * i, "progress": 500} for i in range(379)]
    packets[378]["progress"] = 601
    assert audit.window(packets, 2)["success"] is False
    packets[377]["progress"] = 600
    assert audit.window(packets, 2)["hit_100_ms"] == 12000
    assert audit.paired(False, True) == "save"
    assert audit.paired(True, False) == "harm"
    assert audit.paired(True, None) == audit.paired(None, True) == "censored"


class Camera:
    def reset(self, seed):
        assert seed == 999
        self.ids = []
        return self.packet()

    def packet(self):
        i = len(self.ids)
        return np.array([i], dtype=np.uint8), {
            "decision_id": i,
            "sim_time_ms": 32 * i,
            "progress": i,
        }

    def teacher_state(self):
        return np.full(len(observation.NAMES), len(self.ids), dtype=np.float32)

    def step(self, choice):
        self.ids.append(int(actions.encode(choice)))
        frame, info = self.packet()
        done = len(self.ids) == 110
        if done:
            info.update(outcome="noProgress", finished=False)
        return frame, 0, done, False, info


def student(frame):
    return np.array([2, 1, 0, 0, 0])


def test_handoff_is_pre_action_and_follows_forced_prefix(audit):
    env = Camera()
    rows, _, result = audit.drive(env, student, True)
    assert result["forced"] == result["changed"] == 8
    control = env.ids
    seen = []

    def expert(state):
        seen.append(state[0, 0])
        return np.zeros((1, 5), dtype=int)

    score, ids = audit.drive(env, student, True, reference=rows, cut=108, teacher=expert)
    assert seen == [108, 109]
    assert env.ids == control[:108] + ids
    assert ids[0] != control[108]
    assert score["steps"] == len(ids) == 2
    assert score["success"] is False


@pytest.mark.parametrize(
    ("i", "field"),
    [
        (107, "student_action"),
        (108, "frame_hash"),
        (108, "state_hash"),
        (108, "proposed"),
        (108, "progress"),
    ],
)
def test_prefix_mismatch_aborts_before_expert(audit, i, field):
    env = Camera()
    rows, _, _ = audit.drive(env, student, True)
    rows[i] = replace(rows[i], **{field: -1})
    with pytest.raises(RuntimeError, match=f"prefix mismatch at decision {i}"):
        audit.drive(env, student, True, reference=rows, cut=108, teacher=pytest.fail)


def test_reject_changed_control(audit, monkeypatch):
    monkeypatch.setattr(audit, "student_policy", lambda model: student)
    with pytest.raises(ValueError, match="control mismatch"):
        audit.probe(Camera(), None, pytest.fail, "none", {})
