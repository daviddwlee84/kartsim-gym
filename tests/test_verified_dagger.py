"""Exercise the paired recovery pilot without a simulator or checkpoint."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import verified_dagger

    return verified_dagger


class Race:
    def __init__(self, pilot, gain=50, drift=False):
        self.pilot = pilot
        self.gain = gain
        self.drift = drift
        self.resets = 0

    def obs(self):
        return np.array([self.i + int(self.drift and self.resets == 2)]), {
            "decision_id": self.i,
            "sim_time_ms": 32 * self.i,
            "progress": self.progress,
        }

    def reset(self, seed):
        self.resets += 1
        self.i = self.progress = 0
        return self.obs()

    def teacher_state(self):
        state = np.zeros(82, np.float32)
        state[self.pilot.SPEED] = float(self.i < 115)
        state[-1] = self.i
        return state

    def step(self, choice):
        if 80 <= self.i < 88:
            assert choice[0] == 1
        if self.i >= 115 and choice[0] == 2:
            self.progress += self.gain
        self.i += 1
        frame, info = self.obs()
        return frame, 0, False, False, info


class Teacher:
    def norm(self, state):
        return state

    def actor(self, state):
        logits = state.new_zeros((1, 13))
        logits[:, 2] = state[:, -1]
        return logits


def student(frame):
    return np.zeros(5, dtype=int)


def test_branch_history_and_pre_action_labels(pilot):
    row, normal, verified = pilot.collect(Race(pilot), Teacher(), student, 80, 1, 7)
    assert row["verified"] and row["teacher_ms"] == 64 and row["changed"] == 8
    assert row["student_steps"] == 375 and row["student_gain_m"] == 0
    assert 115 not in normal[1][:, 2]
    x, y, idx = pilot.combine([normal, verified])
    assert x[idx[0]].flatten().tolist() == [108, 109, 110, 111]
    assert x[idx[-2]].flatten().tolist() == [112, 113, 114, 115]
    assert x[idx[-1]].flatten().tolist() == [113, 114, 115, 116]
    assert x[idx[:, -1]].flatten().tolist() == y[:, 2].tolist()


def test_failed_verification_keeps_only_student(pilot):
    row, normal, verified = pilot.collect(Race(pilot, gain=0), Teacher(), student, 80, 1, 7)
    assert not row["verified"] and row["teacher_ms"] == 12000
    assert verified is None and 115 in normal[1][:, 2]
    assert pilot.endpoint({"finished": True, "progress": 6}, 5)


def test_replay_must_reconstruct_the_branch(pilot):
    with pytest.raises(RuntimeError, match="diverged"):
        pilot.collect(Race(pilot, drift=True), Teacher(), student, 80, 1, 7)


def test_no_op_not_collected(pilot):
    def unchanged(frame):
        return np.ones(5, dtype=int)

    row, normal, verified = pilot.collect(Race(pilot), Teacher(), unchanged, 80, 1, 7)
    assert row["forced"] == 8 and row["changed"] == 0
    assert normal is verified is None


def test_strict_requires_failed_control(pilot):
    def capable(frame):
        choice = student(frame)
        if frame[0] >= 115:
            choice[0] = 2
        return choice

    baseline, _, positive = pilot.collect(Race(pilot), Teacher(), capable, 80, 1, 7)
    assert baseline["verified"] and positive is not None
    row, normal, positive = pilot.collect(Race(pilot), Teacher(), capable, 80, 1, 7, strict=True)
    assert row["branch"] == 200 and row["status"] == "both"
    assert not row["verified"] and positive is None and 200 in normal[1][:, 2]


@pytest.mark.parametrize("outcome", ["truncated", "stuck", None])
def test_strict_control_follow_up(pilot, outcome):
    class ShortRace(Race):
        def step(self, choice):
            frame, reward, term, trunc, info = super().step(choice)
            if self.resets == 1 and self.i == 205 and outcome:
                info["outcome"] = outcome
                term, trunc = outcome == "stuck", outcome == "truncated"
            return frame, reward, term, trunc, info

    row, normal, positive = pilot.collect(
        ShortRace(pilot), Teacher(), student, 80, 1, 7, strict=True
    )
    assert row["teacher_ms"] == 64
    if outcome == "truncated":
        assert row["status"] == "censored" and positive is None
        assert row["control"]["success"] is None
    else:
        assert row["status"] == "save" and positive is not None
        assert row["control"]["exposure_ms"] == (160 if outcome else 12000)
        assert 200 not in normal[1][:, 2]


def test_strict_panel_and_history_exclusions(pilot):
    assert len(set(pilot.STRICT_CASES)) == 12
    assert all(t + 8 <= 100 or t >= 108 for t, _ in pilot.STRICT_CASES)
    with pytest.raises(ValueError, match="overlaps"):
        pilot.collect(Race(pilot), Teacher(), student, 99, 1, 7, strict=True)
    case = pilot.collect(Race(pilot), Teacher(), student, 80, 1, 7, strict=True)
    duplicate = pilot.collect(Race(pilot), Teacher(), student, 80, 1, 8, strict=True)
    x, _, idx = case[1]
    fresh, saves = pilot.strict_pool([case, duplicate], set(pilot.history_keys(x, idx[:1])))
    assert duplicate[0]["duplicate_of_seed"] == 7
    assert len(fresh) == len(saves) == 1
    assert fresh[0][1][0, 2] == 112  # Clean overlap removed.
    assert 201 not in fresh[0][1][:, 2]  # Identical recovery history takes priority.


def test_strict_skip_unchanged_or_incomplete_steering(pilot):
    class EarlyRace(Race):
        def step(self, choice):
            frame, reward, _, _, info = super().step(choice)
            return frame, reward, False, self.i == 84, info

    for env, policy, status in (
        (Race(pilot), lambda frame: np.ones(5, dtype=int), "no_op"),
        (EarlyRace(pilot), student, "partial"),
    ):
        row, normal, positive = pilot.collect(env, Teacher(), policy, 80, 1, 7, strict=True)
        assert row["status"] == status and normal is positive is None


def test_same_clean_draws_and_budget(pilot):
    a, b = (pilot.batches(10, 20, 10, w) for w in (1, 4))
    assert a.shape == b.shape == (128, 32)
    assert (a[:, :16] == b[:, :16]).all() and (a[:, :16] < 10).all()
    for batch in (a, b):
        assert batch[:, 16:].min() >= 10 and batch.max() < 40
    assert (b >= 30).sum() > (a >= 30).sum()
