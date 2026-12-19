"""Check student telemetry without simulator, checkpoints or persisted frames."""

from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import observation


@pytest.fixture
def diag(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import diagnose_student

    return diagnose_student


class FakeCamera:
    def __init__(self, progress=None):
        self.progress = progress if progress is not None else range(2, 221, 2)

    def packet(self):
        i = len(self.actions)
        info = {"decision_id": i, "sim_time_ms": 32 * i}
        if i and self.progress[i - 1] is not None:
            info["progress"] = self.progress[i - 1]
        return np.full((27, 48, 3), i, dtype=np.uint8), info

    def reset(self, seed):
        assert seed == 999
        self.actions = []
        return self.packet()

    def teacher_state(self):
        state = np.zeros(len(observation.NAMES), dtype=np.float32)
        state[observation.index("forward_speed")] = len(self.actions) / 128
        state[observation.index("wall_contact")] = int(len(self.actions) == 102)
        state[observation.index("ray+0_distance")] = 0.25
        state[observation.index("gate0_right")] = -0.5
        return state

    def step(self, choice):
        self.actions.append(choice.tolist())
        frame, info = self.packet()
        done = len(self.actions) == len(self.progress)
        if done:
            info.update(outcome="noProgress", finished=False)
        return frame, 0, False, done, info


def record(diag, progress):
    def teacher(state):
        return np.array([[1, 1, 0, 0, 0]])

    return diag.trace(FakeCamera(progress), teacher, None, False)


@pytest.mark.parametrize("steps", [1, 32, 33])
def test_reset_is_not_a_progress_sample(diag, steps):
    rows, result = record(diag, [5] * (steps - 1) + [8])
    report = diag.describe(rows, result, None)
    assert report["pre_action_peak"] is (None if steps == 1 else rows[1])
    tail = report["last_32"]
    assert tail["steps"] == tail["applied"]["left+forward"] == min(steps, 32)
    if steps <= 32:
        assert tail["gain_m"] is None and report["stall"] is None
    else:
        assert tail["gain_m"] == 3
        assert report["stall"]["steps"] == 32 and report["stall"]["start"] is rows[1]


def test_missing_progress_breaks_streak_and_suffix(diag):
    rows, result = record(diag, [10] * 7 + [None] + [10] * 7 + [None])
    ref = [{"progress_m": 0}] * len(rows)
    assert diag.divergence(rows, ref) is None
    assert diag.divergence(ref, rows) is None
    assert diag.describe(rows, result, None)["pre_action_peak"] is rows[1]
    for missing in (0, 12, 32):
        progress = [10] * 33
        progress[missing] = None
        rows, result = record(diag, progress)
        report = diag.describe(rows, result, None)
        assert report["stall"] is None
        if missing != 12:
            assert report["last_32"]["gain_m"] is None


def test_progress_thresholds_use_raw_samples_not_study_rounding(diag):
    rows, result = record(diag, [9.9996] * 31 + [9.9997, 13.0])
    assert diag.divergence(rows, [{"progress_m": 0}] * len(rows)) is None
    report = diag.describe(rows, result, None)
    assert report["pre_action_peak"] is rows[32]
    assert report["stall"] is None  # 13 - 9.9996 > 3

    rows, result = record(diag, [10] * 32 + [13.0004])
    saved = {**result, "progress_m": 13.0}
    report = diag.describe(rows, result, saved)
    assert report["matches_saved"] and report["result"] == saved
    assert result["progress_m"] == 13.0004 and report["stall"] is None
    assert report["last_32"]["gain_m"] == 3.0


def test_reject_existing_output_and_input_aliases_before_loading(diag, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("must reject the output before loading models or starting the simulator")

    monkeypatch.setattr(diag.ppo, "load", unexpected)
    monkeypatch.setattr(diag, "TeacherCameraEnv", unexpected)
    study, data, teacher = tmp_path / "study", tmp_path / "data", tmp_path / "teacher.pt"
    study.mkdir()
    data.mkdir()
    teacher.write_bytes(b"checkpoint")
    summary = study / "summary.json"
    summary.write_text("original")
    alias = tmp_path / "alias"
    alias.symlink_to(study, target_is_directory=True)
    reused = tmp_path / "reused"
    reused.mkdir()
    (reused / "trace.csv").hardlink_to(teacher)
    for out in (study, data, teacher, alias, reused):
        with pytest.raises(FileExistsError, match="output directory"):
            diag.diagnose(study, teacher, data, out)
    assert summary.read_text() == "original" and teacher.read_bytes() == b"checkpoint"
    assert not (reused / "summary.json").exists()


def test_aligned_commands_and_override(diag):
    env = FakeCamera()
    seen = []

    def student(frame):
        assert frame.shape == (27, 48, 3)
        seen.append(int(frame[0, 0, 0]))
        return np.array([2, 1, 0, 0, 1])

    def teacher(state):
        assert state.shape == (1, 82)
        assert state[0, 0] * 128 == len(env.actions)
        return np.array([[1, 0, 1, 0, 0]])

    rows, result = diag.trace(env, teacher, student, True)
    assert seen == list(range(110))
    assert [r["decision"] for r in rows if r["forced"]] == list(range(100, 108))
    assert env.actions[99:109] == [[2, 1, 0, 0, 1]] + [[1, 1, 0, 0, 1]] * 8 + [[2, 1, 0, 0, 1]]
    assert result["changed"] == result["forced"] == 8
    assert rows[0]["progress_m"] is None
    assert rows[-1]["progress_m"] == 218 and result["progress_m"] == 220
    contact = diag.describe(rows, result, result)["first_wall"]
    assert contact["decision"] == 102 and contact["progress_m"] == 204
    assert contact["ahead_m"] == 20 and contact["gate_right_m"] == -50
    assert contact["proposed"] == "right+forward+exceed"
    assert contact["applied"] == "left+forward+exceed"
    assert contact["ppo"] == "left+none+drift"
    assert diag.describe(rows, result, {})["matches_saved"] is False
    _, baseline = diag.trace(env, teacher, None, True)
    assert baseline["forced"] == 8 and baseline["changed"] == 0
    assert env.actions == [[1, 0, 1, 0, 0]] * 110


def test_misaligned_state_rejected(diag, monkeypatch):
    env = FakeCamera()
    monkeypatch.setattr(env, "reset", lambda seed: (None, {"decision_id": 0, "sim_time_ms": 32}))
    with pytest.raises(RuntimeError, match="misaligned"):
        diag.trace(env, None, None, False)


def test_divergence_requires_eight_consecutive_gaps(diag):
    rows = [{"progress_m": x} for x in [None, 10, 9, *([10] * 8)]]
    ref = [{"progress_m": 0}] * len(rows)
    assert diag.divergence(rows, ref[:-1]) is None
    assert diag.divergence(rows, ref)["driver"] is rows[3]


def test_stall_counts_only_terminal_suffix_and_includes_regression(diag):
    rows = [
        {
            "progress_m": min(i, 40),
            "wall": int(i == 41),
            "forward_kmh": 1,
            "applied": "left+forward",
            "ppo": "right+none+drift",
        }
        for i in range(80)
    ]
    result = {"outcome": "noProgress", "progress_m": 35}
    stall = diag.stall(rows, result)
    assert stall["start"] is rows[37] and stall["gain_m"] == -2
    assert stall["wall_steps"] == 1 and stall["steps"] == 43
    assert stall["applied"]["drift"] == 0 and stall["ppo"]["drift"] == 43
    assert diag.stall(rows, {**result, "progress_m": 44}) is None
    assert diag.stall(rows, {**result, "outcome": "finished"}) is None
