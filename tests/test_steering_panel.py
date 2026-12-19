"""Exercise the secondary panel without a simulator or real checkpoints."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import steering_panel

    return steering_panel


class FakeEnv:
    def __init__(self, end=40, *, stop_right=None, outcome="noProgress"):
        self.end = end
        self.stop_right = stop_right
        self.outcome = outcome
        self.runs = []

    def reset(self, seed):
        assert seed == 999
        self.runs.append([])
        return np.array([0, 1]), {"decision_id": 0, "sim_time_ms": 0}

    def progress(self, i):
        return 200 + i

    def step(self, action):
        run = self.runs[-1]
        run.append(action.tolist())
        i = len(run)
        right = action[0] == 2
        done = i == self.end or (right and i == self.stop_right)
        info = {"decision_id": i, "sim_time_ms": 32 * i, "progress": self.progress(i)}
        if done:
            info["outcome"] = self.outcome
        return np.array([i, action[0]]), 0, False, done, info


def left(frame):
    return np.array([1, 1, 0, 1, 0])


def test_fixed_panel_no_op_and_live_proposals(panel):
    env = FakeEnv(end=250)

    def make_policy():
        count = 0

        def follow(frame):
            nonlocal count
            assert frame[0] == count  # Fresh policy at reset, including during overrides.
            count += 1
            return np.array([frame[1], 1, 0, 1, 0])

        return follow

    report = panel.evaluate(env, make_policy)
    rows = report["trials"]
    assert [(r["start"], r["direction"]) for r in rows] == [
        (i, d) for i in (32, 64, 100, 160, 240) for d in ("left", "right")
    ]
    assert len(env.runs) == 11
    assert all(r["prefix_matched"] and r["forced"] == 8 for r in rows)
    assert all(r["no_op"] and r["changed"] == 0 for r in rows[::2])
    assert all(not r["no_op"] and r["changed"] == 1 for r in rows[1::2])
    assert all(r["outcome"] == "noProgress" for r in rows)


@pytest.mark.parametrize("end", [32, 39])
def test_skip_if_clean_cannot_cover_whole_window(panel, end):
    env = FakeEnv(end=end)
    report = panel.evaluate(env, lambda: left)
    assert len(env.runs) == 1
    assert len(report["trials"]) == 10
    assert all(r["status"] == "unreachable" for r in report["trials"])


def test_partial_failure_kept_and_paired_with_clean_terminal(panel):
    env = FakeEnv(stop_right=35)
    report = panel.evaluate(env, lambda: left)
    noop, right = report["trials"][:2]
    assert noop["status"] == "complete" and noop["delta_progress_m"] == 0
    assert right["status"] == "partial" and not right["no_op"]
    assert right["forced"] == right["changed"] == 3
    assert right["decisions"] == 35 and right["outcome"] == "noProgress"
    assert right["start_progress_m"] == 232 and right["progress_m"] == 235
    assert right["delta_progress_m"] == -5 and not right["success"]
    assert env.runs[2] == env.runs[0][:32] + [[2, 1, 0, 1, 0]] * 3


@pytest.mark.parametrize("mismatch", ["frame", "action"])
def test_mismatched_prefix_is_rejected(panel, mismatch):
    env = FakeEnv()

    def make_policy():
        def act(frame):
            choice = left(frame)
            if len(env.runs) > 1 and frame[0] == 9 and mismatch == "action":
                choice[3] = 0
            return choice

        return act

    original = env.step

    def step(action):
        frame, *rest = original(action)
        if len(env.runs) > 1 and frame[0] == 32 and mismatch == "frame":
            frame[1] = 0
        return frame, *rest

    env.step = step
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        panel.evaluate(env, make_policy)


@pytest.mark.parametrize(
    ("peak_step", "outcome", "success"),
    [(407, "noProgress", True), (408, "noProgress", False), (408, "finished", True)],
)
def test_gain_from_pre_action_state_inclusive_deadline_or_finish(
    panel, peak_step, outcome, success
):
    env = FakeEnv(end=410, outcome=outcome)
    # 375 decisions = 12 s. A late crossing or large absolute progress is not enough.
    env.progress = lambda i: 300 if i == peak_step else 200
    row = panel.evaluate(env, lambda: left)["trials"][1]
    assert row["success"] is success
    assert row["clean_recovery"]["success"] is success
    assert row["progress_m"] == 200
    assert row["peak_gain_12s_m"] == (100 if peak_step == 407 else 0)
    assert env.runs[2][32:41] == [[2, 1, 0, 1, 0]] * 8 + [[1, 1, 0, 1, 0]]


def test_refuse_overwrite_before_loading(panel, tmp_path):
    out = tmp_path / "existing.json"
    out.write_text("keep")
    with pytest.raises(FileExistsError):
        panel.panel(tmp_path / "missing.pt", out)
    assert out.read_text() == "keep"


def test_local_report_with_fake_camera(panel, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    import distill

    def camera(track, **kwargs):
        assert track == "village_R01"
        assert kwargs == {"width": 48, "height": 27, "auto_setup": False}
        env = FakeEnv()
        env.workspace = SimpleNamespace(upstream=SimpleNamespace(commit=panel.KARTSIM_COMMIT))
        return nullcontext(env)

    monkeypatch.setattr(panel, "CameraRGBEnv", camera)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(distill, "student_policy", lambda path: left)
    checkpoint = tmp_path / "model.pt"
    out = tmp_path / "results" / "panel.json"
    saved = {"mode": "camera_rgb", "history": 1, "shape": (27, 48, 3)}
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="four-frame"):
        panel.panel(checkpoint, out)
    assert not out.exists()
    torch.save({**saved, "history": 4}, checkpoint)
    panel.panel(checkpoint, out)
    report = json.loads(out.read_text())
    assert report["clean"] == {"decisions": 40, "progress_m": 240, "outcome": "noProgress"}
    assert len(report["trials"]) == 10
    assert list(out.parent.iterdir()) == [out]
