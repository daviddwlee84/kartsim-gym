"""Exercise paired takeover diagnostics without a simulator or checkpoints."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from kartsim_gym import observation


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import assisted_pilot

    return assisted_pilot


class Camera:
    def __init__(self, length=110):
        self.length = length
        self.races = []

    def obs(self):
        i = len(self.races[-1])
        info = {"decision_id": i, "sim_time_ms": 32 * i}
        if i:
            info["progress"] = float(i)
        if i == self.length:
            info.update(outcome="noProgress", finished=False, sim_time_ms=32 * i - 16)
        return np.array([i % 256], dtype=np.uint8), info

    def reset(self, *, seed):
        assert seed == 999
        self.races.append([])
        return self.obs()

    def teacher_state(self):
        i = len(self.races[-1])
        state = np.zeros(82, dtype=np.float32)
        state[observation.index("forward_speed")] = -0.25
        state[observation.index("wall_contact")] = i == 99
        state[-1] = i
        return state

    def step(self, action):
        self.races[-1].append(action.tolist())
        frame, info = self.obs()
        return frame, 0.0, False, len(self.races[-1]) == self.length, info


class Requests:
    def __init__(self, steps):
        self.steps = steps

    def reset(self):
        self.inputs = []

    def request(self, **telemetry):
        self.inputs.append(telemetry)
        return len(self.inputs) - 1 in self.steps


def student(frame):
    return np.array([2, 1, 0, 0, 0])


def test_standard_eval_horizon(pilot):
    limit = pilot.EnvConfig().eval_steps()
    result, trace, _ = pilot.race(Camera(length=limit), student, None, 0)
    assert result["decisions"] == len(trace) == limit == 9375
    with pytest.raises(RuntimeError, match=str(limit)):
        pilot.race(Camera(length=limit + 1), student, None, 0)


def test_pre_action_inputs_and_final_override(pilot):
    env = Camera()
    guard = Requests({99, 100, 107, 109})
    seen, advised = [], []

    def act(frame):
        seen.append(int(frame[0]))
        return student(frame)

    def teacher(state):
        advised.append(int(state[0, -1]))
        return np.array([[0, 1, 1, 0, 0]])

    result, _, stats = pilot.race(env, act, teacher, 1, guard=guard)
    assert len(env.races) == 1
    assert seen == list(range(110))
    assert advised == [99, 100, 107, 109]
    assert guard.inputs == [
        {"progress_m": float(i), "forward_kmh": -54.0, "wall": i == 99} for i in seen
    ]
    assert [a[0] for a in env.races[0][99:]] == [0, *([1] * 8), 2, 0]
    assert [i for i, a in enumerate(env.races[0]) if a[2]] == advised
    assert result["forced"] == result["changed"] == 8
    assert stats["first_request"] == stats["first_effect"] == 99
    assert stats["interventions"] == 3
    assert stats["requested_steps"] == stats["effective_steps"] == 4
    assert stats["duration_ms"] == 112
    assert [b["duration_ms"] for b in stats["bursts"]] == [64, 32, 16]


def expected():
    return {
        "outcome": "noProgress",
        "progress_m": 110.0,
        "seconds": None,
        "decisions": 110,
        "forced": 8,
        "changed": 0,
    }


@pytest.mark.parametrize("requests", [set(), {100, 101}])
def test_noop_and_masked_request(pilot, monkeypatch, requests):
    env = Camera()
    monkeypatch.setattr(pilot, "student_policy", lambda path: student)
    monkeypatch.setattr(pilot, "Takeover", lambda: Requests(requests))
    calls = []

    def teacher(state):
        calls.append(int(state[0, -1]))
        return np.array([[1, 1, 0, 0, 0]])

    pair = pilot.pair(env, None, teacher, 2, expected())
    assert calls == sorted(requests)
    assert env.races[0] == env.races[1]
    assert pair["unassisted"] == expected()
    assert pair["assisted"]["changed"] == len(requests)
    assert pair["perturbation_status"] == ("partial" if requests else "no_op")
    assert pair["requested_steps"] == len(requests)
    assert pair["first_effect"] is None
    assert pair["verified_prefix_steps"] == 110
    assert pair["delta_progress_m"] == 0


@pytest.mark.parametrize("mismatch", [None, 98, 99])
def test_check_prefix_including_trigger_observation(pilot, monkeypatch, mismatch):
    env = Camera()
    obs = env.obs

    def altered():
        frame, info = obs()
        if len(env.races) == 2 and info["decision_id"] == mismatch:
            frame[0] += 1
        return frame, info

    env.obs = altered
    monkeypatch.setattr(pilot, "student_policy", lambda path: student)
    monkeypatch.setattr(pilot, "Takeover", lambda: Requests({99}))

    def teacher(state):
        return np.zeros((1, 5), dtype=int)

    if mismatch is None:
        result = pilot.pair(env, None, teacher, 2, expected())
        assert result["verified_prefix_steps"] == result["first_request"] == 99
    else:
        with pytest.raises(RuntimeError, match="before effective intervention"):
            pilot.pair(env, None, teacher, 2, expected())


def test_reject_saved_mismatch_before_second_race(pilot, monkeypatch):
    env = Camera()
    monkeypatch.setattr(pilot, "student_policy", lambda path: student)
    with pytest.raises(RuntimeError, match="differs from saved"):
        pilot.pair(env, None, None, 2, {**expected(), "progress_m": 111})
    assert len(env.races) == 1


def test_reject_stale_clock_before_acting(pilot):
    env = Camera()
    env.obs = lambda: (None, {"decision_id": 0, "sim_time_ms": 32})
    with pytest.raises(RuntimeError, match="misaligned"):
        pilot.race(env, student, None, 0)
    assert env.races == [[]]


@pytest.fixture
def study(pilot, tmp_path, monkeypatch):
    teacher = tmp_path / "teacher.pt"
    teacher.write_bytes(b"teacher")
    checkpoint = tmp_path / "dagger-3.pt"
    checkpoint.write_bytes(b"student")
    base = {
        "schema": "aligned-teacher-v1",
        "track": "test",
        "pin": pilot.KARTSIM_COMMIT,
        "checkout": pilot.KARTSIM_COMMIT,
        "teacher_sha256": pilot.file_sha256(teacher),
    }
    (tmp_path / "dataset.json").write_text(json.dumps(base))
    final = {
        "fit": {"sha256": pilot.file_sha256(checkpoint)},
        "races": {
            "none": expected() | {"forced": 0},
            "left": expected() | {"changed": 8},
            "right": expected(),
        },
    }
    summary = {
        "schema": "camera-dagger-v1",
        "track": "test",
        "seed": 201,
        "base": base,
        "rounds": [{}, {}, {"dagger": final}],
    }
    env = Camera()
    env.workspace = SimpleNamespace(upstream=SimpleNamespace(commit=pilot.KARTSIM_COMMIT))
    monkeypatch.setattr(pilot, "TeacherCameraEnv", lambda *a, **kw: nullcontext(env))
    monkeypatch.setattr(pilot, "student_policy", lambda path: student)
    monkeypatch.setattr(pilot, "Takeover", lambda: Requests(set()))
    monkeypatch.setattr(pilot.ppo, "load", lambda path: (Mock(), None))
    monkeypatch.setattr(pilot.torch, "set_num_threads", lambda n: None)
    settings = {"mode": "camera_rgb", "history": 4, "shape": (27, 48, 3)}
    monkeypatch.setattr(pilot.torch, "load", lambda path, **kw: settings)

    def run():
        (tmp_path / "summary.json").write_text(json.dumps(summary))
        out = tmp_path / "out"
        pilot.pilot(tmp_path, teacher, tmp_path, out)
        return json.loads((out / "summary.json").read_text())

    return summary, settings, env, run


@pytest.mark.parametrize("seed", [101, 201, 301])
def test_replay_final_for_study_seed(study, seed):
    summary, _, env, run = study
    summary["seed"] = seed
    report = run()
    assert report["study_seed"] == seed
    assert report["reset_seed"] == 999
    assert report["student_sha256"] == summary["rounds"][-1]["dagger"]["fit"]["sha256"]
    assert report["teacher_sha256"] == summary["base"]["teacher_sha256"]
    assert len(env.races) == 6
    pairs = report["pairs"]
    assert pairs["clean"]["perturbation_status"] is None
    assert pairs["left"]["perturbation_status"] == "effective"
    assert pairs["right"]["perturbation_status"] == "no_op"
    for pair in pairs.values():
        assert pair["matches_saved"] and pair["verified_prefix_steps"] == 110
        assert pair["effective_steps"] == 0


@pytest.mark.parametrize("seed", [-1, True, 201.0, "201"])
def test_reject_invalid_seed(study, seed):
    summary, _, env, run = study
    summary["seed"] = seed
    with pytest.raises(ValueError, match="incompatible study"):
        run()
    assert not env.races


@pytest.mark.parametrize("name", ["teacher.pt", "dagger-3.pt"])
def test_reject_wrong_checkpoint(study, tmp_path, name):
    _, _, env, run = study
    (tmp_path / name).write_bytes(b"different run")
    with pytest.raises(ValueError, match="checkpoint does not match"):
        run()
    assert not env.races


def test_reject_wrong_history(study):
    _, settings, env, run = study
    settings["history"] = 1
    with pytest.raises(ValueError, match="four-frame"):
        run()
    assert not env.races
