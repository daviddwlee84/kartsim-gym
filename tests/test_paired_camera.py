"""Local paired camera replay: no simulator, checkpoint deserialization or training required."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256


class FakeEnv:
    def __init__(self):
        self.workspace = SimpleNamespace(upstream=SimpleNamespace(commit=KARTSIM_COMMIT))
        self.frame = np.empty((54, 96, 3), np.uint8)
        self.end = 3
        self.seeds = []

    def packet(self):
        self.frame.fill(self.seed + self.i)
        return self.frame, {"decision_id": self.i, "sim_time_ms": 32 * self.i}

    def reset(self, *, seed):
        self.seeds.append(seed)
        self.seed, self.i = seed, 0
        return self.packet()

    def teacher_state(self):
        return np.full(82, self.seed + self.i, np.float32)

    def step(self, action):
        np.testing.assert_array_equal(action, [self.i, 1, 0, 0, 0])
        self.i += 1
        frame, info = self.packet()
        done = self.i == self.end
        if done:
            info.update(
                episode_steps=self.i,
                sim_time_ms=32 * self.i - 16,
                outcome="finished",
                finished=True,
                race_time=0.08,
            )
        return frame, 0, done, False, info


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from scripts import paired_camera

    runs = tmp_path / "runs"
    data, teacher, out = runs / "source", runs / "teacher.pt", runs / "paired"
    data.mkdir(parents=True)
    teacher.write_bytes(b"not a checkpoint")
    rows = []
    for seed, split in enumerate(("train", "validation"), start=7):
        path = data / f"{split}.npz"
        np.savez(
            path,
            state=np.repeat(np.arange(seed, seed + 3, dtype=np.float32)[:, None], 82, axis=1),
            logits=np.full((3, 13), seed, np.float32),
            camera_rgb=np.zeros((3, 27, 48, 3), np.uint8),
            actions=np.array([[i, 1, 0, 0, 0] for i in range(3)]),
        )
        rows.append(
            {
                "file": path.name,
                "sha256": file_sha256(path),
                "split": split,
                "seed": seed,
                "teacher_greedy": split == "train",
                "decisions": 3,
                "outcome": "finished",
                "seconds": 0.08,
            }
        )
    meta = {
        "schema": "aligned-teacher-v1",
        "teacher_sha256": file_sha256(teacher),
        "track": "test_track",
        "pin": KARTSIM_COMMIT,
        "checkout": KARTSIM_COMMIT,
        "races": rows,
    }
    source = data / "dataset.json"
    source.write_text(json.dumps(meta))
    env = FakeEnv()

    def camera(track, *, width, height, auto_setup):
        assert (track, width, height, auto_setup) == ("test_track", 96, 54, False)
        return nullcontext(env)

    monkeypatch.setattr(paired_camera, "RUNS", runs)
    monkeypatch.setattr(paired_camera, "TeacherCameraEnv", camera)
    return SimpleNamespace(
        collect=paired_camera.collect,
        data=data,
        teacher=teacher,
        out=out,
        source=source,
        meta=meta,
        env=env,
    )


def test_pre_action_pairs_and_provenance(case):
    source_hash = file_sha256(case.source)
    case.collect(case.data, case.teacher, case.out)
    assert case.env.seeds == [7, 8]
    meta = json.loads((case.out / "dataset.json").read_text())
    assert meta["source_dataset_sha256"] == source_hash == file_sha256(case.source)
    assert (meta["camera_width"], meta["camera_height"]) == (96, 54)
    for key in ("schema", "track", "pin", "checkout", "teacher_sha256"):
        assert meta[key] == case.meta[key]
    for row, old in zip(meta["races"], case.meta["races"], strict=True):
        src, dst = case.data / old["file"], case.out / old["file"]
        assert old["sha256"] == file_sha256(src) != file_sha256(dst)
        assert row == {**old, "source_sha256": old["sha256"], "sha256": file_sha256(dst)}
        with np.load(src) as before, np.load(dst) as after:
            for key in ("state", "actions", "logits"):
                np.testing.assert_array_equal(before[key], after[key], strict=True)
            frames = after["camera_rgb"]
            assert frames.shape == (3, 54, 96, 3) and frames.dtype == np.uint8
            for i, frame in enumerate(frames):
                assert np.all(frame == old["seed"] + i)
    with pytest.raises(FileExistsError):
        case.collect(case.data, case.teacher, case.out)


def test_distill_reads_both_splits(case):
    pytest.importorskip("torch")
    from scripts import distill

    case.collect(case.data, case.teacher, case.out)
    rows = json.loads((case.out / "dataset.json").read_text())["races"]
    for row in rows:
        x, y, idx = distill.load_split(case.out, rows, row["split"], "camera_rgb", 2)
        assert x.shape == (3, 54, 96, 3) and y.shape == (3, 13)
        assert y[0, 0].item() == row["seed"]
        assert idx.tolist() == [[0, 0], [0, 1], [1, 2]]


@pytest.mark.parametrize("end", [2, 4])
def test_rejects_early_or_missing_terminal(case, end):
    case.env.end = end
    with pytest.raises(ValueError, match="terminal length"):
        case.collect(case.data, case.teacher, case.out)
    assert not case.out.exists()


@pytest.mark.parametrize("field", ["decision_id", "sim_time_ms", "state"])
def test_checks_every_pre_action_packet(case, field):
    packet = case.env.packet

    def drift():
        frame, info = packet()
        if case.env.seed == 8 and case.env.i == 2:
            if field == "state":
                case.env.seed += 1
            else:
                info[field] += 1
        return frame, info

    case.env.packet = drift
    with pytest.raises(ValueError, match=r"validation.npz: .* before action 2"):
        case.collect(case.data, case.teacher, case.out)
    assert not case.out.exists()


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("outcome", "fell", "terminal result"),
        ("seconds", 0.096, "terminal result"),
        ("decisions", 4, "unaligned"),
        ("file", "../outside.npz", "filename"),
        ("sha256", "wrong", "source hash"),
        ("split", "train", "distinct"),
    ],
)
def test_rejects_invalid_race(case, field, value, error):
    case.meta["races"][1][field] = value
    case.source.write_text(json.dumps(case.meta))
    with pytest.raises(ValueError, match=error):
        case.collect(case.data, case.teacher, case.out)
    assert not case.out.exists()


def test_rejects_wrong_teacher_checkout_or_destination(case, tmp_path):
    with pytest.raises(ValueError, match="runs/"):
        case.collect(case.data, case.teacher, tmp_path / "outside")
    case.env.workspace.upstream.commit = "different"
    with pytest.raises(ValueError, match="checkout"):
        case.collect(case.data, case.teacher, case.out)
    case.teacher.write_bytes(b"different")
    with pytest.raises(ValueError, match="teacher"):
        case.collect(case.data, case.teacher, case.out)
    assert not case.out.exists() and not case.env.seeds
