"""Replay local 48x27 teacher races with a native 96x54 synthetic camera, without resampling."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tyro

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

RUNS = Path(__file__).resolve().parents[1] / "runs"
WIDTH, HEIGHT = 96, 54


def _load(data, row):
    name = row["file"]
    src = data / name
    if src.name != name or src.suffix != ".npz" or src.resolve().parent != data.resolve():
        raise ValueError("invalid source filename")
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"{name}: source hash mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        arrays = dict(archive)
    n = row["decisions"]
    rgb = arrays.pop("camera_rgb")
    state, logits, commands = arrays["state"], arrays["logits"], arrays["actions"]
    if (
        n < 1
        or rgb.shape != (n, 27, 48, 3)
        or rgb.dtype != np.uint8
        or state.shape != (n, OBS_DIM)
        or state.dtype != np.float32
        or not np.isfinite(state).all()
        or logits.shape != (n, sum(actions.HEADS))
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
        or commands.shape != (n, len(actions.HEADS))
        or not np.issubdtype(commands.dtype, np.integer)
    ):
        raise ValueError(f"{name}: invalid or unaligned teacher arrays")
    actions.encode(commands)  # Validate head ranges before starting the race.
    return arrays


def _replay(env, row, arrays):
    name, n = row["file"], row["decisions"]
    images = np.empty((n, HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame, info = env.reset(seed=row["seed"])
    for i, action in enumerate(arrays["actions"]):
        if info["decision_id"] != i or info["sim_time_ms"] != 32 * i:
            raise ValueError(f"{name}: clock mismatch before action {i}")
        if not np.array_equal(env.teacher_state(), arrays["state"][i]):
            raise ValueError(f"{name}: state mismatch before action {i}")
        if frame.shape != images.shape[1:] or frame.dtype != images.dtype:
            raise ValueError(f"{name}: invalid camera frame before action {i}")
        images[i] = frame
        frame, _, term, trunc, info = env.step(action)
        if (term or trunc) != (i + 1 == n):
            raise ValueError(f"{name}: terminal length mismatch after {i + 1} actions")
    # A finish may occur halfway through the final 32 ms decision.
    if (
        info["decision_id"] != n
        or info["episode_steps"] != n
        or info["outcome"] != row["outcome"]
        or info["finished"] != (row["outcome"] == "finished")
        or (info["race_time"] if info["finished"] else None) != row["seconds"]
    ):
        raise ValueError(f"{name}: terminal result mismatch")
    return images


def collect(data: Path, teacher: Path, out: Path):
    """Pair both splits in a fresh directory under runs/. The teacher is hashed, never loaded."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if RUNS not in out.resolve().parents or data.resolve() in out.resolve().parents:
        raise ValueError("use a fresh directory under runs/ outside the source dataset")
    raw = (data / "dataset.json").read_bytes()
    meta = json.loads(raw)
    if (
        meta["schema"] != "aligned-teacher-v1"
        or meta["pin"] != KARTSIM_COMMIT
        or meta["checkout"] != KARTSIM_COMMIT
        or not teacher.is_file()
        or meta["teacher_sha256"] != file_sha256(teacher)
    ):
        raise ValueError("incompatible dataset, simulator or teacher")
    rows = meta["races"]
    if (
        {r["split"] for r in rows} != {"train", "validation"}
        or len({r["file"] for r in rows}) != len(rows)
        or len({r["sha256"] for r in rows}) != len(rows)
    ):
        raise ValueError("need distinct training and validation races")

    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with TemporaryDirectory(dir=out.parent) as tmp:
        with TeacherCameraEnv(meta["track"], width=WIDTH, height=HEIGHT, auto_setup=False) as env:
            if env.workspace.upstream.commit != KARTSIM_COMMIT:
                raise ValueError("simulator checkout changed")
            for row in rows:
                arrays = _load(data, row)
                arrays["camera_rgb"] = _replay(env, row, arrays)
                dst = Path(tmp) / row["file"]
                with dst.open("xb") as f:
                    np.savez(f, **arrays)
                records.append({**row, "source_sha256": row["sha256"], "sha256": file_sha256(dst)})
                print(f"{dst.name}: verified {row['decisions']} decisions", flush=True)
        if len({r["sha256"] for r in records}) != len(records):
            raise ValueError("duplicate paired races")
        report = {
            **meta,
            "source_dataset_sha256": hashlib.sha256(raw).hexdigest(),
            "camera_width": WIDTH,
            "camera_height": HEIGHT,
            "races": records,
        }
        # Reserve the output exclusively, publishing the manifest last.
        staged = Path(tmp) / "dataset.json"
        staged.write_text(json.dumps(report, indent=2) + "\n")
        out.mkdir()
        for path in Path(tmp).glob("*.npz"):
            path.rename(out / path.name)
        manifest = staged.rename(out / staged.name)
        print(f"dataset.json sha256: {file_sha256(manifest)}")


if __name__ == "__main__":
    tyro.cli(collect)
