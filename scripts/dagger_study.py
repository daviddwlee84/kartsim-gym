"""Matched teacher-only vs DAgger expansion of a four-frame camera student."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro
from distill import rollout, student_policy, train

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines import ppo
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.manifest import file_sha256

MODE = "camera_rgb"
HISTORY = 4
BETAS = (0.75, 0.5, 0.25)
BATCH = 64


def copy_base(data, directory, teacher):
    meta = json.loads((data / "dataset.json").read_text())
    if (
        meta["schema"] != "aligned-teacher-v1"
        or meta["pin"] != KARTSIM_COMMIT
        or meta["checkout"] != KARTSIM_COMMIT
        or meta["teacher_sha256"] != file_sha256(teacher)
    ):
        raise ValueError("incompatible dataset, teacher or simulator")
    rows = meta["races"]
    if {r["split"] for r in rows} != {"train", "validation"} or len(
        {r["sha256"] for r in rows}
    ) != len(rows):
        raise ValueError("need separate training and validation episodes")
    for row in rows:
        name = row["file"]
        src = data / name
        if (
            Path(name).name != name
            or not name.endswith(".npz")
            or src.is_symlink()
            or file_sha256(src) != row["sha256"]
        ):
            raise ValueError("invalid base episode")
        shutil.copyfile(src, directory / name)
    return meta


@torch.no_grad()
def gather(env, teacher, student_path, directory, prefix, *, beta, budget, seed):
    """Count pre-action labels, not races. Reset student history on every start."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rows = []
    remaining = budget
    while remaining:
        # Constructing a student initialises layers before loading their weights.
        with torch.random.fork_rng(devices=[]):
            act = student_policy(student_path) if beta < 1 else None
        frame, info = env.reset(seed=seed + len(rows))
        images, labels = [], []
        student_steps = 0
        while True:
            if info["decision_id"] != len(images) or info["sim_time_ms"] != 32 * len(images):
                raise RuntimeError("misaligned teacher capture")
            state = torch.from_numpy(env.teacher_state()[None])
            logits = teacher.actor(teacher.norm(state))[0]
            # Sample the teacher even when the student drives; keep separate RNGs for mixing and actions.
            demo = teacher.act(state, deterministic=False)[0][0].numpy()
            # The student sees all frames even during teacher control.
            proposed = act(frame) if act is not None else None
            student_turn = proposed is not None and rng.random() >= beta
            student_steps += int(student_turn)
            images.append(frame)
            labels.append(logits.numpy())
            frame, _, term, trunc, info = env.step(proposed if student_turn else demo)
            remaining -= 1
            if term or trunc or not remaining:
                break
        file = directory / f"{prefix}-{len(rows)}.npz"
        np.savez(file, camera_rgb=np.stack(images), logits=np.stack(labels))
        rows.append(
            {
                "file": file.name,
                "sha256": file_sha256(file),
                "split": "train",
                "decisions": len(images),
                "student_steps": student_steps,
                "outcome": info["outcome"] if term or trunc else "budget_cut",
            }
        )
    return rows


def evaluate(track, path):
    return {actions.STEER[s]: rollout(track, MODE, student_policy(path), s) for s in (0, 1, 2)}


def study(
    data: Path,
    teacher: Path,
    out: Path,
    work: Path,
    initial: Path | None = None,
    budget: int = 32768,
    epochs: int = 3,
    seed: int = 101,
    device: Literal["cpu", "cuda"] = "cpu",
):
    """Entries in work/ are local-only demonstrations. Only collect out/ from a remote VM."""
    if budget < 1 or epochs < 1 or seed < 0:
        raise ValueError("need positive budget and epochs, and a nonnegative seed")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA but no GPU was assigned")
    if (
        out.exists()
        or work.exists()
        or work.resolve().is_relative_to(out.resolve())
        or out.resolve().is_relative_to(work.resolve())
    ):
        raise ValueError("choose fresh, separate work and out directories")
    base = json.loads((data / "dataset.json").read_text())
    held_out = {r["seed"] for r in base["races"] if r["split"] == "validation"}
    if held_out.intersection(range(seed + 1, seed + 1 + len(BETAS))):
        raise ValueError("collection seed overlaps validation")
    torch.set_num_threads(1)
    work.mkdir(parents=True)
    meta = copy_base(data, work, teacher)
    out.mkdir(parents=True)
    track = meta["track"]
    model, _ = ppo.load(teacher)
    model.eval()
    common = out / "initial.pt"
    if initial is None:
        train(work, meta["races"], MODE, HISTORY, 8, BATCH, 1, common, device=device)
    else:
        saved = torch.load(initial, map_location="cpu", weights_only=True)
        if (saved["mode"], saved["history"], saved["shape"]) != (MODE, HISTORY, (27, 48, 3)):
            raise ValueError("expected a four-frame 48x27 camera student")
        shutil.copyfile(initial, common)
    report = {
        "schema": "camera-dagger-v1",
        "track": track,
        "base": meta,
        "seed": seed,
        "initial_sha256": file_sha256(common),
        "budget_per_round": budget,
        "epochs_per_round": epochs,
        "batch": BATCH,
        "lr": 0.0003,
        "torch": str(torch.__version__),
        "device": device,
        "initial_races": evaluate(track, common),
        "rounds": [],
    }
    datasets = {k: list(meta["races"]) for k in ("teacher_only", "dagger")}
    checkpoints = dict.fromkeys(datasets, common)
    n = sum(r["decisions"] for r in meta["races"] if r["split"] == "train")
    for i, mix in enumerate(BETAS, 1):
        entry = {}
        for arm, rows in datasets.items():
            beta = mix if arm == "dagger" else 1.0
            prefix = f"{arm}-{i}"
            print(f"Collect {prefix}: beta={beta}, labels={budget}", flush=True)
            with TeacherCameraEnv(track, width=48, height=27, auto_setup=False) as env:
                if env.workspace.upstream.commit != KARTSIM_COMMIT:
                    raise ValueError("simulator checkout changed")
                fresh = gather(
                    env,
                    model,
                    checkpoints[arm],
                    work,
                    prefix,
                    beta=beta,
                    budget=budget,
                    seed=seed + i,
                )
            rows.extend(fresh)
            dest = out / f"{prefix}.pt"
            fit = train(
                work,
                rows,
                MODE,
                HISTORY,
                epochs,
                BATCH,
                seed + i,
                dest,
                initial=checkpoints[arm],
                device=device,
                lr=0.0003,
            )
            expected = n + budget * i
            if (
                fit["train_samples"] != expected
                or fit["updates"] != math.ceil(expected / BATCH) * epochs
            ):
                raise RuntimeError("mismatched data or update budget")
            entry[arm] = {
                "beta": beta,
                "additional": fresh,
                "parent": file_sha256(checkpoints[arm]),
                "fit": fit,
                "races": evaluate(track, dest),
            }
            checkpoints[arm] = dest
            print(prefix, fit["updates"], entry[arm]["races"], flush=True)
        report["rounds"].append(entry)
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(study)
