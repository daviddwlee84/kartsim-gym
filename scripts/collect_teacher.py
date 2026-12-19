"""Collect local, synchronous pre-action supervision, one file per complete race."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import tyro

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines import ppo
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.manifest import file_sha256


def array_sha256(values: np.ndarray) -> str:
    """Hash numeric data independently of the NPZ container and memory layout."""
    if values.dtype.hasobject:
        raise ValueError("object arrays cannot be fingerprinted")
    digest = sha256(f"{values.dtype.str}:{values.shape}:".encode())
    digest.update(np.ascontiguousarray(values).view(np.uint8))
    return digest.hexdigest()


@torch.no_grad()
def collect(
    teacher: Path, out: Path, track: str = "village_R01", train_races: int = 3, seed: int = 71
):
    """Use the greedy teacher once, then sample it. Reserve the last sampled race for validation."""
    if train_races < 1:
        raise ValueError("need at least one training race")
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    model, _ = ppo.load(teacher)
    model.eval()
    if tuple(model.heads) != actions.HEADS:
        raise ValueError("expected five standard action heads")
    out.mkdir(parents=True)
    records = []
    with TeacherCameraEnv(track, width=48, height=27, auto_setup=False) as env:
        if env.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("teacher collection requires the pinned simulator")
        for i in range(train_races + 1):
            torch.manual_seed(seed + i)
            frame, info = env.reset(seed=seed + i)
            states, images, labels, commands = [], [], [], []
            while True:
                if info["decision_id"] != len(states) or info["sim_time_ms"] != 32 * len(states):
                    raise RuntimeError("lost alignment before action")
                state = env.teacher_state()
                tensor = torch.from_numpy(state[None])
                logits = model.actor(model.norm(tensor))[0].numpy()
                action = model.act(tensor, deterministic=i == 0)[0][0].numpy()
                states.append(state)
                images.append(frame)
                labels.append(logits)
                commands.append(action)
                frame, _, term, trunc, info = env.step(action)
                if term or trunc:
                    break
            name = f"race-{i}.npz"
            arrays = {
                "state": np.stack(states),
                "camera_rgb": np.stack(images),
                "logits": np.stack(labels),
                "actions": np.stack(commands),
            }
            np.savez(out / name, **arrays)
            row = {
                "file": name,
                "sha256": file_sha256(out / name),
                "array_sha256": {key: array_sha256(value) for key, value in arrays.items()},
                "split": "validation" if i == train_races else "train",
                "teacher_greedy": i == 0,
                "seed": seed + i,
                "decisions": len(states),
                "outcome": info["outcome"],
                "seconds": info["race_time"] if info["finished"] else None,
            }
            print(row, flush=True)
            records.append(row)
    report = {
        "schema": "aligned-teacher-v1",
        "track": track,
        "teacher_sha256": file_sha256(teacher),
        "pin": KARTSIM_COMMIT,
        "checkout": env.workspace.upstream.commit,
        "races": records,
    }
    (out / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(collect)
