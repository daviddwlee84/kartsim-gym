"""Matched camera, camera + forward speed and fixed-window GRU distillation."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from distill import agreement, windows

from kartsim_gym import KARTSIM_COMMIT, actions, observation
from kartsim_gym.baselines.student import distillation_loss, greedy
from kartsim_gym.baselines.vision_variants import VisionVariant
from kartsim_gym.camera_rgb import CameraRGBEnv, SpeedCameraEnv
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

VARIANTS = ("camera", "speed", "gru")
HISTORY = 4
BATCH = 64
LR = 1e-3
SPEED = observation.index("forward_speed")  # Already scaled by the simulator; keep the sign.
RACE_SEED = 999


@dataclass
class Split:
    frames: torch.Tensor
    speed: torch.Tensor
    labels: torch.Tensor
    index: torch.Tensor

    def predict(self, model, index):
        frames = self.frames[index]
        if model.variant == "speed":
            return model(frames, self.speed[index])
        return model(frames)


def load_split(folder, races, split):
    frames, speeds, labels = [], [], []
    for row in races:
        if row["split"] != split:
            continue
        path = folder / row["file"]
        if (
            path.name != row["file"]
            or path.suffix != ".npz"
            or path.is_symlink()
            or file_sha256(path) != row["sha256"]
        ):
            raise ValueError(f"invalid dataset file: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            x, state, y = data["camera_rgb"], data["state"], data["logits"]
        n = row["decisions"]
        if (
            n < 1
            or x.shape not in ((n, 27, 48, 3), (n, 54, 96, 3))
            or (frames and x.shape[1:] != frames[0].shape[1:])
            or x.dtype != np.uint8
            or state.shape != (n, OBS_DIM)
            or state.dtype != np.float32
            or not np.isfinite(state[:, SPEED]).all()
            or y.shape != (n, sum(actions.HEADS))
            or y.dtype != np.float32
            or not np.isfinite(y).all()
        ):
            raise ValueError(f"invalid or unaligned episode: {path.name}")
        frames.append(torch.from_numpy(x))
        speeds.append(torch.from_numpy(state[:, SPEED].copy()))
        labels.append(torch.from_numpy(y))
    index = windows([len(x) for x in frames], HISTORY)
    return Split(torch.cat(frames), torch.cat(speeds), torch.cat(labels), index)


def train(variant, split, epochs, seed, dest):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = VisionVariant(variant, history=HISTORY)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    updates = 0
    for _ in range(epochs):
        for ids in torch.randperm(len(split.index), generator=shuffle).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            predictions = split.predict(model, split.index[ids])
            loss = distillation_loss(predictions, split.labels[ids])
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            optimizer.step()
            updates += 1
    torch.save(
        {
            "variant": variant,
            "history": HISTORY,
            "shape": tuple(split.frames.shape[1:]),
            "weights": model.state_dict(),
        },
        dest,
    )
    return updates


@torch.no_grad()
def validate(model, split):
    output = torch.cat([split.predict(model, batch) for batch in split.index.split(BATCH)])
    return {
        "kl": distillation_loss(output, split.labels).item(),
        **agreement(greedy(output), greedy(split.labels)),
    }


@torch.no_grad()
def rollout(track, model, shape, steer):
    """Run one fresh official start, matching the steering intervention in distill.py."""
    height, width, _ = shape
    hybrid = model.variant == "speed"
    env_type = SpeedCameraEnv if hybrid else CameraRGBEnv
    frames = deque(maxlen=model.history)
    speeds = deque(maxlen=model.history)
    with env_type(track, width=width, height=height, auto_setup=False) as env:
        if env.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("simulator checkout changed")
        frame, _ = env.reset(seed=RACE_SEED)
        n = forced = changed = 0
        while True:
            if frame.shape != shape:
                raise ValueError("evaluation shape differs from training data")
            repeats = model.history if n == 0 else 1
            frames.extend([torch.from_numpy(frame)] * repeats)
            x = torch.stack(list(frames))[None]
            if isinstance(env, SpeedCameraEnv):
                speeds.extend([env.forward_speed()] * repeats)
                logits = model(x, torch.tensor([list(speeds)], dtype=torch.float32))
            else:
                logits = model(x)
            choice = greedy(logits)[0].numpy()
            if steer and 100 <= n < 108:
                forced += 1
                changed += int(choice[0] != steer)
                choice[0] = steer
            frame, _, term, trunc, info = env.step(choice)
            n += 1
            if term or trunc:
                return {
                    "outcome": info["outcome"],
                    "progress_m": round(info["progress"], 3),
                    "seconds": info["race_time"] if info["finished"] else None,
                    "decisions": n,
                    "forced": forced,
                    "changed": changed,
                }


def compare(data: Path, out: Path, epochs: int = 8, seed: int = 1):
    """Train on all training episodes; evaluate only the final saved weights on CPU."""
    if epochs < 1 or seed < 0:
        raise ValueError("need positive epochs and a nonnegative seed")
    manifest = data / "dataset.json"
    meta = json.loads(manifest.read_text())
    if (
        meta["schema"] != "aligned-teacher-v1"
        or meta["pin"] != KARTSIM_COMMIT
        or meta["checkout"] != KARTSIM_COMMIT
    ):
        raise ValueError("incompatible dataset or simulator")
    races = meta["races"]
    if (
        {r["split"] for r in races} != {"train", "validation"}
        or len({r["sha256"] for r in races}) != len(races)
        or len({r["file"] for r in races}) != len(races)
    ):
        raise ValueError("need distinct training and validation races")
    torch.set_num_threads(1)
    training = load_split(data, races, "train")
    validation = load_split(data, races, "validation")
    shape = tuple(training.frames.shape[1:])
    if shape != tuple(validation.frames.shape[1:]):
        raise ValueError("training and validation camera shapes differ")
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "vision-ablation-v1",
        "dataset_sha256": file_sha256(manifest),
        "teacher_sha256": meta["teacher_sha256"],
        "pin": KARTSIM_COMMIT,
        "track": meta["track"],
        "seed": seed,
        "race_seed": RACE_SEED,
        "shape": shape,
        "history": HISTORY,
        "epochs": epochs,
        "batch_size": BATCH,
        "lr": LR,
        "torch": str(torch.__version__),
        "train_samples": len(training.index),
        "validation_samples": len(validation.index),
        "results": {},
    }
    for variant in VARIANTS:
        path = out / f"{variant}.pt"
        updates = train(variant, training, epochs, seed, path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = VisionVariant(saved["variant"], history=saved["history"])
        model.load_state_dict(saved["weights"])
        model.eval()
        result = {
            "sha256": file_sha256(path),
            "parameters": sum(p.numel() for p in model.parameters()),
            "updates": updates,
            "validation": validate(model, validation),
            "races": {
                actions.STEER[s]: rollout(meta["track"], model, saved["shape"], s)
                for s in (0, 1, 2)
            },
        }
        report["results"][variant] = result
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(variant, result, flush=True)


if __name__ == "__main__":
    tyro.cli(compare)
