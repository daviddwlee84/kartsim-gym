"""Compare state and image students on matched demonstrations and closed-loop races."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import tyro

from kartsim_gym import KARTSIM_COMMIT, KartSimEnv, actions
from kartsim_gym.baselines import ppo
from kartsim_gym.baselines.student import Student, distillation_loss, greedy
from kartsim_gym.camera_rgb import CameraRGBEnv
from kartsim_gym.manifest import file_sha256
from kartsim_gym.sensor_rgb import SensorRGB, sensor_frame

MODES = ("state", "sensor_rgb", "camera_rgb")


def windows(lengths, history):
    """Indices oldest to newest; repeat the initial frame instead of crossing episodes."""
    if history < 1 or not lengths or min(lengths) < 1:
        raise ValueError("need non-empty races and a positive history")
    start = 0
    result = []
    for n in lengths:
        idx = torch.arange(n)[:, None] - torch.arange(history - 1, -1, -1)
        result.append(start + idx.clamp_min(0))
        start += n
    return torch.cat(result)


def load_split(folder, races, split, mode, history):
    frames, labels = [], []
    for row in races:
        if row["split"] != split:
            continue
        path = folder / row["file"]
        if path.resolve().parent != folder.resolve() or file_sha256(path) != row["sha256"]:
            raise ValueError(f"invalid dataset file: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            if mode == "sensor_rgb":
                x = np.stack([sensor_frame(s, 48) for s in data["state"]])
            else:
                x = data[mode]
            y = data["logits"]
            if len(x) != row["decisions"] or y.shape != (len(x), sum(actions.HEADS)):
                raise ValueError("unaligned race")
            frames.append(torch.from_numpy(x))
            labels.append(torch.from_numpy(y))
    index = windows([len(x) for x in frames], history)
    return torch.cat(frames), torch.cat(labels), index


def prepared(x, stats):
    if stats is None:
        return x
    return ((x - stats[0]) / stats[1]).clamp(-8, 8)


def agreement(predicted, expected):
    match = predicted == expected
    return {
        "exact": match.all(1).float().mean().item(),
        "by_head": dict(zip(actions.HEAD_NAMES, match.float().mean(0).tolist(), strict=True)),
    }


@torch.no_grad()
def validation(model, frames, labels, idx):
    model.eval()
    output = torch.cat([model(frames[batch]) for batch in idx.split(64)])
    return {
        "kl": distillation_loss(output, labels).item(),
        **agreement(greedy(output), greedy(labels)),
    }


def train(
    folder,
    races,
    mode,
    history,
    epochs,
    batch_size,
    seed,
    dest,
    *,
    initial=None,
    device="cpu",
    lr=1e-3,
):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    x, y, idx = load_split(folder, races, "train", mode, history)
    vx, vy, vidx = load_split(folder, races, "validation", mode, history)
    stats = (x.mean(0), x.std(0, unbiased=False).clamp_min(1e-3)) if mode == "state" else None
    x, vx = prepared(x, stats), prepared(vx, stats)
    model = Student(mode, history)
    if initial is not None:
        saved = torch.load(initial, map_location="cpu", weights_only=True)
        if (saved["mode"], saved["history"], saved["shape"]) != (mode, history, tuple(x.shape[1:])):
            raise ValueError("incompatible initial student")
        if mode == "state":
            raise ValueError("incremental training requires fixed image preprocessing")
        model.load_state_dict(saved["weights"])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    started = time.monotonic()
    updates = 0
    for _ in range(epochs):
        for ids in torch.randperm(len(idx), generator=shuffle).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = distillation_loss(model(x[idx[ids]].to(device)), y[ids].to(device))
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            optimizer.step()
            updates += 1
    elapsed = time.monotonic() - started
    model.cpu()
    torch.save(
        {
            "mode": mode,
            "history": history,
            "weights": model.state_dict(),
            "stats": stats,
            "shape": tuple(x.shape[1:]),
        },
        dest,
    )
    return {
        "majority": agreement(greedy(y).mode(dim=0).values, greedy(vy)),
        "updates": updates,
        "train_samples": len(idx),
        "validation_samples": len(vidx),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_s": round(elapsed, 2),
        "validation": validation(model, vx, vy, vidx),
        "sha256": file_sha256(dest),
    }


def student_policy(path: Path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = Student(saved["mode"], saved["history"])
    model.load_state_dict(saved["weights"])
    model.eval()
    frames = deque(maxlen=saved["history"])

    @torch.no_grad()
    def act(obs):
        if obs.shape != saved["shape"]:
            raise ValueError("evaluation shape differs from training data")
        current = torch.from_numpy(obs)
        if not frames:
            frames.extend([current] * saved["history"])
        else:
            frames.append(current)
        return greedy(model(prepared(torch.stack(list(frames))[None], saved["stats"])))[0].numpy()

    return act


def rollout(track, mode, act, steer):
    if mode == "camera_rgb":
        env = CameraRGBEnv(track, width=48, height=27, auto_setup=False)
    else:
        env = KartSimEnv(track, mode="eval", auto_setup=False)
        if mode == "sensor_rgb":
            env = SensorRGB(env, 48)
    with env:
        obs, _ = env.reset(seed=999)
        n = forced = changed = 0
        while True:
            choice = act(obs).copy()
            if steer and 100 <= n < 108:
                forced += 1
                changed += int(choice[0] != steer)
                choice[0] = steer
            obs, _, term, trunc, info = env.step(choice)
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


def compare(
    data: Path,
    teacher: Path,
    out: Path,
    epochs: int = 8,
    batch_size: int = 64,
    seed: int = 1,
    history: int = 4,
):
    """Pilot: matched example order, fixed number of updates, no validation selection."""
    if min(epochs, batch_size, history) < 1:
        raise ValueError("epochs, batch size and history must be positive")
    manifest = data / "dataset.json"
    dataset = json.loads(manifest.read_text())
    if dataset["schema"] != "aligned-teacher-v1" or dataset["pin"] != KARTSIM_COMMIT:
        raise ValueError("wrong data format or simulator version")
    if dataset["checkout"] != KARTSIM_COMMIT:
        raise ValueError("teacher data collected with a different simulator checkout")
    if dataset["teacher_sha256"] != file_sha256(teacher):
        raise ValueError("wrong teacher")
    races = dataset["races"]
    if {r["split"] for r in races} != {"train", "validation"} or len(
        {r["sha256"] for r in races}
    ) != len(races):
        raise ValueError("need distinct training and validation races")
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    track = dataset["track"]
    report = {
        "dataset_sha256": file_sha256(manifest),
        "track": track,
        "seed": seed,
        "epochs": epochs,
        "history": history,
        "batch_size": batch_size,
        "torch": str(torch.__version__),
        "results": {},
    }
    teacher_policy = ppo.load(teacher)[0].as_policy(True)
    for mode in ("teacher", *MODES):
        target = out / f"{mode}.pt"
        result = (
            {}
            if mode == "teacher"
            else train(data, races, mode, history, epochs, batch_size, seed, target)
        )
        result["races"] = {}
        for steer in (0, 1, 2):
            act = (
                (lambda obs: teacher_policy(obs[None])[0])
                if mode == "teacher"
                else student_policy(target)
            )
            result["races"][actions.STEER[steer]] = rollout(track, mode, act, steer)
        report["results"][mode] = result
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(mode, result, flush=True)


if __name__ == "__main__":
    tyro.cli(compare)
