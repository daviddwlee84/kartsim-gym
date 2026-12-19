"""Compare speed and speed + past executed actions on one frozen camera policy."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from distill import agreement
from vision_ablation import BATCH, HISTORY, LR, RACE_SEED, load_split

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines.action_history import PAST, ActionResidual, encode_actions, past_actions
from kartsim_gym.baselines.student import Student, distillation_loss, greedy
from kartsim_gym.camera_rgb import SpeedCameraEnv
from kartsim_gym.manifest import file_sha256

FORCE = range(100, 108)


@dataclass
class Examples:
    camera: torch.Tensor
    speed: torch.Tensor
    past: torch.Tensor
    labels: torch.Tensor

    def predict(self, model, ids):
        past = self.past[ids] if model.use_actions else None
        return model(self.camera[ids], self.speed[ids], past)


@torch.no_grad()
def prepare(data, rows, split, base, shape):
    # load_split checks each race hash, extracts only signed speed from state and
    # builds per-race frame windows. Shift recorded commands BEFORE concatenation.
    samples = load_split(data, rows, split)
    if tuple(samples.frames.shape[1:]) != shape:
        raise ValueError("camera shape differs from checkpoint")
    histories = []
    for row in rows:
        if row["split"] != split:
            continue
        with np.load(data / row["file"], allow_pickle=False) as race:
            executed = torch.from_numpy(race["actions"])
        if len(executed) != row["decisions"]:
            raise ValueError("unaligned executed actions")
        histories.append(past_actions(executed))
    logits = torch.cat([base(samples.frames[idx]) for idx in samples.index.split(BATCH)])
    return Examples(logits, samples.speed[samples.index], torch.cat(histories), samples.labels)


def train(models, train_set, epochs, seed):
    optimizers = [torch.optim.Adam(model.parameters(), lr=LR) for model in models]
    shuffle = torch.Generator().manual_seed(seed)
    updates = 0
    for _ in range(epochs):
        for ids in torch.randperm(len(train_set.labels), generator=shuffle).split(BATCH):
            for model, optimizer in zip(models, optimizers, strict=True):
                optimizer.zero_grad(set_to_none=True)
                loss = distillation_loss(train_set.predict(model, ids), train_set.labels[ids])
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                loss.backward()
                optimizer.step()
            updates += 1
    return updates


@torch.no_grad()
def validate(model, examples):
    logits = examples.predict(model, slice(None))
    return {
        "kl": distillation_loss(logits, examples.labels).item(),
        **agreement(greedy(logits), greedy(examples.labels)),
    }


@torch.no_grad()
def rollout(track, base, model, shape, steer):
    frames = deque(maxlen=HISTORY)
    speeds = deque(maxlen=HISTORY)
    past = torch.zeros(1, PAST, sum(actions.HEADS)) if model.use_actions else None
    with SpeedCameraEnv(track, width=shape[1], height=shape[0], auto_setup=False) as env:
        if env.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("simulator checkout changed")
        frame, _ = env.reset(seed=RACE_SEED)
        n = forced = changed = 0
        while True:
            if frame.shape != shape:
                raise ValueError("unexpected camera shape")
            repeats = HISTORY if not n else 1
            frames.extend([torch.from_numpy(frame)] * repeats)
            speeds.extend([env.forward_speed()] * repeats)
            camera = base(torch.stack(list(frames))[None])
            choice = greedy(model(camera, torch.tensor([list(speeds)], dtype=torch.float32), past))
            if steer and n in FORCE:
                forced += 1
                changed += int(choice[0, 0] != steer)
                choice[0, 0] = steer
            frame, _, term, trunc, info = env.step(choice[0].numpy())
            if past is not None:
                past = torch.cat((past[:, 1:], encode_actions(choice)[:, None]), dim=1)
            n += 1
            if term or trunc:
                return {
                    "outcome": info["outcome"],
                    "progress_m": round(info["progress"], 3),
                    "seconds": info["race_time"] if info["finished"] else None,
                    "decisions": n,
                    "forced": forced,
                    "changed": changed,
                    "noop": forced - changed,
                }


def compare(data: Path, initial: Path, out: Path, epochs: int = 2, seed: int = 1):
    """Train both residuals on shared batches; score only the final weights."""
    if epochs < 1 or seed < 0:
        raise ValueError("need positive epochs and nonnegative seed")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    manifest = data / "dataset.json"
    meta = json.loads(manifest.read_text())
    rows = meta["races"]
    if (
        meta["schema"] != "aligned-teacher-v1"
        or meta["pin"] != KARTSIM_COMMIT
        or meta["checkout"] != KARTSIM_COMMIT
        or {r["split"] for r in rows} != {"train", "validation"}
        or len({r["sha256"] for r in rows}) != len(rows)
    ):
        raise ValueError(
            "expected pinned teacher demos with distinct training and validation races"
        )
    saved = torch.load(initial, weights_only=True, map_location="cpu")
    if (saved["mode"], saved["history"], saved["stats"]) != ("camera_rgb", HISTORY, None):
        raise ValueError("expected a four-frame camera student")
    shape = saved["shape"]
    base = Student("camera_rgb", HISTORY).requires_grad_(False).eval()
    base.load_state_dict(saved["weights"])
    out.mkdir(parents=True, exist_ok=False)
    training = prepare(data, rows, "train", base, shape)
    validation = prepare(data, rows, "validation", base, shape)
    models = {
        "speed": ActionResidual(HISTORY, False),
        "speed_actions": ActionResidual(HISTORY, True),
    }
    updates = train(models.values(), training, epochs, seed)
    report = {
        "schema": "action-history-v1",
        "dataset_sha256": file_sha256(manifest),
        "base_sha256": file_sha256(initial),
        "teacher_sha256": meta["teacher_sha256"],
        "pin": KARTSIM_COMMIT,
        "track": meta["track"],
        "seed": seed,
        "race_seed": RACE_SEED,
        "forced_decisions": list(FORCE),
        "shape": shape,
        "history": HISTORY,
        "past_actions": PAST,
        "epochs": epochs,
        "batch_size": BATCH,
        "lr": LR,
        "torch": str(torch.__version__),
        "train_samples": len(training.labels),
        "validation_samples": len(validation.labels),
        "results": {},
    }
    for name, model in models.items():
        model.eval()
        path = out / f"{name}.pt"
        torch.save(
            {
                "base_sha256": report["base_sha256"],
                "history": HISTORY,
                "use_actions": model.use_actions,
                "weights": model.state_dict(),
            },
            path,
        )
        result = {
            "sha256": file_sha256(path),
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "updates": updates,
            "validation": validate(model, validation),
            "races": {
                actions.STEER[s]: rollout(meta["track"], base, model, shape, s) for s in (0, 1, 2)
            },
        }
        report["results"][name] = result
        print(name, result, flush=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(compare)
