"""Distil a stateful GRU on complete camera races and ablate memory at deployment."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import tyro

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines.long_memory import FRAME_SHAPE, LongMemoryStudent, MemoryPolicy
from kartsim_gym.baselines.student import Student, distillation_loss, greedy
from kartsim_gym.manifest import file_sha256

if __package__:
    from .distill import agreement, load_split, rollout
else:
    from distill import agreement, load_split, rollout

HORIZON = 96
LR = 0.002


def load_camera(parent, manifest):
    # Require provenance for the frozen encoder, including its validation split.
    summary = json.loads(parent.with_name("summary.json").read_text())
    if summary["dataset_sha256"] != file_sha256(manifest) or summary["results"]["camera_rgb"][
        "sha256"
    ] != file_sha256(parent):
        raise ValueError("parent does not match the dataset or checkpoint hash")
    saved = torch.load(parent, weights_only=True, map_location="cpu")
    if (saved["mode"], saved["history"], saved["shape"]) != ("camera_rgb", 1, FRAME_SHAPE):
        raise ValueError("expected a single-frame 48x27 camera checkpoint")
    camera = Student("camera_rgb", 1)
    camera.load_state_dict(saved["weights"])
    return camera


def episodes(model, data, races, split):
    result = []
    for row in races:
        if row["split"] == split:
            frames, labels, _ = load_split(data, [row], split, "camera_rgb", 1)
            features = torch.cat([model.encode(chunk) for chunk in frames.split(HORIZON)])
            result.append((features, labels))
    return result


def train(model, races, epochs):
    model.train()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=LR)
    updates = 0
    for _ in range(epochs):
        for features, labels in races:
            hidden = None
            for x, y in zip(features.split(HORIZON), labels.split(HORIZON), strict=True):
                optimizer.zero_grad(set_to_none=True)
                logits, hidden = model.from_features(x, hidden)
                hidden = hidden.detach()  # Truncate gradients, not memory.
                loss = distillation_loss(logits, y)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
    return updates


@torch.inference_mode()
def validation(model, races):
    """Compare identical observations, including a probe with a common 96-frame suffix."""
    model.eval()
    carried, scrubbed, targets, probes = [], [], [], []
    for features, labels in races:
        full, _ = model.from_features(features)
        carried.append(full)
        # Batch independent length-one sequences to reset every decision.
        scrubbed.append(model.from_features(features[:, None])[0][:, 0])
        targets.append(labels)
        # Remove only history BEFORE each complete block after the first.
        for end in range(2 * HORIZON, len(features) + 1, HORIZON):
            recent, _ = model.from_features(features[end - HORIZON : end])
            probes.append((full[end - 1], recent[-1]))
    expected = torch.cat(targets)
    metrics = {}
    for name, outputs in (("carried", carried), ("scrubbed", scrubbed)):
        logits = torch.cat(outputs)
        metrics[name] = {
            "kl": distillation_loss(logits, expected).item(),
            **agreement(greedy(logits), greedy(expected)),
        }
    if probes:
        past, recent = (torch.stack(group) for group in zip(*probes, strict=True))
        metrics["common_suffix"] = {
            "frames": HORIZON,
            "samples": len(probes),
            "mean_abs_logit_delta": (past - recent).abs().mean().item(),
            "changed_actions": (greedy(past) != greedy(recent)).any(1).sum().item(),
        }
    return metrics


def pilot(data: Path, parent: Path, out: Path, epochs: int = 4, seed: int = 1):
    """Use the single-frame distill.py checkpoint and its adjacent summary.json."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    started = time.monotonic()
    manifest = data / "dataset.json"
    dataset = json.loads(manifest.read_text())
    races = dataset["races"]
    if (
        epochs < 1
        or dataset["schema"] != "aligned-teacher-v1"
        or dataset["pin"] != KARTSIM_COMMIT
        or dataset["checkout"] != KARTSIM_COMMIT
        or {r["split"] for r in races} != {"train", "validation"}
        or len({r["sha256"] for r in races}) != len(races)
    ):
        raise ValueError("need positive epochs and distinct train/validation races at the pin")
    model = LongMemoryStudent(load_camera(parent, manifest))
    out.mkdir(parents=True, exist_ok=False)
    training = episodes(model, data, races, "train")
    start_train = time.monotonic()
    updates = train(model, training, epochs)
    train_s = time.monotonic() - start_train
    checkpoint = out / "final.pt"
    torch.save({"weights": model.state_dict(), "shape": FRAME_SHAPE}, checkpoint)
    valid = episodes(model, data, races, "validation")
    results = {}
    report = {
        "schema": "camera-long-memory-v1",
        "pin": KARTSIM_COMMIT,
        "track": dataset["track"],
        "dataset_sha256": file_sha256(manifest),
        "teacher_sha256": dataset["teacher_sha256"],
        "parent_sha256": file_sha256(parent),
        "checkpoint_sha256": file_sha256(checkpoint),
        "torch": str(torch.__version__),
        "seed": seed,
        "epochs": epochs,
        "lr": LR,
        "tbptt": HORIZON,
        "train_lengths": [len(x) for x, _ in training],
        "validation_lengths": [len(x) for x, _ in valid],
        "updates": updates,
        "train_s": round(train_s, 3),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "validation": validation(model, valid),
        "rollout": "Seed 999, official start, force only steering at decisions [100,108).",
        "results": results,
    }
    for name, scrub in (("carried", False), ("scrubbed", True)):
        results[name] = {}
        for condition, steer in (("clean", 0), ("left", 1), ("right", 2)):
            policy = MemoryPolicy(model, scrub=scrub)
            race = rollout(dataset["track"], "camera_rgb", policy, steer)
            results[name][condition] = race
            print(name, condition, race, flush=True)
    report["elapsed_s"] = round(time.monotonic() - started, 3)
    with (out / "summary.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    tyro.cli(pilot)
