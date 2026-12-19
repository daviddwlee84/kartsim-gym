"""Block-mixed DAgger on one development layout; score only parent and final weights."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import tyro
from dagger_study import HISTORY, MODE, evaluate
from distill import load_split, student_policy
from torch.nn import functional as F
from verified_dagger import combine, pack

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines import ppo
from kartsim_gym.baselines.student import Student, distillation_loss, greedy
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"
BLOCKS = (64, 96, 128)
TEACHER_BLOCK = 32
PREFIX = (112, 176)  # Sampled teacher, upper bound exclusive. Not training targets.
STEPS = 8192
UPDATES = 384
BATCH = 64
LR = 0.00006
SEED = 601
STEER_WEIGHT = 3


def _check_steer_weight(weight: int) -> None:
    if type(weight) is not int or weight not in (1, 3):
        raise ValueError("steer_weight must be 1 (equal KL) or 3 (steering emphasis)")


@torch.no_grad()
def collect(env, teacher, checkpoint, block, seed):
    """Keep full pre-action RGB context across handoffs, never across starts."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    parts, episodes = [], []
    remaining = STEPS
    while remaining:
        with torch.random.fork_rng(devices=[]):
            act = student_policy(checkpoint)
        frame, info = env.reset(seed=seed)
        prefix = int(rng.integers(*PREFIX))
        frames, labels = [], []
        student_steps = 0
        for i in range(remaining):
            if (info["decision_id"], info["sim_time_ms"]) != (i, i * 32):
                raise RuntimeError("misaligned pre-action label")
            proposal = act(frame)
            state = torch.from_numpy(env.teacher_state()[None])
            logits = teacher.actor(teacher.norm(state))
            frames.append(frame)
            labels.append(logits[0])
            if i < prefix:
                choice = teacher.act(state, deterministic=False)[0][0].numpy()
            elif (i - prefix) % (block + TEACHER_BLOCK) < block:
                choice = proposal
                student_steps += 1
            else:
                choice = greedy(logits)[0].numpy()
            frame, _, term, trunc, info = env.step(choice)
            if term or trunc:
                break
        count = len(frames)
        remaining -= count
        if count > prefix:
            parts.append(pack(frames, labels, prefix))
        episodes.append(
            {
                "steps": count,
                "prefix_steps": min(prefix, count),
                "student_steps": student_steps,
                "teacher_block_steps": max(0, count - prefix) - student_steps,
                "outcome": info.get("outcome", "budget_cut"),
            }
        )
    if not parts:
        raise RuntimeError("no post-prefix targets")
    return combine(parts), episodes


def steering_loss(pred, target, steer_weight: int = STEER_WEIGHT):
    """Weight only the steering head; keep the sum of head weights normalised."""
    _check_steer_weight(steer_weight)
    if steer_weight == 1:
        return distillation_loss(pred, target)
    n = actions.HEADS[0]
    steering = F.kl_div(
        pred[:, :n].log_softmax(-1),
        target[:, :n].detach().log_softmax(-1),
        log_target=True,
        reduction="batchmean",
    )
    heads = len(actions.HEADS)
    extra = steer_weight - 1
    return (heads * distillation_loss(pred, target) + extra * steering) / (heads + extra)


def fit(checkpoint, base, accumulated, seed, dest, *, steer_weight: int = STEER_WEIGHT):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Student(MODE, HISTORY)
    model.load_state_dict(saved["weights"])
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    rng = torch.Generator().manual_seed(seed)
    x, y, idx = combine([base, *accumulated])
    clean = len(base[1])
    for _ in range(UPDATES):
        demo = torch.randint(clean, (BATCH // 4,), generator=rng)
        fresh = torch.randint(clean, len(y), (BATCH - len(demo),), generator=rng)
        ids = torch.cat([demo, fresh])
        optimizer.zero_grad(set_to_none=True)
        loss = steering_loss(model(x[idx[ids]]), y[ids], steer_weight)
        if not torch.isfinite(loss):
            raise ValueError("non-finite training loss")
        loss.backward()
        optimizer.step()
    torch.save({**saved, "weights": model.state_dict()}, dest)


def pilot(
    data: Path,
    teacher: Path,
    study: Path,
    out: Path,
    seed: int = SEED,
    steer_weight: int = STEER_WEIGHT,
):
    """Use the seed-101 study and local demos. Steering KL gets 1 or 3 votes per update."""
    _check_steer_weight(steer_weight)
    if seed < 0 or seed + len(BLOCKS) > 2**64:
        raise ValueError("round seeds must be unsigned 64-bit integers")
    if {74, 999}.intersection(range(seed, seed + len(BLOCKS))):
        raise ValueError("round seed overlaps validation or evaluation")
    started = time.monotonic()
    torch.set_num_threads(1)
    initial = study / "dagger-3.pt"
    parent = json.loads((study / "summary.json").read_text())
    meta = json.loads((data / "dataset.json").read_text())
    saved = torch.load(initial, map_location="cpu", weights_only=True)
    if not (
        parent["seed"] == 101
        and parent["track"] == meta["track"] == TRACK
        and parent["rounds"][2]["dagger"]["fit"]["sha256"] == file_sha256(initial)
        and (saved["mode"], saved["history"], saved["shape"]) == (MODE, HISTORY, (27, 48, 3))
        and saved["stats"] is None
        and meta["schema"] == "aligned-teacher-v1"
        and meta["pin"] == meta["checkout"] == parent["base"]["pin"] == KARTSIM_COMMIT
        and meta["teacher_sha256"] == parent["base"]["teacher_sha256"] == file_sha256(teacher)
    ):
        raise ValueError("incompatible student, teacher, track or simulator")
    races = meta["races"]
    if [(r["seed"], r["split"]) for r in races] != [
        (71, "train"),
        (72, "train"),
        (73, "train"),
        (74, "validation"),
    ]:
        raise ValueError("unexpected demonstration split")
    x, y, idx = load_split(data, races, "train", MODE, HISTORY)
    # As in the strict pilot, no target history touches the development intervention.
    keep = torch.cat(
        [torch.arange(r["decisions"]) >= 108 + HISTORY - 1 for r in races if r["split"] == "train"]
    )
    base = x, y[keep], idx[keep]
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "camera-block-dagger-v1",
        "track": TRACK,
        "pin": KARTSIM_COMMIT,
        "torch": str(torch.__version__),
        "seed": seed,
        "parent_seed": parent["seed"],
        "parent_sha256": file_sha256(initial),
        "teacher_sha256": file_sha256(teacher),
        "data_sha256": file_sha256(data / "dataset.json"),
        "archive_matches_parent": [
            a["sha256"] == b["sha256"] for a, b in zip(races, parent["base"]["races"], strict=True)
        ],
        "demo_targets": len(base[1]),
        "prefix_range": PREFIX,
        "teacher_block": TEACHER_BLOCK,
        "steps_per_round": STEPS,
        "updates_per_round": UPDATES,
        "batch": BATCH,
        "demo_per_batch": BATCH // 4,
        "steer_weight": steer_weight,
        "lr": LR,
        "eval_seed": 999,
        "rounds": [],
        "results": {},
    }
    expert = ppo.load(teacher)[0].eval()
    checkpoint = initial
    accumulated = []
    with TeacherCameraEnv(TRACK, width=48, height=27, auto_setup=False) as env:
        if env.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("simulator checkout changed")
        options = {} if steer_weight == STEER_WEIGHT else {"steer_weight": steer_weight}
        for round_seed, block in enumerate(BLOCKS, start=seed):
            fresh, episodes = collect(env, expert, checkpoint, block, round_seed)
            accumulated.append(fresh)
            dest = out / f"block-{block}.pt"
            fit(checkpoint, base, accumulated, round_seed, dest, **options)
            row = {
                "seed": round_seed,
                "student_block": block,
                "episodes": episodes,
                "new_targets": len(fresh[1]),
                "sha256": file_sha256(dest),
            }
            report["rounds"].append(row)
            print(row, flush=True)
            checkpoint = dest
    # No training decisions or checkpoint selection depend on either evaluation.
    for name, path in (("parent", initial), ("final", checkpoint)):
        report["results"][name] = evaluate(TRACK, path)
        print(name, report["results"][name], flush=True)
    report["elapsed_s"] = round(time.monotonic() - started, 2)
    with (out / "summary.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    tyro.cli(pilot)
