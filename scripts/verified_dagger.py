"""One matched DAgger update round: uniform vs verified recovery sampling."""

from __future__ import annotations

import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import tyro
from dagger_study import HISTORY, MODE, evaluate
from distill import load_split, student_policy, windows
from recovery_audit import STEP_MS, WINDOW_MS, paired, window

from kartsim_gym import KARTSIM_COMMIT, actions, observation
from kartsim_gym.baselines import ppo
from kartsim_gym.baselines.student import Student, distillation_loss, greedy
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.manifest import file_sha256

CASES = ((80, 1), (80, 2), (120, 1), (120, 2))
STRICT_CASES = tuple((i, s) for i in (48, 72, 88, 112, 136, 192) for s in (1, 2))
SPEED = observation.index("forward_speed")
WALL = observation.index("wall_contact")
HORIZON = WINDOW_MS // STEP_MS
SEARCH = 800
SEED = 501
BATCH = 32
UPDATES = 128
LR = 0.0001


def pack(frames, labels, first):
    """Keep the pre-action history of the first target, but no earlier targets."""
    if len(frames) != len(labels) or not HISTORY - 1 <= first < len(frames):
        raise ValueError("missing aligned history")
    start = first - HISTORY + 1
    x = torch.from_numpy(np.stack(frames[start:]))
    y = torch.stack(labels[first:])
    return x, y, windows([len(x)], HISTORY)[HISTORY - 1 :]


def endpoint(info, origin):
    return info.get("finished", False) or info["progress"] - origin >= 100


def difficulty(i, state, strict):
    kmh = state[SPEED] * 216
    if strict:
        return i >= 200 and (kmh < 45 or (state[WALL] and kmh < 90))
    return kmh < 45 or state[WALL]


@torch.no_grad()
def collect(env, teacher, student, start, steer, seed, *, strict=False):
    """Play through the difficulty, then replay applied actions to the exact branch."""
    if strict and start < 108 and start + 8 > 100:
        raise ValueError("training disturbance overlaps the development intervention")
    frame, info = env.reset(seed=seed)
    packets = [info]
    trace = sha256(frame)
    first = max(108, start + 8) + HISTORY - 1
    row = {
        "start": start,
        "steer": actions.STEER[steer],
        "seed": seed,
        "forced": 0,
        "changed": 0,
        "verified": False,
    }
    frames, labels, applied = [], [], []
    branch = None
    for i in range(SEARCH + HORIZON):
        state = env.teacher_state()
        if branch is None and first <= i < SEARCH and difficulty(i, state, strict):
            branch, origin, snapshot = i, info["progress"], state.copy()
            row.update(
                branch=i, progress_m=origin, kmh=float(state[SPEED]) * 216, wall=bool(state[WALL])
            )
        choice = student(frame).copy()
        if start <= i < start + 8:
            row["forced"] += 1
            row["changed"] += int(choice[0] != steer)
            choice[0] = steer
        frames.append(frame)
        labels.append(teacher.actor(teacher.norm(torch.from_numpy(state[None])))[0])
        applied.append(choice)
        frame, _, term, trunc, info = env.step(choice)
        packets.append(info)
        trace.update(frame)
        if i + 1 == start + 8 and not row["changed"]:
            break
        if branch is not None and endpoint(info, origin):
            row["student_hit_ms"] = info["sim_time_ms"] - packets[branch]["sim_time_ms"]
            break
        if term or trunc or i + 1 == (SEARCH if branch is None else branch + HORIZON):
            break

    row.update(trajectory_sha256=trace.hexdigest(), student_queries=len(labels))
    if row["forced"] != 8 or not row["changed"]:
        row["status"] = "partial" if row["forced"] != 8 else "no_op"
        return row, None, None
    if branch is None:
        row["status"] = "no_branch"
        return row, pack(frames, labels, first) if len(frames) > first else None, None
    row.update(student_gain_m=info["progress"] - origin, student_steps=len(frames) - branch)
    control = window(packets, branch)
    frame, info = env.reset(seed=seed)
    for j, action in enumerate(applied[:branch]):
        if strict and not np.array_equal(frame, frames[j]):
            raise RuntimeError(f"replay diverged at decision {j}")
        frame, _, term, trunc, info = env.step(action)
        if term or trunc:
            raise RuntimeError("replay terminated before branch")
    if (
        info["decision_id"] != branch
        or info["sim_time_ms"] != packets[branch]["sim_time_ms"]
        or info["progress"] != origin
        or not np.array_equal(env.teacher_state(), snapshot)
        or not np.array_equal(frame, frames[branch])
    ):
        raise RuntimeError("replay diverged at branch")

    # The first recovery target is also a student-visited state. Count it only once.
    recovery_frames = frames[branch - HISTORY + 1 : branch]
    recovery_labels = labels[branch - HISTORY + 1 : branch]
    continuation = [info]
    for _ in range(HORIZON):
        logits = teacher.actor(teacher.norm(torch.from_numpy(env.teacher_state()[None])))
        recovery_frames.append(frame)
        recovery_labels.append(logits[0])
        frame, _, term, trunc, info = env.step(greedy(logits)[0].numpy())
        continuation.append(info)
        if endpoint(info, origin) or term or trunc:
            break
    expert = window(continuation, 0)
    status = paired(control["success"], expert["success"])
    row.update(
        teacher_gain_m=info["progress"] - origin,
        teacher_ms=expert["exposure_ms"],
        teacher_finished=info.get("finished", False),
        teacher_queries=len(continuation) - 1,
        control=control,
        expert=expert,
        status=status,
        verified=status == "save" if strict else expert["success"] is True,
    )
    recovery = None
    if row["verified"]:
        recovery = pack(recovery_frames, recovery_labels, HISTORY - 1)
        # Remove only the shared branch target; preserve the history of its successors.
        first_student = pack(frames, labels, first)
        x, y, idx = first_student
        keep = idx[:, -1] != branch - first + HISTORY - 1
        return row, (x, y[keep], idx[keep]), recovery
    return row, pack(frames, labels, first), recovery


def combine(parts):
    frames, labels, indices = [], [], []
    offset = 0
    for x, y, idx in parts:
        frames.append(x)
        labels.append(y)
        indices.append(idx + offset)
        offset += len(x)
    return torch.cat(frames), torch.cat(labels), torch.cat(indices)


def batches(clean, ordinary, verified, weight):
    """Identical clean half-batches; sample the other half with replacement."""
    rng = torch.Generator().manual_seed(SEED)
    shape = (UPDATES, BATCH // 2)
    base = torch.randint(clean, shape, generator=rng)
    weights = torch.ones(ordinary + verified)
    weights[ordinary:] = weight
    fresh = torch.multinomial(weights, base.numel(), replacement=True, generator=rng)
    return torch.cat([base, clean + fresh.reshape(shape)], dim=1)


def fit(initial, dataset, ids, dest):
    torch.manual_seed(SEED)
    saved = torch.load(initial, map_location="cpu", weights_only=True)
    model = Student(MODE, HISTORY)
    model.load_state_dict(saved["weights"])
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    x, y, idx = dataset
    for batch in ids:
        optimizer.zero_grad(set_to_none=True)
        loss = distillation_loss(model(x[idx[batch]]), y[batch])
        if not torch.isfinite(loss):
            raise ValueError("non-finite training loss")
        loss.backward()
        optimizer.step()
    torch.save({**saved, "weights": model.state_dict()}, dest)


def history_keys(x, idx):
    """Fingerprint the entire ordered camera input, not its final frame."""
    frames = x.numpy()
    for indices in idx.numpy():
        yield sha256(frames[indices]).digest()


def unique_targets(part, seen):
    if part is None:
        return None
    x, y, idx = part
    keep = []
    for i, key in enumerate(history_keys(x, idx)):
        if key not in seen:
            keep.append(i)
            seen.add(key)
    return (x, y[keep], idx[keep]) if keep else None


def strict_pool(candidates, seen):
    """Keep clean inputs first, then saves, then ordinary student targets."""
    traces = {}
    fresh, recoveries = [], []
    for row, _, _ in candidates:
        key = row["trajectory_sha256"]
        if key in traces:
            row["duplicate_of_seed"] = traces[key]
        traces.setdefault(key, row["seed"])
    for column, name, pool in ((2, "verified", recoveries), (1, "ordinary", fresh)):
        for case in candidates:
            row, part = case[0], case[column]
            retained = None if "duplicate_of_seed" in row else unique_targets(part, seen)
            row[name + "_labels"] = len(retained[1]) if retained else 0
            row[name + "_dropped"] = (len(part[1]) if part else 0) - row[name + "_labels"]
            if retained:
                pool.append(retained)
    return fresh, recoveries


def pilot(data: Path, teacher: Path, study: Path, out: Path, strict: bool = False):
    """Use --strict to upweight only confirmed saves on the separate 12-case panel."""
    started = time.monotonic()
    torch.set_num_threads(1)
    initial = study / "dagger-3.pt"
    parent = json.loads((study / "summary.json").read_text())
    meta = json.loads((data / "dataset.json").read_text())
    track = meta["track"]
    if not (
        parent["seed"] == 101
        and parent["track"] == track == "village_R01"
        and parent["rounds"][2]["dagger"]["fit"]["sha256"] == file_sha256(initial)
        and meta["schema"] == "aligned-teacher-v1"
        and meta["pin"] == meta["checkout"] == parent["base"]["pin"] == KARTSIM_COMMIT
        and meta["teacher_sha256"] == parent["base"]["teacher_sha256"] == file_sha256(teacher)
    ):
        raise ValueError("wrong seed, track, checkpoint or simulator")
    out.mkdir(parents=True, exist_ok=False)
    races = meta["races"]
    x, y, idx = load_split(data, races, "train", MODE, HISTORY)
    # Exclude even clean windows touching the official test prefix or intervention.
    keep = torch.cat(
        [torch.arange(r["decisions"]) >= 108 + HISTORY - 1 for r in races if r["split"] == "train"]
    )
    base = x, y[keep], idx[keep]
    clean = len(base[1])
    model = ppo.load(teacher)[0].eval()
    cases = STRICT_CASES if strict else CASES
    protocol = {
        "strict": strict,
        "cases": [
            {"start": t, "steer": actions.STEER[s], "seed": SEED + i}
            for i, (t, s) in enumerate(cases)
        ],
        "start": "Same official start; reset seeds do not vary the initial conditions.",
        "intervention": "8 decisions; require all 8 and at least one changed steering choice.",
        "development": "none/left/right at [100,108), evaluation only; same adaptation track.",
        "branch": (
            "First eligible i >= 200 with speed <45 km/h or wall and speed <90 km/h."
            if strict
            else "First eligible wall or speed <45 km/h."
        ),
        "search_end_exclusive": SEARCH,
        "endpoint": f"+100 m or finish within {WINDOW_MS} ms from the same pre-action state.",
        "positive": (
            "Teacher succeeds and student fails (game failure or full horizon; not censored)."
            if strict
            else "Teacher succeeds, regardless of student outcome."
        ),
        "history": (
            "All four frames >=108 and past the disturbance for fresh targets. "
            "Clean train windows start >=108."
        ),
        "deduplication": (
            "Drop duplicate student RGB traces. Exclude fresh four-frame inputs matching any "
            "train demo or earlier retained input (saves first)."
            if strict
            else "Branch only."
        ),
        "sampling": "Shared clean half, fresh half with replacement; recovery weight 1 vs 4.",
    }
    if strict:
        with (out / "protocol.json").open("x") as f:
            json.dump(protocol, f, indent=2)
    candidates = []
    with TeacherCameraEnv(track, width=48, height=27, auto_setup=False) as env:
        if env.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("simulator checkout changed")
        for i, (start, steer) in enumerate(cases):
            candidate = collect(
                env, model, student_policy(initial), start, steer, SEED + i, strict=strict
            )
            candidates.append(candidate)
            print(start, actions.STEER[steer], candidate[0]["status"], flush=True)
    events = [row for row, _, _ in candidates]
    if strict:
        fresh, recoveries = strict_pool(candidates, set(history_keys(x, idx)))
    else:
        fresh = [p for _, p, _ in candidates if p is not None]
        recoveries = [p for _, _, p in candidates if p is not None]
    ordinary = sum(len(part[1]) for part in fresh)
    positive = sum(len(part[1]) for part in recoveries)
    report = {
        "schema": "verified-dagger-strict-v1" if strict else "verified-dagger-pilot-v1",
        "protocol": protocol,
        "teacher_queries": sum(r["student_queries"] + r.get("teacher_queries", 0) for r in events),
        "teacher_successes": sum(r.get("expert", {}).get("success") is True for r in events),
        "saves": sum(r["status"] == "save" for r in events),
        "track": track,
        "pin": KARTSIM_COMMIT,
        "parent_sha256": file_sha256(initial),
        "teacher_sha256": file_sha256(teacher),
        "data_sha256": file_sha256(data / "dataset.json"),
        "parent_seed": 101,
        "seed": SEED,
        "clean": clean,
        "ordinary": ordinary,
        "verified": positive,
        "events": events,
        "updates": UPDATES if ordinary and positive else 0,
        "batch": BATCH,
        "lr": LR,
        "eval_seed": 999,
        "torch": str(torch.__version__),
        "results": {},
    }
    if ordinary and positive:
        dataset = combine([base, *fresh, *recoveries])
        for name, weight in (("uniform", 1), ("upweighted", 4)):
            dest = out / f"{name}.pt"
            ids = batches(clean, ordinary, positive, weight)
            fit(initial, dataset, ids, dest)
            result = {
                "weight": weight,
                "recovery_draws": int((ids >= clean + ordinary).sum()),
                "sha256": file_sha256(dest),
                "races": evaluate(track, dest),
            }
            report["results"][name] = result
            print(name, result, flush=True)
    else:
        report["skipped"] = "need both student and verified targets to compare sampling"
    report["elapsed_s"] = round(time.monotonic() - started, 2)
    with (out / "summary.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    tyro.cli(pilot)
