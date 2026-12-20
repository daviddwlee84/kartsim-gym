"""R25: paired recovery-only and half-clean camera imitation from the same M1."""

from __future__ import annotations

import io
import json
import time
from hashlib import sha256
from pathlib import Path

import camera_recovery as collection
import camera_recovery_pilot as pilot
import numpy as np
import torch
import tyro
from camera_recovery import ROOT, TRACK, WINDOW, cpu_seconds, terminal, write
from camera_recovery_pilot import BATCH, LR, SEEDS, SIDES, STEPS, checked
from collect_teacher import array_sha256
from distill import student_policy

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate, runtime
from kartsim_gym.baselines.student import Student, distillation_loss, greedy
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

OFFSET = 216
EXPERT = ROOT / "runs/r2-state-a-send/init.pt"
HORIZON = EnvConfig().eval_steps()


def inputs():
    saved = torch.load(
        io.BytesIO(checked(pilot.M1, pilot.PARENT)), weights_only=True, map_location="cpu"
    )
    if (saved["mode"], saved["history"], saved["shape"], saved["stats"]) != (
        "camera_rgb",
        4,
        (27, 48, 3),
        None,
    ):
        raise ValueError("wrong M1 format")
    source = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, pilot.DATA / "workspace", source.node_bin)
    report = json.loads(checked(pilot.DATA / "summary.json", pilot.SUMMARY))
    plan = json.loads(checked(pilot.DATA / "plan.json", report["plan_sha256"]))
    previous = [*plan["excluded"], *(i for i, _ in plan["grid"]), pilot.OFFSET]
    if (
        source.upstream.commit != KARTSIM_COMMIT
        or source.track_info(TRACK)["laps"] != 2
        or file_sha256(source.track_file(TRACK)) != plan["track_sha256"]
        or plan["teacher_sha256"] != collection.PARENT
        or plan["seed"] != collection.SEED
        or any(abs(OFFSET - i) < WINDOW for i in previous)
        or HORIZON != 9375
    ):
        raise ValueError("wrong simulator, teacher or intervention split")
    recovery = pilot.training_data(ws)  # Also verifies the private JS bundle and train split.
    return saved, source, ws, report["clean"], recovery


def finish_row(info, counters, commands):
    row = terminal(info, counters)
    n = len(commands)
    if (
        not 0 < n <= HORIZON
        or row["decisions"] != n
        or row["sim_ms"] not in (32 * n - 16, 32 * n)
        or len(counters) != n + 1
        or row["rescues"] is None
        or not np.isfinite(row["progress_m"])
    ):
        raise ValueError("invalid horizon, progress or rescue telemetry")
    return dict(row, actions_sha256=sha256(bytes(commands)).hexdigest(), replay=None)


def save_tape(out, name, row, commands):
    tape = out / f"{name}.json"
    race = evaluate.Race(
        row["outcome"], row["seconds"], row["progress_m"], len(commands), actions=commands
    )
    evaluate.save_actions(race, tape, track=TRACK, config=EnvConfig())
    row.update(tape=tape.name, tape_sha256=file_sha256(tape))


def replay(source, out, row):
    if row["outcome"] == "finished":
        pilot.budget()
        path = out / row["tape"]
        checked(path, row["tape_sha256"])
        row["replay"] = pilot.verify_replay(source, path, row)
        if not row["replay"]:
            raise ValueError(f"stock replay mismatch: {path.name}")


def clean_windows(rgb, logits, tape):
    if (
        not 4 <= len(tape) <= HORIZON
        or rgb.shape != (len(tape), 27, 48, 3)
        or rgb.dtype != np.uint8
        or logits.shape != (len(tape), sum(actions.HEADS))
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
        or not np.array_equal(greedy(torch.from_numpy(logits)).numpy(), tape)
    ):
        raise ValueError("misaligned clean Expert labels")
    return torch.from_numpy(rgb), torch.from_numpy(logits), pilot.complete_windows([len(tape)])


def clean_demo(ws, source, expected, out):
    teacher = collection.expert(EXPERT)
    raw = checked(pilot.DATA / expected["tape"], expected["tape_sha256"])
    tape = np.load(io.BytesIO(raw), allow_pickle=False)
    if len(tape) != expected["decisions"] or len(tape) > HORIZON or not expected["strict"]:
        raise ValueError("wrong clean tape horizon")
    frames, labels = [], []
    with (
        collection.Camera(TRACK, workspace=ws, width=48, height=27, auto_setup=False) as env,
        torch.inference_mode(),
    ):
        frame, info = env.reset(seed=collection.SEED)
        counters = [info["counter"]]
        for i, target in enumerate(tape):
            if (info["decision_id"], info["sim_time_ms"]) != (i, 32 * i):
                raise ValueError("clean clock mismatch")
            state = torch.from_numpy(env.teacher_state()[None])
            logits = teacher.actor(teacher.norm(state))[0].numpy()
            action = collection.greedy(logits)
            if not np.array_equal(action, target):
                raise ValueError(f"Expert disagrees with training tape at {i}")
            frames.append(frame)
            labels.append(logits)
            frame, _, term, trunc, info = env.step(action)
            counters.append(info["counter"])
            if (term or trunc) != (i + 1 == len(tape)):
                raise ValueError("unexpected clean terminal packet")
    commands = actions.encode(tape).tolist()
    row = finish_row(info, counters, commands)
    if any(row[k] != expected[k] for k in terminal(info, counters)):
        raise ValueError("clean Expert terminal mismatch")
    save_tape(out, "expert-train", row, commands)
    replay(source, out, row)
    rgb, logits = np.stack(frames), np.stack(labels)
    data = clean_windows(rgb, logits, tape)
    row.update(
        split="train",
        windows=len(data[2]),
        rgb_sha256=array_sha256(rgb),
        logits_sha256=array_sha256(logits),
    )
    return data, row


def paired_draws(seed, recovery_count, clean_count):
    """Index the concatenation of independently windowed pools, never raw frames."""
    rng = torch.Generator().manual_seed(seed)
    recovery = torch.randint(recovery_count, (STEPS, BATCH), generator=rng)
    mixed = recovery.clone()
    clean = torch.randint(clean_count, (STEPS, BATCH // 2), generator=rng)
    mixed[:, BATCH // 2 :] = recovery_count + clean
    return {"recovery": recovery, "mixed": mixed}


def train(saved, recovery, clean, out, fits):
    x, y, idx = recovery
    cx, cy, ci = clean
    histories = torch.cat((idx, ci + len(x)))
    frames, labels = torch.cat((x, cx)), torch.cat((y, cy))
    for seed in SEEDS:
        for arm, draws in paired_draws(seed, len(idx), len(ci)).items():
            name = f"{arm}-{seed}"
            model = Student("camera_rgb", 4)
            model.load_state_dict(saved["weights"])
            opt = torch.optim.Adam(model.parameters(), lr=LR)
            losses = []
            for batch in histories[draws]:
                pilot.budget()
                opt.zero_grad(set_to_none=True)
                loss = distillation_loss(model(frames[batch]), labels[batch[:, -1]])
                if not torch.isfinite(loss):
                    raise ValueError("non-finite loss")
                losses.append(loss.item())
                loss.backward()
                opt.step()
            path = out / f"{name}.pt"
            torch.save({**saved, "weights": model.state_dict()}, path)
            fits[name] = {
                "seed": seed,
                "clean_draws": int((draws >= len(idx)).sum()),
                "draws_sha256": array_sha256(draws.numpy()),
                "paired_sha256": array_sha256(draws[:, : BATCH // 2].numpy()),
                "losses": losses,
                "sha256": file_sha256(path),
            }


def drive(env, act, side, clean=None):
    frame, info = env.reset(seed=999)
    counters = [info["counter"]]
    pixels = sha256()
    prefix, commands, proposals = [], [], []
    steer = None if side == "clean" else actions.STEER.index(side)
    for i in range(HORIZON):
        if (info["decision_id"], info["sim_time_ms"]) != (i, 32 * i):
            raise ValueError("camera clock mismatch")
        pixels.update(frame)
        action = act(frame).copy()
        if i <= OFFSET:
            prefix.append((pixels.digest(), tuple(action)))
            if clean is not None and (i >= len(clean[1]) or prefix[-1] != clean[1][i]):
                raise ValueError(f"clean prefix mismatch at {i}")
        if steer is not None and OFFSET <= i < OFFSET + WINDOW:
            proposals.append(int(action[0]))
            action[0] = steer
        commands.append(int(actions.encode(action)))
        frame, _, term, trunc, info = env.step(action)
        counters.append(info["counter"])
        if term or trunc:
            break
    else:
        raise ValueError("missing terminal packet")
    row = finish_row(info, counters, commands)
    row["frames_sha256"] = pixels.hexdigest()
    changed = sum(p != steer for p in proposals)
    full = len(proposals) == WINDOW
    if full and not changed and any(clean[0][k] != v for k, v in row.items() if k != "replay"):
        raise ValueError("no-op differs from clean")
    row.update(
        proposed_steering=proposals,
        forced=len(proposals),
        changed=changed,
        no_op=full and not changed,
        effective=full and changed > 0,
    )
    return row, prefix, commands


def strict(row):
    return row["outcome"] == "finished" and row["rescues"] == 0 and row["replay"] is True


def gate(panel):
    controls = [panel["m1"], *(panel[f"recovery-{seed}"] for seed in SEEDS)]
    mixed = [panel[f"mixed-{seed}"] for seed in SEEDS]
    retained = all(strict(arm["clean"]) for arm in [panel["m1"], *mixed])
    gains = [
        side
        for side in SIDES
        if all(
            arm[side]["effective"] and arm[side]["rescues"] is not None for arm in panel.values()
        )
        and all(strict(arm[side]) for arm in mixed)
        and not any(strict(arm[side]) for arm in controls)
    ]
    return {"retained": retained, "gain_sides": gains, "passed": retained and bool(gains)}


def evaluate_panel(source, ws, out, fits, panel):
    with pilot.Camera(TRACK, workspace=ws, width=48, height=27, auto_setup=False) as env:
        for name in ("m1", *fits):
            path = pilot.M1 if name == "m1" else out / f"{name}.pt"
            checked(path, pilot.PARENT if name == "m1" else fits[name]["sha256"])
            panel[name] = {}
            clean = None
            for side in ("clean", *SIDES):
                row, prefix, commands = drive(env, student_policy(path), side, clean)
                if side == "clean":
                    clean = (row, prefix)
                save_tape(out, f"{name}-{side}", row, commands)
                panel[name][side] = row
                print(name, side, row["outcome"], row["changed"], row["rescues"], flush=True)
    for arm in panel.values():
        for row in arm.values():
            replay(source, out, row)
    baseline = panel["m1"]["clean"]
    if (
        not strict(baseline)
        or baseline["actions_sha256"]
        != "375cb6dbd9ef40c426cf5f346fc2f5a1982047e999e93e9819b9f01b953f482a"
        or baseline["frames_sha256"]
        != "ec1137cac62f775137cb183eb304fb9ea001df0e4ac27e1a4307844e59c6379a"
    ):
        raise ValueError("M1 qualification mismatch")


def run(out: Path = Path("runs/camera-retention")):
    """Freeze the comparison before collecting any new labels or scores."""
    started = time.monotonic()
    out = out.resolve()
    if out.parent != ROOT / "runs" or not out.name.startswith("camera-retention"):
        raise ValueError("expected a fresh runs/camera-retention* directory")
    torch.set_num_threads(1)
    saved, source, ws, expected, recovery = inputs()
    out.mkdir()
    note = (ROOT / "docs/research/camera-retention.md").read_text()
    plan = {
        "schema": "camera-retention-v1",
        "protocol": note.partition("\n## Reproduce")[0],
        "script_sha256": file_sha256(Path(__file__)),
        "pin": KARTSIM_COMMIT,
        "torch": torch.__version__,
        "summary_sha256": pilot.SUMMARY,
        "parent_sha256": pilot.PARENT,
        "teacher_sha256": collection.PARENT,
        "seeds": SEEDS,
        "steps": STEPS,
        "batch": BATCH,
        "lr": LR,
        "recovery_windows": len(recovery[2]),
        "offset": OFFSET,
        "window": WINDOW,
        "sides": SIDES,
        "horizon": HORIZON,
        "cpu_stop_s": pilot.CPU_STOP,
    }
    write(out / "plan.json", plan)
    fits, panel = {}, {}
    report = {"plan_sha256": file_sha256(out / "plan.json"), "fits": fits, "panel": panel}
    try:
        clean, report["demo"] = clean_demo(ws, source, expected, out)
        train(saved, recovery, clean, out, fits)
        del clean, recovery
        evaluate_panel(source, ws, out, fits, panel)
        report.update(gate(panel))
    except Exception as exc:
        report["incomplete"] = str(exc)
        raise
    finally:
        report.update(cpu_s=round(cpu_seconds(), 3), wall_s=round(time.monotonic() - started, 3))
        write(out / "summary.json", report)
        print({k: v for k, v in report.items() if k not in ("fits", "panel")})


if __name__ == "__main__":
    tyro.cli(run)
