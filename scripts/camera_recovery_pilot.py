"""R25: two fixed camera-only fits and a shared, unchanged M1 control."""

from __future__ import annotations

import io
import json
import subprocess
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import tyro
from camera_recovery import ROOT, TRACK, WINDOW, cpu_seconds, terminal, write
from collect_teacher import array_sha256
from distill import student_policy, windows

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate, runtime
from kartsim_gym.baselines.student import Student, distillation_loss, greedy
from kartsim_gym.build import Workspace
from kartsim_gym.camera_rgb import CameraRGBEnv
from kartsim_gym.manifest import file_sha256

DATA = ROOT / "runs/camera-recovery"
SUMMARY = "18b5063cbddb3c72756f09ffb5d6fe517584c62f74a9d646a16598e2696f15d9"
M1 = ROOT / "runs/camera-m1-local/camera-1201-w3.pt"
PARENT = "f6d12518f24f3cdcd530b4270705bbf80f24b44ca5a0b18645834d657bdb216e"
SEEDS = (2501, 2502)
STEPS, BATCH, LR = 32, 32, 1e-5
OFFSET = 264
SIDES = ("left", "right")
CPU_STOP = 260


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"wrong digest: {path.name}")
    return raw


def episode(data, tape, row):
    release = row["start"] + WINDOW
    n = row["targets"]
    rgb, logits = data["camera_rgb"], data["logits"]
    if (
        n < 4
        or len(tape) != row["decisions"]
        or n != len(tape) - release
        or not np.array_equal(data["decision_id"], np.arange(release, len(tape)))
        or rgb.shape != (n, 27, 48, 3)
        or rgb.dtype != np.uint8
        or logits.shape != (n, sum(actions.HEADS))
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
        or not np.array_equal(data["actions"], tape[release:])
        or not np.array_equal(greedy(torch.from_numpy(logits)).numpy(), tape[release:])
    ):
        raise ValueError("misaligned recovery targets")
    return torch.from_numpy(rgb), torch.from_numpy(logits)


def training_data(ws):
    report = json.loads(checked(DATA / "summary.json", SUMMARY))
    plan = json.loads(checked(DATA / "plan.json", report["plan_sha256"]))
    excluded = [*plan["excluded"], *(i for i, _ in plan["grid"])]
    if (
        plan["split"] != "train"
        or plan["pin"] != KARTSIM_COMMIT
        or plan["track"] != TRACK
        or plan["track_sha256"] != file_sha256(ws.track_file(TRACK))
        or plan["helper_sha256"] != file_sha256(ws.client / "recovery-camera.mjs")
        or plan["window"] != WINDOW
        or WINDOW != 8
        or any(abs(OFFSET - i) < WINDOW for i in excluded)
    ):
        raise ValueError("simulator or split mismatch")
    frames, labels = [], []
    for row in [report["clean"], *report["trials"]]:
        tape = checked(DATA / row["tape"], row["tape_sha256"])
        if not row.get("eligible"):
            continue
        with np.load(
            io.BytesIO(checked(DATA / row["file"], row["sha256"])), allow_pickle=False
        ) as z:
            arrays = dict(z)
        if {k: array_sha256(v) for k, v in arrays.items()} != row["array_sha256"]:
            raise ValueError("array digest mismatch")
        x, y = episode(arrays, np.load(io.BytesIO(tape), allow_pickle=False), row)
        frames.append(x)
        labels.append(y)
    idx = complete_windows([len(x) for x in frames])
    if len(idx) != 8853:
        raise ValueError("unexpected window count")
    return torch.cat(frames), torch.cat(labels), idx


def complete_windows(lengths):
    idx = windows(lengths, 4)
    return idx[idx[:, -1] - idx[:, 0] == 3]


def fit(saved, data, seed, dest):
    x, y, idx = data
    model = Student("camera_rgb", 4)
    model.load_state_dict(saved["weights"])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    draws = torch.randint(len(idx), (STEPS, BATCH), generator=torch.Generator().manual_seed(seed))
    losses = []
    for batch in idx[draws]:
        opt.zero_grad(set_to_none=True)
        loss = distillation_loss(model(x[batch]), y[batch[:, -1]])
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss")
        losses.append(loss.item())
        loss.backward()
        opt.step()
    torch.save({**saved, "weights": model.state_dict()}, dest)
    return {
        "seed": seed,
        "draws_sha256": array_sha256(draws.numpy()),
        "losses": losses,
        "sha256": file_sha256(dest),
    }


def budget(active_s=0):
    if cpu_seconds() + active_s >= CPU_STOP:
        raise TimeoutError("R25 CPU stop")


class Camera(CameraRGBEnv):
    """Use the collection's private telemetry bundle without a side channel."""

    def _start(self):
        ws = self.workspace
        self._proc = subprocess.Popen(
            ["node", "recovery-camera.mjs", TRACK, "2", "48", "27"],
            cwd=ws.client,
            env=ws.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self._episode = 0

    def _exchange(self, command):
        frame, meta, info = super()._exchange(command)
        cpu = meta["cpu"]
        budget((cpu["user"] + cpu["system"]) / 1e6)
        info["counter"] = meta.get("rescues")
        return frame, meta, info


def drive(env, act, side, clean=None):
    frame, info = env.reset(seed=999)
    counters = [info["counter"]]
    pixels = sha256()
    prefix, commands, proposals = [], [], []
    steer = actions.STEER.index(side) if side != "clean" else None
    for i in range(EnvConfig().eval_steps()):
        if (info["decision_id"], info["sim_time_ms"]) != (i, 32 * i):
            raise ValueError("camera clock mismatch")
        pixels.update(frame)
        action = act(frame).copy()
        if i <= OFFSET:
            prefix.append((pixels.digest(), tuple(action)))
            if clean is not None and (i >= len(clean) or prefix[-1] != clean[i]):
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
    changed = sum(p != steer for p in proposals)
    full = len(proposals) == WINDOW
    row = dict(
        terminal(info, counters),
        side=side,
        frames_sha256=pixels.hexdigest(),
        actions_sha256=sha256(bytes(commands)).hexdigest(),
        proposed_steering=proposals,
        forced=len(proposals),
        changed=changed,
        no_op=full and not changed,
        effective=full and changed > 0,
        replay=None,
    )
    return row, prefix, commands


def verify_replay(ws, path, row):
    race = evaluate.replay(path, ws)
    return (
        race.engine == "js"
        and race.finished
        and race.seconds == row["seconds"]
        and race.decisions == row["decisions"]
        and race.progress == row["progress_m"]
        and sha256(bytes(race.actions)).hexdigest() == row["actions_sha256"]
    )


def gate(panel):
    def strict(row):
        return row["outcome"] == "finished" and row["rescues"] == 0 and row["replay"] is True

    arms = [panel[name] for name in ("m1", *map(str, SEEDS))]
    if not all(strict(arm["clean"]) for arm in arms):
        return False
    for side in SIDES:
        control, *students = [arm[side] for arm in arms]
        if (
            all(row["effective"] for row in [control, *students])
            and control["rescues"] is not None
            and not strict(control)
            and all(strict(row) for row in students)
        ):
            return True
    return False


def run(out: Path = Path("runs/camera-recovery-pilot")):
    """Run the predeclared R25 panel once in a fresh directory."""
    started = time.monotonic()
    out = out.resolve()
    if out.parent != ROOT / "runs" or not out.name.startswith("camera-recovery-pilot"):
        raise ValueError("expected a new runs/camera-recovery-pilot* directory")
    torch.set_num_threads(1)
    saved = torch.load(io.BytesIO(checked(M1, PARENT)), weights_only=True, map_location="cpu")
    if (saved["mode"], saved["history"], saved["shape"], saved["stats"]) != (
        "camera_rgb",
        4,
        (27, 48, 3),
        None,
    ):
        raise ValueError("expected M1 camera format")
    source = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, DATA / "workspace", source.node_bin)
    if (
        source.upstream.commit != KARTSIM_COMMIT
        or source.track_info(TRACK)["laps"] != 2
        or file_sha256(source.track_file(TRACK)) != file_sha256(ws.track_file(TRACK))
    ):
        raise ValueError("wrong JS replay workspace")
    data = training_data(ws)
    out.mkdir()
    note = (ROOT / "docs/research/camera-recovery-pilot.md").read_text()
    plan = {
        "schema": "camera-recovery-pilot-v1",
        "protocol": note.partition("\n## Reproduce")[0],
        "summary_sha256": SUMMARY,
        "parent_sha256": PARENT,
        "script_sha256": file_sha256(Path(__file__)),
        "pin": KARTSIM_COMMIT,
        "torch": torch.__version__,
        "seeds": SEEDS,
        "steps": STEPS,
        "batch": BATCH,
        "lr": LR,
        "windows": len(data[2]),
        "offset": OFFSET,
        "window": WINDOW,
    }
    write(out / "plan.json", plan)
    fits, panel = {}, {}
    report = {"plan_sha256": file_sha256(out / "plan.json"), "fits": fits, "panel": panel}
    try:
        for seed in SEEDS:
            budget()
            fits[str(seed)] = fit(saved, data, seed, out / f"{seed}.pt")
        del data
        for name in ("m1", *fits):
            path = M1 if name == "m1" else out / f"{name}.pt"
            checked(path, PARENT if name == "m1" else fits[name]["sha256"])
            panel[name] = {}
            clean = None
            with Camera(TRACK, workspace=ws, width=48, height=27, auto_setup=False) as env:
                for side in ("clean", *SIDES):
                    row, prefix, commands = drive(env, student_policy(path), side, clean)
                    panel[name][side] = row
                    if side == "clean":
                        clean = prefix
                    race = evaluate.Race(
                        row["outcome"],
                        row["seconds"],
                        row["progress_m"],
                        len(commands),
                        actions=commands,
                    )
                    tape = out / f"{name}-{side}.json"
                    evaluate.save_actions(race, tape, track=TRACK, config=EnvConfig())
                    row.update(tape=tape.name, tape_sha256=file_sha256(tape))
                    print(name, side, row["outcome"], row["changed"], row["rescues"], flush=True)
            for row in panel[name].values():
                if row["outcome"] == "finished":
                    budget()
                    row["replay"] = verify_replay(source, out / row["tape"], row)
        if any(r["replay"] is False for arm in panel.values() for r in arm.values()):
            raise ValueError("finish replay mismatch")
        baseline = panel["m1"]["clean"]
        if (
            baseline["actions_sha256"]
            != "375cb6dbd9ef40c426cf5f346fc2f5a1982047e999e93e9819b9f01b953f482a"
            or baseline["frames_sha256"]
            != "ec1137cac62f775137cb183eb304fb9ea001df0e4ac27e1a4307844e59c6379a"
        ):
            raise ValueError("M1 clean qualification mismatch")
        report["passed"] = gate(panel)
    except Exception as exc:
        report["incomplete"] = str(exc)
        raise
    finally:
        report.update(cpu_s=round(cpu_seconds(), 3), wall_s=round(time.monotonic() - started, 3))
        write(out / "summary.json", report)
        print({k: v for k, v in report.items() if k not in ("fits", "panel")})


if __name__ == "__main__":
    tyro.cli(run)
