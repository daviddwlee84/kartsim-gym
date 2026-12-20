"""Collect verified Home recovery targets from a frozen state Expert, without training."""

from __future__ import annotations

import io
import json
import resource
import subprocess
import time
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import torch
import tyro
from collect_teacher import array_sha256
from independent_duels import PARENT, policy
from steering_panel import STARTS, WINDOW

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.manifest import file_sha256

ROOT = Path(__file__).resolve().parents[1]
TRACK = "village_R01"
SEED = 2221
GRID = tuple(product((288, 336), ("left", "right")))
EXCLUDED = (*STARTS, 48, 72, 80, 88, 112, 120, 136, 192, 400, 800)
CPU_STOP = 145  # Leave room for imports, teardown, file writes and targeted tests.


def cpu_seconds():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def expert(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PARENT:
        raise ValueError("wrong Home Expert digest")
    saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    if tuple(saved.get("heads") or actions.HEADS) != actions.HEADS:
        raise ValueError("unexpected action heads")
    return policy(saved["policy"]).requires_grad_(False)


def build(out):
    """Bundle the camera with read-only telemetry; never invoke the shared helper builder."""
    source = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    if source.upstream.commit != KARTSIM_COMMIT or source.track_info(TRACK)["laps"] != 2:
        raise ValueError("wrong simulator pin or Home laps")
    ws = Workspace(source.upstream, out / "workspace", source.node_bin)
    ws.client.mkdir(parents=True)
    ws.site.symlink_to(source.site.resolve(strict=True))
    for name in (
        "kartenv.ts",
        "kartrl.ts",
        "rail-config.ts",
        "ray-grid.ts",
        "kart-profiles.json",
        "practiceV1-param.xml",
        source.track_file(TRACK).name,
        source.track_info_file(TRACK).name,
    ):
        (ws.client / name).symlink_to((source.client / name).resolve(strict=True))
    js = ROOT / "src/kartsim_gym/_js"
    pinhole = js / "kartsim-gym-pinhole.ts"
    (ws.client / pinhole.name).symlink_to(pinhole)
    camera = (js / "kartsim-gym-camera.ts").read_text()
    anchor = "const meta = {episode,"
    if camera.count(anchor) != 1:
        raise ValueError("camera packet format changed")
    entry = ws.client / "recovery-camera.ts"
    entry.write_text(
        camera.replace(anchor, anchor + " rescues: race.env.rescues, cpu: process.cpuUsage(),")
    )
    source.run("node", "esbuild-bench.mjs", str(entry), str(entry.with_suffix(".mjs")))
    return ws


class Camera(TeacherCameraEnv):
    def _start(self):
        ws = self.workspace
        self._proc = subprocess.Popen(
            ["node", "recovery-camera.mjs", TRACK, "2", "48", "27", "--teacher"],
            cwd=ws.client,
            env=ws.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def _exchange(self, command):
        frame, meta, info = super()._exchange(command)
        cpu = meta["cpu"]
        if cpu_seconds() + (cpu["user"] + cpu["system"]) / 1e6 >= CPU_STOP:
            raise TimeoutError(
                f"CPU stop at episode {self.episode_id}, packet {info['decision_id']}"
            )
        info["counter"] = meta.get("rescues")
        return frame, meta, info


def rescue_count(counters):
    if any(n is None for n in counters):
        return None
    if any(type(n) is not int or n < 0 for n in counters) or any(
        b < a for a, b in pairwise(counters)
    ):
        raise ValueError("invalid rescue counter")
    return counters[-1] - counters[0]


def signature(frame, state, info, counters):
    counters.append(info["counter"])
    delta = None if None in (counters[0], counters[-1]) else counters[-1] - counters[0]
    return (
        info["decision_id"],
        info["sim_time_ms"],
        info.get("progress"),
        info.get("race_time"),
        delta,
        sha256(frame).digest(),
        sha256(state).digest(),
    )


def terminal(info, counters):
    return {
        "outcome": info["outcome"],
        "decisions": info["decision_id"],
        "sim_ms": info["sim_time_ms"],
        "seconds": info["race_time"] if info["finished"] else None,
        "progress_m": info["progress"],
        "rescues": rescue_count(counters),
    }


def replay(env, commands, packets, result):
    """Open-loop from a fresh reset, checking every observation including the terminal one."""
    frame, info = env.reset(seed=SEED)
    counters = []
    for i, command in enumerate(commands):
        if signature(frame, env.teacher_state(), info, counters) != packets[i]:
            raise ValueError(f"replay packet mismatch at {i}")
        frame, _, term, trunc, info = env.step(command)
        if (term or trunc) != (i + 1 == len(commands)):
            raise ValueError("replay length mismatch")
    if (
        signature(frame, env.teacher_state(), info, counters) != packets[-1]
        or terminal(info, counters) != result
    ):
        raise ValueError("terminal replay mismatch")


def greedy(logits):
    return np.array([part.argmax() for part in np.split(logits, np.cumsum(actions.HEADS)[:-1])])


@torch.inference_mode()
def race(env, model, out, *, clean=None, start=None, side=None):
    name = "clean" if start is None else f"{start}-{side}"
    release = None if start is None else start + WINDOW
    frame, info = env.reset(seed=SEED)
    packets, counters, commands, prefix, examples = [], [], [], [], []
    forced = changed = 0
    for i in range(EnvConfig().eval_steps()):
        if (info["decision_id"], info["sim_time_ms"]) != (i, 32 * i):
            raise ValueError(f"misaligned pre-action packet at {i}")
        state = env.teacher_state()
        packets.append(signature(frame, state, info, counters))
        logits = model.actor(model.norm(torch.from_numpy(state[None])))[0].numpy()
        if not np.isfinite(logits).all():
            raise ValueError("invalid Expert logits")
        action = greedy(logits)
        if start is None or i <= start:
            key = (packets[-1], logits.tobytes(), tuple(action))
            if clean is None:
                prefix.append(key)
            elif key != clean[1][i]:
                raise ValueError(f"clean prefix mismatch at {i}")
        if start is not None and start <= i < release:
            steer = actions.STEER.index(side)
            forced += 1
            changed += int(action[0] != steer)
            action[0] = steer
        if release is not None and i >= release:
            examples.append((i, frame, state, logits, action))
        commands.append(action)
        frame, _, term, trunc, info = env.step(action)
        if term or trunc:
            break
    else:
        raise ValueError("missing terminal packet at simulator cap")
    packets.append(signature(frame, env.teacher_state(), info, counters))
    result = terminal(info, counters)
    tape = out / f"{name}.npy"
    np.save(tape, np.stack(commands))
    replay(env, np.load(tape, allow_pickle=False), packets, result)
    strict = result["outcome"] == "finished" and result["rescues"] == 0
    row = dict(result, tape=tape.name, tape_sha256=file_sha256(tape), replay=True, strict=strict)
    if clean is None:
        return row, prefix
    eligible = clean[0]["strict"] and strict and forced == WINDOW and changed > 0 and bool(examples)
    row.update(
        start=start,
        side=side,
        matched_pre_actions=min(start + 1, len(commands)),
        forced=forced,
        changed=changed,
        no_op=forced == WINDOW and not changed,
        continuation=len(examples),
        eligible=eligible,
        targets=0,
    )
    if eligible:
        arrays = dict(
            zip(
                ("decision_id", "camera_rgb", "state", "logits", "actions"),
                map(np.stack, zip(*examples, strict=True)),
                strict=True,
            )
        )
        path = out / f"{name}.npz"
        np.savez(path, **arrays)
        row.update(
            file=path.name,
            sha256=file_sha256(path),
            targets=len(examples),
            array_sha256={k: array_sha256(v) for k, v in arrays.items()},
        )
    return row


def write(path, value):
    with path.open("x") as f:
        f.write(json.dumps(value, allow_nan=False, indent=2) + "\n")


def run(out: Path = Path("runs/camera-recovery")):
    """Run the fixed training grid once in a fresh, private directory."""
    started = time.monotonic()
    out = out.resolve()
    if out.parent != ROOT / "runs" or not out.name.startswith("camera-recovery"):
        raise ValueError("expected a new runs/camera-recovery* directory")
    if WINDOW != 8 or any(abs(i - j) < WINDOW for i, _ in GRID for j in EXCLUDED):
        raise ValueError("training grid overlaps an earlier window or width changed")
    torch.set_num_threads(1)
    model = expert(ROOT / "runs/r2-state-a-send/init.pt")
    out.mkdir()
    ws = build(out)
    note = (ROOT / "docs/research/camera-recovery.md").read_text()
    plan = {
        "schema": "camera-recovery-v1",
        "split": "train",
        "track": TRACK,
        "kart": 0,
        "pin": KARTSIM_COMMIT,
        "checkout": ws.upstream.commit,
        "teacher_sha256": PARENT,
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "helper_sha256": file_sha256(ws.client / "recovery-camera.mjs"),
        "seed": SEED,
        "grid": GRID,
        "excluded": EXCLUDED,
        "window": WINDOW,
        "cpu_stop_s": CPU_STOP,
        "protocol": note.partition("\n## Verify a local collection")[0],
    }
    write(out / "plan.json", plan)
    trials = []
    report = {"plan_sha256": file_sha256(out / "plan.json"), "trials": trials}
    try:
        with Camera(TRACK, workspace=ws, width=48, height=27, auto_setup=False) as env:
            clean = race(env, model, out)
            report["clean"] = clean[0]
            print(clean[0], flush=True)
            for start, side in GRID:
                if start + WINDOW > clean[0]["decisions"]:
                    trials.append(
                        {"start": start, "side": side, "status": "unreachable", "eligible": False}
                    )
                    continue
                row = race(env, model, out, clean=clean, start=start, side=side)
                trials.append(row)
                print(row, flush=True)
    except TimeoutError as exc:
        report["incomplete"] = str(exc)
    eligible = [r for r in trials if r["eligible"]]
    report.update(
        targets=sum(r["targets"] for r in eligible),
        both_sides=len(trials) == len(GRID) and {r["side"] for r in eligible} == {"left", "right"},
        cpu_s=round(cpu_seconds(), 3),
        wall_s=round(time.monotonic() - started, 3),
    )
    write(out / "summary.json", report)
    print({k: v for k, v in report.items() if k not in ("trials", "clean")})


if __name__ == "__main__":
    tyro.cli(run)
