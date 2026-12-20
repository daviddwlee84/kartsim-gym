"""Replay two R7 development roads and test a frozen first-stall protocol."""

from __future__ import annotations

import json
import math
import subprocess
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
import tyro
from camera_sync import receive, validate
from first_visits import register
from novel_roads import freeze
from road_clusters import tightest
from road_vote import R7, cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OUTCOMES

TRACKS = {"china_R06": 6, "village_R13": 4}
PROTOCOL = Path(__file__).resolve().parents[1] / "docs/research/stall-trace.md"


def first_stall(samples, *, onset_section=None):
    """Optionally restrict the onset (lap, section), not the running record or lookahead."""
    record = -math.inf
    for i, point in enumerate(samples):
        progress = point["progress_m"]
        if progress <= record:
            continue
        record = progress
        if record < 20:
            continue
        if onset_section is not None and (point["lap"], point["section"]) != onset_section:
            continue
        for j in range(i + 1, len(samples)):
            later = samples[j]
            if later["progress_m"] > record + 2:
                break
            if later["ms"] - point["ms"] >= 1024:
                return {**point, "confirmed_step": j, "rescues_through": later["rescues"]}
    return None


def wall_ids(point, walls):
    """Indices of wall triangles with an XZ edge within two metres of the pose."""
    x, _, z = point["xyz"]
    delta = np.roll(walls, -1, axis=1) - walls
    offset = np.array([x, z]) - walls
    length2 = (delta * delta).sum(axis=2)
    t = (offset * delta).sum(axis=2) / np.where(length2 == 0, 1, length2)
    residual = offset - t.clip(0, 1)[:, :, None] * delta
    near = (residual**2).sum(axis=2) <= 4
    return np.flatnonzero(near.any(axis=1)).tolist()


def compatible(a, b):
    angle = math.remainder(a["heading_deg"] - b["heading_deg"], 360)
    return (
        (a["lap"], a["section"]) == (b["lap"], b["section"])
        and abs(a["progress_m"] - b["progress_m"]) <= 20
        and math.dist(a["xyz"], b["xyz"]) <= 20
        and abs(a["xyz"][1] - b["xyz"][1]) <= 2
        and abs(angle) <= 45
    )


def candidates(stalls):
    """Report every qualifying quartet, never a transitive cluster."""
    spatial, mapped = [], []
    usable = [k for k, v in stalls.items() if v and v["rescues_through"] == 0]
    for names in combinations(usable, 4):
        if len({name.partition("-")[0] for name in names}) != 3:
            continue
        group = [stalls[k] for k in names]
        if not all(compatible(a, b) for a, b in combinations(group, 2)):
            continue
        spatial.append(names)
        common = set.intersection(*(set(s["wall_ids"]) for s in group))
        if common:
            mapped.append({"models": names, "wall_ids": sorted(common)})
    return {"spatial": spatial, "mapped": mapped}


def summarize(rows, traces, walls):
    track = rows[0]["track"]
    window = tightest(rows, 20)
    members = [r["model"] for r in rows if window["start_m"] <= r["progress_m"] <= window["end_m"]]
    if len(members) != TRACKS[track]:
        raise ValueError("unexpected R7 membership")
    drivers = {}
    for name, samples in traces.items():
        stall = first_stall(samples)
        if stall:
            stall["wall_ids"] = wall_ids(stall, walls)
        peak = max(samples, key=lambda s: s["progress_m"])
        drivers[name] = {
            "peak": peak,
            "stall": stall,
            "terminal": samples[-1],
            "rollback_m": peak["progress_m"] - samples[-1]["progress_m"],
            "rescue_steps": [
                b["step"] for a, b in pairwise(samples) if b["rescues"] > a["rescues"]
            ],
        }
    groups = candidates({k: drivers[k]["stall"] for k in members})
    return {"members": members, "drivers": drivers, **groups}


def budget(limit=75):
    # Child CPU is accounted for on exit. Leave headroom for one JS process and output.
    if cpu_seconds() >= limit:
        raise RuntimeError("CPU budget exhausted; no partial scoring")


def control(ws, track, model, policy, *, start_limit=75):
    budget(start_limit)
    config = EnvConfig()
    with KRL1Process(ws, track, 1, evaluate.EVAL_SEED, config, mode="eval", engine="js") as proc:
        obs = proc.reset()
        packets = [("start", obs[0].copy(), 0.0)]
        for step in range(1, config.eval_steps() + 1):
            command = actions.encode(policy(obs))
            block = proc.step(command)
            done = bool(block.done[0])
            obs = block.final_obs if done else block.obs
            progress = float(block.progress[0])
            if not math.isfinite(progress) or block.steps[0] != step:
                raise ValueError("invalid KRL1 step")
            packets.append((int(command[0]), obs[0].copy(), progress))
            if done:
                outcome = OUTCOMES[int(block.outcome[0])]
                return {
                    "track": track,
                    "model": model,
                    "status": "evaluated",
                    "outcome": outcome,
                    "seconds": float(block.race_ms[0]) / 1000 if outcome == "finished" else None,
                    "progress_m": progress,
                    "decisions": step,
                }, packets
    raise RuntimeError("missing JS terminal")


def check_control(rows, expected):
    if len(rows) != 14 or rows != expected:
        raise ValueError("not all 14 terminal rows agree exactly with R7")


def replay(ws, helper, row, packets):
    budget()
    track = row["track"]
    cmd = ["node", str(helper), track, str(ws.track_info(track)["laps"]), "--pose"]
    samples = []
    clock = None
    with subprocess.Popen(
        cmd, cwd=ws.client, env=ws.env(), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        receive(proc)
        for step, (action, obs, progress) in enumerate(packets):
            state = receive(proc, action)
            done = step == row["decisions"]
            clock = validate(state, obs, 1, step, clock, done)
            if (
                float(np.float32(state["progress"])) != progress
                or OUTCOMES[state["outcome"]] != (row["outcome"] if done else "running")
                or state["rescues"] < (samples[-1]["rescues"] if step else 0)
            ):
                raise ValueError(f"pose replay mismatch at {track} {row['model']} step {step}")
            pose = state["pose"]
            x, _, z = pose["forward"]
            if not math.hypot(x, z):
                raise ValueError("undefined heading")
            samples.append(
                {
                    "step": step,
                    "action": action,
                    "ms": clock,
                    "progress_m": progress,
                    "xyz": pose["position"],
                    "forward": pose["forward"],
                    "heading_deg": math.degrees(math.atan2(z, x)),
                    "lap": state["lap"],
                    "section": state["section"],
                    "rescues": state["rescues"],
                }
            )
    if proc.returncode:
        raise RuntimeError("JS pose helper failed")
    return samples


def run(init: Path, studies: tuple[Path, ...], visits: Path, out: Path):
    """Use local R7 weights, JSON, maps and prepared JS bundles only."""
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for key, digest in R7.items():
        if file_sha256(visits / f"{key}.json") != digest:
            raise ValueError(f"wrong R7 {key}")
    prior = json.loads((visits / "plan.json").read_text())
    screen = json.loads((visits / "screen.json").read_text())
    rows = json.loads((visits / "summary.json").read_text())["rows"]
    expected = [r for r in rows if r["track"] in TRACKS]
    paths, hashes = register(init, studies, prior["policy_sha256"]["parent"], tuple(prior["prior"]))
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (visits / "workspace").resolve(), source.node_bin)
    helper = source.client / "kartsim-gym-recovery.mjs"
    server = ws.client / "env-server.mjs"
    if (
        source.upstream.commit != KARTSIM_COMMIT
        or prior["pin"] != KARTSIM_COMMIT
        or prior["seed"] != evaluate.EVAL_SEED
        or prior["policy_sha256"] != hashes
        or file_sha256(server) != file_sha256(source.client / server.name)
        or not helper.is_file()
        or helper.with_suffix(".ts").read_bytes()
        != (PROTOCOL.parents[2] / "src/kartsim_gym/_js/kartsim-gym-recovery.ts").read_bytes()
    ):
        raise ValueError("expected R7 pin, policies and prepared JS helpers")
    walls = {}
    maps = {}
    for track in TRACKS:
        path = ws.client / f"{track}-kartsim-gym-map.json"
        data = json.loads(path.read_text())
        if (
            not ws.is_ready(track)
            or file_sha256(ws.track_file(track)) != screen["hashes"][track]
            or data["track"] != track
            or data["format"] != "kartsim-gym-map-v1"
        ):
            raise ValueError("unexpected R7 track or map")
        maps[track] = file_sha256(path)
        walls[track] = np.asarray(data["wall"], dtype=float).reshape(-1, 3, 2)
        if not np.isfinite(walls[track]).all():
            raise ValueError("non-finite wall geometry")
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema": "stall-trace-v1",
        "owner": "stall",
        "cpu_seconds_cap": 90,
        "protocol_sha256": file_sha256(PROTOCOL),
        "script_sha256": file_sha256(Path(__file__)),
        "r7_sha256": R7,
        "pin": KARTSIM_COMMIT,
        "seed": evaluate.EVAL_SEED,
        "kart": 0,
        "policy_sha256": hashes,
        "map_sha256": maps,
        "server_sha256": file_sha256(server),
        "pose_sha256": file_sha256(helper),
        "development_membership_counts": TRACKS,
    }
    registration = freeze(out / "plan.json", plan)
    print("registered", registration, flush=True)
    policies = {k: ppo.load(p)[0].eval().as_policy(True) for k, p in paths.items()}
    controls, packets = [], []
    for ref in expected:
        model = ref["model"]
        row, stream = control(ws, ref["track"], model, policies[model])
        controls.append(row)
        packets.append(stream)
    control_hash = freeze(out / "control.json", controls)
    check_control(controls, expected)
    print("14 exact R7 controls", cpu_seconds(), flush=True)
    traces = {t: {} for t in TRACKS}
    for row, stream in zip(controls, packets, strict=True):
        traces[row["track"]][row["model"]] = replay(ws, helper, row, stream)
    trace_hash = freeze(out / "traces.json", traces)
    budget()
    results = {
        t: summarize([r for r in controls if r["track"] == t], traces[t], walls[t]) for t in TRACKS
    }
    freeze(
        out / "summary.json",
        {
            "plan_sha256": registration,
            "control_sha256": control_hash,
            "traces_sha256": trace_hash,
            "roads": results,
        },
    )
    for track, result in results.items():
        print(track, "mapped quartets", len(result["mapped"]))
    print("CPU seconds", cpu_seconds())


if __name__ == "__main__":
    tyro.cli(run)
