"""Check whether the nine Ice reverse endpoints also share an unassisted first stall."""

from __future__ import annotations

import io
import json
from itertools import combinations, pairwise, product
from pathlib import Path

import numpy as np
import shared_dnf_clusters as clusters
import stall_trace as trace
import torch
import tyro
import wall_response_replication as replication
from fresh_score import policy
from ground_loss import ROOT, RUNS
from novel_roads import freeze
from pace_grid import checked
from road_vote import cpu_seconds
from student_state_rehearsal import read
from teacher_gaps import teachers

from kartsim_gym import KARTSIM_COMMIT, observation, runtime
from kartsim_gym.manifest import file_sha256

TRACK = "ice_I01_rvs"
R70 = "f0cb348b8b644d420ef79b275437d5498f6e9ace6195b9b65f239fe1d554323e"
LIMIT = 75
NAMES = tuple(f"{family}-{seed}" for family, seed in clusters.DRIVERS)
WALL = observation.index("wall_contact")


def inputs():
    root = RUNS / "shared-dnf-clusters-r70"
    report = read(root / "summary.json", R70)
    plan = read(root / "plan.json", report["plan_sha256"])
    if plan["pin"] != KARTSIM_COMMIT or plan["r69"] != clusters.R69 or plan["primary_m"] != 20:
        raise ValueError("unexpected R70 registration")
    expected = {f"{r['family']}-{r['seed']}": r for r in report["rows"] if r["track"] == TRACK}
    window = report["roads"][TRACK]["windows"]["20"]
    if (
        set(expected) != set(NAMES)
        or sorted(NAMES) != window["members"]
        or not window["pass"]
        or window["outcome"] != "noProgress"
    ):
        raise ValueError("incomplete Ice cluster")
    ws, spec, students = replication.inputs()
    _, groups, catalog, hashes = replication.r29.panel(
        RUNS / "fold-screen-a", RUNS / "fold-drive-a"
    )
    paths, weights = teachers(groups, hashes)
    actors = {
        name: policy(io.BytesIO(checked(path, weights[name]))) for name, path in paths.items()
    }
    for key, actor in students.items():
        name = "student-" + key.split("-")[1]
        actors[name] = actor
        weights[name] = spec["models"][key]
    track_sha = next(r["track_sha256"] for r in catalog if r["track"] == TRACK)
    if (
        set(actors) != set(NAMES)
        or len(set(weights.values())) != 9
        or file_sha256(ws.track_file(TRACK)) != track_sha
    ):
        raise ValueError("changed driver or track")
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    helper = source.client / "kartsim-gym-recovery.mjs"
    ts = helper.with_suffix(".ts")
    if (
        not helper.is_file()
        or ts.read_bytes() != (ROOT / "src/kartsim_gym/_js" / ts.name).read_bytes()
        or file_sha256(ws.client / "env-server.mjs")
        != file_sha256(source.client / "env-server.mjs")
    ):
        raise ValueError("unverified pose helper or server")
    path = ws.client / f"{TRACK}-kartsim-gym-map.json"
    data = json.loads(path.read_bytes())
    walls = np.asarray(data["wall"], dtype=float).reshape(-1, 3, 2)
    if (
        data["format"] != "kartsim-gym-map-v1"
        or data["track"] != TRACK
        or not len(walls)
        or not np.isfinite(walls).all()
    ):
        raise ValueError("invalid wall geometry")
    registration = {
        "pin": KARTSIM_COMMIT,
        "r70": R70,
        "track": TRACK,
        "track_sha256": track_sha,
        "map_sha256": file_sha256(path),
        "helper_sha256": file_sha256(helper),
        "models": weights,
        "reset": 999,
        "kart": 0,
        "engine": "js",
        "cpu_limit": LIMIT,
        "gate": "Six pairwise compatible first stalls, two seeds per family, no rescue through confirmation. Nearby geometry is diagnostic.",
    }
    return ws, helper, walls, actors, expected, registration


def describe(samples, walls):
    stall = trace.first_stall(samples)
    if stall is not None:
        stall["wall_ids"] = trace.wall_ids(stall, walls)
    peak = max(samples, key=lambda s: s["progress_m"])
    return {
        "stall": stall,
        "terminal": samples[-1],
        "peak_m": peak["progress_m"],
        "rollback_m": peak["progress_m"] - samples[-1]["progress_m"],
        "first_wall": next((s["step"] for s in samples if s["wall"]), None),
        "rescues": [b["step"] for a, b in pairwise(samples) if b["rescues"] > a["rescues"]],
    }


def compare(drivers):
    if set(drivers) != set(NAMES):
        raise ValueError("missing driver")
    pairs = []
    for family in clusters.shift.FAMILIES:
        eligible = [
            n
            for n in NAMES
            if n.startswith(family + "-")
            and drivers[n]["stall"] is not None
            and drivers[n]["stall"]["rescues_through"] == 0
        ]
        pairs.append(list(combinations(eligible, 2)))
    matched = []
    for choices in product(*pairs):
        names = [n for pair in choices for n in pair]
        points = [drivers[n]["stall"] for n in names]
        if all(trace.compatible(a, b) for a, b in combinations(points, 2)):
            common = set.intersection(*(set(p["wall_ids"]) for p in points))
            matched.append({"drivers": names, "shared_walls": sorted(common)})
    return {"matched": matched, "pass": bool(matched)}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("ice-stall-trace-") or out.exists():
        raise ValueError("use a fresh runs/ice-stall-trace-* directory")
    ws, helper, walls, actors, expected, registration = inputs()
    out.mkdir(exist_ok=False)
    plan = freeze(out / "plan.json", registration)
    drivers = {}
    for name in NAMES:
        row, packets = trace.control(ws, TRACK, name, actors[name], start_limit=LIMIT - 10)
        ref = expected[name]
        if (
            clusters.endpoint(ref["family"], ref["seed"], row) != ref
            or len(packets) != ref["decisions"] + 1
        ):
            raise ValueError(f"R70 control mismatch: {name}")
        samples = trace.replay(ws, helper, row, packets)
        for sample, (_, obs, _) in zip(samples, packets, strict=True):
            sample["wall"] = bool(obs[WALL])
        digest = freeze(out / f"{name}.json", samples)
        drivers[name] = {**describe(samples, walls), "samples_sha256": digest}
    result = compare(drivers)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json", {"plan_sha256": plan, "drivers": drivers, **result, "cpu_s": cpu}
        ),
        len(result["matched"]),
    )


if __name__ == "__main__":
    tyro.cli(run)
