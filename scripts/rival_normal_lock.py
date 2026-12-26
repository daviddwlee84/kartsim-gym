"""R112: freeze the full Normal panel. No intervention or exchange path."""

import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import grid_rival_lift as geometry
import numpy as np
import rival_contact_pairs as pairs
import rival_fresh_approaches as fresh
import rival_late_attribution as seats
import torch
import tyro
from grid_sweep import audit
from independent_duels import policy
from novel_roads import freeze
from pack_replay import snapshot
from pass_forks import checked as verify
from pass_forks import packet
from rival_residual_scale import RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions, observation
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

REVIEW = "41c2e9af6a8cd9c4daea8b8732aa1680cdcc2cb416d368ed71daae084378c03f"
RULES = "f547b3fa42bd7eb9c40aa65a0f98c2dce4a22b7999fb6ca24e29fc1ec90b6f6a"
LOCKER = "4ded8e82156445d3442e3ab62bb594870314397365c59726c754ffdf4c757b2a"
R109 = "82112ad60d42785b99725bc8788c0f836d458c6b19d3a7df6a084c31a4fb037e"
R110 = "5bd1a05936b8a0669d85944fdb0f25695256fc07edfc82531c9cf0f71550dd22"
TRAIN = "f5ab3b1844bdcad45d2dbe0b344cfef27ddf5dd2d57b203a288d0f5d2cea2909"
ROADS = {
    "forest_R02": "2147a798d2aeb21eb36f440dd98279bec77553a95e6acb6d5163c347085e7c17",
    "desert_R02": "7f217f03fc8bef258f673ed8163eecee77e9dcdd675100684442d4d165fc9df6",
}
LIMIT = 180


def utc():
    return datetime.now(UTC).isoformat()


def schedule():
    return [f"{road}-{n}-{i}" for road in ROADS for n in (3, 5, 8) for i in (0, n // 2, n - 1)]


def preflight(review, archive):
    for name, sha in [("REVIEW.md", REVIEW), ("01-exceed.md", RULES), ("exceed.py", LOCKER)]:
        verify(review / name, sha)
    ws, prior, model, _, _ = fresh.register(archive)
    old = checked(RUNS / "rival-swap-replication-r109/plan.json", R109)
    training = checked(archive / "r14-paired-a/out/study/plan.json", TRAIN)
    if (
        any(
            old[k] != prior[k]
            for k in ("pin", "seed", "parent", "adapter", "reset", "trigger", "window")
        )
        or old["pin"] != KARTSIM_COMMIT
        or ws.upstream.commit != KARTSIM_COMMIT
        or training["pin"] != KARTSIM_COMMIT
        or training["seeds"]["eight"] != 143
    ):
        raise ValueError("lineage drift")
    rival = policy(
        torch.load(
            verify(archive / "r14-paired-a/out/study/eight/actor.pt", old["rivals"]["eight-143"]),
            map_location="cpu",
            weights_only=True,
        )
    )
    roads = {}
    for road, sha in ROADS.items():
        metadata = checked(ws.track_info_file(road), sha)
        if (
            not ws.is_ready(road)
            or not metadata["trainable"]
            or metadata["blockers"]
            or not metadata["routeAudit"]["loopClosed"]
            or metadata["track"] != road
            or road not in training["sources"]["eight"]
        ):
            raise ValueError("unsupported development road")
        verify(ws.track_file(road), training["hashes"][road])
        roads[road] = {"track": training["hashes"][road], "metadata": sha, "laps": metadata["laps"]}
    verify(ws.upstream.bench / "race-probe-core.ts", pairs.CORE)
    verify(
        Path(__file__).resolve().parents[1] / "src/kartsim_gym/_js/kartsim-gym-pack.ts", seats.ENTRY
    )
    inventory = {}
    fixed = set()
    openings = set()
    for folder, sha in [
        ("rival-fresh-approaches-r106", seats.REPORT),
        (
            "rival-swap-replication-r109",
            "a620780a1635d590566c1aa89ce92feb76fb7afbf8caf8f7055c859eccc98d57",
        ),
        ("rival-eight-coverage-r110", R110),
    ]:
        data = checked(RUNS / folder / "summary.json", sha)
        plan = checked(RUNS / folder / "plan.json", data["plan_sha256"])
        if set(plan["roads"]).intersection(roads) or any(r["track"] in roads for r in data["rows"]):
            raise ValueError("previous panel overlap")
        fixed.update(r["fixed"] for r in data["rows"] if r["fixed"])
        openings.update(r["opening"] for r in data["rows"] if r["opening"])
        inventory[folder] = {
            "plan_sha256": data["plan_sha256"],
            "report_sha256": sha,
            "starts": plan["starts"],
        }
    openings.update(prior["excluded"])
    if len(fixed) != 64 or len(openings) != 44:
        raise ValueError("unexpected prior histories")
    plan = {k: old[k] for k in ("pin", "seed", "reset", "parent", "adapter", "rivals", "trigger")}
    plan.update(
        study="R112 Normal only",
        review=REVIEW,
        rules=RULES,
        locker=LOCKER,
        r109=R109,
        training=TRAIN,
        roads=roads,
        engine="PackEnv JS",
        kart=0,
        collisions=True,
        slipstream=True,
        catchup=False,
        entry=seats.ENTRY,
        core=pairs.CORE,
        starts=schedule(),
        prior=inventory,
        fixed_excluded=sorted(fixed),
        opening_excluded=sorted(openings),
        limits={"normal": 18, "combined_resets": 36, "combined_cpu_s": LIMIT},
        normal_window="Offsets 0..95. Stop excludes first focal or target contact, rescue or retirement decision. First near <=0.010 and far >=0.020 by absolute gap from offset 1.",
        code={
            p.name: file_sha256(p)
            for p in map(Path, [__file__, geometry.__file__, pairs.__file__, seats.__file__])
        },
    )
    return ws, model, rival, plan


def stop_index(ticks, frames, i, j):
    for k in range(len(frames) - 1):
        if any(i in p[:2] or j in p[:2] for t in ticks[2 * k : 2 * k + 2] for p in t):
            return k
        if any(
            not frames[k + 1]["active"][s] or frames[k + 1]["rescues"][s] != frames[0]["rescues"][s]
            for s in (i, j)
        ):
            return k
    return len(frames) - 1


def read_seats(stream, obs, step):
    ids = np.full(obs["mask"].shape, -1, dtype=np.int8)
    for i, active in enumerate(obs["active"]):
        tick, slot, order = json.loads(stream.readline())
        expected = set(np.flatnonzero(obs["active"])) - {i} if active else set()
        if (tick, slot) != (2 * step, i) or set(order) != expected or len(order) != len(expected):
            raise ValueError("seat or clock drift")
        ids[i, : len(order)] = order
    if not np.array_equal(ids >= 0, obs["mask"]):
        raise ValueError("seat mask drift")
    return ids


def normal(env, seat_stream, tick_stream, model, rival, item, out, fixed, openings):
    _, n, i = item.split("-")
    n, i = int(n), int(i)
    actor = geometry.Driver(model, rival.as_policy(True), i, "visible")
    obs, info = env.reset(seed=999)
    history = hashlib.sha256()
    first = opening = None
    frames = []
    raw = defaultdict(list)
    while True:
        k = actor.step
        if info["decision_id"] != k:
            raise ValueError("clock drift")
        history.update(packet(obs, info))
        if k == 128:
            first = history.hexdigest()
        frames.append(snapshot(info, obs["active"]))
        for name, v in {**obs, **info}.items():
            raw[name].append(v)
        raw["seats"].append(read_seats(seat_stream, obs, k))
        if actor.event is None:
            if k >= 1024 or not obs["active"].all():
                break
        elif (
            k == actor.event["cut"] + 96
            or not obs["active"][i]
            or not obs["active"][actor.event["rival"]]
        ):
            break
        cmd = actor(obs)
        if actor.event is not None and actor.event["cut"] == k:
            opening = history.hexdigest()
        scores = np.zeros((n, sum(actions.HEADS)), dtype=np.float32)
        ego = {key: v[i : i + 1] for key, v in obs.items()}
        scores[i] = seats.logits.query(model, ego)
        others = obs["active"].copy()
        others[i] = False
        if others.any():
            scores[others] = rival.actor(rival.norm(torch.as_tensor(obs["state"][others]))).numpy()
        picks = np.stack(
            [x.argmax(axis=1) for x in np.split(scores, np.cumsum(actions.HEADS)[:-1], axis=1)],
            axis=1,
        )
        if not np.isfinite(scores).all() or not np.array_equal(cmd, picks):
            raise ValueError("Normal argmax mismatch")
        encoded = actions.encode(cmd)
        raw["logits"].append(scores)
        raw["proposal"].append(cmd.copy())
        raw["commands"].append(encoded)
        history.update(encoded.tobytes())
        obs, reward, term, trunc, info = env.step(cmd)
        audit(obs, term, trunc)
        for key, value in [("reward", reward), ("terminated", term), ("truncated", trunc)]:
            raw[key].append(value)
    ticks = pairs.read_ticks(tick_stream, {"frames": frames}, n)
    event = actor.event
    if first in fixed or opening in openings:
        status = "duplicate"
    elif event:
        status = "trigger"
    else:
        status = "retired" if not obs["active"].all() else "miss"
    if first:
        fixed.add(first)
    if opening:
        openings.add(opening)
    stop = 0
    gap = []
    if status == "trigger":
        cut = event["cut"]
        stop = stop_index(ticks[2 * cut :], frames[cut:], i, event["rival"])
        gap = [float(v[i, 12]) - float(v[i, 11]) for v in raw["logits"][cut : cut + stop]]
    meta = {
        "id": item,
        "status": status,
        "steps": actor.step,
        "event": event,
        "fixed": first,
        "opening": opening,
        "stop": stop,
        "history": history.hexdigest(),
        "obs_keys": list(obs),
        "info_keys": list(info),
        "speed_index": observation.index("forward_speed"),
    }
    path = out / f"{item}.npz"
    with path.open("xb") as stream:
        np.savez(
            stream,
            **{k: np.asarray(v) for k, v in raw.items()},
            meta=json.dumps(meta, allow_nan=False),
            ticks=json.dumps(ticks, allow_nan=False),
        )
    return {
        "id": item,
        "status": status,
        "normal_sha": file_sha256(path),
        "gap": gap,
        "stop": stop,
    }, meta


def lock(review, out):
    script = verify(review / "exceed.py", LOCKER)
    with (out / "lock.json").open("xb") as stream:
        subprocess.run(
            [sys.executable, "-B", str(script), "lock", str(out / "NORMAL.json")],
            stdout=stream,
            check=True,
        )
    return file_sha256(out / "lock.json")


@torch.inference_mode()
def run(out: Path, review: Path, archive: Path, digest: str | None = None):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-normal-lock-"):
        raise ValueError("use a fresh runs/rival-normal-lock-* directory")
    ws, model, rival, plan = preflight(review, archive)
    if digest is None:
        out.mkdir(exist_ok=False)
        print(freeze(out / "starts.json", plan))
        return
    if checked(out / "starts.json", digest) != plan:
        raise ValueError("registration drift")
    freeze(out / "started.json", {"utc": utc(), "starts_sha256": digest})
    traced = seats.SeatTrace(ws.upstream, ws.root, ws.node_bin)
    fixed, openings = set(plan["fixed_excluded"]), set(plan["opening_excluded"])
    rows = []
    attempts = []
    start = time.monotonic()
    with (out / "attempts.jsonl").open("x") as journal:
        for road in ROADS:
            for n in (3, 5, 8):
                traced.trace = out / f"{road}-{n}-ticks.jsonl"
                traced.seats = out / f"{road}-{n}-seats.jsonl"
                traced.trace.touch(exist_ok=False)
                traced.seats.touch(exist_ok=False)
                with (
                    traced.trace.open() as ticks,
                    traced.seats.open() as seat_stream,
                    PackEnv(
                        track=road, racers=n, collisions=True, slipstream=True, workspace=traced
                    ) as env,
                ):
                    for item in plan["starts"]:
                        if not item.startswith(f"{road}-{n}-"):
                            continue
                        if len(rows) >= 18 or cpu_seconds() >= LIMIT:
                            raise RuntimeError("incomplete: budget reached")
                        print(
                            json.dumps({"attempt": len(rows) + 1, "id": item, "utc": utc()}),
                            file=journal,
                            flush=True,
                        )
                        row, meta = normal(
                            env, seat_stream, ticks, model, rival, item, out, fixed, openings
                        )
                        rows.append(row)
                        attempts.append(meta)
                        print(
                            json.dumps({**meta, "normal_sha": row["normal_sha"], "utc": utc()}),
                            file=journal,
                            flush=True,
                        )
                    if ticks.read() or seat_stream.read():
                        raise ValueError("extra telemetry")
                if cpu_seconds() >= LIMIT:
                    raise RuntimeError("incomplete: CPU cap")
    if [r["id"] for r in rows] != schedule():
        raise ValueError("incomplete Normal batch")
    normal_sha = freeze(out / "NORMAL.json", rows)
    lock_sha = lock(review, out)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("incomplete: CPU cap")
    receipt = {
        "stage": "Normal locked; independent review required",
        "utc": utc(),
        "starts_sha256": digest,
        "normal_sha256": normal_sha,
        "lock_sha256": lock_sha,
        "attempts_sha256": file_sha256(out / "attempts.jsonl"),
        "resets": len(rows),
        "triggers": sum(r["status"] == "trigger" for r in rows),
        "cpu_s": cpu_seconds(),
        "wall_s": time.monotonic() - start,
        "steps": sum(r["steps"] for r in attempts),
    }
    print(freeze(out / "receipt.json", receipt), receipt)


if __name__ == "__main__":
    tyro.cli(run)
