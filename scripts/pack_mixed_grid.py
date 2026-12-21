"""Rotate eight distinct frozen controllers through a paired shared-world grid."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import torch
import tyro
from calibrate_passes import exported
from grid_sweep import TRACK, audit
from ground_loss import RUNS
from independent_duels import PARENT
from novel_roads import freeze
from pace_grid import inputs
from pack_eval import load_adapter
from pack_replay import SEATS, snapshot
from pass_feasibility import prepared_workspace
from pass_forks import checked, packet, solo
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, PEER_DIM, PackEnv

FOCAL = "adapter-11"
ROSTER = (
    FOCAL,
    "single-141",
    "eight-141",
    "single-142",
    "expert",
    "eight-142",
    "single-143",
    "eight-143",
)
MODES = ("visible", "masked")
ADAPTER = "e534350c3372f9e162b0297500b2d08c366f4667c44d3c47b123aaa4207047ac"
LIMIT = 480


def schedule():
    return [ROSTER[-i:] + ROSTER[:-i] for i in range(SEATS)]


def controllers(track_digest):
    actors, paths = inputs(RUNS, track_digest)
    expert = solo(checked(RUNS / "r2-state-a-send/init.pt", PARENT))
    adapter = load_adapter(
        checked(RUNS / "pack-r3-visible/last.pt", ADAPTER), expert, PARENT, (MAX_PEERS, PEER_DIM)
    )
    if adapter.blind:
        raise ValueError("expected a peer-visible adapter")
    policies = {n: exported(paths[n], a["sha256"]) for n, a in actors.items()}
    policies["expert"] = expert.as_policy(True)
    digests = {n: a["sha256"] for n, a in actors.items()}
    digests.update({"expert": PARENT, FOCAL: ADAPTER})
    if set(digests) != set(ROSTER) or len(set(digests.values())) != SEATS:
        raise ValueError("unexpected controller lineage")
    return policies, adapter, digests


def choose(obs, roster, mode, policies, adapter):
    if mode not in MODES:
        raise ValueError("unknown visibility mode")
    commands = np.zeros((SEATS, len(actions.HEADS)), dtype=np.int64)
    for slot, name in enumerate(roster):
        if not obs["active"][slot]:
            continue
        if name == FOCAL:
            ego = {k: v[slot : slot + 1] for k, v in obs.items()}
            if mode == "masked":
                ego["mask"] = np.zeros_like(ego["mask"])
            commands[slot] = adapter.greedy(ego)[0]
        else:
            commands[slot] = policies[name](obs["state"][slot : slot + 1])[0]
    return commands


def drive(env, controller=None, tape=None):
    if controller is None and tape is None:
        raise ValueError("provide a controller or tape")
    obs, info = env.reset(seed=999)
    done = np.zeros_like(obs["active"], dtype=bool)
    audit(obs, done, done)
    history = hashlib.sha256(packet(obs, info))
    commands = []
    frames = [snapshot(info, obs["active"])]
    while obs["active"].any():
        if tape is not None:
            if len(commands) >= len(tape):
                raise ValueError("short tape")
            cmd = actions.decode_many(tape[len(commands)])
            if controller is not None and not np.array_equal(controller(obs), cmd):
                raise ValueError("recovered input differs from frozen policy")
        else:
            assert controller is not None
            cmd = controller(obs)
        if cmd[~obs["active"]].any():
            raise ValueError("retired input")
        commands.append(actions.encode(cmd).tolist())
        obs, reward, term, trunc, info = env.step(cmd)
        if (done & ~term).any() or reward[done].any():
            raise ValueError("retired slot changed")
        audit(obs, term, trunc)
        done = term.copy()
        frames.append(snapshot(info, obs["active"]))
        history.update(packet(obs, info))
        if info["decision_id"] != len(commands):
            raise ValueError("decision clock drift")
    if tape is not None and commands != tape:
        raise ValueError("unused or different commands")
    return {
        "commands": commands,
        "frames": frames,
        "outcomes": info["outcome"].tolist(),
        "packet_sha256": history.hexdigest(),
    }


def classify(source, roster):
    if len(roster) != SEATS or set(roster) != set(ROSTER) or len(source["outcomes"]) != SEATS:
        raise ValueError("invalid seat inventory")
    final = source["frames"][-1]
    if any(final["active"]) or len(source["commands"]) + 1 != len(source["frames"]):
        raise ValueError("incomplete shared race")
    times = [
        ms if outcome == "finished" else None
        for ms, outcome in zip(final["ms"], source["outcomes"], strict=True)
    ]
    result = {}
    for i, name in enumerate(roster):
        ms = times[i]
        if ms is not None and not 0 < ms <= final["tick"] * 16:
            raise ValueError("invalid seat finish")
        result[name] = {
            "slot": i,
            "outcome": source["outcomes"][i],
            "finish_ms": ms,
            "rank": None if ms is None else 1 + sum(t is not None and t < ms for t in times),
            "rescues": final["rescues"][i],
            "impacts": final["hits"][i],
            "bursts": final["bursts"][i],
        }
    return result


def summarize(rows):
    if [(r["rotation"], r["mode"]) for r in rows] != [(i, m) for i in range(SEATS) for m in MODES]:
        raise ValueError("missing or out-of-order grid")
    totals = {}
    for mode in MODES:
        races = [r for r in rows if r["mode"] == mode]
        for i, r in enumerate(races):
            if (
                set(r["drivers"]) != set(ROSTER)
                or any(r["drivers"][n]["slot"] != j for j, n in enumerate(schedule()[i]))
                or not r["verified"]
            ):
                raise ValueError("unverified rotation")
        by_driver = {}
        for n in ROSTER:
            data = [r["drivers"][n] for r in races]
            ranks = [x["rank"] for x in data if x["rank"] is not None]
            by_driver[n] = {
                "finished": len(ranks),
                "strict": sum(x["rank"] is not None and x["rescues"] == 0 for x in data),
                "wins": ranks.count(1),
                "mean_finish_rank": sum(ranks) / len(ranks) if ranks else None,
                **{k: sum(x[k] for x in data) for k in ("impacts", "bursts", "rescues")},
            }
        totals[mode] = {"drivers": by_driver, "contacts": sum(r["contacts"] for r in races)}
    pairs = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        v, m = (r["drivers"][FOCAL] for r in (a, b))
        valid = v["rank"] is not None and m["rank"] is not None
        pairs.append(
            {
                "slot": v["slot"],
                "ranks": [v["rank"], m["rank"]],
                "delta_ms": v["finish_ms"] - m["finish_ms"] if valid else None,
                "rank_result": (
                    "unpaired"
                    if not valid
                    else "better"
                    if v["rank"] < m["rank"]
                    else "worse"
                    if v["rank"] > m["rank"]
                    else "tie"
                ),
                "impacts": [v["impacts"], m["impacts"]],
                "contacts": [a["contacts"], b["contacts"]],
            }
        )
    return {
        "totals": totals,
        "pairs": pairs,
        "rank_results": dict(Counter(r["rank_result"] for r in pairs)),
    }


def recover_prefix(folder, digest):
    """Bind an interrupted recording to this exact plan before starting a worker."""
    checked(folder / "plan.json", digest)
    expected = [f"{i}-{mode}.json" for i in range(SEATS) for mode in MODES]
    files = {p.name for p in folder.glob("*.json")} - {"plan.json"}
    if not files or files != set(expected[: len(files)]):
        raise ValueError("expected a nonempty contiguous prefix of an interrupted grid")
    return {name: file_sha256(folder / name) for name in expected[: len(files)]}


@torch.inference_mode()
def run(out: Path = RUNS / "pack-mixed-grid-r38", resume_from: Path | None = None):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("pack-mixed-grid"):
        raise ValueError("use a fresh runs/pack-mixed-grid* directory")
    ws = prepared_workspace()
    track_digest = file_sha256(ws.track_file(TRACK))
    policies, adapter, weights = controllers(track_digest)
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "track_sha256": track_digest,
            "weights": weights,
            "grids": schedule(),
            "modes": MODES,
            "focal": FOCAL,
            "kart": 0,
            "reset": 999,
            "collisions": True,
            "slipstream": True,
            "catchup": False,
            "cpu_limit": LIMIT,
            "rule": "all eight cyclic rotations, identical weights except ego visibility, replay every command grid and compare all packets; no causal interpretation of rank alone",
        },
    )
    recovered = recover_prefix(resume_from, digest) if resume_from is not None else {}

    def actor(roster, mode):
        return partial(choose, roster=roster, mode=mode, policies=policies, adapter=adapter)

    start = time.monotonic()
    rows = []
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for i, roster in enumerate(schedule()):
            for mode in MODES:
                if time.monotonic() - start >= LIMIT - 25:
                    raise RuntimeError("insufficient evaluation headroom")
                path = out / f"{i}-{mode}.json"
                if resume_from is not None and path.name in recovered:
                    old = checked(resume_from / path.name, recovered[path.name])
                    source = json.loads(old.read_bytes())
                else:
                    source = drive(env, controller=actor(roster, mode))
                drivers = classify(source, roster)
                tape_digest = freeze(path, source)
                if path.name in recovered and tape_digest != recovered[path.name]:
                    raise ValueError("recovered tape changed")
                rows.append(
                    {
                        "rotation": i,
                        "mode": mode,
                        "drivers": drivers,
                        "contacts": source["frames"][-1]["contacts"],
                        "decisions": len(source["commands"]),
                        "tape_sha256": tape_digest,
                        "verified": False,
                    }
                )
            print("recorded rotation", i, flush=True)
    # Child CPU becomes visible on exit. Reserve wall time for the active replay worker.
    recording_cpu = cpu_seconds()
    replay_start = time.monotonic()
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for row in rows:
            if recording_cpu + time.monotonic() - replay_start >= LIMIT - 15:
                raise RuntimeError("insufficient replay headroom")
            path = out / "{rotation}-{mode}.json".format(**row)
            source = json.loads(checked(path, row["tape_sha256"]).read_bytes())
            verify_actor = (
                actor(schedule()[row["rotation"]], row["mode"]) if path.name in recovered else None
            )
            if drive(env, controller=verify_actor, tape=source["commands"]) != source:
                raise ValueError("shared packets or command replay diverged")
            row["verified"] = True
    scores = summarize(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "rows": rows,
                **scores,
                "recovered": recovered,
                "cpu_s": cpu_seconds(),
            },
        ),
        scores,
    )


if __name__ == "__main__":
    tyro.cli(run)
