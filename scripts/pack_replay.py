"""Record one shared offline grid and validate its replay with the pinned spectator."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import tyro
from grid_sweep import TRACK, audit
from ground_loss import RUNS
from independent_duels import PARENT
from novel_roads import freeze
from pass_feasibility import prepared_workspace
from pass_forks import checked, solo
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

SEATS = 8
KEYS = ("up", "down", "left", "right", "drift", "boost", "exceed")
LIMIT = 150
DEFAULT = RUNS / "pack-replay-r37"


def mask(action):
    steer, accel, drift, boost, exceed = actions.decode(action)
    return (
        int(accel == 1)
        | (int(accel == 2) << 1)
        | (steer << 2)
        | (drift << 4)
        | (boost << 5)
        | (exceed << 6)
    )


def snapshot(info, active):
    return {
        "tick": info["sim_time_ms"] // 16,
        "contacts": info["contacts"],
        "active": active.tolist(),
        "route": info["route_m"].tolist(),
        "bursts": info["slipstream_bursts"].tolist(),
        "rescues": info["rescues"].tolist(),
        "hits": info["kart_impacts"].tolist(),
        "ms": info["race_ms"].tolist(),
    }


def drive(ws, actor=None, tape=None):
    if (actor is None) == (tape is None):
        raise ValueError("supply exactly one controller")
    with PackEnv(track=TRACK, racers=SEATS, collisions=True, slipstream=True, workspace=ws) as env:
        obs, info = env.reset(seed=999)
        done = np.zeros(SEATS, dtype=bool)
        audit(obs, done, done)
        frames = [snapshot(info, obs["active"])]
        commands = []
        while obs["active"].any():
            active = obs["active"]
            if actor is not None:
                cmd = actor(obs["state"]).copy()
                cmd[~active] = 0
            else:
                if len(commands) >= len(tape):
                    raise ValueError("short synchronized tape")
                cmd = actions.decode_many(tape[len(commands)])
            if cmd[~active].any():
                raise ValueError("nonzero retired input")
            commands.append(actions.encode(cmd).tolist())
            obs, reward, terminated, truncated, info = env.step(cmd)
            if (done & ~terminated).any() or reward[done].any() or truncated.any():
                raise ValueError("invalid retirement or timeout")
            audit(obs, terminated, truncated)
            done = terminated.copy()
            frames.append(snapshot(info, obs["active"]))
        if not info["finished"].all() or (tape is not None and commands != tape):
            raise ValueError("incomplete race or unused commands")
        return {"commands": commands, "frames": frames}


def changes(commands, slot, finish, ticks):
    # Controller output is held for two ticks. Finished seats are neutral.
    result = []
    previous = 0
    for tick in range(ticks):
        value = mask(commands[tick // 2][slot]) if tick < finish else 0
        if value != previous:
            result.append([tick, value])
            previous = value
    return result


def validate(source, race):
    frames = source["frames"]
    commands = source["commands"]
    last = frames[-1]
    meta = race["metadata"]
    if (
        race["format"] != "kart-race"
        or race["version"] != 1
        or meta["track"]["id"] != TRACK
        or meta["kart"]["id"] != 0
        or meta["laps"] != 2
        or meta["tickMs"] != 16
        or meta["ticks"] != last["tick"]
        or not meta["rules"]["collisions"]
        or not meta["rules"]["slipstream"]["enabled"]
        or meta["rules"]["catchup"]
        or len(frames) != len(commands) + 1
        or len(race["frames"]) != len(frames)
    ):
        raise ValueError("different clock or race configuration")
    if [(r["slot"], r["id"]) for r in race["participants"]] != [
        (i, f"ai-{i + 1}") for i in range(SEATS)
    ]:
        raise ValueError("different seat identity")
    expected = sorted(range(SEATS), key=lambda i: (last["ms"][i], i))
    if [(r["rank"], r["slot"], r["outcome"], r["raceMs"]) for r in race["standings"]] != [
        (rank, i, "finished", last["ms"][i]) for rank, i in enumerate(expected, 1)
    ]:
        raise ValueError("different standings")
    if (
        race["statistics"]["contacts"] != last["contacts"]
        or race["statistics"]["slipstreamCounts"] != last["bursts"]
        or last["contacts"] <= 0
        or sum(last["bursts"]) <= 0
        or any(last["rescues"])
    ):
        raise ValueError("different interactions or automatic rescue")
    if tuple(race["inputs"]["keys"]) != KEYS or len(race["inputs"]["slots"]) != SEATS:
        raise ValueError("different input schema")
    for slot in range(SEATS):
        ms = last["ms"][slot]
        finish = ms // 16
        if (
            not ms
            or ms % 16
            or race["inputs"]["slots"][slot]["changes"]
            != changes(commands, slot, finish, last["tick"])
        ):
            raise ValueError(f"input or finish clock drift in slot {slot}")
        if (
            sum(e["type"] == "slipstream-burst" and e["slot"] == slot for e in race["events"])
            != last["bursts"][slot]
        ):
            raise ValueError("different draft events")
    columns = race["state"]["columns"]
    route, draft = columns.index("distance"), columns.index("draftCount")
    for i, (packet, visual) in enumerate(zip(frames, race["frames"], strict=True)):
        tick = packet["tick"]
        if (
            tick != min(i * 2, last["tick"])
            or visual["tick"] != tick
            or len(visual["cars"]) != SEATS
        ):
            raise ValueError("different frame clock")
        for slot, car in enumerate(visual["cars"]):
            if packet["active"][slot] != (tick * 16 < last["ms"][slot]):
                raise ValueError("different retirement tick")
            # The spectator rounds distance to millimetres; PackEnv uses float32.
            if (
                abs(car[route] - packet["route"][slot]) > 0.0011
                or car[draft] != packet["bursts"][slot]
            ):
                raise ValueError(f"different seat trajectory at frame {i}, slot {slot}")
    return {
        "order": expected,
        "finish_ms": last["ms"],
        "contacts": last["contacts"],
        "bursts": last["bursts"],
        "rescues": last["rescues"],
        "ticks": last["tick"],
        "frames": len(frames),
        "decisions": len(commands),
    }


def record(ws, source, work):
    # Only substitute the policy input in a disposable copy of the upstream recorder.
    for folder in ("bench", "live", "race"):
        shutil.copytree(ws.upstream.webclone / folder, work / folder)
    for target in ("live-policy.ts", "live-driver.ts"):
        shutil.copyfile(Path(__file__).with_name("pack_tape.ts"), work / "live" / target)
    ws.run("node", str(work / "bench/build-race-probe.mjs"), str(ws.client), str(work / "out"))
    lineup = []
    for i in range(SEATS):
        filename = f"seat-{i}.json"
        freeze(
            work / filename,
            {
                "track": TRACK,
                "name": "Village Highway",
                "laps": 2,
                "kart": 0,
                "repeat": 2,
                "tickMs": 16,
                "obsDim": 82,
                "source": "PackEnv",
                "masks": [mask(cmd[i]) for cmd in source["commands"]],
            },
        )
        lineup.append({"slot": i, "id": f"ai-{i + 1}", "name": f"AI {i + 1}", "driver": filename})
    freeze(work / "lineup.json", {"format": "kart-lineup", "version": 1, "participants": lineup})
    dest = work / "recorded.json"
    ws.run(
        "node",
        str(work / "out/race-probe.mjs"),
        str(ws.track_file(TRACK)),
        str(work / "lineup.json"),
        str(dest),
        "300",
        "1",
        "1",
        "0",
        str(SEATS),
        "0",
        TRACK,
    )
    race = json.loads(dest.read_bytes())
    for entry in race["participants"]:
        entry["model"] = {"source": "shared PackEnv expert", "sha256": PARENT}
    race["statistics"].pop("trace", None)
    return race


def check_reader(ws, path):
    js = ws.upstream.webclone / "race-viewer/replay-source.mjs"
    code = """import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const { ReplaySource } = await import(pathToFileURL(process.argv[1]).href);
const replay = new ReplaySource(JSON.parse(readFileSync(process.argv[2], 'utf8')));
for (const t of [0, replay.durationSeconds / 2, replay.durationSeconds]) {
  const frame = replay.sample(t);
  if (frame.length !== 8 || !frame.flat().every(Number.isFinite)) throw Error('bad viewer sample');
}
for (let slot=0; slot<8; slot++) {
  const finish=replay.finishTimes.get(slot);
  if (replay.finished(slot,(finish-1)/1000) || !replay.finished(slot,(finish+1)/1000)) throw Error('bad retirement');
}
console.log(JSON.stringify({duration:replay.durationSeconds, seats:replay.finishTimes.size}));"""
    return json.loads(ws.run("node", "--input-type=module", "-e", code, str(js), str(path)))


def run(out: Path = DEFAULT, init: Path = RUNS / "r2-state-a-send/init.pt"):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("pack-replay"):
        raise ValueError("use a fresh runs/pack-replay* directory")
    ws = prepared_workspace()
    actor = solo(checked(init, PARENT)).as_policy(True)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "track_sha256": file_sha256(ws.track_file(TRACK)),
            "actor": PARENT,
            "seats": SEATS,
            "collisions": True,
            "slipstream": True,
            "catchup": False,
            "tick_ms": 16,
            "repeat": 2,
            "cpu_limit": LIMIT,
            "rule": "match fresh replay packets, all seat inputs, standings, retirements, contact and draft counters",
        },
    )
    source = drive(ws, actor=actor)
    tape_hash = freeze(out / "shared.json", source)
    if drive(ws, tape=source["commands"]) != source:
        raise ValueError("independent PackEnv replay diverged")
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        race = record(ws, source, Path(scratch))
        result = validate(source, race)
        candidate = Path(scratch) / "candidate.json"
        candidate.write_text(json.dumps(race, allow_nan=False, separators=(",", ":")))
        reader = check_reader(ws, candidate)
        if reader["seats"] != SEATS or abs(reader["duration"] - result["ticks"] * 0.016) > 1e-6:
            raise ValueError("spectator reader clock mismatch")
        if cpu_seconds() >= LIMIT:
            raise RuntimeError("budget exceeded")
        candidate.rename(out / "race.json")
    result.update(
        plan_sha256=plan,
        source_sha256=tape_hash,
        replay_sha256=file_sha256(out / "race.json"),
        reader=reader,
        cpu_s=cpu_seconds(),
    )
    print(freeze(out / "summary.json", result), result)


if __name__ == "__main__":
    tyro.cli(run)
