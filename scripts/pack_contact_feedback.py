"""Compare first-impact feedback with a collision-free input tape and matched traffic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import tyro
from grid_sweep import audit
from ground_loss import RUNS
from novel_roads import freeze
from pack_mixed_grid import FOCAL, SEATS, TRACK, choose, controllers, schedule
from pass_feasibility import prepared_workspace
from pass_forks import checked, packet
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

SEARCH = 400
HORIZON = 96
ARMS = ("fixed", "visible", "masked")
LIMIT = 180
GRID_PLAN = "7ca9f375de0f5d1a7de6c76ebcd0f9e693daac9ad9fe7b0f0c8f67b6e187a239"


def command(obs, base, slot, mode, adapter):
    if mode not in ARMS:
        raise ValueError("unknown branch")
    cmd = base.copy()
    if mode != "fixed":
        ego = {k: v[slot : slot + 1] for k, v in obs.items()}
        if mode == "masked":
            ego["mask"] = np.zeros_like(ego["mask"])
        cmd[slot] = adapter.greedy(ego)[0]
    return cmd


def trace(env, n, act, *, limit=LIMIT):
    """Stop at any retirement: an identical eight-driver tape is no longer possible."""
    obs, info = env.reset(seed=999)
    empty = np.zeros(SEATS, dtype=bool)
    audit(obs, empty, empty)
    h = hashlib.sha256(packet(obs, info))
    frames = []
    tape = []

    def save():
        frames.append(
            {
                "digest": h.hexdigest(),
                "route": info["route_m"].tolist(),
                "impacts": info["kart_impacts"].tolist(),
                "rescues": info["rescues"].tolist(),
                "contacts": info["contacts"],
                "retired": np.flatnonzero(~obs["active"]).tolist(),
            }
        )

    save()
    for i in range(n):
        if cpu_seconds() >= limit - 10:
            raise RuntimeError("CPU allowance exhausted")
        cmd = act(obs, i)
        ids = actions.encode(cmd)
        tape.append(ids.tolist())
        obs, _, term, trunc, info = env.step(cmd)
        audit(obs, term, trunc)
        if info["decision_id"] != i + 1:
            raise ValueError("shared clock drift")
        h.update(ids.tobytes())
        h.update(packet(obs, info))
        save()
        if not obs["active"].all():
            break
    return {"frames": frames, "tape": tape}


LATE_END = 1200
CLEAR = 32


def first_hit(frames, slot, mid_race=False):
    begin, end, clear = (SEARCH, LATE_END, CLEAR) if mid_race else (0, SEARCH, 0)
    for i in range(begin + 1, min(end + 1, len(frames))):
        previous = frames[i - 1]["impacts"][slot]
        if (
            frames[i]["impacts"][slot] > previous
            and previous == frames[i - 1 - clear]["impacts"][slot]
        ):
            return i
    return None


def outcome(result, reference, base, slot, cut):
    frames = result["frames"]
    if frames[cut] != reference["frames"][cut]:
        raise ValueError("unmatched release history")
    cmds = np.array(result["tape"])
    diff = cmds != actions.encode(base[: len(cmds)])
    if diff[:cut].any() or np.delete(diff, slot, axis=1).any():
        raise ValueError("traffic or prefix inputs changed")
    start, end = frames[cut], frames[-1]
    return {
        "steps": len(cmds) - cut,
        "changed": int(diff[:, slot].sum()),
        "metres": end["route"][slot] - start["route"][slot],
        "impacts": end["impacts"][slot] - start["impacts"][slot],
        "contacts": end["contacts"] - start["contacts"],
        "rescues": end["rescues"],
        "retired": end["retired"],
        "digest": end["digest"],
    }


def contrast(row):
    if row["status"] != "complete":
        raise ValueError("cannot score an incomplete grid")
    on, off = row["on"], row["off"]
    if off["visible"] != off["fixed"]:
        raise ValueError("original Visible policy did not reproduce the donor")
    for arms in (on, off):
        if set(arms) != set(ARMS) or any(
            x["steps"] != HORIZON or any(x["rescues"]) or x["retired"] for x in arms.values()
        ):
            raise ValueError("ineligible branch")

    def delta(arms, other, key):
        return arms["visible"][key] - arms[other][key]

    return {
        "live_m": delta(on, "fixed", "metres"),
        "live_hits": delta(on, "fixed", "impacts"),
        "peer_m": delta(on, "masked", "metres") - delta(off, "masked", "metres"),
        "peer_hits": delta(on, "masked", "impacts") - delta(off, "masked", "impacts"),
    }


def summarize(rows, mid_race=False):
    if [r["slot"] for r in rows] != list(range(SEATS)):
        raise ValueError("incomplete grid")
    complete = [r for r in rows if r["status"] == "complete"]
    data = [contrast(r) for r in complete]
    summary = {}
    for key in ("live", "peer"):
        gains = [x[key + "_m"] for x in data]
        hits = sum(x[key + "_hits"] for x in data)
        up = sum(v > 0 for v in gains)
        down = sum(v < 0 for v in gains)
        enough = len(data) == SEATS
        if mid_race:
            effective = sum(
                r["on"]["visible"]["changed"] > 0 if key == "live" else r["peer_changed"]
                for r in complete
            )
            enough = effective >= 4 and not any(r["status"] == "ineligible" for r in rows)
        summary[key] = {
            "up": up,
            "down": down,
            "ties": len(gains) - up - down,
            "total_m": sum(gains),
            "impacts": hits,
            "pass": up > down and hits <= 0 and enough,
            **({"effective": effective} if mid_race else {}),
        }
    return summary


def branch(env, reference, base, slot, cut, mode, adapter):
    def act(obs, i):
        return command(obs, base[i], slot, mode if i >= cut else "fixed", adapter)

    run = trace(env, cut + HORIZON, act)
    score = outcome(run, reference, base, slot, cut)
    if mode == "fixed" and score["changed"]:
        raise ValueError("fixed inputs changed")
    return score, run["tape"]


def study(env, slot, donor, mid_race):
    end = LATE_END if mid_race else SEARCH
    base = actions.decode_many(donor["tape"])
    ref = trace(env, min(len(base), end), lambda _, i: base[i])
    cut = first_hit(ref["frames"], slot, mid_race)
    row = {
        "slot": slot,
        "cut": cut,
        "observed": len(ref["tape"]),
        "retired": ref["frames"][-1]["retired"],
        "search_sha256": ref["frames"][-1]["digest"],
    }
    if cut is None:
        row["status"] = "short" if len(ref["tape"]) < end else "miss"
    elif len(base) < cut + HORIZON or ref["frames"][cut]["retired"]:
        row["status"] = "short"
    else:
        row["status"] = "pending"
        row["at_hit"] = ref["frames"][cut]
    return row, ref


def branches(env, row, donor, reference, adapter):
    base = actions.decode_many(donor["tape"])
    scores, tapes = {}, {}
    for mode in ARMS:
        scores[mode], tapes[mode] = branch(
            env, reference, base, row["slot"], row["cut"], mode, adapter
        )
    return scores, tapes


def verify(env, records, rows, key, donors, mid_race):
    for slot, mode, tape, digest in records:
        base = actions.decode_many(tape)
        result = trace(env, len(base), lambda _, i, b=base: b[i])
        if result["tape"] != tape or result["frames"][-1]["digest"] != digest:
            raise ValueError(f"replay mismatch at slot {slot}: {mode}")
        row = rows[slot]
        if mode == "search" and first_hit(result["frames"], slot, mid_race) != row["cut"]:
            raise ValueError("first impact changed")
        if mode in ARMS:
            cut = row["cut"]
            donor = donors[slot]
            if key == "on" and result["frames"][cut] != row["at_hit"]:
                raise ValueError("impact boundary changed")
            reference = result if key == "on" else donor
            recomputed = outcome(result, reference, actions.decode_many(donor["tape"]), slot, cut)
            if recomputed != row[key][mode]:
                raise ValueError("post-impact score mismatch")


@torch.inference_mode()
def run(out: Path, mid_race: bool = False):
    end = LATE_END if mid_race else SEARCH
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("pack-contact-feedback"):
        raise ValueError("use a fresh runs/pack-contact-feedback* directory")
    ws = prepared_workspace()
    track = file_sha256(ws.track_file(TRACK))
    policies, adapter, weights = controllers(track)
    plan = json.loads(
        checked(RUNS / "pack-mixed-grid-r38-resumed/plan.json", GRID_PLAN).read_bytes()
    )
    if (plan["pin"], plan["track_sha256"], plan["weights"], plan["grids"]) != (
        KARTSIM_COMMIT,
        track,
        weights,
        [list(g) for g in schedule()],
    ):
        raise ValueError("R38 lineup changed")
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "grid": GRID_PLAN,
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "weights": weights,
            "search": end,
            "horizon": HORIZON,
            "reset": 999,
            "slipstream": True,
            "arms": ARMS,
            "cpu_limit": LIMIT,
            "rule": "First new impact at decisions 401-1200 after 32 clear decisions. Require four changed on branches per contrast, no ineligible branches, more progress gains than losses and no aggregate impact increase. Peer contrast subtracts collision-off difference."
            if mid_race
            else "First focal impact on taped traffic. Require eight full unassisted grids, more gains than losses and no aggregate impact increase for Visible over fixed and separately for (Visible - Masked) on minus off.",
        },
    )

    def world(collisions):
        return PackEnv(
            track=TRACK, racers=SEATS, collisions=collisions, slipstream=True, workspace=ws
        )

    donors = []
    rows = []
    hashes = {}
    replays = {False: [], True: []}
    with world(False) as env:
        for slot, roster in enumerate(schedule()):
            if roster[slot] != FOCAL:
                raise ValueError("slot mismatch")
            donor = trace(
                env,
                end + HORIZON,
                lambda obs, _, r=roster: choose(obs, r, "visible", policies, adapter),
            )
            final = donor["frames"][-1]
            if final["contacts"] or any(final["impacts"]):
                raise ValueError("collision-free donor has impacts")
            donors.append(donor)
            replays[False].append((slot, "donor", donor["tape"], final["digest"]))
    for enabled, key in ((True, "on"), (False, "off")):
        with world(enabled) as env:
            for slot, donor in enumerate(donors):
                if enabled:
                    row, ref = study(env, slot, donor, mid_race)
                    rows.append(row)
                    replays[True].append((slot, "search", ref["tape"], row["search_sha256"]))
                else:
                    row, ref = rows[slot], donor
                if row["status"] != "pending":
                    continue
                scores, tapes = branches(env, row, donor, ref, adapter)
                row[key] = scores
                if enabled and mid_race:
                    row["peer_changed"] = tapes["visible"] != tapes["masked"]
                for mode in ARMS:
                    replays[enabled].append((slot, mode, tapes[mode], scores[mode]["digest"]))
                if not enabled:
                    row["status"] = (
                        "ineligible"
                        if any(
                            x["retired"] or any(x["rescues"])
                            for k in ("on", "off")
                            for x in row[k].values()
                        )
                        else "complete"
                    )
                    if row["status"] == "complete":
                        row["contrast"] = contrast(row)
    for enabled, key in ((True, "on"), (False, "off")):
        path = out / f"{key}.json"
        hashes[key] = freeze(path, replays[enabled])
        with world(enabled) as env:
            verify(
                env,
                json.loads(checked(path, hashes[key]).read_bytes()),
                rows,
                key,
                donors,
                mid_race,
            )
    summary = summarize(rows, mid_race)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "archives": hashes,
                "rows": rows,
                "summary": summary,
                "cpu_s": cpu_seconds(),
            },
        ),
        summary,
    )


if __name__ == "__main__":
    tyro.cli(run)
