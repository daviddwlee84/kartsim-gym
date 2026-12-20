"""Compare immediate and delayed feedback following impacts in archived live races."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pack_contact_feedback import CLEAR, GRID_PLAN, HORIZON, SEARCH, command, outcome, trace
from pack_mixed_grid import FOCAL, SEATS, TRACK, controllers, schedule
from pass_feasibility import prepared_workspace
from pass_forks import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

ARCHIVE = RUNS / "pack-mixed-grid-r38-resumed"
REFERENCE = "e78dab021687d6674d827e24a824d7a0b7c342caa7c2b90c985a1ed2677f378d"
HOLD = 8
LIMIT = 260


def select(frames, slot):
    for i in range(SEARCH + 1, len(frames)):
        previous = frames[i - 1]["hits"][slot]
        if frames[i]["hits"][slot] > previous == frames[i - 1 - CLEAR]["hits"][slot]:
            if i + HORIZON >= len(frames) or not all(frames[i + HORIZON]["active"]):
                return {"slot": slot, "cut": i, "status": "short"}
            m = frames[i]["route"][slot]
            return {
                "slot": slot,
                "cut": i,
                "metres": m,
                "section": int(m // 500),
                "status": "ready",
            }
    return {"slot": slot, "cut": None, "status": "miss"}


def inventory(ws, weights):
    report = json.loads(checked(ARCHIVE / "summary.json", REFERENCE).read_bytes())
    plan = json.loads(checked(ARCHIVE / "plan.json", GRID_PLAN).read_bytes())
    if (
        report["plan_sha256"] != GRID_PLAN
        or plan["pin"] != KARTSIM_COMMIT
        or plan["track_sha256"] != file_sha256(ws.track_file(TRACK))
        or plan["weights"] != weights
    ):
        raise ValueError("different R38 inputs")
    rows = []
    for slot, roster in enumerate(schedule()):
        ref = report["rows"][2 * slot]
        if (ref["rotation"], ref["mode"], ref["verified"], roster[slot]) != (
            slot,
            "visible",
            True,
            FOCAL,
        ):
            raise ValueError("wrong R38 grid")
        race = json.loads(
            checked(ARCHIVE / f"{slot}-visible.json", ref["tape_sha256"]).read_bytes()
        )
        rows.append({**select(race["frames"], slot), "sha256": ref["tape_sha256"]})
    return rows


def compare(env, adapter, row, *, archive=ARCHIVE, limit=LIMIT):
    slot, cut = row["slot"], row["cut"]
    race = json.loads(checked(archive / f"{slot}-visible.json", row["sha256"]).read_bytes())
    n = cut + HORIZON
    base = actions.decode_many(race["commands"][:n])

    def act(obs, i, delay):
        if i < cut:
            return base[i]
        if i < cut + delay:
            cmd = base[i].copy()
            cmd[slot] = base[cut - 1, slot]
            return cmd
        return command(obs, base[i], slot, "visible", adapter)

    live = trace(env, n, lambda obs, i: act(obs, i, 0), limit=limit)
    if live["tape"] != race["commands"][:n]:
        raise ValueError("Visible actions did not reproduce")
    for f, g in zip(live["frames"], race["frames"][: n + 1], strict=True):
        if (f["route"], f["impacts"], f["contacts"], f["rescues"]) != (
            g["route"],
            g["hits"],
            g["contacts"],
            g["rescues"],
        ):
            raise ValueError("live approach drift")
    held = trace(env, n, lambda obs, i: act(obs, i, HOLD), limit=limit)
    cmds = actions.decode_many(held["tape"])
    if trace(env, len(cmds), lambda _, i: cmds[i], limit=limit) != held:
        raise ValueError("held replay drift")
    live_score = outcome(live, live, base, slot, cut)
    held_score = outcome(held, live, base, slot, cut)
    changed = int((cmds[cut : cut + HOLD, slot] != base[cut : cut + HOLD, slot]).any(axis=1).sum())
    if not changed and held != live:
        raise ValueError("no-op drift")
    status = "changed" if changed else "noop"
    if any(x["retired"] or any(x["rescues"]) for x in (live_score, held_score)):
        status = "ineligible"
    return {
        **row,
        "status": status,
        "changed": changed,
        "live": live_score,
        "held": held_score,
        "tape": held["tape"],
    }


def summarize(rows):
    if [x["slot"] for x in rows] != list(range(SEATS)):
        raise ValueError("incomplete grids")
    changed = [r for r in rows if r["status"] == "changed"]
    sections = sorted({x["section"] for x in changed})
    gains = [x["live"]["metres"] - x["held"]["metres"] for x in changed]
    hits = sum(x["live"]["impacts"] - x["held"]["impacts"] for x in changed)
    up, down = sum(v > 0 for v in gains), sum(v < 0 for v in gains)
    return {
        "changed": len(changed),
        "sections": sections,
        "up": up,
        "down": down,
        "hits": hits,
        "pass": len(changed) >= 4
        and len(sections) >= 2
        and up > down
        and hits <= 0
        and all(r["status"] != "ineligible" for r in rows),
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("live-impact-entry"):
        raise ValueError("use a fresh live-impact-entry directory")
    ws = prepared_workspace()
    _, adapter, weights = controllers(file_sha256(ws.track_file(TRACK)))
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "source": REFERENCE,
            "pin": KARTSIM_COMMIT,
            "first_after": SEARCH,
            "clear": CLEAR,
            "horizon": HORIZON,
            "hold": HOLD,
            "weights": weights,
            "cpu_limit": LIMIT,
            "gate": "First new focal contact after 400 and 32 clear decisions. Compare immediate response to repeating the impact action eight times then returning to live control. Require four changed pairs across two 500 m route bands, more distance gains than losses, no extra aggregate impacts and no ineligible branches.",
        },
    )
    cuts = inventory(ws, weights)
    print("locations", [(x["slot"], x.get("metres")) for x in cuts], flush=True)
    panel = freeze(out / "cuts.json", cuts)
    rows = []
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for row in cuts:
            if cpu_seconds() >= LIMIT - 20:
                raise RuntimeError("CPU limit")
            rows.append(compare(env, adapter, row) if row["status"] == "ready" else row)
    scores = summarize(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "cuts_sha256": panel,
                "rows": rows,
                "scores": scores,
                "cpu_s": cpu_seconds(),
            },
        ),
        scores,
    )


if __name__ == "__main__":
    tyro.cli(run)
