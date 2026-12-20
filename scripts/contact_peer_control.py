"""Mask peer observations only after a verified live impact in the R44 grids."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from impact_orders import STRIDES, grids
from live_impact_entry import GRID_PLAN, HORIZON, select
from novel_roads import freeze
from pack_contact_feedback import command, outcome, trace
from pack_mixed_grid import SEATS, TRACK, controllers
from pass_feasibility import prepared_workspace
from pass_forks import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

SOURCE = RUNS / "impact-orders-r44-resumed"
REPORT = "3b8fac59dbdd8d555615dc5f4f3e561ec76ae2861f6f5fc230506c686454f4c4"
LIMIT = 300
MODES = ("visible", "masked")


def archive(ws, weights):
    ref = json.loads(checked(SOURCE / "summary.json", REPORT).read_bytes())
    plan = json.loads(checked(SOURCE / "plan.json", ref["plan_sha256"]).read_bytes())
    cuts = json.loads(checked(SOURCE / "cuts.json", ref["cuts_sha256"]).read_bytes())
    grid = json.loads(
        checked(RUNS / "pack-mixed-grid-r38-resumed/plan.json", GRID_PLAN).read_bytes()
    )
    if (
        plan["grid"] != GRID_PLAN
        or plan["pin"] != KARTSIM_COMMIT
        or grid["weights"] != weights
        or grid["track_sha256"] != file_sha256(ws.track_file(TRACK))
        or plan["horizon"] != HORIZON
    ):
        raise ValueError("changed inputs")
    for s in STRIDES:
        k = str(s)
        if [list(g) for g in grids(s)] != plan["orders"][k] or len(cuts[k]) != 8:
            raise ValueError("changed orders")
        for slot, (cut, row) in enumerate(zip(cuts[k], ref["rows"][k], strict=True)):
            if (
                row["slot"] != slot
                or cut["slot"] != slot
                or cut["cut"] != row["cut"]
                or cut["sha256"] != row["sha256"]
            ):
                raise ValueError("changed cut")
            if (cut["status"], row["status"]) not in [("ready", "changed"), ("miss", "miss")]:
                raise ValueError("unexpected R44 eligibility")
    return ref["rows"]


def pair(env, adapter, stride, row):
    slot, cut = row["slot"], row["cut"]
    src = json.loads(
        checked(SOURCE / str(stride) / f"{slot}-visible.json", row["sha256"]).read_bytes()
    )
    first = select(src["frames"], slot)
    if first["cut"] != cut or (first["status"] == "miss" and row["status"] != "miss"):
        raise ValueError("event drift")
    if first["status"] == "miss":
        return first
    if first["status"] != "ready" or first["section"] != row["section"]:
        raise ValueError("incomplete event")
    n = cut + HORIZON
    base = actions.decode_many(src["commands"][:n])

    def branch(mode):
        def act(obs, i):
            if i < cut:
                return base[i]
            return command(obs, base[i], slot, mode, adapter)

        return trace(env, n, act, limit=LIMIT)

    visible = branch("visible")
    control = outcome(visible, visible, base, slot, cut)
    if control != row["live"] or control["changed"]:
        raise ValueError("visible response mismatch")
    masked = branch("masked")
    alternative = outcome(masked, visible, base, slot, cut)
    tape = actions.decode_many(masked["tape"])
    if trace(env, len(tape), lambda _, i: tape[i], limit=LIMIT) != masked:
        raise ValueError("masked replay mismatch")
    status = "changed" if alternative["changed"] else "noop"
    if alternative["retired"] or any(alternative["rescues"]) or alternative["steps"] != HORIZON:
        status = "ineligible"
    return {
        **first,
        "status": status,
        "visible": control,
        "masked": alternative,
        "tape": masked["tape"],
    }


def summarize(rows):
    if [r["slot"] for r in rows] != list(range(SEATS)) or any(
        r["status"] not in ("miss", "changed", "noop", "ineligible") for r in rows
    ):
        raise ValueError("incomplete order")
    active = [r for r in rows if r["status"] == "changed"]
    bands = sorted({r["section"] for r in active})
    gains = [r["visible"]["metres"] - r["masked"]["metres"] for r in active]
    hits = sum(r["visible"]["impacts"] - r["masked"]["impacts"] for r in active)
    up = sum(x > 0 for x in gains)
    down = sum(x < 0 for x in gains)
    return {
        "changed": len(active),
        "bands": bands,
        "up": up,
        "down": down,
        "ties": len(active) - up - down,
        "impacts": hits,
        "pass": len(active) >= 4
        and len(bands) >= 2
        and up > down
        and hits <= 0
        and all(r["status"] != "ineligible" for r in rows),
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("contact-peer-control"):
        raise ValueError("use a fresh contact-peer-control directory")
    ws = prepared_workspace()
    _, adapter, weights = controllers(file_sha256(ws.track_file(TRACK)))
    frozen = archive(ws, weights)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "reference": REPORT,
            "modes": MODES,
            "grid": GRID_PLAN,
            "horizon": HORIZON,
            "cpu_limit": LIMIT,
            "gate": "Both orders separately: at least four changed post-hit pairs across two bands, more route gains than losses, no extra focal impacts in aggregate and no rescue or retirement.",
        },
    )
    rows = {}
    scores = {}
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for stride in STRIDES:
            rows[stride] = [pair(env, adapter, stride, r) for r in frozen[str(stride)]]
            scores[stride] = summarize(rows[stride])
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU budget exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "rows": rows,
                "scores": scores,
                "pass": all(x["pass"] for x in scores.values()),
                "cpu_s": cpu_seconds(),
            },
        ),
        scores,
    )


if __name__ == "__main__":
    tyro.cli(run)
