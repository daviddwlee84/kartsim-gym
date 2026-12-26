"""R101: follow the exact R100 branches beyond the original 32 decisions."""

import time
from pathlib import Path
from statistics import mean

import rival_coast_control as coast
import torch
import tyro
from novel_roads import freeze
from rival_residual_scale import PANEL, RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "rival-coast-control-r100"
REPORT = "d6560a725ab8358891c451257232904a3a836dbca9b1e47888d258986ea3d24f"
END = 96


def first_hit(frames, slot):
    initial = frames[0]["hits"][slot]
    return next((k for k, f in enumerate(frames) if f["hits"][slot] > initial), None)


def change(old, live, pulse):
    pair = coast.compare(live, pulse)
    complete = pair["complete"]
    for key in ("live", "coast"):
        arm = pair[key]
        for metric in ("hits", "rescues", "field"):
            arm["late_" + metric] = arm[metric] - old[key][metric]
            if arm["late_" + metric] < 0:
                raise ValueError("counter went backwards")
        arm["late_first"] = complete and not old[key]["hits"] and arm["hits"] > 0
    pair.update(
        delta32=old["delta_m"],
        recovery_m=pair["delta_m"] - old["delta_m"] if complete else None,
        delayed=complete and old["avoided"] and pulse["hits"] > 0,
        retained=old["avoided"] and pair["avoided"],
        later_avoided=not old["avoided"] and pair["avoided"],
        later_new=not old["new"] and pair["new"],
        caught_up=complete and old["delta_m"] < 0 and pair["delta_m"] >= 0,
    )
    return pair


def summarize(rows, panel):
    result = coast.summarize(rows, panel)
    for size, grid in result["scores"].items():
        for branch in coast.ARMS:
            group = [r[branch] for r in rows if size == "all" or str(r["size"]) == size]
            totals = grid[branch]
            for k in ("retained", "delayed", "later_avoided", "later_new", "caught_up"):
                totals[k] = sum(x[k] for x in group)
            totals["mean32"] = mean(x["delta32"] for x in group)
            totals["recovery_m"] = (
                None if totals["interrupted"] else mean(x["recovery_m"] for x in group)
            )
            for arm in ("live", "coast"):
                for k in ("late_hits", "late_rescues", "late_first", "late_field"):
                    totals[arm][k] = sum(x[arm][k] for x in group)
        grid["pass"] &= not grid["lift"]["delayed"]
    result["pass"] = all(s["pass"] for s in result["scores"].values())
    return result


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-coast-horizon-"):
        raise ValueError("use a fresh runs/rival-coast-horizon-* directory")
    ws, plan, model, rival, sources = coast.inputs(archive)
    old = checked(ROOT / "summary.json", REPORT)
    if checked(ROOT / "plan.json", old["plan_sha256"]) != plan:
        raise ValueError("R100 plan drift")
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            **plan,
            "r100": REPORT,
            "window": END,
            "verify": coast.WINDOW,
            "gate": plan["gate"] + " Also retain all original Lift avoidances.",
        },
    )
    rows = []
    for n in PANEL:
        with PackEnv(track=plan["track"], racers=n, workspace=ws) as env:
            for r, prior in zip(sources, old["rows"], strict=True):
                if r["size"] != n:
                    continue
                row = {k: r[k] for k in ("size", "slot", "event")}
                if any(prior[k] != v for k, v in row.items()):
                    raise ValueError("approach drift")
                i = r["slot"]
                for branch in coast.ARMS:
                    tape = coast.reference(archive, r, branch)
                    control = None
                    arms = []
                    for arm in ("live", "coast"):
                        name = f"{n}-{i}-{branch}-{arm}.json"
                        anchor = checked(ROOT / name, prior[branch][arm]["sha256"])
                        rec = coast.rollout(
                            env, model, rival, r, branch, tape, control, window=END, prior=anchor
                        )
                        stats = coast.measure(rec, i, r["event"]["rival"], window=END)
                        stats.update(
                            first=first_hit(rec["frames"], i), sha256=freeze(out / name, rec)
                        )
                        arms.append(stats)
                        control = rec
                    row[branch] = change(prior[branch], *arms)
                rows.append(row)
        if cpu_seconds() >= coast.LIMIT:
            raise RuntimeError("CPU cap reached")
    result = summarize(rows, plan["pairs"])
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "rows": rows,
                **result,
                "cpu_s": cpu_seconds(),
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
