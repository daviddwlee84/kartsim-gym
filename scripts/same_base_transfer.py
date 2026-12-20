"""Transfer the same-base visibility comparison to all three pace-grid rivals."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import tyro
from challenge_train import BASE, TRAINER
from novel_roads import freeze
from pace_grid import FOCAL, HOME, inputs, select
from pace_grid import TRAINER as TRAINER_NAME
from pace_score import RIVALS
from pass_feasibility import prepared_workspace
from peer_substitution import WEIGHTS, read, summarize
from road_vote import cpu_seconds
from same_base_passes import (
    DELAYS,
    HOLD,
    HORIZON,
    LAST,
    LIMIT,
    RESET,
    SLOTS,
    evaluate_rival,
    validate,
)

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256


def transfer_pass(reports):
    if set(reports) != set(RIVALS):
        raise ValueError("incomplete rival panel")
    passed = True
    for report in reports.values():
        if [r["slot"] for r in report["slots"]] != list(SLOTS):
            raise ValueError("incomplete slot grid")
        for row in report["slots"]:
            visible, masked = row["visible"], row["masked"]
            if (
                row["n"] == 0
                or visible["clean"] <= masked["clean"]
                or visible["contacts"] > masked["contacts"]
            ):
                passed = False
    return passed


def paired_counts(rows):
    counts = {"visible_only": 0, "masked_only": 0, "both": 0, "neither": 0}
    labels = {
        (True, True): "both",
        (True, False): "visible_only",
        (False, True): "masked_only",
        (False, False): "neither",
    }
    for row in rows:
        counts[labels[row["visible"]["clean_pass"], row["masked"]["clean_pass"]]] += 1
    return counts


def recount(out):
    report = json.loads((out / "summary.json").read_bytes())
    plan = read(out / "plan.json", report["plan_sha256"])
    if (
        set(plan["rivals"]) != set(RIVALS)
        or plan["pin"] != KARTSIM_COMMIT
        or plan["base"] != BASE
        or plan["trainer"] != TRAINER
        or plan["adapters"] != {str(k): v for k, v in WEIGHTS.items()}
        or plan["delays"] != list(DELAYS)
        or plan["slots"] != list(SLOTS)
        or plan["seed"] != RESET
        or plan["last"] != LAST
        or plan["hold"] != HOLD
        or plan["horizon"] != HORIZON
    ):
        raise ValueError("changed transfer plan")
    for name in RIVALS:
        root = out / name
        data = read(root / "summary.json", report["sources"][name])
        panel = read(root / "panel.json", data["panel_sha256"])
        local = read(root / "plan.json", panel["plan_sha256"])
        if (
            local["rival"] != plan["rivals"][name]
            or local["track_hash"] != plan["track_sha256"]
            or local["track"] != HOME
            or any(
                local[k] != plan[k]
                for k in (
                    "pin",
                    "base",
                    "adapters",
                    "delays",
                    "slots",
                    "seed",
                    "last",
                    "hold",
                    "horizon",
                )
            )
        ):
            raise ValueError("changed rival registration")
        cases = validate(panel["histories"])
        if [(r["slot"], r["prefix_sha256"]) for r in cases] != [
            (r["slot"], r["prefix_sha256"]) for r in data["controls"]
        ]:
            raise ValueError("base control grid mismatch")
        result = json.loads(json.dumps(summarize(cases, data["rows"])))
        if report["reports"][name] != result or any(data[k] != v for k, v in result.items()):
            raise ValueError("recount mismatch")
        for slot in SLOTS:
            group = [r for r in data["rows"] if r["slot"] == slot]
            print(name, slot, paired_counts(group))
    if report["pass"] != transfer_pass(report["reports"]):
        raise ValueError("transfer decision mismatch")
    print("verified transfer gate", report["pass"])


def run(out: Path, summarize_only: bool = False):
    if summarize_only:
        return recount(out)
    torch.set_num_threads(1)
    ws = prepared_workspace()
    home_hash = file_sha256(ws.track_file(HOME))
    actors, paths = inputs(Path("runs"), home_hash)
    if (
        ws.upstream.commit != KARTSIM_COMMIT
        or actors[FOCAL]["sha256"] != BASE
        or actors[TRAINER_NAME]["sha256"] != TRAINER
        or {k for k, v in select(actors).items() if v == "held-out"} != set(RIVALS)
    ):
        raise ValueError("unexpected pace grid")
    out.mkdir(parents=True, exist_ok=False)
    registration = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "home": HOME,
            "track_sha256": home_hash,
            "base": BASE,
            "trainer": TRAINER,
            "rivals": {k: actors[k]["sha256"] for k in RIVALS},
            "adapters": WEIGHTS,
            "slots": SLOTS,
            "delays": DELAYS,
            "seed": RESET,
            "hold": HOLD,
            "horizon": HORIZON,
            "last": LAST,
            "cpu_per_rival": LIMIT,
            "selection": "first post-delay closing setup, no projected lead filter",
            "gate": "more visible clean passes without more contacts in each slot for every rival",
        },
    )
    reports = {}
    for name in RIVALS:
        reports[name] = evaluate_rival(ws, paths[name], actors[name]["sha256"], out / name)
    result = {
        "plan_sha256": registration,
        "reports": reports,
        "pass": transfer_pass(reports),
        "sources": {k: file_sha256(out / k / "summary.json") for k in RIVALS},
        "cpu_s": cpu_seconds(),
    }
    freeze(out / "summary.json", result)
    print("transfer gate", result["pass"], "CPU", result["cpu_s"])


if __name__ == "__main__":
    tyro.cli(run)
