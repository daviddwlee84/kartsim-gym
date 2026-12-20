"""Compare two fixed development panels using verified historical finish records."""

from __future__ import annotations

import json
from collections import Counter
from itertools import product
from pathlib import Path

import rescue_coverage
import torch
import transfer_wall_response as wall
import tyro
import wall_response_replication as replication
from exposure_score import R15_SHA256, verify_reference
from ground_loss import RUNS
from novel_roads import freeze
from pass_forks import checked
from road_vote import cpu_seconds
from scale_score import ARMS, SEEDS, study_pass
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT

R20 = "dff1dcd336ff5c9344b94699de8d2c7e54e12634914690b6f40ddb70fc4e9046"
R66 = "0ef6dd2aad396edcd2c5aab2b3be12e527934b458c67c1e646ff3b5273a6951c"
FAMILIES = {"eight": SEEDS, "sixteen": SEEDS, "student": wall.SEEDS}
LIMIT = 30


def reconcile(rows, measurements):
    """The historical rescue ledger covers finishes only, not DNF rescue counts."""
    finishes = [r for r in rows if r["outcome"] == "finished"]
    if [{k: v for k, v in m.items() if k != "rescues"} for m in measurements] != finishes:
        raise ValueError("finish ledger drift")
    counts = {(m["model"], m["track"]): m["rescues"] for m in measurements}
    if len(counts) != len(finishes) or any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("invalid rescue ledger")
    return counts


def record(family, seed, track, finished, rescues):
    if finished and (type(rescues) is not int or rescues < 0):
        raise ValueError("missing finish counter")
    return {
        "family": family,
        "seed": seed,
        "track": track,
        "finished": finished,
        "strict": finished and rescues == 0,
    }


def ppo_rows(groups, selected):
    root = RUNS / "rescue-coverage-r20-recount"
    report = read(root / "summary.json", R20)
    plan = read(root / "plan.json", report["plan_sha256"])
    if plan["pin"] != KARTSIM_COMMIT or plan["r15"] != R15_SHA256 or plan["seed"] != 999:
        raise ValueError("R20 protocol drift")
    result = []
    pairs = []
    for seed in SEEDS:
        digest, rows, _ = verify_reference(RUNS / f"r15-score/seed-{seed}", seed, groups)
        if (
            plan["pairs"][str(seed)] != digest
            or Counter((r["model"], r["track"]) for r in rows) != Counter(product(ARMS, groups))
            or any(r["status"] != "evaluated" for r in rows)
        ):
            raise ValueError("incomplete R15 score grid")
        stored = read(root / f"seed-{seed}.json", report["ledger_sha256"][str(seed)])
        measurements = stored.pop("rows")
        counts = reconcile(rows, measurements)
        pair = {"training_seed": seed, **rescue_coverage.score_pair(rows, groups, measurements)}
        if json.loads(json.dumps(pair)) != stored:
            raise ValueError("R20 scores differ from measurements")
        pairs.append(stored)
        for r in rows:
            arm, t = r["model"], r["track"]
            if t in selected:
                result.append(
                    record(ARMS[arm], seed, t, r["outcome"] == "finished", counts.get((arm, t)))
                )
    if pairs != report["pairs"] or study_pass(pairs) != report["strict_comparison_pass"]:
        raise ValueError("R20 aggregate drift")
    return result


def students(folder, digest, tracks, models):
    report = read(folder / "summary.json", digest)
    plan = read(folder / "plan.json", report["plan_sha256"])
    if plan["pin"] != KARTSIM_COMMIT or plan["tracks"] != tracks or plan["models"] != models:
        raise ValueError("student panel drift")
    logs = checked(folder / wall.LOG, report["counters_sha256"]).read_bytes().splitlines()
    rows = report["rows"]
    if [(r["model"], r["track"]) for r in rows] != list(product(wall.MODELS, tracks)):
        raise ValueError("student grid drift")
    result = []
    index = 0
    for r in rows:
        live = r["live"]
        model, t = r["model"], r["track"]
        if (live["model"], live["track"]) != (model, t):
            raise ValueError("wrong live identity")
        tape = read(folder / f"{model}-{t}-live.json", live["tape_sha256"])
        events = wall.check_counter(json.loads(logs[index]), 0, len(tape))
        if events != live["events"] or live["decisions"] != len(tape):
            raise ValueError("student rescue history drift")
        index += 1 + sum(arm in r for arm in replication.ARMS)
        result.append(
            record(
                "student", int(model.split("-")[1]), t, live["outcome"] == "finished", len(events)
            )
        )
    if index != len(logs) or index != report["races"]:
        raise ValueError("student counter inventory drift")
    return result


def score(rows, panels, groups):
    if (
        len(panels) != 2
        or len(set(panels[0]) | set(panels[1])) != 20
        or any(
            Counter(groups[t]["fold"] for t in panel) != Counter(dict.fromkeys(range(1, 6), 2))
            for panel in panels
        )
    ):
        raise ValueError("expected two disjoint five-fold panels")
    tracks = [t for panel in panels for t in panel]
    expected = Counter(
        (f, s, t) for f, seeds in FAMILIES.items() for s, t in product(seeds, tracks)
    )
    if Counter((r["family"], r["seed"], r["track"]) for r in rows) != expected:
        raise ValueError("incomplete or duplicate panel grid")
    if any(type(r[k]) is not bool for r in rows for k in ("finished", "strict")) or any(
        r["strict"] and not r["finished"] for r in rows
    ):
        raise ValueError("invalid endpoint")
    families = {}
    for family, seeds in FAMILIES.items():
        data = {(r["seed"], r["track"]): r for r in rows if r["family"] == family}

        def counts(endpoint, *, subset=seeds, omit=None, data=data):
            return [
                sum(
                    data[s, t][endpoint]
                    for s, t in product(subset, panel)
                    if groups[t]["fold"] != omit
                )
                for panel in panels
            ]

        strict = counts("strict")
        by_seed = {str(s): counts("strict", subset=[s]) for s in seeds}
        omitted = [counts("strict", omit=i) for i in range(1, 6)]
        families[family] = {
            "finished": counts("finished"),
            "strict": strict,
            "by_seed": by_seed,
            "omit_fold": omitted,
            "roads": {
                t: {k: sum(data[s, t][k] for s in seeds) for k in ("finished", "strict")}
                for t in tracks
            },
        }
        if family != "student":
            families[family]["pass"] = (
                strict[0] > strict[1]
                and sum(a > b for a, b in by_seed.values()) >= 2
                and all(a > b for a, b in omitted)
            )
    return {"families": families, "pass": all(families[k]["pass"] for k in ("eight", "sixteen"))}


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("panel-shift-") or out.exists():
        raise ValueError("use a fresh runs/panel-shift-* directory")
    _, spec, _ = replication.inputs()
    second = RUNS / "wall-response-replication-r66"
    r66 = read(second / "summary.json", R66)
    if read(second / "plan.json", r66["plan_sha256"]) != spec:
        raise ValueError("R66 selection drift")
    _, groups, _, _ = replication.r29.panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    panels = [list(spec["previous"]), list(spec["tracks"])]
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r15": R15_SHA256,
            "r20": R20,
            "r64": wall.REFERENCE,
            "r66": R66,
            "panels": panels,
            "groups": {t: groups[t] for panel in panels for t in panel},
            "families": FAMILIES,
            "cpu_limit": LIMIT,
            "gate": "Both PPO families: fewer strict finishes on panel two overall, in at least two seeds and after omitting any fold. Students are descriptive only.",
        },
    )
    rows = ppo_rows(groups, set(panels[0]) | set(panels[1]))
    rows.extend(students(wall.R64, wall.REFERENCE, spec["previous"], spec["models"]))
    rows.extend(students(second, R66, spec["tracks"], spec["models"]))
    result = score(rows, panels, groups)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(out / "summary.json", {"plan_sha256": plan, "rows": rows, **result, "cpu_s": cpu}),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
