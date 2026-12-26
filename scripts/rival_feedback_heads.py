"""R105: steering x remaining heads after a one-decision coast."""

import time
from pathlib import Path
from statistics import mean

import rival_coast_control as coast
import rival_coast_feedback as feedback
import rival_contact_pairs as pairs
import rival_single_coast as single
import torch
import tyro
from novel_roads import freeze
from rival_residual_scale import PANEL, RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import actions
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "rival-coast-feedback-r104"
REPORT = "5dbb4b93d7ff4a2613c29bd9ca851d2232077e79447310e3c1efc98b422c971a"
MODES = {"steer": slice(0, 1), "rest": slice(1, None)}
CELLS = ("one", "steer", "rest", "both")
GATE = "Same partial arm beats One in mean metres at 96 on Normal and Lift, no new target or third-kart contact approaches or extra rescues, no interruptions, with and without (8,1)."


def validate(rec, log, one, zero, i, mode):
    if (
        not rec["prefix"] == one["prefix"] == zero["prefix"]
        or rec["frames"][:2] != one["frames"][:2]
        or rec["commands"][0] != one["commands"][0]
    ):
        raise ValueError("pulse drift")
    edits = [0] * len(actions.HEADS)
    for k, (entry, cmd) in enumerate(zip(log, rec["commands"], strict=True), 1):
        proposal = actions.decode(entry["proposal"])
        actual = actions.decode(cmd[i])
        expected = proposal
        if k == 1:
            expected = actions.decode(one["commands"][0][i])
        elif k <= 8:
            donor = actions.decode(zero["commands"][k - 1][i])
            expected = donor[:1] + proposal[1:] if mode == "steer" else proposal[:1] + donor[1:]
            for j in range(len(edits)):
                edits[j] += actual[j] != proposal[j]
        if actual != expected or entry["step"] != k or entry["applied"] != cmd[i]:
            raise ValueError("head override drift")
    if not any(edits) and rec != one:
        raise ValueError("no-op drift")
    return edits


def effects(values):
    if None in values:
        return None
    one, s, r, b = values
    return {
        "steer": ((s - one) + (b - r)) / 2,
        "rest": ((r - one) + (b - s)) / 2,
        "interaction": b - s - r + one,
    }


def passes(d):
    return (
        not (d["interrupted"] or d["extra_rescue"] or d["target"]["new"] or d["other"]["new"])
        and d["96"] > 0
    )


def aggregate(group):
    result = {}
    for arm in ("steer", "rest", "both"):
        comparisons = [{**x, "feedback": x[arm]} for x in group]
        result[arm] = {
            base: feedback.compare(comparisons, base) for base in ("one", "zero", "both")
        }
        result[arm]["pass"] = passes(result[arm]["one"])
    result["effects"] = {}
    for t in map(str, feedback.TIMES):
        deltas = [effects([x[a]["metres"][t] for a in CELLS]) for x in group]
        result["effects"][t] = (
            None if None in deltas else {k: mean(d[k] for d in deltas) for k in deltas[0]}
        )
    for kind in ("target", "other", "any"):
        result["effects"][kind] = effects([sum(x[a][kind]["event"] for x in group) for a in CELLS])
    return result


def summarize(rows, panel):
    if (
        [[r["size"], r["slot"]] for r in rows] != panel
        or len(set(map(tuple, panel))) != 13
        or [8, 1] not in panel
    ):
        raise ValueError("incomplete panel")
    groups = {}
    for key in ("all", "without_8_1", *PANEL):
        subset = [
            r
            for r in rows
            if key == "all"
            or key == r["size"]
            or (key == "without_8_1" and (r["size"], r["slot"]) != (8, 1))
        ]
        groups[str(key)] = {b: aggregate([r[b] for r in subset]) for b in coast.ARMS}
    passed = [
        arm
        for arm in MODES
        if all(groups[k][b][arm]["pass"] for k in ("all", "without_8_1") for b in coast.ARMS)
    ]
    return {"groups": groups, "passed": passed}


def controls(row, b, p, t, o, f):
    n, i = row["size"], row["slot"]
    name = f"{n}-{i}-{b}.json"
    zero, zt = single.baseline(p, t, b, "live")
    one = checked(feedback.ROOT / name, o[b]["one"]["sha256"])
    both = checked(ROOT / name, f[b]["sha256"])
    feedback.validate(both["record"], both["log"], one["record"], zero, i)
    data = {}
    for arm, rec, ticks in (
        ("zero", zero, zt),
        ("one", one["record"], one["ticks"]),
        ("both", both["record"], both["ticks"]),
    ):
        pairs.audit(ticks, rec["frames"], n)
        data[arm] = feedback.describe(rec, ticks, i, row["event"]["rival"])
        if data[arm] != f[b]["feedback" if arm == "both" else arm]:
            raise ValueError("R104 score drift")
    return data, zero, one


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-feedback-heads-"):
        raise ValueError("use a fresh runs/rival-feedback-heads-* directory")
    ws, plan, model, rival, sources = coast.inputs(archive)
    traced = pairs.TraceWorkspace(ws.upstream, ws.root, ws.node_bin)
    reports = [checked(m.ROOT / "summary.json", m.REPORT) for m in (pairs, single, feedback)]
    full = checked(ROOT / "summary.json", REPORT)
    old = checked(ROOT / "plan.json", full["plan_sha256"])
    if (
        old["override"] != [2, 8]
        or old["pulse"] != 1
        or old["core"] != pairs.CORE
        or old["r103"] != feedback.REPORT
        or old["r102"] != single.REPORT
        or old["r101"] != pairs.REPORT
        or old["window"] != pairs.WINDOW
        or any(old[k] != v for k, v in plan.items() if k not in ("window", "gate", "pulse"))
    ):
        raise ValueError("plan drift")
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", {**old, "r104": REPORT, "cells": CELLS, "gate": GATE})
    rows = []
    for n in PANEL:
        traced.trace = out / f"{n}-ticks.jsonl"
        traced.trace.touch(exist_ok=False)
        with (
            traced.trace.open() as stream,
            PackEnv(track=plan["track"], racers=n, workspace=traced) as env,
        ):
            for source, p, t, o, f in zip(
                sources, *(x["rows"] for x in reports), full["rows"], strict=True
            ):
                if source["size"] != n:
                    continue
                row = {k: source[k] for k in ("size", "slot", "event")}
                if any(not p[k] == t[k] == o[k] == f[k] == v for k, v in row.items()):
                    raise ValueError("event drift")
                i = row["slot"]
                target = row["event"]["rival"]
                for b in coast.ARMS:
                    data, zero, one = controls(row, b, p, t, o, f)
                    tape = coast.reference(archive, source, b)
                    for mode, heads in MODES.items():
                        driver = feedback.Feedback(model, rival, i, target, b, zero)
                        driver.replay_heads = heads
                        rec = coast.rollout(
                            env,
                            model,
                            rival,
                            source,
                            b,
                            tape,
                            zero,
                            window=pairs.WINDOW,
                            pulse=1,
                            feedback=driver,
                        )
                        edits = validate(rec, driver.log, one["record"], zero, i, mode)
                        ticks = pairs.read_ticks(stream, rec, n)
                        if ticks[:2] != one["ticks"][:2]:
                            raise ValueError("pulse contact drift")
                        data[mode] = feedback.describe(rec, ticks, i, target)
                        data[mode]["edits"] = edits
                        data[mode]["sha256"] = freeze(
                            out / f"{n}-{i}-{b}-{mode}.json",
                            {"record": rec, "ticks": ticks, "log": driver.log},
                        )
                    row[b] = data
                rows.append(row)
            if stream.read():
                raise ValueError("extra ticks")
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
        result["passed"],
    )


if __name__ == "__main__":
    tyro.cli(run)
