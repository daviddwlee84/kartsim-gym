"""R103: one neutral decision on the R102 contact panel."""

import time
from pathlib import Path
from statistics import mean

import rival_coast_control as coast
import rival_contact_pairs as pairs
import torch
import tyro
from novel_roads import freeze
from rival_residual_scale import PANEL, RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import actions
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "rival-contact-pairs-r102"
REPORT = "33012bec4396172adee7468021f964ba58f0a97135bc36befb25f568251d1be3"
GATE = "One vs zero: fewer Lift target-positive approaches overall, no new third-kart or Normal contact approaches, no extra focal rescues or interruptions, nonnegative mean progress change per size and branch."
ARMS = ("zero", "one", "four")
KINDS = ("any", "target", "other")


def describe(rec, ticks, i, target):
    stats = coast.measure(rec, i, target, window=pairs.WINDOW)
    contacts = pairs.classify(ticks, i)["contacts"]
    intervals = contacts["intervals"]
    stats.update(
        intervals=intervals,
        ticks=contacts["ticks"],
        field_rescues=sum(rec["frames"][-1]["rescues"]) - sum(rec["frames"][0]["rescues"]),
    )
    for kind in KINDS:
        group = [
            x for x in intervals if kind == "any" or (x["peer"] == target) == (kind == "target")
        ]
        stats[kind] = {
            "event": bool(group),
            "first": any(x["start"] == contacts["first_tick"] for x in group),
            "later": any(x["start"] > contacts["first_tick"] for x in group),
            "bouts": len(group),
            "pair_ticks": sum(x["end"] - x["start"] + 1 for x in group),
        }
    return stats


def baseline(prior, trace, branch, arm):
    n, i = prior["size"], prior["slot"]
    name = f"{n}-{i}-{branch}-{arm}.json"
    ref = trace[f"{branch}-{arm}"]
    data = checked(ROOT / name, ref["sha256"])
    if data["source"] != prior[branch][arm]["sha256"]:
        raise ValueError("baseline lineage drift")
    rec = checked(pairs.ROOT / name, data["source"])
    ticks = data["ticks"]
    pairs.audit(ticks, rec["frames"], n)
    if len(ticks) != 2 * pairs.WINDOW or any(
        ref[k] != v for k, v in pairs.classify(ticks, i).items()
    ):
        raise ValueError("baseline telemetry drift")
    return rec, ticks


def verify_start(live, one, four, i):
    for key in ("prefix", "opening"):
        if not live[key] == one[key] == four[key]:
            raise ValueError("prefix mismatch")
    expected = live["commands"][0].copy()
    command = list(actions.decode(expected[i]))
    if command[1] != 1 or one["proposals"][0] != 1:
        raise ValueError("ineffective pulse")
    command[1] = 0
    expected[i] = int(actions.encode(command))
    if (
        expected != one["commands"][0]
        or expected != four["commands"][0]
        or one["frames"][:2] != four["frames"][:2]
    ):
        raise ValueError("first edit mismatch")
    for cmd, proposal in zip(one["commands"][1:], one["proposals"][1:], strict=True):
        if actions.decode(cmd[i])[1] != proposal:
            raise ValueError("pulse extended")


def aggregate(group):
    result = {}
    for arm in ARMS:
        data = [x[arm] for x in group]
        totals = {k: sum(d[k] for d in data) for k in ("ticks", "rescues", "field_rescues", "hits")}
        totals["interrupted"] = sum(not d["complete"] for d in data)
        for kind in KINDS:
            totals[kind] = {
                k: sum(d[kind][k] for d in data)
                for k in ("event", "first", "later", "bouts", "pair_ticks")
            }
        result[arm] = totals
    for base in ("zero", "four"):
        values = [(x[base], x["one"]) for x in group]
        diff = {
            "extra_rescue": sum(b["rescues"] > a["rescues"] for a, b in values),
            "mean_m": mean(b["progress"] - a["progress"] for a, b in values)
            if all(a["complete"] and b["complete"] for a, b in values)
            else None,
        }
        for kind in KINDS:
            flags = [(a[kind]["event"], b[kind]["event"]) for a, b in values]
            diff[kind] = {
                "new": sum(not a and b for a, b in flags),
                "avoided": sum(a and not b for a, b in flags),
            }
        result["vs_" + base] = diff
    return result


def score(rows):
    groups = {}
    for n in (*PANEL, "all"):
        subset = [r for r in rows if n == "all" or r["size"] == n]
        groups[str(n)] = {b: aggregate([r[b] for r in subset]) for b in coast.ARMS}
    lift = groups["all"]["lift"]
    passed = (
        lift["one"]["target"]["event"] < lift["zero"]["target"]["event"]
        and not groups["all"]["normal"]["vs_zero"]["any"]["new"]
        and all(
            d["mean_m"] is not None
            and d["mean_m"] >= 0
            and not d["extra_rescue"]
            and not d["other"]["new"]
            for grid in groups.values()
            for branch in grid.values()
            for d in [branch["vs_zero"]]
        )
    )
    return {"groups": groups, "pass": passed}


def summarize(rows, panel):
    if (
        [[r["size"], r["slot"]] for r in rows] != panel
        or len(set(map(tuple, panel))) != 13
        or [8, 1] not in panel
    ):
        raise ValueError("incomplete panel")
    return {
        "full": score(rows),
        "without_8_1": score([r for r in rows if (r["size"], r["slot"]) != (8, 1)]),
    }


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-single-coast-"):
        raise ValueError("use a fresh runs/rival-single-coast-* directory")
    ws, plan, model, rival, sources = coast.inputs(archive)
    traced = pairs.TraceWorkspace(ws.upstream, ws.root, ws.node_bin)
    prior = checked(pairs.ROOT / "summary.json", pairs.REPORT)
    trace = checked(ROOT / "summary.json", REPORT)
    old = checked(ROOT / "plan.json", trace["plan_sha256"])
    if (
        old["core"] != pairs.CORE
        or old["r101"] != pairs.REPORT
        or old["window"] != pairs.WINDOW
        or any(old[k] != v for k, v in plan.items() if k not in ("window", "gate"))
    ):
        raise ValueError("plan drift")
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {**old, "r102": REPORT, "pulse": 1, "controls": [0, 4], "exclude": [8, 1], "gate": GATE},
    )
    rows = []
    for n in PANEL:
        traced.trace = out / f"{n}-ticks.jsonl"
        traced.trace.touch(exist_ok=False)
        with (
            traced.trace.open() as stream,
            PackEnv(track=plan["track"], racers=n, workspace=traced) as env,
        ):
            for source, p, t in zip(sources, prior["rows"], trace["rows"], strict=True):
                if source["size"] != n:
                    continue
                row = {k: source[k] for k in ("size", "slot", "event")}
                if any(not p[k] == t[k] == v for k, v in row.items()):
                    raise ValueError("event drift")
                i = row["slot"]
                for b in coast.ARMS:
                    live = baseline(p, t, b, "live")
                    four = baseline(p, t, b, "coast")
                    rec = coast.rollout(
                        env,
                        model,
                        rival,
                        source,
                        b,
                        coast.reference(archive, source, b),
                        live[0],
                        window=pairs.WINDOW,
                        pulse=1,
                    )
                    verify_start(live[0], rec, four[0], i)
                    ticks = pairs.read_ticks(stream, rec, n)
                    row[b] = {
                        a: describe(record, events, i, row["event"]["rival"])
                        for a, (record, events) in zip(
                            ARMS, (live, (rec, ticks), four), strict=True
                        )
                    }
                    row[b]["one"]["sha256"] = freeze(
                        out / f"{n}-{i}-{b}.json", {"record": rec, "ticks": ticks}
                    )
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
        result["full"]["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
