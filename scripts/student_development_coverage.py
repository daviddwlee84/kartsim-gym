"""Complete the R28 student census on the exposed development directions only."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import panel_shift as shift
import torch
import transfer_wall_response as wall
import tyro
import wall_response_replication as replication
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

R67 = "873714f0b556d76037141e2ea9e6488e39d875bd901c0ac9a9c931c2154560f2"
LIMIT = 720


def remaining(groups, hashes, training, first, second):
    if (
        len(groups) != 59
        or set(hashes) != set(groups)
        or len(training) != 16
        or set(groups) & set(training)
        or set(hashes.values()) & set(training.values())
        or len(first) != 10
        or len(second) != 10
        or set(first) & set(second)
        or any(hashes.get(t) != h for t, h in {**first, **second}.items())
    ):
        raise ValueError("development split drift")
    proxies = {(g["proxy"], g["fold"]) for g in groups.values()}
    if (
        len(proxies) != 51
        or len({p for p, _ in proxies}) != 51
        or {f for _, f in proxies} != set(range(1, 6))
    ):
        raise ValueError("invalid proxy folds")
    return {t: hashes[t] for t in groups if t not in first and t not in second}


def inputs():
    stock, spec, policies = replication.inputs()
    _, groups, catalog, training = replication.r29.panel(
        RUNS / "fold-screen-a", RUNS / "fold-drive-a"
    )
    hashes = {r["track"]: r["track_sha256"] for r in catalog}
    first, second = spec["previous"], spec["tracks"]
    pending = remaining(groups, hashes, training, first, second)
    r66 = RUNS / "wall-response-replication-r66"
    old = read(r66 / "summary.json", shift.R66)
    if read(r66 / "plan.json", old["plan_sha256"]) != spec:
        raise ValueError("R66 plan drift")
    reference = read(RUNS / "panel-shift-r67/summary.json", R67)
    expected = {(r["seed"], r["track"]): r for r in reference["rows"] if r["family"] == "student"}
    reused = []
    for folder, digest, tracks, label in (
        (wall.R64, wall.REFERENCE, first, "r64"),
        (r66, shift.R66, second, "r66"),
    ):
        # Recheck the Live tape digests and counter offsets, not the intervention outcomes.
        controls = shift.students(folder, digest, tracks, spec["models"])
        stored = read(folder / "summary.json", digest)["rows"]
        for endpoint, row in zip(controls, stored, strict=True):
            if endpoint != expected.pop((endpoint["seed"], endpoint["track"])):
                raise ValueError("historical endpoint drift")
            reused.append({**row["live"], "source": label})
    if expected or len(reused) != 60 or len(pending) != 39:
        raise ValueError("incomplete historical coverage")
    plan = {
        "pin": KARTSIM_COMMIT,
        "r64": wall.REFERENCE,
        "r66": shift.R66,
        "r67": R67,
        "ledger": spec["ledger"],
        "models": spec["models"],
        "training": training,
        "groups": groups,
        "first": first,
        "second": second,
        "pending": pending,
        "engine": "js",
        "reset": 999,
        "kart": 0,
        "cpu_limit": LIMIT,
        "gate": "All three frozen students must finish all 59 exposed development directions without rescue.",
    }
    return stock, plan, policies, reused


def coverage(rows, groups, *, strict):
    values = defaultdict(list)
    codes = defaultdict(list)
    for row in rows:
        g = groups[row["track"]]
        ok = wall.strict(row) if strict else row["outcome"] == "finished"
        values[g["fold"], g["proxy"]].append(ok)
        codes[str(g["code"])].append(ok)
    folds = {
        str(f): mean(mean(v) for (fold, _), v in values.items() if fold == f) for f in range(1, 6)
    }
    return {
        "finishes": sum(sum(v) for v in codes.values()),
        "proxy_mean": mean(map(mean, values.values())),
        "folds": folds,
        "weakest": min(folds.values()),
        "codes": {k: [sum(v), len(v)] for k, v in codes.items()},
    }


def summarize(rows, plan):
    groups = plan["groups"]
    pending = remaining(
        groups,
        {**plan["first"], **plan["second"], **plan["pending"]},
        plan["training"],
        plan["first"],
        plan["second"],
    )
    if pending != plan["pending"] or Counter((r["model"], r["track"]) for r in rows) != Counter(
        product(wall.MODELS, groups)
    ):
        raise ValueError("incomplete or duplicate census")
    scores = {}
    roads = Counter()
    for r in rows:
        source = "new" if r["track"] in pending else "r64" if r["track"] in plan["first"] else "r66"
        if r["source"] != source or r["status"] != "evaluated" or r["decisions"] <= 0:
            raise ValueError("invalid census record")
        roads[r["track"]] += int(wall.strict(r))
    for model in wall.MODELS:
        group = [r for r in rows if r["model"] == model]
        scores[model] = {
            "standard": coverage(group, groups, strict=False),
            "strict": coverage(group, groups, strict=True),
            "rescues": sum(len(r["events"]) for r in group),
            "outcomes": dict(Counter(r["outcome"] for r in group)),
        }
    return {
        "scores": scores,
        "strict_by_road": dict(roads),
        "pass": all(n == len(wall.MODELS) for n in roads.values()),
    }


@torch.inference_mode()
def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    out = out.resolve()
    if (
        out.parent != RUNS
        or not out.name.startswith("student-development-coverage-")
        or out.exists()
    ):
        raise ValueError("use a fresh runs/student-development-coverage-* directory")
    stock, plan, policies, rows = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    ledger = wall.ReplayLedger(out, plan["pending"], stock, LIMIT)
    for model, track in product(wall.MODELS, plan["pending"]):
        row, _, _, _ = ledger.drive(track, model, policies[model], "live")
        rows.append({**row, "source": "new"})
    result = summarize(rows, plan)
    cpu = cpu_seconds()
    if ledger.races != 117 or cpu >= LIMIT:
        raise RuntimeError("incomplete run or CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "counters_sha256": file_sha256(out / wall.LOG),
                "rows": rows,
                "new_races": ledger.races,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
