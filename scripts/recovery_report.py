"""Check timing replications against the same frozen donors before pooling counts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import recovery_transfer as rt
import tyro
from novel_roads import freeze

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256


def read(path):
    return json.loads(path.read_text())


def check_row(row, original, offset):
    donor = original["donor"]
    tape = original["tape"]
    if row["donor"] != donor or len(tape) != donor["steps"]:
        raise ValueError("different donor")
    release = offset + rt.WIDTH
    if len(tape) <= release:
        if (
            row["status"] != "donor_early"
            or row["changed"] is not None
            or "live" in row
            or "fixed" in row
        ):
            raise ValueError("invalid early donor")
        return
    forced, changed = rt.override(list(map(tuple, tape)), row["side"], offset)
    live, fixed = row["live"], row["fixed"]
    snapshots = live["snapshots"]
    if (
        snapshots != fixed["snapshots"]
        or snapshots[str(offset)] != donor["snapshots"][str(offset)]
        or row["changed"] != changed
    ):
        raise ValueError("unmatched prefix or steering changes")
    if min(live["steps"], fixed["steps"]) <= release:
        if row["status"] != "early_terminal" or live != fixed:
            raise ValueError("invalid terminal during intervention")
        return
    first = release - 1 - rt.pending_at_release(offset)
    expected = [[i, list(forced[i])] for i in range(first, release)]
    if snapshots[str(release)]["fifo"] != expected:
        raise ValueError("wrong pending proposals")
    if row["status"] != ("changed" if changed else "no_op") or (
        not changed and (live != donor or fixed != donor)
    ):
        raise ValueError("unverified intervention")


def check(folder, offset):
    plan = read(folder / "plan.json")
    summary = read(folder / "summary.json")
    required = {
        "schema": "recovery-transfer-v1",
        "pin": KARTSIM_COMMIT,
        "engine": "native",
        "eval_seed": rt.lag.dr.SEED,
        "actors": rt.ACTORS,
        "pairs": rt.PAIRS,
        "profile": rt.PROFILE,
        "offset": offset,
        "width": rt.WIDTH,
        "sides": rt.SIDES,
        "horizon": rt.HORIZON,
    }
    if file_sha256(folder / "plan.json") != summary["plan_sha256"] or any(
        plan.get(k) != v for k, v in json.loads(json.dumps(required)).items()
    ):
        raise ValueError("wrong timing plan")

    def key(r):
        return (r["seed"], r["track"], r["kart"])

    donors = [read(f) for f in sorted(folder.glob("donor-*.json"))]
    index = {key(r): r for r in donors}
    if len(donors) != len(index) or len(index) != len(rt.ACTORS) * len(rt.PAIRS):
        raise ValueError("invalid donor set")
    rows = [read(f) for f in sorted(folder.glob("slot-*.json"))]
    for row in rows:
        check_row(row, index[key(row)], offset)
    metrics = rt.score(rows)
    if json.loads(json.dumps(metrics)) != {
        k: v for k, v in summary.items() if k not in ("cpu_s", "plan_sha256")
    }:
        raise ValueError("recomputed metrics differ")
    return (
        rows,
        metrics,
        {k: (r["tape"], r["donor"]["trace"]) for k, r in index.items()},
        plan["hashes"],
    )


def run(studies: tuple[Path, Path, Path], out: Path):
    panels = [check(folder, offset) for folder, offset in zip(studies, rt.OFFSETS, strict=True)]
    if any(p[2:] != panels[0][2:] for p in panels[1:]):
        raise ValueError("donors or track bytes changed across offsets")
    rows = [r for panel in panels for r in panel[0]]
    changed = [r for r in rows if r["status"] == "changed"]
    result = {
        "replication_pass": all(p[1]["gate"] == "pass" for p in panels[1:]),
        "unique_donors": len(panels[0][2]),
        "slots": dict(Counter(r["status"] for r in rows)),
        "primary": rt.compare([r for r in changed if r["donor"]["outcome"] == "finished"]),
        "failed_donors": rt.compare([r for r in changed if r["donor"]["outcome"] != "finished"]),
        "sources": [file_sha256(p / "summary.json") for p in studies],
    }
    out.mkdir(parents=True, exist_ok=False)
    freeze(out / "summary.json", result)
    print(result)


if __name__ == "__main__":
    tyro.cli(run)
