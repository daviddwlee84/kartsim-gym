"""R99: paired greedy choices on archived normal and throttle-lift approaches."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tyro
from novel_roads import freeze

from kartsim_gym import actions

RUNS = Path(__file__).resolve().parents[1] / "runs"
SOURCES = {
    "rival-lift-logits-r96": "61523134f497840ad9245497470501de71aa704ddde44091e6e111be523451fc",
    "rival-margin-source-r97": "3a86117882dc87f8035293c2bca111c57149d3a3a372e7d2548b37256623a9a5",
}
PANEL = {3: (2, 26), 5: (4, 56), 8: (7, 102)}
SCALES = (1, 2, 4, 8)
MODES = ("full", "measurement")


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"archive drift: {path.name}")
    return json.loads(data)


def load(root):
    plans, rows = [], []
    for folder, digest in SOURCES.items():
        report = checked(root / folder / "summary.json", digest)
        plans.append(checked(root / folder / "plan.json", report["plan_sha256"]))
        rows.append(report["rows"])
    a, b = plans
    if b["r96"] != next(iter(SOURCES.values())) or any(a[k] != b[k] for k in a if k != "gate"):
        raise ValueError("lineage drift")
    for group in rows:
        if [[r["size"], r["slot"]] for r in group] != a["pairs"]:
            raise ValueError("approach mismatch")
    return a, list(zip(*rows, strict=True))


def winners(scores):
    if scores.shape[-1] != sum(actions.HEADS) or not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    parts = np.split(scores, np.cumsum(actions.HEADS)[:-1], axis=-1)
    return np.stack([part.argmax(axis=-1) for part in parts], axis=-1)


def vectors(old, new):
    # Axes: decision offset, ego history, peer history, logit. Solo broadcasts over peers.
    anchors, bases, commands = [], [], []
    for k, (s, t) in enumerate(zip(old["samples"], new["samples"], strict=True), 1):
        if s["offset"] != k or t["offset"] != k:
            raise ValueError("offset mismatch")
        anchors.append(s["anchors"])
        bases.append([p["base"] for p in t["parts"]])
        command = actions.decode(s["command"])
        if command[1] != 1 or any(
            tuple(p["heads"][h]["winner"] for h in actions.HEAD_NAMES) != command
            for p in t["parts"]
        ):
            raise ValueError("R97 winner mismatch")
        commands.append(command)
    full, masked = [
        np.asarray([[a[key] for a in pair] for pair in anchors], dtype=float)
        for key in ("scores", "presence")
    ]
    if full.shape != (len(commands), 2, 2, sum(actions.HEADS)) or not np.array_equal(
        masked[:, :, 0], masked[:, :, 1]
    ):
        raise ValueError("invalid peer control")
    return (
        full,
        {"full": np.asarray(bases)[:, :, None, :], "measurement": masked},
        np.asarray(commands),
    )


def evaluate(full, reference, commands, scale):
    scores = reference + scale * (full - reference)
    choices = winners(scores)
    changed = choices != commands[:, None, None, :]
    if scale == 1 and (not np.array_equal(scores, full) or changed.any()):
        raise ValueError("1x reconstruction failed")
    normal, lift = changed[:, 0, 0], changed[:, 1, 1]
    # Additional check: exchange the peer rows holding each ego history fixed.
    robust = (~changed[:, :, 0] & changed[:, :, 1]).all(axis=1) & (
        choices[:, 0, 1] == choices[:, 1, 1]
    )
    flags = {"normal": normal, "lift": lift, "lift_only": lift & ~normal, "both_egos": robust}
    accel = scores[..., 4:7]
    gap = accel[..., 1] - np.maximum(accel[..., 0], accel[..., 2])
    return {
        "min_forward_gap": float(gap.min()),
        "offsets": {
            key: {
                h: (np.flatnonzero(values[:, i]) + 1).tolist()
                for i, h in enumerate(actions.HEAD_NAMES)
            }
            for key, values in flags.items()
        },
    }


def summarize(rows):
    grids = {}
    for size, expected in PANEL.items():
        group = [r for r in rows if r["size"] == size]
        count = sum(r["n"] for r in group)
        if (len(group), count) != expected or len({r["slot"] for r in group}) != len(group):
            raise ValueError("incomplete grid")
        counts = {}
        for key in group[0]["offsets"]:
            counts[key] = {}
            for h in (*actions.HEAD_NAMES, "any"):
                offsets = [r["offsets"][key] for r in group]
                hits = [len(set().union(*o.values())) if h == "any" else len(o[h]) for o in offsets]
                counts[key][h] = {"events": sum(x > 0 for x in hits), "offsets": sum(hits)}
        grids[str(size)] = {
            "events": len(group),
            "offsets": count,
            "counts": counts,
            "pass": counts["normal"]["accel"]["events"] == 0
            and counts["lift_only"]["accel"]["events"] >= 2,
        }
    return {
        "grids": grids,
        "pass": all(g["pass"] for g in grids.values()),
        "min_forward_gap": min(r["min_forward_gap"] for r in rows),
        "rows": rows,
    }


def sweep(pairs):
    panel = [(r, *vectors(r, s)) for r, s in pairs]
    results = {}
    for mode in MODES:
        for scale in SCALES:
            rows = [
                {
                    "size": r["size"],
                    "slot": r["slot"],
                    "cut": r["cut"],
                    "n": len(commands),
                    **evaluate(full, refs[mode], commands, scale),
                }
                for r, full, refs, commands in panel
            ]
            results[f"{mode}-{scale}"] = summarize(rows)
    return results


def run(out: Path, archive: Path = RUNS):
    start = time.perf_counter()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-residual-scale-"):
        raise ValueError("use a fresh runs/rival-residual-scale-* directory")
    prior, pairs = load(archive)
    out.mkdir(exist_ok=False)
    plan = {
        k: prior[k]
        for k in (
            "pin",
            "track",
            "track_sha256",
            "parent",
            "adapter",
            "seed",
            "reset",
            "pairs",
            "heads",
        )
    }
    plan.update(
        sources=SOURCES,
        scales=SCALES,
        modes=MODES,
        gate="One common setting: lift-only acceleration changes in >=2 slots per size, zero normal acceleration changes anywhere.",
    )
    digest = freeze(out / "plan.json", plan)
    results = sweep(pairs)
    passed = [key for key, value in results.items() if value["pass"]]
    print(
        freeze(out / "summary.json", {"plan_sha256": digest, "results": results, "passed": passed}),
        passed,
        time.perf_counter() - start,
    )


if __name__ == "__main__":
    tyro.cli(run)
