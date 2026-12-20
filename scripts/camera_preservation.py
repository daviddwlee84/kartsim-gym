"""R26: audit archived clean command prefixes without loading policies or frames."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import tyro

from kartsim_gym import EnvConfig, actions

ROOT = Path(__file__).resolve().parents[1]
RETENTION = "373f018cfa6904a699549755285853d8a4a488d92ce77bdf3282e626558de706"
PILOT = "0ddb8e4d30a5f575987766811ca091b8c03f1b9d6191126f12edec70a69d4a43"
SEEDS = (2501, 2502)
OFFSET, WINDOW = 216, 8
MATCH = (
    "actions_sha256",
    "frames_sha256",
    "outcome",
    "seconds",
    "progress_m",
    "sim_ms",
    "rescues",
    "replay",
)


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"digest mismatch: {path.name}")
    return json.loads(raw)


def archive(folder, digest, offset):
    report = checked(folder / "summary.json", digest)
    plan = checked(folder / "plan.json", report["plan_sha256"])
    if (
        "incomplete" in report
        or plan["schema"] != f"{folder.name}-v1"
        or plan["seeds"] != list(SEEDS)
        or (plan["offset"], plan["window"]) != (offset, WINDOW)
    ):
        raise ValueError(f"wrong archive: {folder.name}")
    return plan, report


def tape(folder, name, row):
    if row["tape"] != f"{name}.json":
        raise ValueError(f"wrong tape: {name}")
    data = checked(folder / row["tape"], row["tape_sha256"])
    ids = data["actions"]
    if (
        data["format"] != "kartsim-gym-actions-v1"
        or data["track"] != "village_R01"
        or data["repeat"] != 2
        or data["config"] != asdict(EnvConfig())
        or data["outcome"] != row["outcome"]
        or data["seconds"] != row["seconds"]
        or not isinstance(ids, list)
        or not OFFSET + WINDOW <= len(ids) == row["decisions"] <= 9375
        or any(type(i) is not int or not 0 <= i < actions.N_ACTIONS for i in ids)
        or sha256(bytes(ids)).hexdigest() != row["actions_sha256"]
    ):
        raise ValueError(f"invalid action tape: {name}")
    return ids


def compare(a, b):
    """Only the first disagreement has a fully matched command history."""
    if min(len(a), len(b)) < OFFSET:
        raise ValueError("incomplete opening")
    first = None
    counts = dict.fromkeys(actions.HEAD_NAMES, 0)
    unequal = 0
    for i in range(OFFSET):
        if a[i] == b[i]:
            continue
        unequal += 1
        heads = {}
        for key, x, y in zip(
            actions.HEAD_NAMES, actions.decode(a[i]), actions.decode(b[i]), strict=True
        ):
            if x != y:
                counts[key] += 1
                heads[key] = [x, y]
        if first is None:
            first = {"decision": i, "ids": [a[i], b[i]], "heads": heads}
    return {
        "shared_prefix": OFFSET if first is None else first["decision"],
        "first": first,
        "clock_mismatches": unequal,
        "clock_head_mismatches": counts,
    }


def intervention(clean, ids, baseline, row, side):
    steer = actions.STEER.index(side)
    proposals = row["proposed_steering"]
    if (
        ids[:OFFSET] != clean[:OFFSET]
        or len(proposals) != WINDOW
        or row["forced"] != WINDOW
        or any(type(p) is not int or not 0 <= p < len(actions.STEER) for p in proposals)
    ):
        raise ValueError("wrong prefix or forcing window")
    changed = 0
    first = None
    for i, p in enumerate(proposals, OFFSET):
        applied = actions.decode(ids[i])
        if applied[0] != steer:
            raise ValueError("wrong forced steering")
        # Once an override bites, later live proposals need not follow the clean tape.
        if first is None and (p, *applied[1:]) != actions.decode(clean[i]):
            raise ValueError("unmatched pre-override proposal")
        if p != steer:
            changed += 1
            if first is None:
                first = i
    if (row["changed"], row["no_op"], row["effective"]) != (changed, changed == 0, changed > 0):
        raise ValueError("wrong intervention flags")
    if not changed and (ids != clean or any(row[k] != baseline[k] for k in MATCH)):
        raise ValueError("unmatched no-op")
    return {"first_change": first, "changed": changed, "no_op": not changed}


def analyze():
    folder = ROOT / "runs/camera-retention"
    pilot = ROOT / "runs/camera-recovery-pilot"
    plan, report = archive(folder, RETENTION, OFFSET)
    prior, original = archive(pilot, PILOT, 264)
    shared = ("parent_sha256", "pin", "summary_sha256", "steps", "batch", "lr")
    if any(plan[k] != prior[k] for k in shared):
        raise ValueError("pilot lineage mismatch")
    pairs = [(f"recovery-{s}", f"mixed-{s}") for s in SEEDS]
    fits, panel = report["fits"], report["panel"]
    names = [name for pair in pairs for name in pair]
    if set(fits) != set(names) or set(panel) != {"m1", *names}:
        raise ValueError("incomplete paired panel")
    for seed, (a, b) in zip(SEEDS, pairs, strict=True):
        control = original["fits"][str(seed)]
        if (
            fits[a]["seed"] != seed
            or fits[b]["seed"] != seed
            or fits[a]["paired_sha256"] != fits[b]["paired_sha256"]
            or (fits[a]["clean_draws"], fits[b]["clean_draws"]) != (0, 512)
            or any(fits[a][k] != control[k] for k in ("draws_sha256", "losses"))
        ):
            raise ValueError(f"unmatched fits: {seed}")

    clean, checks = {}, {}
    for name, arm in panel.items():
        baseline = arm["clean"]
        clean[name] = tape(folder, f"{name}-clean", baseline)
        if not name.startswith("mixed-"):
            key = name.removeprefix("recovery-")
            row = original["panel"][key]["clean"]
            if tape(pilot, f"{key}-clean", row) != clean[name] or any(
                row[k] != baseline[k] for k in MATCH
            ):
                raise ValueError(f"pilot clean mismatch: {name}")
        for side in ("left", "right"):
            trial = f"{name}-{side}"
            ids = tape(folder, trial, arm[side])
            checks[trial] = intervention(clean[name], ids, baseline, arm[side], side)
    return {
        "vs_m1": {n: compare(clean["m1"], clean[n]) for n in names},
        "recovery_vs_mixed": {
            str(s): compare(clean[a], clean[b]) for s, (a, b) in zip(SEEDS, pairs, strict=True)
        },
        "interventions": checks,
    }


def run(out: Path = Path("runs/camera-preservation")):
    """Check the private R25 and pilot archives; never overwrite a prior audit."""
    start, cpu = time.monotonic(), time.process_time()
    out = out.resolve()
    if out.parent != ROOT / "runs" or not out.name.startswith("camera-preservation"):
        raise ValueError("expected a fresh runs/camera-preservation* directory")
    out.mkdir()
    note = (ROOT / "docs/research/camera-preservation.md").read_text()
    plan = {
        "schema": "camera-preservation-v1",
        "protocol": note.partition("\n## Reproduce")[0],
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "retention_sha256": RETENTION,
        "pilot_sha256": PILOT,
        "offset": OFFSET,
        "window": WINDOW,
        "seeds": SEEDS,
    }
    raw = (json.dumps(plan, indent=2) + "\n").encode()
    (out / "plan.json").write_bytes(raw)
    result = analyze()
    result.update(
        plan_sha256=sha256(raw).hexdigest(),
        cpu_s=round(time.process_time() - cpu, 6),
        wall_s=round(time.monotonic() - start, 6),
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    tyro.cli(run)
