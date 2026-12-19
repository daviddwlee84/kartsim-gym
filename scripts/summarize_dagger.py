"""Audit camera-dagger-v1 directories and compare paired final rounds as JSON.

Only clean starts and interventions that changed both policies enter paired stats.
Progress wins use terminal metres, not peak progress, finish time or best round.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

ARMS = ("teacher_only", "dagger")
CASES = ("none", "left", "right")
BETAS = (0.75, 0.5, 0.25)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def count(value, minimum=0):
    require(type(value) is int and value >= minimum, f"expected integer >= {minimum}")
    return value


def checkpoint(path, digest):
    require(path.is_file() and not path.is_symlink(), f"missing or unsafe {path.name}")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, f"SHA256: {path.name}")
    return digest


def records(rows, name):
    require(isinstance(rows, list) and all(isinstance(r, dict) for r in rows), f"invalid {name}")
    return rows


def check_outcome(row):
    outcome = row["outcome"]
    require(outcome in ("finished", "stuck", "fell", "noProgress", "truncated"), "outcome")
    seconds = row["seconds"]
    if outcome == "finished":
        require(
            type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0, "finish time"
        )
    else:
        require(seconds is None, "unfinished race with finish time")


def races(rows):
    require(
        isinstance(rows, dict) and set(rows) == set(CASES), "expected none, left and right races"
    )
    result = {}
    for case, row in rows.items():
        n = count(row["decisions"], 1)
        forced = 0 if case == "none" else max(0, min(8, n - 100))
        require(count(row["forced"]) == forced and count(row["changed"]) <= forced, "overrides")
        progress = row["progress_m"]
        require(type(progress) in (int, float) and math.isfinite(progress), "invalid progress")
        check_outcome(row)
        fields = ("outcome", "progress_m", "seconds", "decisions", "forced", "changed")
        result[case] = {key: row[key] for key in fields}
    clean = result["none"]
    for side in ("left", "right"):
        race = result[side]
        if not race["changed"]:
            require(
                race == (clean | {"forced": race["forced"]}), f"{side}: no-op differs from clean"
            )
        else:
            require(clean["decisions"] > 100, "intervention after clean race ended")
    if clean["decisions"] > 100:
        require(
            result["left"]["changed"] or result["right"]["changed"], "both directions unchanged"
        )
    return result


def settings(report):
    base = report["base"]
    require(
        report["schema"] == "camera-dagger-v1" and base["schema"] == "aligned-teacher-v1", "schema"
    )
    for key in ("track", "torch", "device"):
        require(isinstance(report[key], str) and report[key], f"invalid {key}")
    require(base["track"] == report["track"] and base["pin"] == base["checkout"], "track or pin")
    require(re.fullmatch("[0-9a-f]{40}", base["pin"]), "pin SHA")
    require(re.fullmatch("[0-9a-f]{64}", base["teacher_sha256"]), "teacher SHA256")
    rows = records(base["races"], "base races")
    require({r["split"] for r in rows} == {"train", "validation"}, "base splits")
    for key in ("file", "sha256", "seed"):
        require(len({r[key] for r in rows}) == len(rows), f"duplicate base {key}")
    # Rebuilt archives need not be byte-identical; match the ordered episode recipes.
    split = []
    for row in rows:
        require(re.fullmatch(r"[^/\\\x00]+\.npz", row["file"]), "invalid base file")
        require(re.fullmatch("[0-9a-f]{64}", row["sha256"]), "base SHA256")
        count(row["decisions"], 1)
        count(row["seed"])
        require(type(row["teacher_greedy"]) is bool, "teacher mode")
        check_outcome(row)
        fields = ("split", "seed", "teacher_greedy", "decisions", "outcome", "seconds")
        split.append({k: row[k] for k in fields})
    keys = ("track", "budget_per_round", "epochs_per_round", "batch", "lr", "device", "torch")
    return {
        **{k: report[k] for k in keys},
        "teacher_sha256": base["teacher_sha256"],
        "pin": base["pin"],
        "split": split,
        "parameters": count(report["rounds"][0]["teacher_only"]["fit"]["parameters"], 1),
    }


def round_seeds(seed):
    # Both arms use the same seed for sampling, mixture control and shuffling.
    return range(seed + 1, seed + len(BETAS) + 1)


def audit(directory):
    report = json.loads((directory / "summary.json").read_text())
    seed = count(report["seed"])
    entries = records(report["rounds"], "rounds")
    require(len(entries) == len(BETAS), "expected three complete rounds")
    config = settings(report)
    budget = count(config["budget_per_round"], 1)
    epochs = count(config["epochs_per_round"], 1)
    batch = count(config["batch"], 1)
    require(batch == 64 and config["lr"] == 0.0003, "unexpected batch or learning rate")
    train = sum(r["decisions"] for r in config["split"] if r["split"] == "train")
    valid = sum(r["decisions"] for r in config["split"] if r["split"] == "validation")
    base = report["base"]["races"]
    files = {r["file"] for r in base}
    validation = [r for r in base if r["split"] == "validation"]
    held_out = {r["sha256"] for r in validation}
    require(
        {r["seed"] for r in validation}.isdisjoint(round_seeds(seed)), "validation seed overlap"
    )
    initial = checkpoint(directory / "initial.pt", report["initial_sha256"])
    parents = dict.fromkeys(ARMS, initial)
    rounds = []
    for i, entry in enumerate(entries, 1):
        require(set(entry) == set(ARMS), f"round {i}: expected both arms")
        train += budget
        updates = ((train + batch - 1) // batch) * epochs
        pair = {"train_samples": train, "updates": updates}
        for arm in ARMS:
            run = entry[arm]
            name = f"{arm}-{i}"
            require(run["parent"] == parents[arm], f"{name}: parent")
            beta = BETAS[i - 1] if arm == "dagger" else 1.0
            require(type(run["beta"]) in (int, float) and run["beta"] == beta, f"{name}: beta")
            labels = steps = 0
            for j, row in enumerate(records(run["additional"], f"{name}: additional")):
                file = row["file"]
                require(file not in files, f"{name}: duplicate file")
                require(file == f"{name}-{j}.npz", f"{name}: unexpected file")
                files.add(file)
                require(re.fullmatch("[0-9a-f]{64}", row["sha256"]), f"{name}: SHA256")
                require(row["split"] == "train" and row["sha256"] not in held_out, f"{name}: split")
                labels += count(row["decisions"], 1)
                steps += count(row["student_steps"])
                require(row["student_steps"] <= row["decisions"], f"{name}: student steps")
            require(arm == "dagger" or not steps, f"{name}: student control")
            require(labels == budget, f"{name}: labels")
            fit = run["fit"]
            expected = {
                "train_samples": train,
                "validation_samples": valid,
                "updates": updates,
                "parameters": config["parameters"],
            }
            for key, value in expected.items():
                require(count(fit[key]) == value, f"{name}: {key}")
            parents[arm] = checkpoint(directory / f"{name}.pt", fit["sha256"])
            pair[arm] = {"student_steps": steps, "races": races(run["races"])}
        rounds.append(pair)
    return config, {
        "seed": seed,
        "initial_sha256": initial,
        "initial_races": races(report["initial_races"]),
        "rounds": rounds,
    }


def compare(studies, case):
    pairs = [tuple(s["rounds"][-1][arm]["races"][case] for arm in ARMS) for s in studies]
    used = [p for p in pairs if case == "none" or all(r["changed"] for r in p)]
    stats = {"pairs": len(used), "excluded_no_op": len(pairs) - len(used)}
    stats["ties"] = sum(a["progress_m"] == b["progress_m"] for a, b in used)
    for i, arm in enumerate(ARMS):
        stats[arm] = {
            "changed_all": sum(p[i]["changed"] for p in pairs),
            "forced_all": sum(p[i]["forced"] for p in pairs),
            "median_progress_m": median(p[i]["progress_m"] for p in used) if used else None,
            "wins": sum(p[i]["progress_m"] > p[1 - i]["progress_m"] for p in used),
            "finishes": sum(p[i]["outcome"] == "finished" for p in used),
        }
    return stats


def summarize(directories):
    studies = {}
    used_seeds = set()
    initial_races = {}
    common = None
    for directory in directories:
        try:
            config, study = audit(directory)
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"study {len(studies) + 1}: {exc}") from exc
        seed = study["seed"]
        require(seed not in studies, f"duplicate seed {seed}")
        require(used_seeds.isdisjoint(round_seeds(seed)), f"seed {seed}: round seed overlap")
        used_seeds.update(round_seeds(seed))
        require(common is None or config == common, f"seed {seed}: incompatible settings or split")
        previous = initial_races.setdefault(study["initial_sha256"], study["initial_races"])
        require(previous == study["initial_races"], f"seed {seed}: inconsistent initial races")
        common = config
        studies[seed] = study
    require(studies, "no studies")
    ordered = [studies[s] for s in sorted(studies)]
    return {
        "settings": common,
        "studies": ordered,
        "final": {c: compare(ordered, c) for c in CASES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, nargs="+", help="directories containing summary.json")
    try:
        print(json.dumps(summarize(parser.parse_args().studies), indent=2, allow_nan=False))
    except ValueError as error:
        parser.exit(4, f"invalid study: {error}\n")
