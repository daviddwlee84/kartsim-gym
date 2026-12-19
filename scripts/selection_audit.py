"""Post-hoc R6 selection audit from frozen records only. No simulator or policy loads."""

from __future__ import annotations

import json
import math
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from statistics import mean

import tyro

# Published first-visits registration fixes the parent, final weights, pin and road order.
PLAN = "edde379fe2bd1f929a6987a5a0368f8ce7d68b5a5f01e5f83daeba1d7c83c651"
SCREEN = "9d5c4bb9c091ef5c11eff0ac0e219ee0075ba5258200ceffa5da946d036d233c"
VISITS = "a65689524b5f89872d40547346be5fa392eb4f07175978f6aa5d0e982b980876"
SEEDS = (61, 62, 63)
RESETS = {"default": {}, "official75": {"official": 0.75}}
CHILDREN = tuple(f"{arm}-{seed}" for seed in SEEDS for arm in RESETS)


def read(path, digest=None):
    data = path.read_bytes()
    if digest and sha256(data).hexdigest() != digest:
        raise ValueError(f"not the published first-visits {path.name}")
    return json.loads(data)


def check_studies(studies, plan, screen):
    """Validate lineage and coverage; native times never enter the selection scores."""
    prior = plan["prior"]
    weights = plan["policy_sha256"]
    tracks = {prior[0], *prior[8:]}
    initial = None
    for seed, directory in zip(SEEDS, studies, strict=True):
        study = read(directory / "plan.json")
        summary = read(directory / "summary.json")
        if (
            study["schema"] != "road-start-study-v1"
            or study["pin"] != plan["pin"]
            or study["parent"] != weights["parent"]
            or study["seed"] != seed
            or study["rounds"] != 128
            or study["training_overrides"] != RESETS
            or study["source"] != prior[:8]
            or study["added"] != prior[8:16]
            or study["development"] != prior[16:]
            or study["hashes"] != {t: screen["hashes"][t] for t in prior}
            or set(summary["initial"]) != tracks
            or (initial is not None and summary["initial"] != initial)
        ):
            raise ValueError("inconsistent R6 study, split or parent")
        initial = summary["initial"]
        for arm in RESETS:
            result = summary[arm]
            digest = sha256((directory / arm / "last.pt").read_bytes()).hexdigest()
            if (
                digest != result["sha256"]
                or digest != weights[f"{arm}-{seed}"]
                or result["decisions"] != 1_048_576
                or set(result["evaluation"]) != tracks
            ):
                raise ValueError(f"wrong final weights, budget or coverage: {arm}-{seed}")


def finish(seconds):
    if seconds is not None and (type(seconds) not in (float, int) or not 0 < seconds < math.inf):
        raise ValueError("expected positive finite seconds or null")
    return seconds


def control_table(report, plan, screen):
    tracks = {plan["prior"][0], *plan["prior"][8:]}
    weights = plan["policy_sha256"]
    if (
        report["schema"] != "retention-probe-v1"
        or report["pin"] != plan["pin"]
        or report["parent"] != weights["parent"]
        or report["engine"] != "js"
        or report["seed"] != plan["seed"]
        or report["hashes"] != {t: screen["hashes"][t] for t in tracks}
    ):
        raise ValueError("incompatible JS controls")
    table = {}
    for row in report["rows"]:
        name = f"{row['arm']}-{row['seed']}"
        track = row["track"]
        if name not in CHILDREN or row["child"] != weights[name] or (name, track) in table:
            raise ValueError("duplicate or unregistered child control")
        parent = finish(row["parent_finish"])
        if table.setdefault(("parent", track), parent) != parent:
            raise ValueError("inconsistent parent controls")
        # The probe's outcome and progress fields belong to the mixture, not this child.
        table[name, track] = finish(row["child_finish"])
    if table.keys() != set(product(weights, tracks)):
        raise ValueError("incomplete JS control matrix")
    return table


def visit_table(summary, plan, screen):
    roads = {r["track"] for r in screen["roads"] if r["status"] == "eligible"}
    if len(roads) != 11 or roads.intersection(plan["prior"]) or summary["screen_sha256"] != SCREEN:
        raise ValueError("wrong first-visit panel")
    table = {}
    for row in summary["rows"]:
        key = row["model"], row["track"]
        seconds = finish(row["seconds"])
        if (
            key in table
            or row["status"] != "evaluated"
            or (row["outcome"] == "finished") != (seconds is not None)
        ):
            raise ValueError("duplicate or invalid first visit")
        table[key] = seconds
    if table.keys() != set(product(plan["policy_sha256"], roads)):
        raise ValueError("incomplete first-visit matrix")
    return table, roads


def changes(table, roads, name):
    parent = {t for t in roads if table["parent", t] is not None}
    child = {t for t in roads if table[name, t] is not None}
    return {
        "finished": len(child),
        "kept": len(parent & child),
        "gained": len(child - parent),
        "lost": len(parent - child),
    }


def selection(scores, target):
    """Higher is better. Credit all maximisers equally, never break ties by target."""
    best = max(scores.values())
    top = sorted(k for k, v in scores.items() if v == best)
    outcomes = [target[k] for k in top]
    concordant = discordant = score_ties = target_ties = both = 0
    for a, b in combinations(scores, 2):
        x, y = scores[a] - scores[b], target[a] - target[b]
        if x == y == 0:
            both += 1
        elif x == 0:
            score_ties += 1
        elif y == 0:
            target_ties += 1
        elif x * y > 0:
            concordant += 1
        else:
            discordant += 1
    ordered = concordant + discordant
    denom = math.sqrt((ordered + score_ties) * (ordered + target_ties))
    return {
        "top": top,
        "top_mean": mean(outcomes),
        "top_range": [min(outcomes), max(outcomes)],
        "concordant": concordant,
        "discordant": discordant,
        "score_only_ties": score_ties,
        "target_only_ties": target_ties,
        "both_tied": both,
        "tau_b": (concordant - discordant) / denom if denom else None,
    }


def audit(studies, controls, visits):
    plan = read(visits / "plan.json", PLAN)
    screen = read(visits / "screen.json", SCREEN)
    if screen["plan_sha256"] != PLAN or plan["engine"] != "js" or plan["seed"] != 999:
        raise ValueError("wrong registration or platform")
    check_studies(studies, plan, screen)
    report = read(controls)
    table = control_table(report, plan, screen)
    prior = plan["prior"]  # Eight original sources, eight added sources, five development.
    home, added, dev = prior[0], prior[8:16], prior[16:]
    if any(table[name, home] is None for name in CHILDREN):
        raise ValueError("home time requires complete finishes")
    scores = {
        "home": {k: -table[k, home] for k in CHILDREN},
        "development": {k: changes(table, dev, k)["finished"] for k in CHILDREN},
    }
    panel, roads = visit_table(read(visits / "summary.json", VISITS), plan, screen)
    models = {
        k: {
            "home_seconds": table[k, home],
            "development": changes(table, dev, k),
            "added": changes(table, added, k),
            "dev_plus_added": changes(table, dev + added, k),
            "first_visits": changes(panel, roads, k),
        }
        for k in ("parent", *CHILDREN)
    }
    target = {k: models[k]["first_visits"]["finished"] for k in CHILDREN}
    return {
        "schema": "selection-audit-v1",
        "post_hoc": True,
        "pin": plan["pin"],
        "engine": plan["engine"],
        "seed": plan["seed"],
        "control_mismatches": len(report["control_mismatches"]),
        "models": models,
        "uniform_mean": mean(target.values()),
        "selection": {metric: selection(s, target) for metric, s in scores.items()},
        "within_seed": {
            str(seed): {
                metric: selection({k: s[k] for k in s if k.endswith(f"-{seed}")}, target)
                for metric, s in scores.items()
            }
            for seed in SEEDS
        },
    }


def run(studies: tuple[Path, Path, Path], controls: Path, visits: Path, out: Path):
    """Supply R6 study directories in seed order, JS control summary and first-visits directory."""
    result = audit(studies, controls, visits)
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["selection"], indent=2))


if __name__ == "__main__":
    tyro.cli(run)
