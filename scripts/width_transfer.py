"""Score all frozen R28 student pairs on proxy-disjoint development directions."""

from __future__ import annotations

import hashlib
import io
import json
from itertools import product
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from scale_score import panel
from source_distill import counts
from source_width import PER_ROAD, SEEDS, UPDATES, WIDTHS
from teacher_disagreement import BANK, GAP_REPORT, SOURCES, sources

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256

REPORT = "3736a4f0be619216d50385b9f42e92301db00aeede281858eef6bf3845bb135c"
LEDGER = "9d6a31e1e5ca2da4e98b9b45b93e52fc295c298852030bdb5be542bcf6bd753c"
LIMIT = 480


def select(groups, ledger, training):
    proxies = {r["id"]: r["proxy"] for r in ledger}
    if len(proxies) != len(ledger) or not (set(training) | set(groups)) <= proxies.keys():
        raise ValueError("incomplete proxy ledger")
    used = {proxies[t] for t in training}
    chosen = []
    for fold in range(1, 6):
        options = sorted(
            (t for t, g in groups.items() if g["fold"] == fold),
            key=lambda t: hashlib.sha256(("r29:" + t).encode()).digest(),
        )
        for track in options:
            family = {proxies[track], groups[track]["proxy"]}
            if used & family:
                continue
            chosen.append(track)
            used.update(family)
            if len(chosen) == fold * 2:
                break
        if len(chosen) != fold * 2:
            raise ValueError("not enough distinct development groups")
    return chosen


def compare(scores, tracks, groups):
    if (
        len(tracks) != 10
        or len(set(tracks)) != 10
        or [groups[t]["fold"] for t in tracks] != [n for n in range(1, 6) for _ in range(2)]
    ):
        raise ValueError("wrong panel")
    result = {}
    for seed in SEEDS:
        a, b = [set(scores[f"w{width}-{seed}"]["strict"]) for width in WIDTHS]
        if not (a | b) <= set(tracks):
            raise ValueError("unexpected direction")
        result[seed] = {
            "gain": sorted(b - a),
            "loss": sorted(a - b),
            "pass": b > a,
            "fold_counts": [
                [len(set(tracks[i : i + 2]) & s) for i in range(0, 10, 2)] for s in (a, b)
            ],
        }
    return result


def students(root, hashes, weights):
    report = json.loads(checked(root / "summary.json", REPORT))
    plan = json.loads(checked(root / "plan.json", report["plan_sha256"]))
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["parent"] is not None
        or plan["weights"] != weights
        or plan["tracks"] != {t: hashes[t] for t in SOURCES}
        or plan["sources"] != [BANK, GAP_REPORT]
        or tuple(plan["seeds"]) != SEEDS
        or tuple(plan["widths"]) != WIDTHS
        or plan["updates"] != UPDATES
        or plan["per_road"] != PER_ROAD
        or plan["reset"] != 999
        or plan["kart"] != 0
    ):
        raise ValueError("unexpected training registration")
    models = report["models"]
    expected = {f"w{w}-{s}" for s, w in product(SEEDS, WIDTHS)}
    if set(models) != expected or len({r["sha256"] for r in models.values()}) != len(expected):
        raise ValueError("incomplete frozen exports")
    for seed in SEEDS:
        if len({models[f"w{w}-{seed}"]["draws"] for w in WIDTHS}) != 1:
            raise ValueError("unpaired training samples")
    return {name: r["sha256"] for name, r in models.items()}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("width-transfer"):
        raise ValueError("use a fresh runs/width-transfer* directory")
    root = RUNS / "source-width-r28"
    screened = RUNS / "fold-screen-a"
    roads, groups, catalog, hashes = panel(screened, RUNS / "fold-drive-a")
    ledger = json.loads(checked(RUNS / "fold-audit.json", LEDGER))
    if (
        ledger["pin"] != KARTSIM_COMMIT
        or json.loads((screened / "plan.json").read_bytes())["registration"] != LEDGER
        or evaluate.EVAL_SEED != 999
    ):
        raise ValueError("wrong ledger or environment")
    _, _, weights = sources()
    models = students(root, hashes, weights)
    tracks = select(groups, ledger["ledger"], hashes)
    table = {r["track"]: r["track_sha256"] for r in catalog}
    selected = {t: table[t] for t in tracks}
    if len(set(selected.values())) != 10 or set(selected.values()) & set(hashes.values()):
        raise ValueError("overlapping tracks")
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "report": REPORT,
            "ledger": LEDGER,
            "excluded": hashes,
            "models": models,
            "tracks": selected,
            "groups": {t: groups[t] for t in tracks},
            "reset": 999,
            "kart": 0,
            "cpu_limit": LIMIT,
            "gate": "each 512 actor must retain and strictly extend its matched 256 strict set",
        },
    )
    ws = build(out, selected, roads=roads)
    rows = []
    for seed, width in product(SEEDS, WIDTHS):
        name = f"w{width}-{seed}"
        net = Policy(hidden=width).eval()
        blob = checked(root / f"{name}.pt", models[name])
        net.load_state_dict(
            torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True), strict=True
        )
        if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError("invalid actor")
        act = net.as_policy(True)
        for track in tracks:
            if cpu_seconds() >= LIMIT - 15:
                raise RuntimeError("budget exhausted; no partial report")
            race = evaluate.race(act, ws, track, EnvConfig(), engine="js")
            logs = (ws.client / "counts.jsonl").read_text().splitlines()
            if len(logs) != len(rows) + 1:
                raise ValueError("missing terminal counter")
            n = len(check_counter(json.loads(logs[-1]), 0, race.decisions))
            row = {
                "model": name,
                "track": track,
                "outcome": race.outcome,
                "steps": race.decisions,
                "seconds": race.seconds,
                "rescues": n,
            }
            if race.finished:
                tape = out / f"{name}-{track}.json"
                evaluate.save_actions(race, tape, track=track, config=EnvConfig())
                stock = evaluate.replay(tape, roads)
                if (stock.actions, stock.seconds, stock.progress, stock.outcome) != (
                    race.actions,
                    race.seconds,
                    race.progress,
                    race.outcome,
                ):
                    raise ValueError("stock replay mismatch")
                row["tape_sha256"] = file_sha256(tape)
            rows.append(row)
    scores = counts(rows, models, tracks)
    pairs = compare(scores, tracks, groups)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "rows": rows,
                "scores": scores,
                "pairs": pairs,
                "passed": all(p["pass"] for p in pairs.values()),
                "cpu_s": cpu_seconds(),
            },
        ),
        pairs,
    )


if __name__ == "__main__":
    tyro.cli(run)
