"""Compare trajectory-level multi-teacher imitation with a matched single teacher."""

from __future__ import annotations

import hashlib
import io
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from fresh_score import panel, policy
from ground_loss import RUNS
from kart_diversity import PANEL
from novel_roads import freeze
from pace_grid import checked, inputs
from recovery_rescues import PROFILES, build, check_counter
from road_diversity import BASE
from road_vote import cpu_seconds
from verified_teachers import TEACHERS, inventory

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import distillation_loss, greedy
from kartsim_gym.manifest import file_sha256

BANK = "48290ea27a0bf9b7321a5c6e42c8c1925a80615c481a4808128963f98a41919b"
SEEDS = (251, 252, 253)
ARMS = ("single", "multi")
SINGLE = TEACHERS[0]
UPDATES = 1024
PER_ROAD = 48
LR = 0.0003
LIMIT = 640


def development(groups):
    """Two distinct proxies per existing fold, excluding all R24 panel proxies."""
    used = {groups[t]["proxy"] for t in PANEL}
    chosen = []
    for fold in range(1, 6):
        options = sorted(
            (t for t, g in groups.items() if g["fold"] == fold),
            key=lambda t: hashlib.sha256(("r25:" + t).encode()).hexdigest(),
        )
        for t in options:
            if groups[t]["proxy"] in used:
                continue
            chosen.append(t)
            used.add(groups[t]["proxy"])
            if len(chosen) == 2 * fold:
                break
        if len(chosen) != 2 * fold:
            raise ValueError("incomplete development fold")
    if set(chosen).intersection(BASE):
        raise ValueError("source overlap")
    return chosen


def load_bank(root, hashes, weights):
    data = json.loads(checked(root / "summary.json", BANK))
    plan = json.loads(checked(root / "plan.json", data["plan_sha256"]))
    members = inventory(data["rows"])
    if (
        members != data["eligible"]
        or plan["pin"] != KARTSIM_COMMIT
        or plan["seed"] != 999
        or plan["kart"] != 0
        or plan["tracks"] != hashes
        or plan["teachers"] != weights
        or plan["profiles"] != PROFILES
    ):
        raise ValueError("different demonstration lineage")
    bank = {t: {} for t in BASE if members[t]}
    if len(bank) != 5 or any(SINGLE not in members[t] for t in bank):
        raise ValueError("unmatched source coverage")
    for row in data["rows"]:
        if not row.get("demo_sha256"):
            continue
        track, name = row["track"], row["model"]
        stem = f"{track}-{name}"
        tape = json.loads(checked(root / f"{stem}.json", row["tape_sha256"]))
        with np.load(
            io.BytesIO(checked(root / f"{stem}.npz", row["demo_sha256"])), allow_pickle=False
        ) as sample:
            x, y = sample["states"], sample["logits"]
        n = row["decisions"]
        if (
            x.shape != (n, 82)
            or y.shape != (n, sum(actions.HEADS))
            or x.dtype != np.float32
            or y.dtype != np.float32
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or actions.encode(greedy(torch.from_numpy(y)).numpy()).tolist() != tape
        ):
            raise ValueError("invalid pre-action demonstration")
        bank[track][name] = (torch.from_numpy(x), torch.from_numpy(y))
    return bank


def sample(bank, arm, gen):
    """Use common random quantiles; distribute each road evenly among its teachers."""
    states = []
    logits = []
    for teachers in bank.values():
        subset = [teachers[SINGLE]] if arm == "single" else list(teachers.values())
        if PER_ROAD % len(subset):
            raise ValueError("unbalanced teacher allocation")
        quantiles = torch.rand(PER_ROAD, generator=gen)
        for (x, y), q in zip(subset, quantiles.chunk(len(subset)), strict=True):
            idx = (q * len(x)).long()
            states.append(x[idx])
            logits.append(y[idx])
    return torch.cat(states), torch.cat(logits)


def fit(bank, arm, seed, path):
    torch.manual_seed(seed)
    net = Policy()
    # Both arms see exactly the same normalization statistics, from the single source only.
    net.update_norm(torch.cat([teachers[SINGLE][0] for teachers in bank.values()]))
    gen = torch.Generator().manual_seed(seed + 1000)
    optimizer = torch.optim.Adam(net.actor.parameters(), lr=LR)
    for _ in range(UPDATES):
        x, y = sample(bank, arm, gen)
        loss = distillation_loss(net.actor(net.norm(x)), y)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite imitation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("nonfinite student")
    torch.save(net.state_dict(), path)
    return file_sha256(path)


def counts(rows, names, tracks):
    grid = {(r["model"], r["track"]): r for r in rows}
    if set(grid) != set(product(names, tracks)) or len(rows) != len(grid):
        raise ValueError("missing or duplicated race")
    if any(
        type(r["rescues"]) is not int
        or r["rescues"] < 0
        or (r["outcome"] == "finished" and not r.get("tape_sha256"))
        for r in rows
    ):
        raise ValueError("unverified result")
    result = {}
    for name in names:
        finished = [t for t in tracks if grid[name, t]["outcome"] == "finished"]
        result[name] = {
            "standard": len(finished),
            "strict": [t for t in finished if grid[name, t]["rescues"] == 0],
        }
    return result


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("source-distill"):
        raise ValueError("use a fresh runs/source-distill* directory")
    roads, groups, inventory_rows, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    actors, paths = inputs(RUNS, hashes[BASE[0]])
    weights = {t: actors[t]["sha256"] for t in TEACHERS}
    bank = load_bank(RUNS / "verified-teachers-r25", hashes, weights)
    dev = development(groups)
    tracks = {
        **hashes,
        **{r["track"]: r["track_sha256"] for r in inventory_rows if r["track"] in dev},
    }
    if len(tracks) != len(BASE) + len(dev) or evaluate.EVAL_SEED != 999:
        raise ValueError("unexpected panel")
    out.mkdir(exist_ok=False)
    registration = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "bank": BANK,
            "sources": list(bank),
            "teachers": weights,
            "single": SINGLE,
            "seeds": SEEDS,
            "arms": ARMS,
            "tracks": tracks,
            "development": dev,
            "reset": 999,
            "kart": 0,
            "lr": LR,
            "updates": UPDATES,
            "per_road": PER_ROAD,
            "cpu_limit": LIMIT,
            "gate": "each multi student beats its paired single and the best teacher in strict development finishes without losing strict source coverage vs single",
        },
    )
    exports = {}
    for seed, arm in product(SEEDS, ARMS):
        name = f"{arm}-{seed}"
        exports[name] = fit(bank, arm, seed, out / f"{name}.pt")
    freeze(out / "exports.json", exports)
    print("all final students frozen", cpu_seconds(), flush=True)
    ws = build(out, tracks, roads=roads)
    rows = []
    log = ws.client / "counts.jsonl"
    for name, digest in {**weights, **exports}.items():
        path = paths[name] if name in TEACHERS else out / f"{name}.pt"
        act = policy(io.BytesIO(checked(path, digest)))
        for track in dev if name in TEACHERS else [*BASE, *dev]:
            if cpu_seconds() > LIMIT - 15:
                raise RuntimeError("budget exhausted; do not score partial panel")
            race = evaluate.race(act, ws, track, EnvConfig(), engine="js")
            logs = log.read_text().splitlines()
            if len(logs) != len(rows) + 1:
                raise ValueError("missing counter log")
            rescues = len(check_counter(json.loads(logs[-1]), 0, race.decisions))
            row = {
                "model": name,
                "track": track,
                "outcome": race.outcome,
                "seconds": race.seconds,
                "steps": race.decisions,
                "rescues": rescues,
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
        print(name, len(rows), cpu_seconds(), flush=True)
    source = counts([r for r in rows if r["track"] in BASE], exports, BASE)
    tested = counts([r for r in rows if r["track"] in dev], [*TEACHERS, *exports], dev)
    best = max(len(tested[t]["strict"]) for t in TEACHERS)
    passed = []
    for seed in SEEDS:
        a, b = f"single-{seed}", f"multi-{seed}"
        if len(tested[b]["strict"]) > max(best, len(tested[a]["strict"])) and len(
            source[b]["strict"]
        ) >= len(source[a]["strict"]):
            passed.append(seed)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    freeze(
        out / "summary.json",
        {
            "plan_sha256": registration,
            "exports": exports,
            "rows": rows,
            "source": source,
            "development": tested,
            "passed": passed,
            "cpu_s": cpu_seconds(),
        },
    )
    print("passed seeds", passed)


if __name__ == "__main__":
    tyro.cli(run)
