"""Match ordinary and recovery rehearsal on six roads at previously unused cuts."""

from __future__ import annotations

import copy
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from ground_loss import RUNS
from held_teachers import CUTS, HOLD, Held, eligible, summarize
from novel_roads import freeze
from pass_forks import checked
from recovery_rescues import build, check_counter
from retention_anchor import LR, ROOT, UPDATES, digest, draws, inputs
from road_vote import cpu_seconds
from source_width import PER_ROAD, SEEDS
from stall_trace import control
from target_only_fit import check_pair, load
from teacher_disagreement import SOURCES
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, actions, runtime
from kartsim_gym.baselines.student import distillation_loss, greedy
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

SOURCE = "4366ca0c4d1df651583c2179e0a5ad8ed646b2238b4fea762e9b6b46d0dd6b45"
ARMS = ("ordinary", "recovery")
TEST = (None, 512, 1024)
REPLACE = 8
LIMIT = 580


def load_windows(tracks, weights):
    folder = RUNS / "held-teachers-r43"
    summary = json.loads(checked(folder / "summary.json", SOURCE).read_bytes())
    plan = json.loads(checked(folder / "plan.json", summary["plan_sha256"]).read_bytes())
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["tracks"] != tracks
        or plan["teachers"] != weights
        or plan["cuts"] != list(CUTS)
        or plan["hold"] != HOLD
        or set(CUTS) & set(TEST)
        or not summarize(summary["rows"])["pass"]
    ):
        raise ValueError("unmatched teacher archive")
    result = {}
    for row in summary["rows"]:
        if not eligible(row):
            continue
        stem = folder / "{track}-{cut}".format(**row)
        tape = json.loads(checked(stem.with_suffix(".json"), row["tape_sha256"]).read_bytes())
        with np.load(
            checked(stem.with_suffix(".npz"), row["demo_sha256"]), allow_pickle=False
        ) as data:
            x, y = torch.from_numpy(data["states"]), torch.from_numpy(data["logits"])
        start = row["cut"] + HOLD
        if (
            x.shape != (96, 82)
            or y.shape != (96, 13)
            or actions.encode(greedy(y).numpy()).tolist() != tape[start : start + 96]
        ):
            raise ValueError("bad response window")
        result.setdefault(row["track"], []).append((x, y))
    return {t: tuple(torch.cat(z) for z in zip(*parts, strict=True)) for t, parts in result.items()}


def indices(bank, windows, seed):
    original = draws([len(bank[t][0]) for t in SOURCES], seed)
    revised = original.clone()
    offset = sum(len(x) for x, _ in bank.values())
    gen = torch.Generator().manual_seed(43000 + seed)
    for i, t in enumerate(SOURCES):
        if t not in windows:
            continue
        n = len(windows[t][0])
        start = i * PER_ROAD
        revised[:, start : start + REPLACE] = offset + torch.randint(
            n, (UPDATES, REPLACE), generator=gen
        )
        offset += n
    return original, revised


def fit(parent, x, y, idx, path):
    net = copy.deepcopy(parent).train()
    opt = torch.optim.Adam(net.actor.parameters(), lr=LR)
    for batch in idx:
        loss = distillation_loss(net.actor(net.norm(x[batch])), y[batch])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite KL")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    check_pair(parent, net)
    if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError("invalid export")
    torch.save(net.state_dict(), path)
    return file_sha256(path)


def verdict(rows):
    keys = list(product(SEEDS, ARMS, SOURCES, TEST))
    if [(r["seed"], r["arm"], r["track"], r["cut"]) for r in rows] != keys:
        raise ValueError("missing or reordered race")
    table = dict(zip(keys, rows, strict=True))
    pairs = {}

    def strict(r):
        return r["outcome"] == "finished" and not r["rescues"]

    for seed in SEEDS:
        wins = []
        losses = []
        clean_lost = []
        effective = 0
        for t, c in product(SOURCES, TEST):
            a, b = (table[seed, arm, t, c] for arm in ARMS)
            if c is None:
                if strict(a) and not strict(b):
                    clean_lost.append(t)
            elif a["status_hold"] == b["status_hold"] == "effective":
                effective += 1
                if strict(a) != strict(b):
                    (wins if strict(b) else losses).append([t, c])
        pairs[seed] = {
            "wins": wins,
            "losses": losses,
            "clean_lost": clean_lost,
            "effective": effective,
            "pass": len(wins) > len(losses) and not clean_lost,
        }
    return {"pairs": pairs, "pass": all(p["pass"] for p in pairs.values())}


@torch.inference_mode()
def drive(out, ws, roads, exports):
    rows = []
    for seed, arm in product(SEEDS, ARMS):
        name = f"{arm}-{seed}"
        net = load(out / f"{name}.pt", exports[name])
        clean = {}
        for track, cut in product(SOURCES, TEST):
            actor = Held(net.as_policy(True), cut)
            row, packets = control(ws, track, name, actor, start_limit=LIMIT - 15)
            commands = [c for c, _, _ in packets[1:]]
            logs = (ws.client / "counts.jsonl").read_text().splitlines()
            if len(logs) != len(rows) + 1:
                raise ValueError("missing rescue ledger")
            events = check_counter(json.loads(logs[-1]), 0, len(commands))
            if cut is None:
                clean[track] = commands
                status = "clean"
            else:
                if commands[:cut] != clean[track][:cut]:
                    raise ValueError("pre-hold drift")
                status = (
                    "short"
                    if len(commands) < cut + HOLD
                    else "effective"
                    if actor.changed
                    else "noop"
                )
            row.update(
                seed=seed,
                arm=arm,
                cut=cut,
                status_hold=status,
                changed=actor.changed,
                rescues=len(events),
            )
            if row["outcome"] == "finished":
                replay(roads, track, commands, row)
                row["tape_sha256"] = freeze(out / f"{name}-{track}-{cut}.json", commands)
            rows.append(row)
    return rows


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("recovery-rehearsal"):
        raise ValueError("use a fresh recovery-rehearsal directory")
    bank, tracks, weights, previous = inputs()
    windows = load_windows(tracks, weights)
    datasets = [*bank.values(), *(windows[t] for t in SOURCES if t in windows)]
    x, y = (torch.cat(parts) for parts in zip(*datasets, strict=True))
    batches = {seed: indices(bank, windows, seed) for seed in SEEDS}
    parents = {s: previous["models"][f"w256-{s}"]["sha256"] for s in SEEDS}
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "source": SOURCE,
            "tracks": tracks,
            "parents": parents,
            "draws": {s: [digest(a) for a in pair] for s, pair in batches.items()},
            "lr": LR,
            "updates": UPDATES,
            "replace": REPLACE,
            "arms": ARMS,
            "test": TEST,
            "hold": HOLD,
            "cpu_limit": LIMIT,
            "gate": "For every seed no clean strict loss and more strict gains than losses on joint effective holds.",
        },
    )
    exports = {}
    for seed in SEEDS:
        parent = load(ROOT / f"w256-{seed}.pt", parents[seed])
        for arm, idx in zip(ARMS, batches[seed], strict=True):
            name = f"{arm}-{seed}"
            exports[name] = fit(parent, x, y, idx, out / f"{name}.pt")
    export_hash = freeze(out / "exports.json", exports)
    src = runtime.workspace(auto_setup=False, allow_node_download=False)
    roads = Workspace(src.upstream, RUNS / "fold-screen-a/workspace", src.node_bin)
    rows = drive(out, build(out, tracks, roads=roads), roads, exports)
    result = verdict(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "exports_sha256": export_hash,
                "rows": rows,
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
