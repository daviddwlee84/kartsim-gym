"""Can one verified extra demonstration extend a frozen student's source coverage?"""

from __future__ import annotations

import io
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from fresh_score import panel, policy
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import PROFILES, build, check_counter
from road_diversity import BASE
from road_vote import cpu_seconds
from source_agreement import REPORT
from source_distill import BANK, SEEDS, SINGLE, counts, load_bank
from teacher_gaps import GAPS
from verified_teachers import inventory

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import distillation_loss, greedy
from kartsim_gym.manifest import file_sha256

GAP_REPORT = "2f956f372422ce7dba5c9d26dc52126cb4e77afbcff9a93f5dc7d6286d452af6"
TARGET = "village_R03"
DONOR = "sixteen-151"
ARMS = ("rehearsal", "extended")
UPDATES = 256
LR = 0.0001
LIMIT = 350


def extra_demo(root, hashes):
    report = json.loads(checked(root / "summary.json", GAP_REPORT))
    plan = json.loads(checked(root / "plan.json", report["plan_sha256"]))
    eligible = inventory(report["rows"], tuple(plan["teachers"]), GAPS)
    if (
        plan["prior_bank"] != BANK
        or plan["pin"] != KARTSIM_COMMIT
        or plan["seed"] != 999
        or plan["kart"] != 0
        or plan["profiles"] != PROFILES
        or plan["tracks"] != {t: hashes[t] for t in GAPS}
        or eligible != report["eligible"]
        or eligible[TARGET] != [DONOR]
        or sum(map(len, eligible.values())) != 1
    ):
        raise ValueError("unexpected gap lineage")
    row = next(r for r in report["rows"] if r["track"] == TARGET and r["model"] == DONOR)
    stem = f"{TARGET}-{DONOR}"
    tape = json.loads(checked(root / f"{stem}.json", row["tape_sha256"]))
    with np.load(
        io.BytesIO(checked(root / f"{stem}.npz", row["demo_sha256"])), allow_pickle=False
    ) as data:
        x, y = data["states"], data["logits"]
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
        raise ValueError("unaligned gap demonstration")
    return torch.from_numpy(x), torch.from_numpy(y)


def batches(original, extra, arm, generator):
    if len(original) != 5 or TARGET in original or arm not in ARMS:
        raise ValueError("unexpected paired inputs")
    # Draw the same 200 examples in both arms; only the last 40 change.
    common, replacement = [], []
    for x, y in original.values():
        indices = torch.randint(len(x), (48,), generator=generator)
        common.append((x[indices[:40]], y[indices[:40]]))
        replacement.append((x[indices[40:]], y[indices[40:]]))
    q = torch.rand(40, generator=generator)
    if arm == "extended":
        x, y = extra
        indices = (q * len(x)).long()
        replacement = [(x[indices], y[indices])]
    return tuple(torch.cat(parts) for parts in zip(*common, *replacement, strict=True))


def fit(parent, original, extra, arm, seed, dest):
    net = Policy()
    net.load_state_dict(
        torch.load(io.BytesIO(parent), weights_only=True, map_location="cpu"), strict=True
    )
    gen = torch.Generator().manual_seed(26000 + seed)
    optimizer = torch.optim.Adam(net.actor.parameters(), lr=LR)
    for _ in range(UPDATES):
        x, y = batches(original, extra, arm, gen)
        loss = distillation_loss(net.actor(net.norm(x)), y)
        if not torch.isfinite(loss):
            raise ValueError("invalid loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if any(not torch.isfinite(w).all() for w in net.state_dict().values()):
        raise ValueError("invalid student")
    torch.save(net.state_dict(), dest)
    return file_sha256(dest)


def compare(before, after, original, parent):
    old = set(original)
    if len(old) != 5 or TARGET in old:
        raise ValueError("unexpected original directions")
    a, b = set(before), set(after)
    gain = TARGET in b and TARGET not in a
    lost = sorted((a & old) - b)
    return {
        "gain": gain,
        "lost": lost,
        "old_gains": sorted((b & old) - a),
        "lost_from_parent": sorted((set(parent) & old) - b),
        "pass": gain and not lost,
    }


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("gap-student"):
        raise ValueError("use a fresh runs/gap-student* folder")
    root = RUNS / "source-distill-r25"
    old = json.loads(checked(root / "summary.json", REPORT))
    prior = json.loads(checked(root / "plan.json", old["plan_sha256"]))
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if (
        set(BASE) & groups.keys()
        or prior["bank"] != BANK
        or prior["single"] != SINGLE
        or evaluate.EVAL_SEED != 999
        or tuple(prior["seeds"]) != SEEDS
    ):
        raise ValueError("unexpected parent or sources")
    bank = load_bank(RUNS / "verified-teachers-r25", hashes, prior["teachers"])
    original = {t: teachers[SINGLE] for t, teachers in bank.items()}
    extra = extra_demo(RUNS / "teacher-gaps-r26", hashes)
    parents = {s: old["exports"][f"single-{s}"] for s in SEEDS}
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "bank": BANK,
            "new_bank": GAP_REPORT,
            "prior": REPORT,
            "parents": parents,
            "tracks": hashes,
            "original": list(original),
            "target": TARGET,
            "teacher": DONOR,
            "arms": ARMS,
            "updates": UPDATES,
            "lr": LR,
            "common_per_road": 40,
            "replaced": 40,
            "reset": 999,
            "cpu_limit": LIMIT,
            "gate": "every seed gains a strict target finish vs rehearsal without losing any rehearsal strict finish on the five old roads",
        },
    )
    exports = {}
    for seed, arm in product(SEEDS, ARMS):
        name = f"{arm}-{seed}"
        parent = checked(root / f"single-{seed}.pt", parents[seed])
        exports[name] = fit(parent, original, extra, arm, seed, out / f"{name}.pt")
    freeze(out / "exports.json", exports)
    ws = build(out, hashes, roads=roads)
    rows = []
    for name, h in exports.items():
        act = policy(io.BytesIO(checked(out / f"{name}.pt", h)))
        for track in BASE:
            if cpu_seconds() >= LIMIT - 15:
                raise RuntimeError("insufficient scoring budget")
            race = evaluate.race(act, ws, track, EnvConfig(), engine="js")
            logs = (ws.client / "counts.jsonl").read_text().splitlines()
            if len(logs) != len(rows) + 1:
                raise ValueError("missing or duplicate terminal record")
            n = len(check_counter(json.loads(logs[-1]), 0, race.decisions))
            row = {
                "model": name,
                "track": track,
                "outcome": race.outcome,
                "seconds": race.seconds,
                "steps": race.decisions,
                "rescues": n,
            }
            if race.finished:
                path = out / f"{name}-{track}.json"
                evaluate.save_actions(race, path, track=track, config=EnvConfig())
                replay = evaluate.replay(path, roads)
                if (race.actions, race.progress, race.seconds, race.outcome) != (
                    replay.actions,
                    replay.progress,
                    replay.seconds,
                    replay.outcome,
                ):
                    raise ValueError("stock replay mismatch")
                row["tape_sha256"] = file_sha256(path)
            rows.append(row)
        print(name, len(rows), cpu_seconds(), flush=True)
    result = counts(rows, exports, BASE)
    pairs = {
        s: compare(
            result[f"rehearsal-{s}"]["strict"],
            result[f"extended-{s}"]["strict"],
            original,
            old["source"][f"single-{s}"]["strict"],
        )
        for s in SEEDS
    }
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    freeze(
        out / "summary.json",
        {
            "plan_sha256": digest,
            "exports": exports,
            "rows": rows,
            "scores": result,
            "pairs": pairs,
            "pass": all(pair["pass"] for pair in pairs.values()),
            "cpu_s": cpu_seconds(),
        },
    )
    print(pairs)


if __name__ == "__main__":
    tyro.cli(run)
