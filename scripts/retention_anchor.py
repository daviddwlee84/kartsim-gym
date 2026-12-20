"""Adapt R28 on Village R03 with or without a frozen-parent KL on training states."""

from __future__ import annotations

import copy
import hashlib
import json
import time
import traceback
from itertools import product
from pathlib import Path

import torch
import tyro
from gap_fit import measure
from gap_student import DONOR, GAP_REPORT, extra_demo
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from source_distill import BANK, SINGLE, counts, load_bank
from source_width import PER_ROAD, SEEDS
from target_only_fit import BATCH, REFERENCE, WIDTH, check_pair, load, reference
from teacher_disagreement import SOURCES, TARGET

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, runtime
from kartsim_gym.baselines.student import distillation_loss
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

ROOT = RUNS / "source-width-r28"
ARMS = ("adapt", "anchor")
MODELS = ("w256", *ARMS)
UPDATES = 256
LR = 0.0001
OFFSET = 40000
LIMIT = 450


def budget():
    if cpu_seconds() >= LIMIT - 30:
        raise RuntimeError("insufficient remaining CPU budget")


def archive_plan(root, digest):
    summary = json.loads(checked(root / "summary.json", digest))
    return json.loads(checked(root / "plan.json", summary["plan_sha256"]))


def inputs():
    # Do not open the larger evaluation panel, even to hash its track files.
    base = RUNS / "verified-teachers-r25"
    gap = RUNS / "teacher-gaps-r26"
    original = archive_plan(base, BANK)
    donor = archive_plan(gap, GAP_REPORT)
    hashes = original["tracks"]
    bank = {t: demos[SINGLE] for t, demos in load_bank(base, hashes, original["teachers"]).items()}
    bank[TARGET] = extra_demo(gap, hashes)
    if (
        tuple(bank) != SOURCES
        or SOURCES[-1] != TARGET
        or TARGET != "village_R03"
        or evaluate.EVAL_SEED != 999
        or (BATCH, PER_ROAD) != (240, 40)
    ):
        raise ValueError("unexpected training split or batch")
    tracks = {t: hashes[t] for t in SOURCES}
    teachers = {SINGLE: original["teachers"][SINGLE], DONOR: donor["teachers"][DONOR]}
    previous = reference(ROOT, tracks, teachers)
    return bank, tracks, teachers, previous


def draws(lengths, seed):
    if len(lengths) != len(SOURCES) or min(lengths) <= 0 or seed not in SEEDS:
        raise ValueError("invalid training bank or seed")
    generator = torch.Generator().manual_seed(OFFSET + seed)
    blocks = []
    offset = 0
    for size in lengths:
        blocks.append(torch.randint(size, (UPDATES, PER_ROAD), generator=generator) + offset)
        offset += size
    return torch.cat(blocks, dim=1)


def digest(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def objective(predicted, teacher, parent, arm):
    if (
        arm not in ARMS
        or len(predicted) != BATCH
        or predicted[-PER_ROAD:].shape != teacher.shape
        or predicted[:-PER_ROAD].shape != parent.shape
    ):
        raise ValueError("unmatched adaptation blocks")
    target = distillation_loss(predicted[-PER_ROAD:], teacher) * (PER_ROAD / BATCH)
    if arm == "adapt":
        return target
    auxiliary = distillation_loss(predicted[:-PER_ROAD], parent)
    return target + auxiliary * ((BATCH - PER_ROAD) / BATCH)


def adapt(parent, x, teacher, idx, arm):
    net = copy.deepcopy(parent).train()
    optimizer = torch.optim.Adam(net.actor.parameters(), lr=LR)
    start = len(x) - len(teacher)
    if (
        idx.shape != (UPDATES, BATCH)
        or idx.min() < 0
        or idx.max() >= len(x)
        or (idx[:, :-PER_ROAD] >= start).any()
        or (idx[:, -PER_ROAD:] < start).any()
    ):
        raise ValueError("incorrect target block")
    for batch in idx:
        budget()
        states = x[batch]
        with torch.no_grad():
            frozen = parent.actor(parent.norm(states[:-PER_ROAD]))
        labels = teacher[batch[-PER_ROAD:] - start]
        loss = objective(net.actor(net.norm(states)), labels, frozen, arm)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite adaptation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    check_pair(parent, net)
    if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError("nonfinite student")
    return net


def decision(rows):
    names = [f"{a}-{s}" for s, a in product(SEEDS, MODELS)]
    scores = counts(rows, names, SOURCES)
    pairs = {}
    for seed in SEEDS:
        strict = [set(scores[f"{a}-{seed}"]["strict"]) for a in MODELS]
        parent, alone, anchored = strict
        gain = TARGET in anchored - parent
        pairs[seed] = {
            "target": [TARGET in roads for roads in strict],
            "other_strict": [len(roads - {TARGET}) for roads in strict],
            "target_gain": gain,
            "lost_parent": sorted(parent - anchored),
            "lost_adapt": sorted(alone - anchored),
            "pass": gain and parent <= anchored and alone <= anchored,
        }
    passed = [s for s in SEEDS if pairs[s]["pass"]]
    return {"scores": scores, "pairs": pairs, "passed_seeds": passed, "pass": passed == list(SEEDS)}


@torch.inference_mode()
def score(out, tracks, demo, exports, previous):
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    roads = Workspace(source.upstream, RUNS / "fold-screen-a/workspace", source.node_bin)
    ws = build(out, tracks, roads=roads)
    rows, fits = [], {}
    x, y = demo
    for seed, arm in product(SEEDS, MODELS):
        name = f"{arm}-{seed}"
        root = ROOT if arm == "w256" else out
        net = load(root / f"{name}.pt", exports[name])
        fits[name] = measure(net.actor(net.norm(x)), y)
        if arm == "w256" and fits[name] != previous["models"][name]["fit"][TARGET]:
            raise ValueError("R28 target fit mismatch")
        act = net.as_policy(True)
        for track in SOURCES:
            budget()
            race = evaluate.race(act, ws, track, EnvConfig(), engine="js")
            logs = (ws.client / "counts.jsonl").read_text().splitlines()
            if len(logs) != len(rows) + 1:
                raise ValueError("missing or duplicate counter record")
            row = {
                "model": name,
                "track": track,
                "outcome": race.outcome,
                "seconds": race.seconds,
                "steps": race.decisions,
                "rescues": len(check_counter(json.loads(logs[-1]), 0, race.decisions)),
            }
            if race.finished:
                budget()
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
            if arm == "w256" and row not in previous["rows"]:
                raise ValueError(f"R28 control mismatch: {name} {track}")
            rows.append(row)
    return {"fits": fits, "rows": rows, **decision(rows)}


def experiment(out, start):
    budget()
    bank, tracks, teachers, previous = inputs()
    lengths = [len(x) for x, _ in bank.values()]
    samples = {s: draws(lengths, s) for s in SEEDS}
    parents = {f"w256-{s}": previous["models"][f"w256-{s}"]["sha256"] for s in SEEDS}
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "report": REFERENCE,
            "parents": parents,
            "width": WIDTH,
            "teachers": teachers,
            "sources": [BANK, GAP_REPORT],
            "tracks": tracks,
            "training": {t: {"n": len(x), "states": digest(x)} for t, (x, _) in bank.items()},
            "target": TARGET,
            "target_logits": digest(bank[TARGET][1]),
            "seeds": SEEDS,
            "arms": ARMS,
            "draw_seed_offset": OFFSET,
            "draws": {s: digest(idx) for s, idx in samples.items()},
            "updates": UPDATES,
            "lr": LR,
            "batch": BATCH,
            "per_road": PER_ROAD,
            "loss": "Fresh actor Adam; sum 40 teacher KLs plus (anchor only) 200 frozen parent KLs, divided by 240; mean over heads. Final weights only.",
            "reset": evaluate.EVAL_SEED,
            "kart": 0,
            "engine": "js",
            "cpu_limit": LIMIT,
            "gate": "Every seed: anchor gains a strict target over R28 and retains the union of R28 and adapt strict roads. Strict = autonomous stock-replayed finish, zero rescues.",
        },
    )
    x = torch.cat([states for states, _ in bank.values()])
    exports = dict(parents)
    for seed in SEEDS:
        name = f"w256-{seed}"
        parent = load(ROOT / f"{name}.pt", parents[name])
        for arm in ARMS:
            student = adapt(parent, x, bank[TARGET][1], samples[seed], arm)
            path = out / f"{arm}-{seed}.pt"
            torch.save(student.state_dict(), path)
            exports[path.stem] = file_sha256(path)
    export_hash = freeze(out / "exports.json", exports)
    budget()
    result = score(out, tracks, bank[TARGET], exports, previous)
    budget()
    result.update(
        plan_sha256=plan,
        exports_sha256=export_hash,
        cpu_s=cpu_seconds(),
        wall_s=time.monotonic() - start,
    )
    print(freeze(out / "summary.json", result), result["pairs"], result["cpu_s"])


def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("retention-anchor-r40"):
        raise ValueError("use a fresh runs/retention-anchor-r40* directory")
    out.mkdir(exist_ok=False)
    try:
        experiment(out, start)
    except Exception:
        freeze(out / "error.json", {"error": traceback.format_exc(), "cpu_s": cpu_seconds()})
        raise


if __name__ == "__main__":
    tyro.cli(run)
