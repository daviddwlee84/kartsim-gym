"""Compare target-only imitation with the original mixed R28 students on one source."""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import torch
import tyro
from fresh_score import panel
from gap_fit import measure
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from source_distill import counts
from source_width import LR, PER_ROAD, SEEDS, UPDATES, draws, fit
from teacher_disagreement import BANK, GAP_REPORT, SOURCES, TARGET, sources

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256

REFERENCE = "3736a4f0be619216d50385b9f42e92301db00aeede281858eef6bf3845bb135c"
WIDTH = 256
BATCH = PER_ROAD * len(SOURCES)
LIMIT = 150


def reference(root, tracks, weights):
    report = json.loads(checked(root / "summary.json", REFERENCE))
    plan = json.loads(checked(root / "plan.json", report["plan_sha256"]))
    expected = {
        "pin": KARTSIM_COMMIT,
        "tracks": tracks,
        "sources": [BANK, GAP_REPORT],
        "weights": weights,
        "parent": None,
        "seeds": list(SEEDS),
        "widths": [WIDTH, 512],
        "lr": LR,
        "per_road": PER_ROAD,
        "updates": UPDATES,
        "kart": 0,
        "reset": evaluate.EVAL_SEED,
    }
    if any(plan[k] != v for k, v in expected.items()) or tuple(plan["tracks"]) != SOURCES:
        raise ValueError("incompatible R28 controls")
    return report


def target_draws(lengths, seed, mixed_digest):
    if len(lengths) != 6 or SOURCES[-1] != TARGET:
        raise ValueError("expected target last in six-source bank")
    indices = draws(lengths, seed)
    if hashlib.sha256(indices.numpy().tobytes()).hexdigest() != mixed_digest:
        raise ValueError("different mixed draws")
    # Keep the original target block; replace only the other five blocks.
    indices[:, :-PER_ROAD] = torch.randint(
        sum(lengths[:-1]),
        sum(lengths),
        (UPDATES, BATCH - PER_ROAD),
        generator=torch.Generator().manual_seed(29000 + seed),
    )
    return indices


def load(path, digest):
    net = Policy(hidden=WIDTH).eval()
    state = torch.load(io.BytesIO(checked(path, digest)), weights_only=True, map_location="cpu")
    net.load_state_dict(state, strict=True)
    return net


def check_pair(mixed, target):
    # R28 fit updates only the actor. The critic fingerprints the seeded initialization.
    other = target.state_dict()
    for key, value in mixed.state_dict().items():
        if not key.startswith("actor.") and not torch.equal(value, other[key]):
            raise ValueError(f"unmatched initialization or normalization: {key}")


def budget():
    if cpu_seconds() >= LIMIT - 15:
        raise RuntimeError("insufficient remaining CPU budget")


def drive(name, net, ws, roads, out, index):
    budget()
    race = evaluate.race(net.as_policy(True), ws, TARGET, EnvConfig(), engine="js")
    logs = (ws.client / "counts.jsonl").read_text().splitlines()
    if len(logs) != index + 1:
        raise ValueError("missing or duplicate counter record")
    rescues = len(check_counter(json.loads(logs[-1]), 0, race.decisions))
    row = {
        "model": name,
        "track": TARGET,
        "outcome": race.outcome,
        "seconds": race.seconds,
        "steps": race.decisions,
        "rescues": rescues,
    }
    if race.finished:
        budget()
        tape = out / f"{name}-{TARGET}.json"
        evaluate.save_actions(race, tape, track=TARGET, config=EnvConfig())
        stock = evaluate.replay(tape, roads)
        if (stock.actions, stock.seconds, stock.progress, stock.outcome) != (
            race.actions,
            race.seconds,
            race.progress,
            race.outcome,
        ):
            raise ValueError("stock replay mismatch")
        row["tape_sha256"] = file_sha256(tape)
    return row


def summarize(rows, models):
    names = [f"{arm}-{seed}" for seed in SEEDS for arm in ("w256", "target")]
    scores = counts(rows, names, (TARGET,))
    pairs = {}
    for seed in SEEDS:
        a, b = f"w256-{seed}", f"target-{seed}"
        kl = [models[name]["fit"]["kl"] for name in (a, b)]
        strict = [TARGET in scores[name]["strict"] for name in (a, b)]
        pairs[seed] = {"kl": kl, "strict": strict, "pass": strict == [False, True]}
    return {"pairs": pairs, "pass": all(pair["pass"] for pair in pairs.values())}


@torch.inference_mode()
def score(out, root, report, exports, demo, ws, roads):
    rows, models = [], {}
    x, y = demo
    for seed in SEEDS:
        a, b = f"w256-{seed}", f"target-{seed}"
        control = report["models"][a]
        mixed = load(root / f"{a}.pt", control["sha256"])
        target = load(out / f"{b}.pt", exports[b]["sha256"])
        check_pair(mixed, target)
        for name, net, rec in ((a, mixed, control), (b, target, exports[b])):
            fit_stats = measure(net.actor(net.norm(x)), y)
            row = drive(name, net, ws, roads, out, len(rows))
            if name == a and (fit_stats != control["fit"][TARGET] or row not in report["rows"]):
                raise ValueError("R28 target fit or race mismatch")
            models[name] = {"sha256": rec["sha256"], "draws": rec["draws"], "fit": fit_stats}
            rows.append(row)
    return {"models": models, "rows": rows, **summarize(rows, models)}


def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("target-only-fit"):
        raise ValueError("use a fresh runs/target-only-fit* directory")
    root = RUNS / "source-width-r28"
    bank, _, weights = sources()
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if tuple(bank) != SOURCES or set(bank) & groups.keys() or TARGET != "village_R03":
        raise ValueError("unexpected source split")
    tracks = {t: hashes[t] for t in SOURCES}
    report = reference(root, tracks, weights)
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "reference": REFERENCE,
            "tracks": tracks,
            "sources": [BANK, GAP_REPORT],
            "weights": weights,
            "target": TARGET,
            "normalization": SOURCES,
            "seeds": SEEDS,
            "width": WIDTH,
            "lr": LR,
            "updates": UPDATES,
            "batch": BATCH,
            "target_draws": [UPDATES * PER_ROAD, UPDATES * BATCH],
            "replacement_seed_offset": 29000,
            "kart": 0,
            "reset": evaluate.EVAL_SEED,
            "cpu_limit": LIMIT,
            "gate": "strict target gain over reproduced mixed control for every seed; KL descriptive only",
        },
    )
    x, y = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    lengths = [len(states) for states, _ in bank.values()]
    exports = {}
    for seed in SEEDS:
        budget()
        name = f"target-{seed}"
        indices = target_draws(lengths, seed, report["models"][f"w256-{seed}"]["draws"])
        exports[name] = fit(x, y, indices, seed, WIDTH, out / f"{name}.pt")
    export_hash = freeze(out / "exports.json", exports)
    ws = build(out, {TARGET: tracks[TARGET]}, roads=roads)
    result = score(out, root, report, exports, bank[TARGET], ws, roads)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    result.update(
        plan_sha256=digest,
        exports_sha256=export_hash,
        cpu_s=cpu_seconds(),
        wall_s=time.monotonic() - start,
    )
    print(freeze(out / "summary.json", result), result["pairs"], result["cpu_s"])


if __name__ == "__main__":
    tyro.cli(run)
