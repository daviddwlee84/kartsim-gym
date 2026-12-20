"""Compare a four-decision context with duplicate current inputs at matched capacity."""

from __future__ import annotations

import copy
from collections import deque
from pathlib import Path

import anchor_transfer as transfer
import numpy as np
import torch
import tyro
from adapt_transfer import verify_rows
from adaptive_road_loss import check_blocks
from ground_loss import RUNS
from mirror_imitation import LIMIT, budget, decision, registration
from novel_roads import freeze
from pass_forks import checked
from recovery_rescues import build
from retention_anchor import digest
from road_vote import cpu_seconds
from source_width import LR, SEEDS, UPDATES
from target_only_fit import BATCH, WIDTH, check_pair
from teacher_disagreement import SOURCES

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import distillation_loss
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

LAG = 4
DIM = 2 * OBS_DIM
ARMS = ("duplicate", "history")
NAMES = tuple(f"{arm}-{seed}" for arm in ARMS for seed in SEEDS)


def trajectory(x, arm):
    if arm not in ARMS or x.ndim != 2 or not len(x) or x.shape[1] != OBS_DIM:
        raise ValueError("expected one nonempty trajectory")
    previous = x if arm == "duplicate" else x[(torch.arange(len(x)) - LAG).clamp_min(0)]
    return torch.cat((x, previous), dim=1)


class Context:
    """One instance per race. Never hold a view into simulator memory."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown history arm")
        self.arm = arm
        self.buffer = deque(maxlen=LAG)

    def __call__(self, obs):
        if obs.shape != (1, OBS_DIM):
            raise ValueError("expected a single live observation")
        previous = self.buffer[0] if self.arm == "history" and self.buffer else obs
        self.buffer.append(obs.copy())
        return np.concatenate((obs, previous), axis=1)


@torch.no_grad()
def initial_model(raw, seed):
    torch.manual_seed(seed)
    base = Policy(hidden=WIDTH)
    base.update_norm(raw)
    net = Policy(obs_dim=DIM, hidden=WIDTH)
    for target, original in ((net.actor, base.actor), (net.critic, base.critic)):
        state = original.state_dict()
        state["0.weight"] = torch.nn.functional.pad(state["0.weight"], (0, OBS_DIM))
        target.load_state_dict(state, strict=True)
    net.obs_mean.copy_(base.obs_mean.repeat(2))
    net.obs_var.copy_(base.obs_var.repeat(2))
    net.obs_count.copy_(base.obs_count)
    return net


def paired_fit(out, raw, data, labels, indices, seed):
    original = initial_model(raw, seed)
    with torch.no_grad():
        logits = [original.actor(original.norm(data[arm])) for arm in ARMS]
        if not torch.equal(*logits):
            raise ValueError("different initial predictions")
        initial = digest(logits[0])
    exports = {}
    for arm in ARMS:
        budget()
        net = copy.deepcopy(original)
        opt = torch.optim.Adam(net.actor.parameters(), lr=LR)
        for idx in indices:
            loss = distillation_loss(net.actor(net.norm(data[arm][idx])), labels[idx])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        check_pair(original, net)
        if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
            raise ValueError("nonfinite model")
        path = out / f"{arm}-{seed}.pt"
        torch.save({"arm": arm, "lag": LAG, "padding": "reset", "model": net.state_dict()}, path)
        exports[path.stem] = {
            "sha256": file_sha256(path),
            "draws": digest(indices),
            "initial_logits": initial,
            "actor_parameters": sum(p.numel() for p in net.actor.parameters()),
        }
    return exports


def load_student(path, sha, arm):
    state = torch.load(checked(path, sha), map_location="cpu", weights_only=True)
    if arm not in ARMS or (state["arm"], state["lag"], state["padding"]) != (arm, LAG, "reset"):
        raise ValueError("wrong history preprocessing")
    net = Policy(obs_dim=DIM, hidden=WIDTH)
    net.load_state_dict(state["model"], strict=True)
    return net.eval()


def driver(policy, arm):
    context = Context(arm)
    return lambda obs: policy(context(obs))


@torch.inference_mode()
def score(out, tracks, exports):
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = Workspace(source.upstream, RUNS / "fold-screen-a/workspace", source.node_bin)
    ws = build(out, tracks, roads=stock)
    rows = []
    for name in NAMES:
        arm = name.split("-")[0]
        model = load_student(out / f"{name}.pt", exports[name]["sha256"], arm)
        for track in tracks:
            budget()
            act = driver(model.as_policy(True), arm)
            row, _ = transfer.drive(out, ws, stock, name, act, track, len(rows))
            rows.append(row)
    verify_rows(out, rows, (out / transfer.LOG).read_bytes().splitlines(), NAMES, tracks, {})
    return rows


def results(rows, prior, sources, tracks, groups):
    paired = decision(rows, sources, tracks, groups, "history", control_arm="duplicate")
    histories = [r for r in rows if r["model"].startswith("history-")]
    baseline = decision(prior + histories, sources, tracks, groups, "history")
    passed = [s for s in SEEDS if paired["pairs"][s]["pass"] and baseline["pairs"][s]["pass"]]
    return {
        "vs_duplicate": paired,
        "vs_original": baseline,
        "passed_seeds": passed,
        "pass": passed == list(SEEDS),
    }


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("short-road-history"):
        raise ValueError("use a fresh short-road-history directory")
    bank, sources, tracks, groups, teachers, parents, indices, prior = registration()
    if tuple(bank) != SOURCES:
        raise ValueError("source order changed")
    lengths = [len(x) for x, _ in bank.values()]
    for idx in indices.values():
        check_blocks(idx, lengths)
    raw, labels = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    data = {a: torch.cat([trajectory(x, a) for x, _ in bank.values()]) for a in ARMS}
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r28": transfer.REPORT,
            "r29": transfer.ARCHIVE,
            "teachers": teachers,
            "controls": parents,
            "sources": sources,
            "development": tracks,
            "groups": groups,
            "seeds": SEEDS,
            "width": WIDTH,
            "dim": DIM,
            "lr": LR,
            "updates": UPDATES,
            "batch": BATCH,
            "lag": LAG,
            "padding": "reset",
            "normalization": "repeat current R28 statistics",
            "lengths": lengths,
            "arms": ARMS,
            "engine": "js",
            "reset": 999,
            "kart": 0,
            "cpu_limit": LIMIT,
            "draws": {s: digest(idx) for s, idx in indices.items()},
            "inputs": {a: digest(x) for a, x in data.items()},
            "labels": digest(labels),
            "gate": "Each seed must gain net strict development finishes and lose no strict source finishes against both Duplicate and R28.",
        },
    )
    exports = {}
    for seed in SEEDS:
        exports.update(paired_fit(out, raw, data, labels, indices[seed], seed))
    export_hash = freeze(out / "exports.json", exports)
    rows = score(out, {**sources, **tracks}, exports)
    result = results(rows, prior, sources, tracks, groups)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "exports_sha256": export_hash,
                "counters_sha256": file_sha256(out / transfer.LOG),
                "rows": rows,
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result["passed_seeds"],
    )


if __name__ == "__main__":
    tyro.cli(run)
