"""Compare redundant and relative gate features while retaining all 82 inputs."""

from __future__ import annotations

import io
from pathlib import Path

import anchor_transfer as transfer
import numpy as np
import torch
import tyro
from adapt_transfer import verify_rows
from gate_turns import CHANGED, EPS, relative_normals
from ground_loss import RUNS
from mirror_imitation import LIMIT, budget, decision, registration
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build
from retention_anchor import digest
from road_vote import cpu_seconds
from source_width import LR, SEEDS, UPDATES
from target_only_fit import BATCH, WIDTH

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import distillation_loss
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

ARMS = ("duplicate", "adjacent")
NAMES = tuple(f"{arm}-{seed}" for arm in ARMS for seed in SEEDS)
DIM = OBS_DIM + len(CHANGED)


def augment(raw, arm):
    x = np.asarray(raw)
    if arm not in ARMS or x.ndim < 1 or x.shape[-1] != OBS_DIM:
        raise ValueError("invalid gate appendix or input width")
    if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
        raise ValueError("expected finite floating-point observations")
    directions = relative_normals(x) if arm == "adjacent" else x
    return np.concatenate((x, directions[..., CHANGED]), axis=-1)


@torch.no_grad()
def initialize(original, features):
    """Pad the same actor and critic, fitting only the eight new statistics separately."""
    net = Policy(obs_dim=DIM, hidden=WIDTH)
    net.update_norm(features)
    for target, source in ((net.actor, original.actor), (net.critic, original.critic)):
        state = source.state_dict()
        state["0.weight"] = torch.nn.functional.pad(state["0.weight"], (0, DIM - OBS_DIM))
        target.load_state_dict(state, strict=True)
    net.obs_mean[:OBS_DIM].copy_(original.obs_mean)
    net.obs_var[:OBS_DIM].copy_(original.obs_var)
    if not torch.equal(net.obs_count, original.obs_count):
        raise ValueError("normalization counts differ")
    return net


def paired_fit(out, raw, features, labels, indices, seed):
    torch.manual_seed(seed)
    original = Policy(hidden=WIDTH)
    original.update_norm(raw)
    models = {arm: initialize(original, features[arm]) for arm in ARMS}
    with torch.no_grad():
        initial = [net.actor(net.norm(features[arm])) for arm, net in models.items()]
        if not torch.equal(*initial):
            raise ValueError("unequal initial predictions")
        initial_hash = digest(initial[0])
    exports = {}
    for arm, net in models.items():
        budget()
        optimizer = torch.optim.Adam(net.actor.parameters(), lr=LR)
        for idx in indices:
            logits = net.actor(net.norm(features[arm][idx]))
            loss = distillation_loss(logits, labels[idx])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite imitation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError("nonfinite student")
        name = f"{arm}-{seed}"
        path = out / f"{name}.pt"
        torch.save(
            {"arm": arm, "columns": CHANGED, "epsilon": EPS, "model": net.state_dict()}, path
        )
        exports[name] = {
            "sha256": file_sha256(path),
            "initial_logits": initial_hash,
            "draws": digest(indices),
            "actor_parameters": sum(p.numel() for p in net.actor.parameters()),
        }
    return exports


def load_student(path, sha, arm):
    state = torch.load(io.BytesIO(checked(path, sha)), map_location="cpu", weights_only=True)
    if (
        arm not in ARMS
        or state["arm"] != arm
        or state["columns"] != CHANGED
        or state["epsilon"] != EPS
    ):
        raise ValueError("wrong gate preprocessing")
    net = Policy(obs_dim=DIM, hidden=WIDTH)
    net.load_state_dict(state["model"], strict=True)
    return net.eval()


@torch.inference_mode()
def score(out, tracks, exports):
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = Workspace(source.upstream, RUNS / "fold-screen-a/workspace", source.node_bin)
    ws = build(out, tracks, roads=stock)
    rows = []
    for name in NAMES:
        arm = name.split("-")[0]
        policy = load_student(out / f"{name}.pt", exports[name]["sha256"], arm).as_policy(True)

        def act(obs, policy=policy, arm=arm):
            return policy(augment(obs, arm))

        for track in tracks:
            budget()
            row, _ = transfer.drive(out, ws, stock, name, act, track, len(rows))
            rows.append(row)
    verify_rows(out, rows, (out / transfer.LOG).read_bytes().splitlines(), NAMES, tracks, {})
    return rows


def results(rows, prior, sources, tracks, groups):
    paired = decision(rows, sources, tracks, groups, "adjacent", control_arm="duplicate")
    adjacent = [r for r in rows if r["model"].startswith("adjacent-")]
    paired["vs_original"] = decision(prior + adjacent, sources, tracks, groups, "adjacent")
    return paired


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("gate-appendix"):
        raise ValueError("use a fresh gate-appendix directory")
    bank, sources, tracks, groups, teachers, parents, indices, prior = registration()
    raw, labels = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    features = {a: torch.from_numpy(augment(raw.numpy(), a)) for a in ARMS}
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "sources": sources,
            "development": tracks,
            "groups": groups,
            "teachers": teachers,
            "controls": parents,
            "r28": transfer.REPORT,
            "r29": transfer.ARCHIVE,
            "seeds": SEEDS,
            "arms": ARMS,
            "columns": CHANGED,
            "epsilon": EPS,
            "dim": DIM,
            "width": WIDTH,
            "batch": BATCH,
            "updates": UPDATES,
            "lr": LR,
            "reset": 999,
            "kart": 0,
            "draws": {s: digest(idx) for s, idx in indices.items()},
            "labels": digest(labels),
            "inputs": {a: digest(x) for a, x in features.items()},
            "cpu_limit": LIMIT,
            "gate": "Each seed needs more strict development gains than losses and no strict source loss against the duplicate 90-input control. Compare the original 82-input policy separately.",
        },
    )
    exports = {}
    for seed in SEEDS:
        exports.update(paired_fit(out, raw, features, labels, indices[seed], seed))
    export_hash = freeze(out / "exports.json", exports)
    rows = score(out, {**sources, **tracks}, exports)
    report = results(rows, prior, sources, tracks, groups)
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
                **report,
                "cpu_s": cpu_seconds(),
            },
        ),
        report["passed_seeds"],
    )


if __name__ == "__main__":
    tyro.cli(run)
