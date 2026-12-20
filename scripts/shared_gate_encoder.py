"""Compare shared and position-specific gate residuals at equal parameter count."""

from __future__ import annotations

import copy
import io
from pathlib import Path

import anchor_transfer as transfer
import torch
import tyro
from ground_loss import RUNS
from mirror_imitation import LIMIT, budget, decision, registration, score
from novel_roads import freeze
from pace_grid import checked
from retention_anchor import digest
from road_vote import cpu_seconds
from source_width import LR, SEEDS, UPDATES
from target_only_fit import BATCH, WIDTH
from torch import nn

from kartsim_gym import KARTSIM_COMMIT, observation
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import distillation_loss
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

ARMS = ("separate", "shared")
NAMES = tuple(f"{a}-{s}" for a in ARMS for s in SEEDS)
START = observation.index("gate0_forward")
END = START + len(observation.GATES)
GATES = 5
FIELDS = 5
PER_GATE = 4
UNITS = GATES * PER_GATE


class GateResidual(nn.Module):
    """Retain gate order and the skip path, changing only hidden-unit routing."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS or END - START != GATES * FIELDS:
            raise ValueError("invalid gate encoder")
        self.arm = arm
        self.hidden = nn.Linear(FIELDS, UNITS)
        self.output = nn.Linear(UNITS, FIELDS, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, x):
        if x.shape[-1] != OBS_DIM:
            raise ValueError("expected 82 normalized inputs")
        gates = x[..., START:END].unflatten(-1, (GATES, FIELDS))
        if self.arm == "shared":
            delta = self.output(torch.tanh(self.hidden(gates)))
        else:
            # Each contiguous group of four units serves only one gate.
            w = self.hidden.weight.view(GATES, PER_GATE, FIELDS)
            b = self.hidden.bias.view(GATES, PER_GATE)
            h = torch.tanh(torch.einsum("...gf,ghf->...gh", gates, w) + b)
            v = self.output.weight.view(FIELDS, GATES, PER_GATE)
            delta = torch.einsum("...gh,fgh->...gf", h, v)
        return torch.cat((x[..., :START], (gates + delta).flatten(-2), x[..., END:]), dim=-1)


def with_encoder(base, arm):
    net = copy.deepcopy(base)
    net.actor = nn.Sequential(GateResidual(arm), net.actor)
    return net


def pair(raw, seed):
    torch.manual_seed(seed)
    base = Policy(hidden=WIDTH)
    base.update_norm(raw)
    models = {a: with_encoder(base, a) for a in ARMS}
    models["shared"].load_state_dict(models["separate"].state_dict(), strict=True)
    with torch.no_grad():
        expected = base.actor(base.norm(raw))
        for model in models.values():
            if not torch.equal(model.actor(model.norm(raw)), expected):
                raise ValueError("initial gate correction must be zero")
            if sum(p.numel() for p in model.actor[0].parameters()) != 220:
                raise ValueError("unexpected gate capacity")
    return models, digest(expected)


def fit(out, raw, labels, indices, seed):
    models, initial = pair(raw, seed)
    exports = {}
    for arm, net in models.items():
        budget()
        optimizer = torch.optim.Adam(net.actor.parameters(), lr=LR)
        for idx in indices:
            loss = distillation_loss(net.actor(net.norm(raw[idx])), labels[idx])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite imitation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError("nonfinite export")
        name = f"{arm}-{seed}"
        path = out / f"{name}.pt"
        torch.save({"arm": arm, "columns": observation.GATES, "model": net.state_dict()}, path)
        exports[name] = {
            "sha256": file_sha256(path),
            "initial_logits": initial,
            "draws": digest(indices),
            "actor_parameters": sum(p.numel() for p in net.actor.parameters()),
        }
    return exports


def load_student(path, sha):
    saved = torch.load(io.BytesIO(checked(path, sha)), map_location="cpu", weights_only=True)
    arm = path.stem.split("-")[0]
    if saved["arm"] != arm or saved["columns"] != observation.GATES:
        raise ValueError("gate routing metadata mismatch")
    net = with_encoder(Policy(hidden=WIDTH), arm)
    net.load_state_dict(saved["model"], strict=True)
    return net.eval()


def results(rows, prior, sources, tracks, groups):
    report = decision(rows, sources, tracks, groups, "shared", control_arm="separate")
    report["vs_original"] = {
        a: decision(
            prior + [r for r in rows if r["model"].startswith(a + "-")], sources, tracks, groups, a
        )
        for a in ARMS
    }
    return report


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("shared-gate-encoder"):
        raise ValueError("use a fresh shared-gate-encoder directory")
    bank, sources, tracks, groups, teachers, parents, indices, prior = registration()
    raw, labels = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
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
            "arms": ARMS,
            "columns": observation.GATES,
            "units": UNITS,
            "per_gate": PER_GATE,
            "width": WIDTH,
            "batch": BATCH,
            "updates": UPDATES,
            "lr": LR,
            "reset": 999,
            "kart": 0,
            "draws": {s: digest(idx) for s, idx in indices.items()},
            "raw": digest(raw),
            "labels": digest(labels),
            "cpu_limit": LIMIT,
            "gate": "For each seed, more strict development gains than losses and no strict source loss against Separate. Original 82-input scores reported independently.",
        },
    )
    exports = {}
    for seed in SEEDS:
        exports.update(fit(out, raw, labels, indices[seed], seed))
    export_hash = freeze(out / "exports.json", exports)
    rows = score(
        out,
        {**sources, **tracks},
        {k: v["sha256"] for k, v in exports.items()},
        NAMES,
        loader=load_student,
    )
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
