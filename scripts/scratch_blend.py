"""One equal-logit driver over three independent eight-road actors; no routing."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import tyro
from fold_drive import metrics
from fresh_score import audit, panel
from novel_roads import drive, freeze
from pace_grid import SCORES
from scratch_recovery import ACTORS

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256


def combine(models):
    if len(models) != 3:
        raise ValueError("need three actors")

    @torch.inference_mode()
    def act(obs):
        x = torch.as_tensor(obs, dtype=torch.float32)
        scores = torch.stack([m.actor(m.norm(x)) for m in models]).mean(0)
        return torch.stack(
            [head.argmax(-1) for head in scores.split(actions.HEADS, -1)], -1
        ).numpy()

    return act


def run(screened: Path, baseline: Path, out: Path, root: Path = Path("runs")):
    torch.set_num_threads(1)
    ws, groups, roads, hashes = panel(screened, baseline)
    models = {}
    for schedule, (prefix, _) in SCORES.items():
        folder = root / f"{prefix}-a/out/study"
        digest = audit(folder, hashes, schedule)["eight"]["actor_sha256"]
        seed = next(k for k, v in ACTORS.items() if v == digest)
        net = Policy()
        net.load_state_dict(
            torch.load(folder / "eight/actor.pt", weights_only=True, map_location="cpu")
        )
        if not all(torch.isfinite(value).all() for value in net.state_dict().values()):
            raise ValueError("nonfinite weight")
        models[seed] = net.eval()
    ref = root / "r14-paired-score"
    if file_sha256(ref / "summary.json") != SCORES["paired"][1]:
        raise ValueError("unexpected reference")
    original = json.loads((ref / "summary.json").read_text())
    if file_sha256(ref / "rows.json") != original["rows_sha256"]:
        raise ValueError("unexpected reference rows")
    rows = [
        {**r, "model": "parent"}
        for r in json.loads((ref / "rows.json").read_text())
        if r["model"] == "candidate"
    ]
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "weights": ACTORS,
            "reference_seed": 143,
            "aggregation": "equal raw logits",
            "gate": "more finishes without lower weakest fold",
        },
    )
    candidate = combine([models[s] for s in sorted(ACTORS)])
    new = drive(ws, roads, {"candidate": candidate}, out)
    summary = metrics(rows + new, groups)
    freeze(out / "summary.json", {"metrics": summary, "rows": new})
    print(summary)


if __name__ == "__main__":
    tyro.cli(run)
