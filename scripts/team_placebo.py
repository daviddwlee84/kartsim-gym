"""Does the value in the team channel help, or just its presence?"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import tyro
from pack_ppo import PackPolicy
from team_learning import GRIDS, evaluate

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, PEER_DIM, PackEnv


class RadioControl:
    """Only modify the extra team row. Keep ordinary peers and all masks intact."""

    def __init__(self, policy, factor):
        self.policy = policy
        self.factor = factor

    def greedy(self, obs):
        peers = obs["peers"].copy()
        peers[:, -1, 0] *= self.factor
        return self.policy.greedy({**obs, "peers": peers})


def run(init: Path, studies: tuple[Path, ...], out: Path):
    """Test a preregistered set of frozen radio adapters against the same parent."""
    if not studies:
        raise ValueError("supply at least one study")
    torch.set_num_threads(1)
    base = ppo.load(init)[0].eval()
    rival = base.as_policy(True)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with PackEnv(racers=4) as env:
        for directory in studies:
            path = directory / "radio.pt"
            meta = json.loads((directory / "summary.json").read_text())
            if (
                meta["schema"] != "team-learning-v1"
                or meta["parent_sha256"] != file_sha256(init)
                or meta["pin"] != KARTSIM_COMMIT
                or meta["track"] != "village_R01"
                or meta["training"]["radio"]["adapter_sha256"] != file_sha256(path)
                or any(row["seed"] == meta["seed"] for row in rows)
            ):
                raise ValueError("incompatible or duplicate study")
            model = PackPolicy(base, (MAX_PEERS + 1, PEER_DIM)).eval()
            model.adapter.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            conditions = {}
            for label, value in (("real", 1), ("zero", 0), ("inverted", -1)):
                driver = RadioControl(model, value)
                conditions[label] = [evaluate(env, rival, driver, team, True) for team in GRIDS]
                if label == "real" and conditions[label] != meta["evaluation"]["radio"]:
                    raise RuntimeError("original radio results did not reproduce")
            rows.append(
                {"seed": meta["seed"], "sha256": file_sha256(path), "conditions": conditions}
            )
            print(
                meta["seed"],
                {k: [r["points"] for r in v] for k, v in conditions.items()},
                flush=True,
            )
    report = {
        "schema": "team-placebo-v1",
        "pin": KARTSIM_COMMIT,
        "parent_sha256": file_sha256(init),
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
