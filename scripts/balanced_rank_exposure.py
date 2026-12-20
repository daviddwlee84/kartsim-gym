"""Extend R46 continuously and require real rank events on both training grids."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from independent_duels import PARENT
from novel_roads import freeze
from pass_feasibility import prepared_workspace
from road_vote import cpu_seconds
from team_learning import EPOCHS, GRIDS, LR, ROLLOUT, train
from team_reward_pilot import ARMS, ROUNDS, Events, matched
from team_reward_transfer import PILOT, evaluate_panel, inputs, read, summarize
from team_transfer import RIVALS, SEEDS, TRACK

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import TeamRaceEnv

EXTENDED = 2 * ROUNDS
LIMIT = 420
PREVIOUS = "3e98f7e10feb61ac3c69238bd20e39678634df724be60f54bbc2bd8749c97cea"


class Audit(Events):
    def __init__(self, baseline):
        super().__init__()
        self.baseline = baseline
        self.midpoint = False

    def __call__(self, team, cmd, obs, info, old, new, active):
        super().__call__(team, cmd, obs, info, old, new, active)
        if new != old:
            self.events[-1]["grid"] = GRIDS.index(team)

    def checkpoint(self, number, adapter):
        if number == ROUNDS:
            actual = adapter.state_dict()
            expected = self.baseline.state_dict()
            if (
                self.steps != ROUNDS * ROLLOUT
                or actual.keys() != expected.keys()
                or any(not torch.equal(actual[k], expected[k]) for k in expected)
            ):
                raise ValueError("R46 midpoint changed")
            self.midpoint = True

    def result(self):
        if not self.midpoint or self.steps != EXTENDED * ROLLOUT:
            raise ValueError("missing midpoint or incomplete training")
        return {
            "midpoint": True,
            "steps": self.steps,
            "events": self.events,
            "prefix": self.prefix.hexdigest(),
            "grids": self.grids,
        }


def blockers(training):
    if set(training) != set(map(str, SEEDS)):
        raise ValueError("missing seed")
    problems = []
    for seed, pair in training.items():
        a, b = (pair[k] for k in ARMS)
        for arm, log in pair.items():
            if (
                not log["midpoint"]
                or log["steps"] != EXTENDED * ROLLOUT
                or log["updates"] != EXTENDED * EPOCHS
            ):
                raise ValueError("unmatched training budget")
            if {e["grid"] for e in log["events"] if e["active"] > 0 and e["delta"] > 0} != {0, 1}:
                problems.append(f"{seed}-{arm}: missing rank exposure")
        if a["grids"] != b["grids"]:
            problems.append(f"{seed}: different reset sequence")
        elif a["events"] and b["events"]:
            matched(a, b)
    return problems


def same_seed(a, b, team):
    if b["points"][0] <= a["points"][0] or b["contacts"] > a["contacts"]:
        return False
    for own in (True, False):
        seats = [i for i in range(4) if (i in team) == own]
        for strict in (False, True):

            def count(record, seats=seats, strict=strict):
                return sum(
                    record["outcome"][i] == "finished" and (not strict or not record["rescues"][i])
                    for i in seats
                )

            if count(b) < count(a):
                return False
    return True


def decision(rows):
    compiled = summarize(rows)
    data = {(r["rival"], tuple(r["team"]), r["seed"], r["arm"]): r["scores"] for r in rows}
    for rival in RIVALS:
        for grid, cell in zip(GRIDS, compiled["opponents"][rival]["grids"], strict=True):
            cell["same_seed"] = [
                s
                for s in SEEDS
                if same_seed(data[rival, grid, s, "progress"], data[rival, grid, s, "points"], grid)
            ]
            cell["combined_pass"] = cell["pass"] and bool(cell["same_seed"])
    compiled["combined_pass"] = all(
        c["combined_pass"] for v in compiled["opponents"].values() for c in v["grids"]
    )
    return compiled


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("balanced-rank-exposure"):
        raise ValueError("use a fresh balanced-rank-exposure directory")
    ws = prepared_workspace()
    baselines, rivals, _ = inputs(ws)
    root = RUNS / "team-reward-pilot-r46"
    pilot = read(root / "summary.json", PILOT)
    short = read(root / "plan.json", pilot["plan_sha256"])
    earlier = read(RUNS / "team-reward-transfer-r47/summary.json", PREVIOUS)
    if (
        short["rounds"] != ROUNDS
        or short["lr"] != LR
        or short["epochs"] != EPOCHS
        or short["rollout"] != ROLLOUT
    ):
        raise ValueError("different short schedule")
    base = baselines[f"points-{SEEDS[0]}"].base
    opponent = base.as_policy(True)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "track_sha256": file_sha256(ws.track_file(TRACK)),
            "pilot": PILOT,
            "previous": PREVIOUS,
            "parent": PARENT,
            "seeds": SEEDS,
            "rivals": RIVALS,
            "grids": GRIDS,
            "arms": ARMS,
            "rounds": EXTENDED,
            "rollout": ROLLOUT,
            "lr": LR,
            "epochs": EPOCHS,
            "scale": short["scale"],
            "cpu_limit": LIMIT,
            "gate": "Verify all midpoint tensors and rank events on both grids in all six fits. Require the original R47 gate and at least one same-seed score gain without extra contacts or fewer finishes or strict finishes on either side in each cell.",
        },
    )
    training = {str(s): {} for s in SEEDS}
    models = {}
    with TeamRaceEnv(track=TRACK, shared_gauge=True, workspace=ws) as env:
        for seed, arm in product(SEEDS, ARMS):
            if cpu_seconds() >= LIMIT - 30:
                raise RuntimeError("CPU limit")
            name = f"{arm}-{seed}"
            audit = Audit(baselines[name].adapter)
            model, log = train(
                env,
                base,
                opponent,
                True,
                EXTENDED,
                short["scale"],
                seed,
                out / f"{name}.pt",
                rank_credit=arm == "points",
                observer=audit,
                after_round=audit.checkpoint,
            )
            models[name] = model.requires_grad_(False).eval()
            training[str(seed)][arm] = {
                **audit.result(),
                "active_samples": log["active_samples"],
                "updates": log["updates"],
                "sha256": log["adapter_sha256"],
            }
    trained = freeze(out / "training.json", training)
    reasons = blockers(training)
    if reasons:
        freeze(
            out / "blocked.json",
            {
                "plan_sha256": plan,
                "training_sha256": trained,
                "reasons": reasons,
                "cpu_s": cpu_seconds(),
            },
        )
        raise RuntimeError("training exposure blocked: " + str(reasons))
    rows = evaluate_panel(out, ws, models, rivals, limit=LIMIT)
    result = decision(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "training_sha256": trained,
                "rows": rows,
                "short": decision(earlier["rows"]),
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
