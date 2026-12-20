"""Check continuous PPO training exposure and paired team outcomes."""

import copy
import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import balanced_rank_exposure

    assert balanced_rank_exposure.torch is torch
    return balanced_rank_exposure


def test_midpoint_must_be_seen_and_exact(study):
    reference = study.torch.nn.Linear(2, 1)
    adapter = copy.deepcopy(reference)
    audit = study.Audit(reference)
    audit.steps = 4096
    audit.checkpoint(31, adapter)
    assert not audit.midpoint
    with pytest.raises(ValueError, match="midpoint"):
        audit.result()
    audit.checkpoint(32, adapter)
    assert audit.midpoint
    with study.torch.no_grad():
        adapter.bias.add_(1)
    with pytest.raises(ValueError, match="R46"):
        audit.checkpoint(32, adapter)


def test_rank_events_need_both_grids_not_just_a_reset(study):
    def log():
        return {
            "midpoint": True,
            "steps": 8192,
            "updates": 256,
            "prefix": "same",
            "grids": [[0, 2], [1, 3]],
            "events": [
                {"step": 3300, "delta": 6, "active": 2, "grid": 0},
                {"step": 7100, "delta": 8, "active": 2, "grid": 1},
            ],
        }

    training = {str(s): {a: log() for a in study.ARMS} for s in study.SEEDS}
    assert not study.blockers(training)
    trial = training["21"]["points"]
    trial["events"][-1]["grid"] = 0
    assert study.blockers(training) == ["21-points: missing rank exposure"]
    trial["events"][-1]["grid"] = 1
    trial["grids"].append([0, 2])
    assert study.blockers(training) == ["21: different reset sequence"]


def test_grid_gain_cannot_be_split_across_seeds(study):
    rows = [
        {
            "rival": r,
            "seed": s,
            "team": g,
            "arm": a,
            "scores": {
                "points": [14, 14],
                "contacts": 50,
                "outcome": ["finished"] * 4,
                "rescues": [0] * 4,
            },
        }
        for r, s, g, a in product(study.RIVALS, study.SEEDS, study.GRIDS, study.ARMS)
    ]
    for row in rows:
        if row["arm"] == "points":
            if row["seed"] == 11:
                row["scores"].update(points=[16, 12], contacts=51)
            elif row["seed"] == 21:
                row["scores"]["contacts"] = 48
    split = study.decision(rows)
    assert split["pass"] and not split["combined_pass"]
    for row in rows:
        if row["arm"] == "points" and row["seed"] == 11:
            row["scores"]["contacts"] = 50
    assert study.decision(rows)["combined_pass"]
    rows[1]["scores"]["rescues"][1] = 1
    assert not study.decision(rows)["combined_pass"]


def test_local_training_and_evaluation(study):
    folder = study.RUNS / "balanced-rank-exposure-r48"
    if not any((folder / name).is_file() for name in ("blocked.json", "summary.json")):
        pytest.skip("requires completed R48 training and either a blocker or an evaluation")
    training = json.loads((folder / "training.json").read_bytes())
    for s, a in product(study.SEEDS, study.ARMS):
        row = training[str(s)][a]
        assert study.file_sha256(folder / f"{a}-{s}.pt") == row["sha256"]
        assert row["midpoint"] and row["steps"] == 8192
    reasons = study.blockers(training)
    name = "blocked.json" if reasons else "summary.json"
    report = json.loads((folder / name).read_bytes())
    assert report["training_sha256"] == study.file_sha256(folder / "training.json")
    plan = study.read(folder / "plan.json", report["plan_sha256"])
    assert (plan["rounds"], plan["pilot"], plan["previous"]) == (64, study.PILOT, study.PREVIOUS)
    assert report["cpu_s"] < plan["cpu_limit"]
    if reasons:
        assert reasons == report["reasons"] and not (folder / "summary.json").exists()
        return
    for r in report["rows"]:
        data = study.read(folder / r["file"], r["sha256"])
        assert data["scores"] == r["scores"] and all(len(c) == 4 for c in data["commands"])
    previous = study.read(study.RUNS / "team-reward-transfer-r47/summary.json", study.PREVIOUS)
    assert json.loads(json.dumps(study.decision(previous["rows"]))) == report["short"]
    assert json.loads(json.dumps(study.decision(report["rows"]))) == {
        k: report[k] for k in ("opponents", "pass", "combined_pass")
    }
