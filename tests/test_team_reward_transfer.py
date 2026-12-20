"""Check the two-rival panel without pooling away a failed grid."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import team_reward_transfer

    return team_reward_transfer


def test_every_rival_and_grid_needed(study):
    rows = [
        {
            "seed": seed,
            "team": team,
            "arm": arm,
            "rival": rival,
            "scores": {
                "points": [16, 12] if arm == "points" else [14, 14],
                "contacts": 10,
                "outcome": ["finished"] * 4,
                "rescues": [0] * 4,
            },
        }
        for rival, seed, team, arm in product(study.RIVALS, study.SEEDS, study.GRIDS, study.ARMS)
    ]
    assert study.summarize(rows)["pass"]
    rows[-1]["scores"]["contacts"] += 1
    assert not study.summarize(rows)["pass"]
    with pytest.raises(ValueError, match="inventory"):
        study.summarize(rows[:-1])
    rows[-1]["team"] = rows[0]["team"]
    with pytest.raises(ValueError, match="start"):
        study.summarize(rows)


def test_control_checks_more_than_score(study):
    control = {
        "points": [14, 14],
        "finish_ms": [101, 102, 103, 104],
        "contacts": 5,
        "outcome": ["finished"] * 4,
        "winner": None,
        "first_team_slots": [0, 3],
    }
    study.check_control(control, control)
    with pytest.raises(ValueError, match="finish_ms"):
        study.check_control({**control, "finish_ms": [101, 102, 103, 105]}, control)


def test_private_archive(study):
    import json

    root = study.RUNS / "team-reward-transfer-r47"
    if not (root / "summary.json").exists():
        pytest.skip("requires local R47 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["pilot"] == study.PILOT and plan["reference"] == study.TRANSFER
    assert report["cpu_s"] < plan["cpu_limit"]
    old = study.read(study.RUNS / "team-transfer/summary.json", study.TRANSFER)
    controls = {
        (r["seed"], tuple(r["team"]), r["rival"]): r["normal"]
        for r in old["rows"]
        if r["partner"] == "shared"
    }
    for row in report["rows"]:
        data = study.read(root / row["file"], row["sha256"])
        scores = data["scores"]
        assert row["scores"] == scores
        assert all(len(c) == 4 for c in data["commands"])
        times = sorted((t, i) for i, t in enumerate(scores["finish_ms"]) if t is not None)
        points = [0, 0]
        for rank, (_, slot) in enumerate(times):
            points[int(slot not in row["team"])] += (10, 8, 6, 4)[rank]
        assert points == scores["points"]
        if row["arm"] == "points":
            study.check_control(scores, controls[row["seed"], tuple(row["team"]), row["rival"]])
    assert json.loads(json.dumps(study.summarize(report["rows"]))) == {
        k: report[k] for k in ("opponents", "pass")
    }
