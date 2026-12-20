"""Reject missing rank exposure and score gains bought by lost finishes."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import team_reward_pilot

    return team_reward_pilot


def test_rank_exposure_must_match_before_divergence(pilot):
    a = {"prefix": "a", "grids": [[0, 2]], "events": [{"step": 3000, "delta": 8, "active": 2}]}
    assert pilot.matched(
        a, {**a, "events": [*a["events"], {"step": 3001, "delta": 6, "active": 1}]}
    )
    assert not pilot.matched(a, {**a, "events": []})
    for diff in (
        {"prefix": "b"},
        {"grids": [[1, 3]]},
        {"events": [{"step": 3001, "delta": 8, "active": 2}]},
    ):
        with pytest.raises(ValueError, match="mismatch"):
            pilot.matched(a, {**a, **diff})


@pytest.mark.parametrize("delta,active", [(0, 2), (-1, 1), (10, 0)])
def test_rank_delta_needs_an_active_recipient(pilot, delta, active):
    row = {"events": [{"step": 3150, "delta": delta, "active": active}]}
    with pytest.raises(ValueError, match="invalid team rank credit"):
        pilot.matched(row, row)


def test_points_require_safe_finishes_in_both_grids(pilot):
    rows = [
        {
            "seed": s,
            "team": g,
            "arm": a,
            "scores": {
                "outcome": ["finished"] * 4,
                "rescues": [0] * 4,
                "points": [16, 12] if a == "points" else [14, 14],
                "contacts": 10,
            },
        }
        for s, g, a in product(pilot.SEEDS, pilot.GRIDS, pilot.ARMS)
    ]
    assert pilot.decision(rows)["pass"]
    rows[1]["scores"]["outcome"][1] = "timeout"
    assert not pilot.decision(rows)["pass"]
    rows[1]["scores"]["outcome"][1] = "finished"
    rows[1]["scores"]["rescues"][0] = 1
    assert not pilot.decision(rows)["pass"]
    rows[1]["scores"]["rescues"][0] = 0
    rows[1]["scores"]["contacts"] = 11
    assert not pilot.decision(rows)["pass"]
    with pytest.raises(ValueError, match="missing"):
        pilot.decision(rows[1:])


def test_archive_if_present(pilot):
    root = pilot.RUNS / "team-reward-pilot-r46"
    if not (root / "summary.json").exists():
        pytest.skip("requires R46 team training")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(pilot.checked(root / "plan.json", result["plan_sha256"]).read_bytes())
    assert plan["pin"] == pilot.KARTSIM_COMMIT and plan["reference"] == pilot.REFERENCE
    assert result["cpu_s"] < plan["cpu_limit"]
    training = json.loads(
        pilot.checked(root / "training.json", result["training_sha256"]).read_bytes()
    )
    for seed in pilot.SEEDS:
        pair = training[str(seed)]
        assert pilot.matched(pair["progress"], pair["points"]) and pair["matched"]
        for arm in pilot.ARMS:
            log = pair[arm]
            assert log["steps"] == 4096 and log["updates"] == 128
            assert any(e["delta"] > 0 and e["active"] > 0 for e in log["events"])
            pilot.checked(root / f"{arm}-{seed}.pt", log["sha256"])
    for row in result["rows"]:
        tape = json.loads(pilot.checked(root / row["file"], row["sha256"]).read_bytes())
        assert tape["scores"] == row["scores"]
        assert all(len(cmd) == 4 for cmd in tape["commands"])
    assert json.loads(json.dumps(pilot.decision(result["rows"]))) == {
        k: result[k] for k in ("grids", "pass")
    }
