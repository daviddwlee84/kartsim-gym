"""Verify that removing the route gap preserves the rest of the team channel."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import team_gap_control

    return team_gap_control


@pytest.mark.parametrize("retired", [True, False])
def test_only_gap_changes(study, retired):
    obs = {
        "active": np.array([True, True, not retired, True]),
        "peers": np.ones((4, 7, 8)),
        "mask": np.ones((4, 7), dtype=bool),
        "teammates": np.eye(4, 7, dtype=bool),
        "team_gauge": np.full(4, 0.25),
        "blue_slots": np.ones(4),
        "blue_locked": np.zeros(4),
    }
    info = {"route_m": [10, 20, 40, 80]}
    a, b = (study.radio(obs, info, (0, 2), m) for m in study.MODES)
    if not retired:
        assert a["peers"][:, 7, 0].tolist() == [1, -1]
    assert a["mask"][:, 7].tolist() == [not retired] * 2
    assert (b["peers"][:, 9, 0] == 0.25).all() and (b["peers"][:, 7, 0] == 0).all()
    a["peers"][:, 7, 0] = 0
    for k, v in a.items():
        np.testing.assert_array_equal(v, b[k])


def test_both_grids_need_points_and_retention(study):
    rows = [
        {
            "seed": s,
            "team": g,
            "mode": m,
            "scores": {
                "points": [16, 12] if m == "truth" else [14, 14],
                "outcome": ["finished"] * 4,
                "rescues": [0] * 4,
                "contacts": 1,
                "blue_uses": [2] * 4,
            },
        }
        for s, g, m in product(study.SEEDS, study.GRIDS, study.MODES)
    ]
    assert study.totals(rows)["pass"]
    rows[0]["scores"]["rescues"][0] = 1
    assert not study.totals(rows)["pass"]
    rows[0]["scores"]["rescues"][0] = 0
    rows[0]["scores"]["contacts"] += 1
    assert not study.totals(rows)["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.totals(rows[:-1])


def test_archive_if_present(study):
    root = study.RUNS / "team-gap-control-r43"
    if not (root / "summary.json").is_file():
        pytest.skip("requires private 2v2 race archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", report["plan_sha256"]).read_bytes())
    assert plan["pin"] == study.KARTSIM_COMMIT and report["cpu_s"] < plan["cpu_limit"]
    assert json.loads(json.dumps(study.totals(report["rows"]))) == {
        k: report[k] for k in ("grids", "pass")
    }
    for r in report["rows"]:
        data = json.loads(study.checked(root / r["file"], r["sha256"]).read_bytes())
        assert data["scores"] == r["scores"] and all(len(c) == 4 for c in data["commands"])
        scores = data["scores"]
        assert sum(scores["kart_impacts"]) == 2 * scores["contacts"]
        times = sorted((ms, i) for i, ms in enumerate(scores["finish_ms"]) if ms is not None)
        expected = [0, 0]
        for rank, (_, i) in enumerate(times):
            expected[int(i not in r["team"])] += (10, 8, 6, 4)[rank]
        assert expected == scores["points"]
        if r["mode"] == "truth":
            folder = study.RUNS / f"team-gauge-r4-{r['seed']}"
            src = json.loads(
                study.checked(
                    folder / "summary.json", plan["controls"][str(r["seed"])]
                ).read_bytes()
            )
            study.check_history(data["scores"], src["evaluation"]["radio"][r["team"][0]])
