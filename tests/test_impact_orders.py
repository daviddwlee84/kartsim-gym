"""Check lineup balance and the first eligible live hit in both new orders."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import impact_orders

    return impact_orders


def test_new_grids_are_distinct_and_balanced(study):
    from pack_mixed_grid import FOCAL, schedule

    all_grids = set(schedule())
    for s in study.STRIDES:
        orders = study.grids(s)
        assert all(g[i] == FOCAL for i, g in enumerate(orders))
        for seats in zip(*orders, strict=True):
            assert set(seats) == set(study.ROSTER)
        all_grids.update(orders)
    assert len(all_grids) == 24
    with pytest.raises(ValueError, match="order"):
        study.grids(2)


def test_private_orders(study):
    original_root = study.RUNS / "impact-orders-r44"
    root = study.RUNS / "impact-orders-r44-resumed"
    if not root.exists():
        root = original_root
    if not (root / "summary.json").exists():
        pytest.skip("requires R44 live traffic")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]).read_bytes())
    cuts = json.loads(study.checked(root / "cuts.json", result["cuts_sha256"]).read_bytes())
    assert plan["grid"] == study.GRID_PLAN and plan["hold"] == 8 and plan["horizon"] == 96
    assert result["cpu_s"] < plan["cpu_limit"]
    if root != original_root:
        assert result["resumed_cuts"] == result["cuts_sha256"]
        study.checked(original_root / "plan.json", result["plan_sha256"])
        study.checked(original_root / "cuts.json", result["cuts_sha256"])
    for s in ("3", "5"):
        assert plan["orders"][s] == [list(g) for g in study.grids(int(s))]
        assert study.summarize(result["rows"][s]) == result["scores"][s]
        for slot, (cut, r) in enumerate(zip(cuts[s], result["rows"][s], strict=True)):
            path = root / s / f"{slot}-visible.json"
            data = json.loads(study.checked(path, cut["sha256"]).read_bytes())
            assert study.classify(data, plan["orders"][s][slot]) == cut["drivers"]
            assert {
                **study.select(data["frames"], slot),
                "sha256": cut["sha256"],
                "drivers": cut["drivers"],
            } == cut
            if cut["status"] != "ready":
                assert r == cut
                continue
            n = cut["cut"]
            original = data["commands"]
            assert r["tape"][:n] == original[:n]
            assert all(c[slot] == original[n - 1][slot] for c in r["tape"][n : n + 8])
            for i, c in enumerate(r["tape"]):
                assert c[:slot] + c[slot + 1 :] == original[i][:slot] + original[i][slot + 1 :]
    assert result["pass"] == all(x["pass"] for x in result["scores"].values())
