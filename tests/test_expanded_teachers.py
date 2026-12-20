"""Check the extra-road split and deterministic label admission."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import expanded_teachers

    return expanded_teachers


def test_excludes_entire_teacher_lineage(study):
    hashes = {t: f"h{i}" for i, t in enumerate(study.BASE + study.ADDED)}
    study.validate_split(hashes, hashes, {"dev": "different"})
    for invalid in ({"dev": "h14"}, {study.BASE[0]: "other"}):
        with pytest.raises(ValueError, match="lineage"):
            study.validate_split(hashes, hashes, invalid)
    with pytest.raises(ValueError, match="lineage"):
        study.validate_split(hashes, {k: v for k, v in hashes.items() if k != study.ADDED[-1]}, {})


def test_earliest_eligible_seed_not_fastest_or_first_row(study):
    rows = [
        {"track": t, "model": m, "outcome": "fell", "status": "evaluated", "rescues": 0}
        for t, m in product(study.ADDED, study.ACTORS)
    ]
    for i, seconds in enumerate([105, 110, 100, 102]):
        rows[i].update(outcome="finished", seconds=seconds, tape_sha256="tape", demo_sha256="demo")
    rows[0]["rescues"] = 1
    del rows[0]["demo_sha256"]
    result = study.selection(list(reversed(rows)))
    assert result["pass"] and result["selected"] == {
        study.ADDED[0]: "sixteen-152",
        study.ADDED[1]: "sixteen-151",
    }
    rows[3]["rescues"] = 1
    del rows[3]["demo_sha256"]
    assert not study.selection(rows)["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.selection(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        study.selection([*rows[:-1], rows[0]])


def test_local_extra_road_archive(study):
    import io

    from pace_grid import checked

    from kartsim_gym import actions
    from kartsim_gym.baselines.student import greedy

    folder = study.RUNS / "expanded-teachers-r50"
    if not (folder / "summary.json").exists():
        pytest.skip("requires local R50 teacher runs")
    report = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(checked(folder / "plan.json", report["plan_sha256"]))
    assert plan["pin"] == study.KARTSIM_COMMIT and report["cpu_s"] < plan["cpu_limit"]
    _, panel = study.archive(study.R29, plan["panel"])
    study.validate_split(plan["lineage"], panel["excluded"], panel["tracks"])
    result = study.selection(report["rows"])
    assert {k: report[k] for k in result} == result
    for row in report["rows"]:
        stem = "{track}-{model}".format(**row)
        if row["outcome"] != "finished":
            assert not (folder / f"{stem}.json").exists()
            continue
        tape = json.loads(checked(folder / f"{stem}.json", row["tape_sha256"]))
        assert len(tape) == row["decisions"]
        if row["rescues"]:
            assert not (folder / f"{stem}.npz").exists()
            continue
        with np.load(
            io.BytesIO(checked(folder / f"{stem}.npz", row["demo_sha256"])), allow_pickle=False
        ) as demo:
            assert demo["states"].shape == (len(tape), 82) and demo["logits"].shape == (
                len(tape),
                13,
            )
            assert np.isfinite(demo["states"]).all() and np.isfinite(demo["logits"]).all()
            assert (
                actions.encode(greedy(study.torch.from_numpy(demo["logits"])).numpy()).tolist()
                == tape
            )
