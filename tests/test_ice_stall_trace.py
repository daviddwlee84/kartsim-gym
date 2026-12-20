"""Verify first-stall timing, cross-family agreement and the R71 pose archive."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ice_stall_trace

    return ice_stall_trace


def drivers(study):
    return {
        name: {
            "stall": {
                "step": 20,
                "lap": 1,
                "section": 4,
                "progress_m": 100.0,
                "xyz": [0, 0, 0],
                "heading_deg": 179,
                "rescues_through": 0,
                "wall_ids": [1, 3],
            }
        }
        for name in study.NAMES
    }


def test_family_pairs_and_geometry_are_separate(study):
    data = drivers(study)
    assert len(study.compare(data)["matched"]) == 27
    for n in study.NAMES[::3]:
        data[n]["stall"] = None
    data["student-282"]["stall"].update(heading_deg=-179, wall_ids=[8])
    result = study.compare(data)
    assert result["pass"] and len(result["matched"]) == 1
    assert result["matched"][0]["shared_walls"] == []
    data["student-282"]["stall"]["rescues_through"] = 1
    assert not study.compare(data)["pass"]
    del data["student-282"]
    with pytest.raises(ValueError, match="missing driver"):
        study.compare(data)


@pytest.mark.parametrize(
    "difference",
    [
        {"section": 5},
        {"lap": 2},
        {"xyz": [0, 2.01, 0]},
        {"heading_deg": 133},
        {"xyz": [20.01, 0, 0]},
        {"progress_m": 120.01},
    ],
)
def test_every_pair_must_be_compatible(study, difference):
    data = drivers(study)
    for n in study.NAMES[::3]:
        data[n]["stall"] = None
    data["student-282"]["stall"].update(difference)
    assert not study.compare(data)["pass"]


def test_first_stall_window_and_rollback(study):
    walls = np.asarray([[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
    samples = [
        {
            "step": i,
            "progress_m": p,
            "ms": 32 * i,
            "wall": i == 3,
            "rescues": int(i >= 33),
            "xyz": [0, 0, 0],
        }
        for i, p in enumerate([0, 20, 22, *([20] * 30), 17])
    ]
    assert study.describe(samples[:-1], walls)["stall"] is None
    result = study.describe(samples, walls)
    assert result["stall"]["step"] == 1 and result["stall"]["confirmed_step"] == 33
    assert result["stall"]["rescues_through"] == 1 and result["rescues"] == [33]
    assert (
        result["first_wall"] == 3
        and result["rollback_m"] == 5
        and result["stall"]["wall_ids"] == [0]
    )


def test_local_inputs(study):
    if not (study.RUNS / "shared-dnf-clusters-r70/summary.json").is_file():
        pytest.skip("requires R70 and the verified private actors")
    _, _, _, actors, expected, plan = study.inputs()
    assert set(actors) == set(expected) == set(study.NAMES)
    assert len(set(plan["models"].values())) == 9 and plan["r70"] == study.R70


def test_local_archive(study):
    root = study.RUNS / "ice-stall-trace-r71"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R71 replay")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    _, _, walls, _, expected, original = study.inputs()
    assert plan == original and report["cpu_s"] < plan["cpu_limit"]
    stalls = {}
    for name, ref in expected.items():
        driver = report["drivers"][name]
        samples = study.read(root / f"{name}.json", driver["samples_sha256"])
        assert len(samples) == ref["decisions"] + 1
        assert samples[-1]["progress_m"] == ref["progress_m"]
        assert [p["step"] for p in samples] == list(range(len(samples)))
        assert {
            **study.describe(samples, walls),
            "samples_sha256": driver["samples_sha256"],
        } == driver
        point = driver["stall"]
        if point is not None and point["rescues_through"] == 0:
            stalls[name] = point
    groups = []
    for names in combinations(stalls, 6):
        if Counter(n.split("-")[0] for n in names) != Counter(
            dict.fromkeys(study.clusters.shift.FAMILIES, 2)
        ):
            continue
        if all(study.trace.compatible(stalls[a], stalls[b]) for a, b in combinations(names, 2)):
            groups.append(tuple(sorted(names)))
    assert sorted(groups) == sorted(tuple(sorted(r["drivers"])) for r in report["matched"])
    assert report["pass"] == bool(groups)
