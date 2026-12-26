"""Read-only R112 regressions. No simulator, policy inference or new swaps."""

import hashlib
import json
import os
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

RUNS = Path(__file__).resolve().parents[1] / "runs"
NORMAL = RUNS / "rival-normal-lock-r112"
LIFT = RUNS / "rival-locked-lift-r112"
SCORER = "4ded8e82156445d3442e3ab62bb594870314397365c59726c754ffdf4c757b2a"
LOCK = "ee798e9e4a3e86012bc346d10595f2b4aab9700657330955258dd8e95570d9d3"
RECEIPT = "b2349828cfaa2e7ca6653e976691641a2e3a78b9ffc35239706c78205bcebe12"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def batch():
    if not NORMAL.exists() and not LIFT.exists():
        pytest.skip("local R112 archives required")
    assert digest(LIFT / "receipt.json") == RECEIPT
    receipt = json.loads((LIFT / "receipt.json").read_bytes())
    assert receipt["resets"] == 32 and receipt["combined_cpu"] == pytest.approx(39.52)
    for name, sha in receipt["files"].items():
        assert digest(LIFT / name) == sha
    assert digest(NORMAL / "receipt.json") == receipt["normal_receipt"]
    assert digest(NORMAL / "lock.json") == receipt["lock"] == LOCK
    lock = json.loads((NORMAL / "lock.json").read_bytes())
    assert digest(NORMAL / "NORMAL.json") == lock["normal_sha256"]
    return (
        json.loads((NORMAL / "NORMAL.json").read_bytes()),
        lock["indices"],
        json.loads((LIFT / "LIFT.json").read_bytes()),
        json.loads((LIFT / "score.json").read_bytes()),
    )


def test_indices_and_trigger_order(batch):
    normal, indices, lifts, score = batch
    assert [r["id"] for r in normal] == [
        f"{road}-{n}-{i}"
        for road in ("forest_R02", "desert_R02")
        for n in (3, 5, 8)
        for i in (0, n // 2, n - 1)
    ]
    for r, ix in zip(normal, indices, strict=True):
        assert all(r[k] == ix[k] for k in ("id", "status", "normal_sha"))
        assert digest(NORMAL / f"{r['id']}.npz") == r["normal_sha"]
        assert len(r["gap"]) == r["stop"] <= 96
        offsets = range(1, r["stop"])
        assert ix["near"] == next((k for k in offsets if abs(r["gap"][k]) <= 0.010), None)
        assert ix["far"] == next((k for k in offsets if abs(r["gap"][k]) >= 0.020), None)
    triggers = [ix["id"] for ix in indices if ix["status"] == "trigger"]
    assert len(triggers) == len(set(triggers)) == 14
    assert [r["id"] for r in lifts] == triggers == [c["id"] for c in score["cases"]]
    assert score["screens"] == 18 and score["resets"] == 32


def test_common_windows_and_overlap(batch):
    normal, indices, lifts, score = batch
    stops = {r["id"]: r["stop"] for r in normal}
    windows = {}
    for r in lifts:
        edits = r["edits"]
        assert bool(edits) == (sum(r["speed_delta"]) < 0)
        end = min(stops[r["id"]], r["stop"])
        if edits and edits[0] + 1 < end:
            windows[r["id"]] = range(edits[0] + 1, end)
        assert r["first_diff"] is None or r["first_diff"] > end
    assert sum(bool(r["edits"]) for r in lifts) == 13
    assert sum(len(r["edits"]) for r in lifts) == 178
    assert len(windows) == 7 and sum(map(len, windows.values())) == 177
    assert sum(r["first_diff"] is not None for r in lifts) == 10
    for key, locked, exposed, absent in (("near", 1, 1, 13), ("far", 9, 7, 5)):
        assert score["counts"][key] == {
            "locked": locked,
            "exposed": exposed,
            "unexposed": locked - exposed,
            "negative": exposed,
            "positive": 0,
            "ambiguous": 0,
        }
        assert sum(c[key] == "absent" for c in score["cases"]) == absent
        assert {r["id"] for r in lifts if key in r} == {
            ix["id"] for ix in indices if ix[key] in windows.get(ix["id"], ())
        }
    near = {c["id"] for c in score["cases"] if c["near"] == "negative"}
    far = {c["id"] for c in score["cases"] if c["far"] == "negative"}
    assert near == near & far == {"forest_R02-3-0"}
    assert near | far == set(windows)
    assert [sum(f"-{n}-" in item for item in near) for n in (3, 5, 8)] == [1, 0, 0]
    assert score["coverage"] is False and score["replication"] is False


def test_unexposed_and_absolute_indices(batch):
    _, indices, lifts, score = batch
    assert {c["id"] for c in score["cases"] if c["far"] == "unexposed"} == {
        "desert_R02-3-2",
        "desert_R02-5-0",
    }
    by_id = {r["id"]: r for r in lifts}
    assert by_id["desert_R02-3-2"]["edits"][0] == 2
    noop = by_id["desert_R02-5-0"]
    assert noop["edits"] == [] and noop["speed_delta"] == [0] * 15
    assert {x["far"] for x in indices if x["far"] is not None} == {1}
    assert indices[0]["near"] == 43
    sources = json.loads((LIFT / "sources.json").read_bytes())
    assert sources[0]["near"]["normal"]["step"] == 216
    assert sources[0]["far"]["normal"]["step"] == 174
    assert lifts[0]["first_diff"] is None
    for src, r in zip(sources, lifts, strict=True):
        assert src["id"] == r["id"]
        for key in ("near", "far"):
            if key in src:
                assert (key in r) == (not src[key]["reasons"])
            for anchor in r.get(key, {}).values():
                assert anchor["same"] == anchor["restore"] == anchor["factual"]
                assert anchor["masked_swap"] == anchor["masked"]
                assert all(anchor[q][12] > anchor[q][11] for q in ("factual", "swap"))


def test_zero_gap_argmax_and_exclusive_stop(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(RUNS.parent / "scripts"))
    import rival_normal_lock as study

    assert list(study.seats.choices(np.zeros(13)).values()) == [0] * 5
    frame = {"active": [True] * 3, "rescues": [0] * 3}
    ticks = [[], [], [], [[1, 2, True, False]]]
    assert study.stop_index(ticks, [frame] * 3, 0, 2) == 1
    assert study.stop_index(ticks[2:], [frame] * 2, 0, 2) == 0


@pytest.fixture(scope="module")
def v1():
    path = os.environ.get("R112_SCORER")
    if not path:
        pytest.skip("set R112_SCORER to the registered v1 exceed.py")
    assert digest(Path(path)) == SCORER
    return runpy.run_path(path)


def test_v1_boundaries(v1):
    rows = [
        {"id": item, "status": "miss", "normal_sha": "0" * 64, "gap": [], "stop": 0}
        for item in v1["IDS"]
    ]
    rows[0].update(status="trigger", gap=[0, 0.015, -0.010, 0, -0.020], stop=5)
    ix = v1["lock"](rows)[0]
    assert (ix["near"], ix["far"]) == (2, 4)
    with pytest.raises(ValueError, match="schedule"):
        v1["lock"](rows[::-1])


@pytest.mark.parametrize("gap", [0.0, 1e-5, -1e-5])
def test_v1_ambiguous_stays_in_denominator(v1, batch, gap):
    normal, _, lifts, _ = batch
    # Perturb a private in-memory copy only; never issue a swap query.
    rows = deepcopy(lifts)
    rows[0]["near"]["lift"]["swap"][11:] = [0, gap]
    result = v1["score"](normal, rows)
    counts = result["counts"]["near"]
    assert counts["locked"] == counts["exposed"] == counts["ambiguous"] == 1
    assert counts["negative"] == counts["positive"] == 0
    assert not result["coverage"]


@pytest.mark.parametrize("change", [{"stop": 43}, {"edits": [1]}, {"speed_delta": [0] * 15}])
def test_v1_exposure_is_strict(v1, batch, change):
    normal, _, lifts, _ = batch
    rows = deepcopy(lifts)
    rows[0].update(change)
    key = "near" if "stop" in change else "far"
    del rows[0][key]
    result = v1["score"](normal, rows)
    assert result["cases"][0][key] == "unexposed"
    assert result["counts"][key]["locked"] == (1 if key == "near" else 9)


def test_v1_coverage_requires_two_interpretable_starts_per_size(v1):
    # Synthetic score vectors only. Six negatives suffice for coverage, never replication.
    normal, lifts = [], []
    vector = [0.0] * 12 + [0.005]
    anchor = dict.fromkeys(
        (
            "factual",
            "swap",
            "same",
            "restore",
            "masked",
            "masked_swap",
            "zero_target",
            "zero_all",
            "solo",
        ),
        vector,
    )
    for i, item in enumerate(v1["IDS"]):
        selected = i < 9 and i % 3 < 2
        normal.append(
            {
                "id": item,
                "normal_sha": "a" * 64,
                "status": "trigger" if selected else "miss",
                "gap": [0, 0.005] if selected else [],
                "stop": 2 if selected else 0,
            }
        )
        if selected:
            lifts.append(
                {
                    "id": item,
                    "normal_sha": "a" * 64,
                    "lift_sha": "b" * 64,
                    "pair_ok": True,
                    "edits": [0],
                    "speed_delta": [-1] * 15,
                    "stop": 2,
                    "first_diff": None,
                    "near": {"normal": anchor, "lift": anchor},
                }
            )
    result = v1["score"](normal, lifts)
    assert result["coverage"] and not result["replication"]
    lifts[-1]["stop"] = 1
    result = v1["score"](normal, lifts)
    assert result["counts"]["near"]["locked"] == 6
    assert result["counts"]["near"]["negative"] == 5 and not result["coverage"]


def test_v1_exact_score_and_missing_pair(v1, batch):
    normal, indices, lifts, _ = batch
    assert v1["lock"](normal) == indices
    assert v1["canonical"](v1["score"](normal, lifts)) == (LIFT / "score.json").read_bytes()
    with pytest.raises(ValueError, match="missing/extra Lift"):
        v1["score"](normal, lifts[:-1])
