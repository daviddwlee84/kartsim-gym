"""Check fixed-clock scoring, neighboring cuts and R74 control identity."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ice_approach_timing

    return ice_approach_timing


def test_fixed_clock_not_intervention_or_branch_crossing(study):
    progress = [0.0, 130.0, 140.0, 150.0, *([200.0] * 96), *([224.0] * 20)]
    assert study.cuts_for(progress, 2) == {"live": 2, "back": 2, "early": 1, "late": 3}
    # Offset 97 on Live is step 99. A branch-relative clock would incorrectly pass Late.
    measure = study.approach.measure
    assert measure(progress, [], 3, start_m=150)["clear"]
    assert not measure(progress, [], 3, start_m=150, clock=2)["clear"]
    progress[99] = 224.0
    progress[2:4] = [132.0, 133.0]
    assert measure(progress, [], 1, start_m=130, clock=2)["clear"]
    assert not measure(progress, [227], 1, start_m=130, clock=2)["clear"]
    assert measure(progress, [228], 1, start_m=130, clock=2)["clear"]
    assert measure(progress[:114], [], 1, start_m=130, clock=2)["short"]
    with pytest.raises(ValueError, match="clock"):
        measure(progress, [], 1, start_m=130, clock=-1)


def test_cuts_require_order_and_complete_control(study):
    with pytest.raises(ValueError, match="crossings"):
        study.cuts_for([0, 151, *([190] * 120)], 1)
    with pytest.raises(ValueError, match="crossings"):
        study.cuts_for([0, 130, 140, 150], 2)
    with pytest.raises(ValueError, match="incomplete"):
        study.cuts_for([0, 130, 140, 150, 160], 2)


def test_both_neighbors_must_retain_target_and_cover_families(study):
    rows = [
        {
            "model": name,
            "arm": arm,
            "cut": 5,
            "clock": 5,
            "prefix": name,
            "prefixes": dict.fromkeys(study.NEIGHBORS, name),
            "short": False,
            "rescues_through": 0,
            "outcome": "noProgress",
            "events": [],
            "clear": arm != "live",
            "changes": [5] if arm != "live" else [],
        }
        for name, arm in product(study.ice.NAMES, study.DISTANCES)
    ]
    assert study.summarize(rows)["pass"]
    by_key = {(r["model"], r["arm"]): r for r in rows}
    target = by_key[study.TARGET, "early"]
    target["clear"] = False
    assert not study.summarize(rows)["pass"]
    target["clear"] = True
    for name in ("student-281", "student-282"):
        by_key[name, "late"]["changes"] = []
    result = study.summarize(rows)
    assert result["scores"]["early"]["pass"] and not result["pass"]
    by_key["student-281", "late"]["changes"] = [5]
    by_key["student-282", "live"]["clear"] = True
    by_key["student-282", "late"]["clear"] = False
    assert not study.summarize(rows)["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1])
    target["clock"] = 4
    with pytest.raises(ValueError, match="clock"):
        study.summarize(rows)


def test_r74_controls(study):
    if not (study.R74 / "summary.json").is_file():
        pytest.skip("requires local R74 archives")
    _, _, plan, refs, cuts = study.inputs()
    assert len(refs) == 18 and len(cuts) == 9
    for name, c in cuts.items():
        assert c["early"] < c["live"] == c["back"] == plan["cuts"][name] < c["late"]
    assert refs[study.TARGET, "back"]["clear"]


def test_local_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "ice-approach-timing-r75"
    if not (root / "summary.json").is_file():
        pytest.skip("requires completed R75 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    _, _, old, refs, cuts = study.inputs()
    assert plan["r74"] == study.REPORT and plan["cuts"] == cuts and plan["models"] == old["models"]
    assert plan["clock"] == "live-140" and report["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == len(report["rows"]) == 36
    rows = {}
    controls = {}
    for row, line, (name, arm) in zip(
        report["rows"], logs, product(study.ice.NAMES, study.DISTANCES), strict=True
    ):
        cut = cuts[name][arm]
        clock = old["cuts"][name]
        assert (row["model"], row["arm"], row["cut"], row["clock"]) == (name, arm, cut, clock)
        if arm in ("live", "back"):
            assert {k: v for k, v in row.items() if k not in ("clock", "prefixes")} == refs[
                name, arm
            ]
        tape = study.read(root / f"{name}-{study.ice.TRACK}-{arm}.json", row["tape_sha256"])
        progress = study.read(root / f"{name}-{arm}-progress.json", row["progress_sha256"])
        events = check_counter(json.loads(line), 0, len(tape))
        assert events == row["events"] and len(progress) == len(tape) + 1 == row["decisions"] + 1
        if arm == "live":
            controls[name] = (tape, progress)
        else:
            base, p = controls[name]
            assert max(p[:cut]) < study.DISTANCES[arm] <= p[cut]
            assert base[:cut] == tape[:cut] and p[: cut + 1] == progress[: cut + 1]
            assert row["prefix"] == rows[name, "live"]["prefixes"][arm]
            before = study.approach.actions.decode_many(row["proposals"])
            after = study.approach.actions.decode_many(tape[cut : cut + 16])
            np.testing.assert_array_equal(before[:, [0, 2, 3, 4]], after[:, [0, 2, 3, 4]])
            assert np.all(after[:, 1] == 2)
            assert row["changes"] == (np.flatnonzero(before[:, 1] != 2) + cut).tolist()
            if not row["changes"]:
                assert tape == base
        window = progress[clock + 97 : clock + 113]
        assert row["short"] == (len(window) < 16)
        assert row["clear"] == (
            len(window) == 16
            and min(window) >= 224
            and not any(t < 2 * (clock + 112) for t in events)
        )
        rows[name, arm] = row
    for arm in study.NEIGHBORS:
        gains = [
            n
            for n in cuts
            if rows[n, arm]["changes"] and rows[n, arm]["clear"] and not rows[n, "live"]["clear"]
        ]
        losses = [n for n in cuts if rows[n, "live"]["clear"] and not rows[n, arm]["clear"]]
        counts = Counter(n.partition("-")[0] for n in gains)
        score = report["scores"][arm]
        assert score["retained"] == ("eight-151" in gains)
        assert score["pass"] == (
            score["retained"]
            and not losses
            and all(counts[f] >= 2 for f in ("eight", "sixteen", "student"))
        )
    assert report["pass"] == all(x["pass"] for x in report["scores"].values())
