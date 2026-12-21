"""Require a complete exchange grid and a unique win for real clock specificity."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import warning_clock_swap

    return warning_clock_swap


def test_all_assignments_and_ties(study):
    identity = [[i == j for j in range(4)] for i in range(4)]
    result = study.compare(identity)
    assert result["pass"] and result["histogram"] == {"4": 1, "2": 6, "1": 8, "0": 9}
    tied = study.compare([[i % 2 == 0] * 4 for i in range(4)])
    assert tied["original"] == 2 and tied["tied"] == 23 and not tied["pass"]
    assert study.compare(identity[::-1])["better"] > 0
    with pytest.raises(ValueError, match="grid"):
        study.compare(identity[:3])


def test_local_sources(study):
    if not (study.R83 / "summary.json").is_file():
        pytest.skip("requires R83")
    _, _, plan, _, original = study.inputs()
    assert plan["clocks"] == [150, 28, 38, 33]
    assert len(original) == 4 and len(plan["tracks"]) == 2


def test_local_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "warning-clock-swap-r84"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R84")
    d = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", d["plan_sha256"])
    _, _, spec, _, original = study.inputs()
    assert plan == json.loads(json.dumps(spec)) and d["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.LOG, d["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == 20 and len(d["rows"]) == 4
    for i, r in enumerate(d["rows"]):
        m, t = plan["pairs"][i]
        live = study.read(root / f"{m}-{t}-live.json", r["live"]["tape_sha256"])
        assert check_counter(json.loads(logs[i * 5]), 0, len(live)) == r["live"]["events"]
        for j, cut in enumerate(plan["clocks"]):
            run = r[f"clock{j}"]
            tape = study.read(root / f"{m}-{t}-clock{j}.json", run["tape_sha256"])
            assert (
                live[:cut] == tape[:cut]
                and check_counter(json.loads(logs[i * 5 + 1 + j]), 0, len(tape)) == run["events"]
            )
            edits = study.warning.search.approach.check_pulse(tape, run["proposals"], cut, "back")
            assert edits == run["changes"]
            assert d["matrix"][i][j] == (
                bool(edits)
                and len(tape) > cut + 16
                and not run["events"]
                and run["outcome"] == "finished"
            )
    counts = [
        sum(d["matrix"][i][j] for i, j in enumerate(p))
        for p in product(range(4), repeat=4)
        if len(set(p)) == 4
    ]
    assert (
        len(counts) == 24
        and counts[0] == d["original"]
        and d["pass"] == (counts[0] > max(counts[1:]))
    )
    assert all(d[k] == v for k, v in study.summarize(d["rows"], spec, original).items())
