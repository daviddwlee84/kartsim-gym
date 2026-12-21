"""Verify the fixed panel, original Right successes and individual clean starts."""

import json
from itertools import product
from pathlib import Path
from statistics import median

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import steering_retention

    return steering_retention


def sample(study):
    clean = [f"road{i}" for i in range(16)]
    rows = []
    for t, m in product([study.TARGET, *clean], study.MODELS):
        right = {"outcome": "finished", "seconds": 101.0, "events": [], "decisions": 100}
        live = (
            {**right, "seconds": 100.0}
            if t != study.TARGET
            else {"outcome": "stuck", "seconds": None, "events": []}
        )
        rows.append(
            {"model": m, "track": t, "cut": 8, "changes": [8], "live": live, "right": right}
        )
    return clean, rows


def test_targets_never_compensate_for_a_loss(study):
    clean, rows = sample(study)
    assert study.summarize(rows, clean)["pass"]
    rows[3]["right"]["events"] = [101]
    result = study.summarize(rows, clean)
    assert not result["pass"] and result["all"]["strict"] == 47
    assert result["models"][study.MODELS[0]]["losses"] == ["road0"]
    rows[0]["right"]["decisions"] = 16
    with pytest.raises(ValueError, match="conversion"):
        study.summarize(rows, clean)


def test_misses_noops_and_dnf_are_not_dropped(study):
    clean, rows = sample(study)
    rows[3].update(cut=None, changes=[], right=rows[3]["live"])
    rows[4].update(changes=[], right=rows[4]["live"])
    rows[5]["right"].update(outcome="fell", seconds=None)
    counts = study.summarize(rows, clean)["all"]
    assert (counts["miss"], counts["noop"], counts["changed"]) == (1, 1, 46)
    assert counts["slower"] == 45 and counts["median_delta_ms"] == 1000 and counts["strict"] == 47
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1] + rows[:1], clean)
    with pytest.raises(ValueError, match="clean"):
        rows[6]["live"]["events"] = [4]
        study.summarize(rows, clean)


def test_census_requires_all_three_strict(study):
    tracks = [study.TARGET, *[f"t{i}" for i in range(58)]]
    rows = [
        {
            "model": m,
            "track": t,
            "outcome": "finished" if i else "fell",
            "events": [] if i <= 16 or m != study.MODELS[0] else [10],
        }
        for i, t in enumerate(tracks)
        for m in study.MODELS
    ]
    clean, _ = study.select(rows, tracks)
    assert set(clean) == set(tracks[1:17])
    with pytest.raises(ValueError, match="census"):
        study.select(rows[:-1] + rows[:1], tracks)


def test_local_sources(study):
    if not (study.R87 / "summary.json").is_file():
        pytest.skip("requires R87")
    _, plan, _, refs, old = study.inputs()
    assert len(plan["pairs"]) == 51 and len(plan["tracks"]) == 17
    assert sum(refs[m, t]["decisions"] for m, t in plan["pairs"] if t != study.TARGET) == 233473
    assert [old[m]["cut"] for m in study.MODELS] == [619, 1349, 1921]


def test_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "steering-retention-r88"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R88")
    d = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", d["plan_sha256"])
    _, registration, _, refs, old = study.inputs()
    assert plan == json.loads(json.dumps(registration)) and d["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.LOG, d["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == 102
    for i, (r, (m, t)) in enumerate(zip(d["rows"], registration["pairs"], strict=True)):
        assert (r["model"], r["track"]) == (m, t)
        assert all(refs[m, t][k] == v for k, v in r["live"].items())
        flags = study.read(root / f"{m}-{t}-flags.json", r["flags_sha256"])
        assert len(flags) == r["live"]["decisions"]
        cut = next((j for j, hit in enumerate(flags) if hit), None)
        assert cut == r["cut"]
        tapes = {}
        for j, a in enumerate(("live", "right")):
            run = r[a]
            tape = study.read(root / f"{m}-{t}-{a}.json", run["tape_sha256"])
            tapes[a] = tape
            assert (
                len(tape) == run["decisions"]
                and check_counter(json.loads(logs[2 * i + j]), 0, len(tape)) == run["events"]
            )
        if t == study.TARGET:
            assert cut == old[m]["cut"] and all(
                old[m]["right"][k] == v for k, v in r["right"].items()
            )
        if cut is not None:
            assert tapes["live"][:cut] == tapes["right"][:cut]
            edits = []
            for step, (a, b) in enumerate(
                zip(r["proposals"], tapes["right"][cut : cut + 8], strict=True), cut
            ):
                assert study.steering.actions.decode(b) == (
                    2,
                    *study.steering.actions.decode(a)[1:],
                )
                if a != b:
                    edits.append(step)
            assert edits == r["changes"]
        if not r["changes"]:
            assert tapes["live"] == tapes["right"] and r["live"] == r["right"]
    controls = d["rows"][3:]
    assert len(controls) == 48
    for m in [None, *study.MODELS]:
        group = [r for r in controls if not m or r["model"] == m]
        retained = [
            r for r in group if r["right"]["outcome"] == "finished" and not r["right"]["events"]
        ]
        score = d["all"] if m is None else d["models"][m]
        assert score["strict"] == len(retained)
        assert score["losses"] == [r["track"] for r in group if r not in retained]
        deltas = [
            round(1000 * r["right"]["seconds"]) - round(1000 * r["live"]["seconds"])
            for r in retained
        ]
        assert score["median_delta_ms"] == (median(deltas) if deltas else None)
    assert d["pass"] == (d["all"]["strict"] == 48)
