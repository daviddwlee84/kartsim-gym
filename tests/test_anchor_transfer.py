"""Check the frozen development panel, exact controls and strict paired gate."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import anchor_transfer

    return anchor_transfer


@pytest.fixture
def grid(study):
    tracks = {f"t{i}": str(i) for i in range(10)}
    groups = {t: {"fold": i // 2 + 1, "proxy": t} for i, t in enumerate(tracks)}
    rows = []
    for name, track in product(study.NAMES, tracks):
        row = {"model": name, "track": track, "outcome": "noProgress", "rescues": 0}
        if track == "t0" or (name.startswith("anchor-") and track == "t1"):
            row.update(outcome="finished", tape_sha256="verified")
        rows.append(row)
    return rows, tracks, groups


def test_seed_gate_rejects_replacement_even_with_net_gain(study, grid):
    rows, tracks, groups = grid
    assert study.decision(*grid)["pass"]
    for row in rows:
        if row["model"] == "anchor-282":
            if row["track"] == "t0":
                row["rescues"] = 1
            if row["track"] == "t2":
                row.update(outcome="finished", tape_sha256="verified")
        if row["model"] == "anchor-283" and row["track"] == "t1":
            row["rescues"] = 2
    result = study.decision(rows, tracks, groups)
    assert not result["pass"] and result["passed_seeds"] == [281]
    pair = result["pairs"][282]
    assert pair["gain"] == ["t1", "t2"] and pair["loss"] == ["t0"]
    assert pair["folds"][0]["strict"] == [1, 1] and pair["folds"][0]["loss"] == ["t0"]
    assert result["scores"]["anchor-283"]["rescues"] == 2
    assert result["scores"]["anchor-283"]["assisted_finishes"] == 1
    assert result["pairs"][283]["gain"] == []


def test_unverified_or_incomplete_races_rejected(study, grid):
    rows, tracks, groups = grid
    for bad in (rows[:-1], [*rows, rows[-1]]):
        with pytest.raises(ValueError, match="duplicated"):
            study.decision(bad, tracks, groups)
    del rows[0]["tape_sha256"]
    with pytest.raises(ValueError, match="unverified"):
        study.decision(*grid)


@pytest.mark.parametrize("change", ["fold", "proxy", "hash"])
def test_inconsistent_panel(study, grid, change):
    _, tracks, groups = grid
    if change == "hash":
        tracks["t0"] = tracks["t1"]
    else:
        groups["t0"][change] = groups["t2"][change]
    with pytest.raises(ValueError, match="panel"):
        study.decision(*grid)


def test_control_checks_row_and_counter_not_just_rescue_total(study):
    row = {"model": "w256-281", "track": "t0", "steps": 99, "rescues": 1}
    counter = {"events": [12]}
    controls = {("w256-281", "t0"): (row, counter)}
    study.verify_parent(row, counter, controls)
    with pytest.raises(ValueError, match="control"):
        study.verify_parent(row, {"events": [13]}, controls)
    with pytest.raises(ValueError, match="control"):
        study.verify_parent({**row, "steps": 100}, counter, controls)


def test_cpu_limit(study, monkeypatch):
    assert study.LIMIT == 480
    monkeypatch.setattr(study, "cpu_seconds", lambda: 470)
    with pytest.raises(RuntimeError, match="budget"):
        study.budget()


def test_local_lineage_and_full_replay_evidence_if_present(study):
    if not (study.R40 / "summary.json").exists():
        pytest.skip("requires local R28, R29 and R40 archives")
    tracks, groups, models, actors, controls = study.inputs()
    assert len(controls) == 30 and len(actors) == 6 and len(tracks) == 10
    folder = study.RUNS / "anchor-transfer-r41"
    if not (folder / "summary.json").exists():
        return
    result = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(study.checked(folder / "plan.json", result["plan_sha256"]))
    assert plan["tracks"] == tracks and plan["groups"] == groups and plan["models"] == models
    assert plan["r29"] == study.ARCHIVE and plan["r40"] == study.ANCHORS
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["r28"] == study.REPORT
    assert 0 < result["cpu_s"] < plan["cpu_limit"] == 480
    assert result["matched_controls"] == 30
    logs = study.checked(folder / study.LOG, result["counters_sha256"]).splitlines()
    rows = result["rows"]
    assert [(r["model"], r["track"]) for r in rows] == list(product(study.NAMES, tracks))
    strict = {name: set() for name in models}
    for row, line in zip(rows, logs, strict=True):
        name, track = row["model"], row["track"]
        counter = json.loads(line)
        assert len(study.check_counter(counter, 0, row["steps"])) == row["rescues"]
        if name.startswith("w256-"):
            assert (row, counter) == controls[name, track]
        if row["outcome"] == "finished":
            tape = f"{name}-{track}.json"
            raw = study.checked(folder / tape, row["tape_sha256"])
            if name.startswith("w256-"):
                assert raw == (study.R29 / tape).read_bytes()
            payload = json.loads(raw)
            assert len(payload["actions"]) == row["steps"]
            assert all(payload[k] == row[k] for k in ("track", "seconds", "outcome"))
            if not row["rescues"]:
                strict[name].add(track)
    passed = [s for s in study.SEEDS if strict[f"anchor-{s}"] > strict[f"w256-{s}"]]
    assert passed == result["passed_seeds"] and result["pass"] == (len(passed) == 3)
    for key, value in study.decision(rows, tracks, groups).items():
        assert json.loads(json.dumps(value)) == result[key]
