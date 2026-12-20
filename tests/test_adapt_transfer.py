"""R42 archive checks and three-way transfer comparisons."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import adapt_transfer

    return adapt_transfer


@pytest.fixture
def panel(study):
    tracks = {f"t{i}": str(i) for i in range(10)}
    groups = {t: {"fold": i // 2 + 1, "proxy": t} for i, t in enumerate(tracks)}
    strict = {"w256": {"t0"}, "adapt": {"t2"}, "anchor": {"t0", "t1"}}
    rows = []
    for seed, arm, track in product(study.SEEDS, study.ARMS, tracks):
        row = {"model": f"{arm}-{seed}", "track": track, "outcome": "stuck", "rescues": 0}
        if track in strict[arm]:
            row.update(outcome="finished", tape_sha256="checked")
        rows.append(row)
    return rows, tracks, groups


def test_net_win_allows_adapt_loss_but_never_parent_loss(study, panel):
    result = study.decision(*panel)
    assert result["pass"] and result["passed_seeds"] == [281, 282, 283]
    pair = result["pairs"][281]
    assert pair["strict"] == [1, 1, 2]
    assert pair["anchor_vs_adapt"] == {"wins": ["t0", "t1"], "losses": ["t2"]}
    assert pair["folds"][0]["strict"] == [1, 0, 2]
    assert pair["folds"][1]["adapt_vs_parent"] == {"wins": ["t2"], "losses": []}
    for row in panel[0]:
        if row["model"] == "anchor-282" and row["track"] == "t0":
            row["rescues"] = 1
        if row["model"] == "adapt-282" and row["track"] == "t2":
            row["rescues"] = 2
        if row["model"] == "anchor-283" and row["track"] == "t1":
            row["rescues"] = 1
    result = study.decision(*panel)
    assert not result["pass"] and result["passed_seeds"] == [281]
    swap = result["pairs"][282]
    assert swap["net_win"] and swap["parent_count_retained"]
    assert swap["anchor_vs_parent"]["losses"] == ["t0"] and not swap["pass"]
    assert not result["pairs"][283]["net_win"]
    assert result["scores"]["adapt-282"]["rescues"] == 2


def test_reject_incomplete_duplicate_or_unreplayed(study, panel):
    rows, tracks, groups = panel
    for bad in (rows[1:], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="duplicated"):
            study.decision(bad, tracks, groups)
    del rows[0]["tape_sha256"]
    with pytest.raises(ValueError, match="unverified"):
        study.decision(*panel)


def test_counter_alignment_and_race_order(study):
    row = {"model": "adapt-281", "track": "t1", "steps": 2, "outcome": "stuck", "rescues": 1}
    log = json.dumps({"kart": 0, "steps": 2, "ticks": 4, "start": 0, "end": 1, "events": [1]})
    args = ([log], ["adapt-281"], ["t1"], {})
    study.verify_rows(None, [row], *args)
    with pytest.raises(ValueError, match="rescue"):
        study.verify_rows(None, [{**row, "rescues": 0}], *args)
    with pytest.raises(ValueError, match="order"):
        study.verify_rows(None, [{**row, "track": "t0"}], *args)


def test_budget(study, monkeypatch):
    assert study.LIMIT == 300
    monkeypatch.setattr(study, "cpu_seconds", lambda: 280)
    with pytest.raises(RuntimeError, match="budget"):
        study.budget()


def test_local_archive_and_new_evidence_if_present(study):
    if not (study.R41 / "summary.json").is_file():
        pytest.skip("requires R41 archive")
    tracks, groups, models, students, prior = study.inputs()
    assert len(models) == 9 and len(prior) == 60 and len(tracks) == 10
    assert list(students) == ["adapt-281", "adapt-282", "adapt-283"]
    folder = study.RUNS / "adapt-transfer-r42"
    if not (folder / "summary.json").exists():
        return
    result = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(study.checked(folder / "plan.json", result["plan_sha256"]))
    assert plan["r41"] == study.ARCHIVE and plan["models"] == models
    assert plan["tracks"] == tracks and plan["groups"] == groups
    assert plan["new"] == list(students) and plan["reuse"] == list(study.r41.NAMES)
    assert 0 < result["cpu_s"] < plan["cpu_limit"] == 300
    logs = study.checked(folder / study.r41.LOG, result["counters_sha256"]).splitlines()
    rows = result["rows"]
    assert rows[:60] == prior and len(rows) == 90 and len(logs) == 30
    study.verify_rows(folder, rows[60:], logs, students, tracks, {})
    for key, value in study.decision(rows, tracks, groups).items():
        assert json.loads(json.dumps(value)) == result[key]
    for seed, pair in result["pairs"].items():
        strict = {
            arm: {
                r["track"]
                for r in rows
                if r["model"] == f"{arm}-{seed}" and r["outcome"] == "finished" and not r["rescues"]
            }
            for arm in study.ARMS
        }
        assert pair["pass"] == (
            len(strict["anchor"]) > len(strict["adapt"]) and strict["w256"] <= strict["anchor"]
        )
        for fold in pair["folds"]:
            roads = {t for t in tracks if groups[t]["fold"] == fold["fold"]}
            assert fold["strict"] == [len(strict[a] & roads) for a in study.ARMS]
