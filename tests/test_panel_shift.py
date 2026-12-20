"""Verify finish reconciliation and the panel comparison independently of driving."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import panel_shift

    return panel_shift


def test_finish_identity_and_unknown_dnf_rescues(study):
    finish = {"model": "parent", "track": "a", "outcome": "finished", "seconds": 11.0}
    dnf = {"model": "parent", "track": "b", "outcome": "fell", "seconds": None}
    measured = {**finish, "rescues": 1}
    assert study.reconcile([finish, dnf], [measured]) == {("parent", "a"): 1}
    for bad in (
        [],
        [measured, measured],
        [{**measured, "seconds": 12.0}],
        [{**measured, "rescues": -1}],
        [{**measured, "rescues": False}],
    ):
        with pytest.raises(ValueError, match="ledger"):
            study.reconcile([finish, dnf], bad)
    assert not study.record("eight", 151, "a", True, 1)["strict"]
    assert not study.record("eight", 151, "b", False, None)["strict"]
    with pytest.raises(ValueError, match="counter"):
        study.record("eight", 151, "a", True, None)


def sample(study):
    panels = [[f"{p}-{i}" for i in range(10)] for p in ("a", "b")]
    groups = {t: {"fold": i // 2 + 1} for panel in panels for i, t in enumerate(panel)}
    rows = [
        study.record(f, s, t, True, int(t.startswith("b") and f != "student"))
        for f, seeds in study.FAMILIES.items()
        for s, t in product(seeds, groups)
    ]
    return rows, panels, groups


def test_students_do_not_supply_confirmatory_votes(study):
    rows, panels, groups = sample(study)
    result = study.score(rows, panels, groups)
    assert result["pass"] and "pass" not in result["families"]["student"]
    assert result["families"]["eight"]["finished"] == [30, 30]
    assert result["families"]["eight"]["strict"] == [30, 0]
    assert result["families"]["sixteen"]["omit_fold"] == [[24, 0]] * 5
    for r in rows:
        if r["family"] == "sixteen" and r["seed"] != 151:
            r["strict"] = True
    # Aggregate and all leave-one-fold-out counts still drop, but only for one seed.
    assert not study.score(rows, panels, groups)["pass"]


def test_one_fold_cannot_explain_the_entire_drop(study):
    rows, panels, groups = sample(study)
    for r in rows:
        if r["family"] == "eight" and groups[r["track"]]["fold"] != 4:
            r["strict"] = True
    result = study.score(rows, panels, groups)
    assert result["families"]["eight"]["strict"] == [30, 24]
    assert result["families"]["eight"]["omit_fold"][3] == [24, 24]
    assert not result["pass"]


def test_duplicate_grids_and_panel_overlap_fail(study):
    rows, panels, groups = sample(study)
    with pytest.raises(ValueError, match="grid"):
        study.score([*rows[:-1], rows[0]], panels, groups)
    with pytest.raises(ValueError, match="disjoint"):
        study.score(rows, [panels[0], panels[0]], groups)
    rows[0].update(finished=False, strict=True)
    with pytest.raises(ValueError, match="endpoint"):
        study.score(rows, panels, groups)


def test_local_archive(study):
    root = study.RUNS / "panel-shift-r67"
    if not (root / "summary.json").is_file():
        pytest.skip("requires completed R67 audit")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["pin"] == study.KARTSIM_COMMIT and report["cpu_s"] < plan["cpu_limit"]
    assert (plan["r15"], plan["r20"], plan["r64"], plan["r66"]) == (
        study.R15_SHA256,
        study.R20,
        study.wall.REFERENCE,
        study.R66,
    )
    panels = plan["panels"]
    _, spec, _ = study.replication.inputs()
    assert panels == [list(spec["previous"]), list(spec["tracks"])]
    assert len(report["rows"]) == 180
    # Rebuild each strict endpoint directly from the finish-only ledgers and Live rows.
    expected = {}
    r20 = study.RUNS / "rescue-coverage-r20-recount"
    meta = study.read(r20 / "summary.json", study.R20)
    for seed in study.SEEDS:
        ledger = study.read(r20 / f"seed-{seed}.json", meta["ledger_sha256"][str(seed)])
        finishes = {(r["model"], r["track"]): r["rescues"] for r in ledger["rows"]}
        for arm, family in study.ARMS.items():
            for t in plan["groups"]:
                expected[family, seed, t] = ((arm, t) in finishes, finishes.get((arm, t)) == 0)
    for folder, digest in (
        (study.wall.R64, study.wall.REFERENCE),
        (study.RUNS / "wall-response-replication-r66", study.R66),
    ):
        for r in study.read(folder / "summary.json", digest)["rows"]:
            finish = r["live"]["outcome"] == "finished"
            expected["student", int(r["model"].split("-")[1]), r["track"]] = (
                finish,
                finish and not r["live"]["events"],
            )
    assert expected == {
        (r["family"], r["seed"], r["track"]): (r["finished"], r["strict"]) for r in report["rows"]
    }
    votes = []
    for family, seeds in study.FAMILIES.items():
        values = report["families"][family]
        for t in plan["groups"]:
            assert values["roads"][t] == {
                key: sum(expected[family, s, t][j] for s in seeds)
                for j, key in enumerate(("finished", "strict"))
            }
        for key in ("finished", "strict"):
            assert values[key] == [sum(values["roads"][t][key] for t in p) for p in panels]
        if family == "student":
            continue
        delta = [
            sum(
                expected[family, s, t][1]
                for s in seeds
                for t in panels[0]
                if plan["groups"][t]["fold"] == i
            )
            - sum(
                expected[family, s, t][1]
                for s in seeds
                for t in panels[1]
                if plan["groups"][t]["fold"] == i
            )
            for i in range(1, 6)
        ]
        drops = sum(
            sum(expected[family, s, t][1] for t in panels[0])
            > sum(expected[family, s, t][1] for t in panels[1])
            for s in seeds
        )
        passed = sum(delta) > 0 and drops >= 2 and min(sum(delta) - v for v in delta) > 0
        assert values["pass"] == passed
        votes.append(passed)
    assert report["pass"] == all(votes)
