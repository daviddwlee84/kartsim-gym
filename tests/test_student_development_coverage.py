"""Verify complete coverage, provenance and proxy-weighted scoring."""

import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import student_development_coverage

    return student_development_coverage


def sample():
    groups = {
        f"t{i}": {"proxy": f"p{i % 51}", "fold": 1 + (i % 51) % 5, "code": str(i % 6 + 1)}
        for i in range(59)
    }
    hashes = {t: "digest-" + t for t in groups}
    training = {f"s{i}": f"train-{i}" for i in range(16)}
    first, second, pending = (
        {t: hashes[t] for t in list(groups)[a:b]} for a, b in [(0, 10), (10, 20), (20, 59)]
    )
    return {
        "groups": groups,
        "training": training,
        "first": first,
        "second": second,
        "pending": pending,
    }


def test_complete_disjoint_sources(study):
    plan = sample()
    hashes = {**plan["first"], **plan["second"], **plan["pending"]}

    def split():
        return study.remaining(
            plan["groups"], hashes, plan["training"], plan["first"], plan["second"]
        )

    assert split() == plan["pending"]
    plan["second"]["t0"] = plan["first"]["t0"]
    del plan["second"]["t10"]
    with pytest.raises(ValueError, match="split"):
        split()
    plan = sample()
    hashes["t50"] = "train-1"
    with pytest.raises(ValueError, match="split"):
        split()
    hashes["t50"] = "digest-t50"
    plan["groups"]["t51"]["fold"] = 2
    with pytest.raises(ValueError, match="proxy"):
        split()


def test_equal_proxy_weights_not_direction_counts(study):
    groups = {i: {"fold": i, "proxy": i, "code": "3"} for i in range(1, 6)}
    groups[6] = dict(groups[1])
    groups[7] = {**groups[1], "proxy": 7}
    rows = [{"track": t, "outcome": "finished", "events": [1] if t == 6 else []} for t in groups]
    assert study.coverage(rows, groups, strict=False)["weakest"] == 1.0
    result = study.coverage(rows, groups, strict=True)
    assert result["codes"] == {"3": [6, 7]}
    assert result["weakest"] == result["folds"]["1"] == 0.75
    assert result["proxy_mean"] == pytest.approx(5.5 / 6)


def test_every_seed_and_direction_required(study):
    plan = sample()
    rows = [
        {
            "model": model,
            "track": t,
            "status": "evaluated",
            "decisions": 10,
            "events": [],
            "outcome": "finished",
            "source": "r64" if t in plan["first"] else "r66" if t in plan["second"] else "new",
        }
        for model, t in product(study.wall.MODELS, plan["groups"])
    ]
    assert study.summarize(rows, plan)["pass"]
    rows[-1]["events"] = [4]
    report = study.summarize(rows, plan)
    assert not report["pass"] and report["strict_by_road"]["t58"] == 2
    with pytest.raises(ValueError, match="duplicate"):
        study.summarize([*rows[:-1], rows[0]], plan)
    rows[0]["source"] = "new"
    with pytest.raises(ValueError, match="invalid census"):
        study.summarize(rows, plan)


def test_local_inputs(study):
    if not (study.RUNS / "panel-shift-r67/summary.json").is_file():
        pytest.skip("requires verified historical panels")
    _, plan, policies, rows = study.inputs()
    assert list(policies) == list(study.wall.MODELS)
    assert Counter(r["source"] for r in rows) == {"r64": 30, "r66": 30}
    assert sum(study.wall.strict(r) for r in rows) == 23
    assert len(plan["pending"]) == 39 and len(plan["groups"]) == 59
    assert len({g["proxy"] for g in plan["groups"].values()}) == 51
    assert not set(plan["pending"]) & {r["track"] for r in rows}


def test_complete_local_archive(study):
    from pass_forks import checked

    root = study.RUNS / "student-development-coverage-r68"
    if not (root / "summary.json").is_file():
        pytest.skip("requires the complete R68 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    _, expected, _, historical = study.inputs()
    assert plan == expected and report["cpu_s"] < plan["cpu_limit"]
    rows = report["rows"]
    assert len(rows) == 177 and rows[:60] == historical
    logs = checked(root / study.wall.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == report["new_races"] == 117
    for r, line, (model, t) in zip(
        rows[60:], logs, product(study.wall.MODELS, plan["pending"]), strict=True
    ):
        assert r["source"] == "new" and (r["model"], r["track"]) == (model, t)
        tape = study.read(root / f"{model}-{t}-live.json", r["tape_sha256"])
        assert len(tape) == r["decisions"]
        assert study.wall.check_counter(json.loads(line), 0, len(tape)) == r["events"]
    for model in study.wall.MODELS:
        selected = [r for r in rows if r["model"] == model]
        assert Counter(r["track"] for r in selected) == Counter(plan["groups"].keys())
        scores = report["scores"][model]
        assert scores["rescues"] == sum(len(r["events"]) for r in selected)
        for key in ("standard", "strict"):
            good = {
                r["track"]
                for r in selected
                if r["outcome"] == "finished" and (key == "standard" or not r["events"])
            }
            assert scores[key]["finishes"] == len(good)
            groups = plan["groups"]
            by_proxy = {
                p: mean(t in good for t, g in groups.items() if g["proxy"] == p)
                for p in {g["proxy"] for g in groups.values()}
            }
            assert scores[key]["proxy_mean"] == pytest.approx(mean(by_proxy.values()))
            folds = [
                mean(by_proxy[p] for p in {g["proxy"] for g in groups.values() if g["fold"] == i})
                for i in range(1, 6)
            ]
            assert scores[key]["weakest"] == pytest.approx(min(folds))
            assert scores[key]["folds"] == pytest.approx(
                {str(i): value for i, value in enumerate(folds, 1)}
            )
            totals = Counter(str(g["code"]) for g in groups.values())
            successes = Counter(str(groups[t]["code"]) for t in good)
            assert scores[key]["codes"] == {
                code: [successes[code], total] for code, total in totals.items()
            }
    strict_by_road = {
        t: sum(r["outcome"] == "finished" and not r["events"] for r in rows if r["track"] == t)
        for t in plan["groups"]
    }
    assert report["strict_by_road"] == strict_by_road
    assert report["pass"] == (min(strict_by_road.values()) == 3)
    result = study.summarize(rows, plan)
    assert result == {k: report[k] for k in result}
