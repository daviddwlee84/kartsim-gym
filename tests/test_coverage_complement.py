"""Validate family-specific strict coverage without selecting a driver by road."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import coverage_complement

    return coverage_complement


def sample(study):
    tracks = [f"t{i}" for i in range(59)]
    rows = [
        study.shift.record(f, s, t, True, 1)
        for f, seeds in study.shift.FAMILIES.items()
        for s, t in product(seeds, tracks)
    ]
    return rows, tracks[:20], tracks[20:]


def test_same_family_replication_and_disjoint_categories(study):
    rows, first, rest = sample(study)
    for r in rows:
        family, seed, t = r["family"], r["seed"], r["track"]
        r["strict"] = (
            (t == "t20" and family == "student" and seed in (281, 282))
            or (t == "t21" and family != "student" and seed == 151)
            or t == "t22"
        )
    result = study.score(rows, first, rest)
    assert not result["pass"]
    info = result["remaining"]
    assert info["groups"]["student_only"] == ["t20"]
    assert info["groups"]["ppo_only"] == ["t21"]
    assert info["groups"]["both"] == ["t22"]
    assert info["groups"]["neither"] == rest[3:]
    assert info["replicated"] == {"student_only": ["t20"], "ppo_only": []}
    next(r for r in rows if r["family"] == "eight" and r["seed"] == 152 and r["track"] == "t21")[
        "strict"
    ] = True
    assert study.score(rows, first, rest)["pass"]
    next(r for r in rows if r["family"] == "student" and r["track"] == "t21")["strict"] = True
    assert not study.score(rows, first, rest)["pass"]


def test_original_panels_cannot_supply_the_gate(study):
    rows, first, rest = sample(study)
    for r in rows:
        r["strict"] = (r["track"] == "t0" and r["family"] == "student") or (
            r["track"] == "t1" and r["family"] == "sixteen"
        )
    result = study.score(rows, first, rest)
    assert result["original"]["replicated"] == {"student_only": ["t0"], "ppo_only": ["t1"]}
    assert not result["pass"] and result["remaining"]["groups"]["neither"] == rest


def test_incomplete_or_invalid_records_fail_closed(study):
    rows, first, rest = sample(study)
    with pytest.raises(ValueError, match="direction split"):
        study.score(rows, first, [first[0], *rest[1:]])
    with pytest.raises(ValueError, match="grid"):
        study.score([*rows[:-1], rows[0]], first, rest)
    rows[0].update(finished=False, strict=True)
    with pytest.raises(ValueError, match="endpoint"):
        study.score(rows, first, rest)


def test_local_student_endpoints(study):
    if not (study.ROOT / "summary.json").exists():
        pytest.skip("requires R68 student archive")
    plan, rows = study.students()
    assert len(rows) == 177 and len(plan["pending"]) == 39
    assert sum(r["strict"] for r in rows) == 66 and sum(r["finished"] for r in rows) == 74


def test_complete_archive(study):
    root = study.RUNS / "coverage-complement-r69"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R69 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["pin"] == study.KARTSIM_COMMIT and report["cpu_s"] < plan["cpu_limit"]
    assert (plan["r68"], plan["r20"], plan["r15"]) == (
        study.R68,
        study.shift.R20,
        study.shift.R15_SHA256,
    )
    source, students = study.students()
    assert plan["original"] == [*source["first"], *source["second"]] and plan["remaining"] == list(
        source["pending"]
    )
    reference = [*students, *study.shift.ppo_rows(source["groups"], set(source["groups"]))]
    assert report["rows"] == reference and len(reference) == 531
    expected = Counter(
        (f, s, t)
        for f, seeds in study.shift.FAMILIES.items()
        for s, t in product(seeds, source["groups"])
    )
    assert Counter((r["family"], r["seed"], r["track"]) for r in reference) == expected
    for part in ("original", "remaining"):
        groups = report[part]["groups"]
        assert Counter(t for ts in groups.values() for t in ts) == Counter(plan[part])
        for t in plan[part]:
            winners = {
                f: {
                    r["seed"]
                    for r in reference
                    if r["family"] == f and r["track"] == t and r["strict"]
                }
                for f in study.shift.FAMILIES
            }
            assert report["counts"][t] == {f: len(v) for f, v in winners.items()}
            student = bool(winners["student"])
            ppo = bool(winners["eight"] or winners["sixteen"])
            key = {
                (False, False): "neither",
                (True, False): "student_only",
                (False, True): "ppo_only",
                (True, True): "both",
            }[student, ppo]
            assert t in groups[key]
            for side in ("student_only", "ppo_only"):
                replicated = key == side and any(len(v) >= 2 for v in winners.values())
                assert (t in report[part]["replicated"][side]) == replicated
    assert report["pass"] == all(
        report["remaining"]["replicated"][side] for side in ("student_only", "ppo_only")
    )
