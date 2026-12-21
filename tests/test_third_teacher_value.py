"""Check equal-sized teacher portfolios against the original per-driver endpoints."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import third_teacher_value

    return third_teacher_value


def data(study):
    tracks = [f"t{i}" for i in range(59)]
    folds = {t: i % 5 + 1 for i, t in enumerate(tracks)}
    rows = [
        {"family": f, "seed": s, "track": t, "strict": False, "finished": True}
        for f, seeds in study.FAMILIES.items()
        for s, t in product(seeds, tracks)
    ]
    return rows, tracks[:20], tracks[20:], folds


def test_no_best_selection_or_repeated_teacher(study):
    rows, old, new, folds = data(study)
    for r in rows:
        r["strict"] = r["track"] == new[0] and (r["family"], r["seed"]) in {
            ("student", 281),
            ("eight", 151),
        }
    result = study.score(rows, old, new, folds)
    pairs = result["remaining"]["pairs"]
    assert len(pairs) == 9 and not result["pass"]
    for p in pairs:
        assert len(p["student"]) == 3 and len(p["ppo"]) == 4
        assert f"eight-{p['eight']}" not in p["ppo"] and f"sixteen-{p['sixteen']}" not in p["ppo"]
        assert p["delta12"] == (0 if p["eight"] == 151 else 1)
    assert result["remaining"]["positive"] == 6 and result["original"]["delta"] == 0


def test_single_fold_cannot_pass_and_original_roads_do_not_vote(study):
    rows, old, new, folds = data(study)
    for r in rows:
        r["strict"] = r["family"] == "student" and r["track"] in [*old, new[0]]
    result = study.score(rows, old, new, folds)
    assert result["remaining"]["delta"] == 1 and result["remaining"]["positive"] == 9
    assert not result["pass"] and result["omit_fold"]["1"]["delta"] == 0
    for r in rows:
        if r["family"] == "student" and r["track"] == new[1]:
            r["strict"] = True
    assert study.score(rows, old, new, folds)["pass"]
    with pytest.raises(ValueError, match="folds"):
        study.score(rows, old, new, dict.fromkeys(folds, 1))
    with pytest.raises(ValueError, match="endpoint"):
        study.score(rows[:-1] + rows[:1], old, new, folds)


def test_local_sources(study):
    if not (study.R69 / "summary.json").is_file():
        pytest.skip("requires R69 inputs")
    rows, old, new, folds = study.inputs()
    assert (len(rows), len(old), len(new), len(folds)) == (531, 20, 39, 59)
    assert sum(r["strict"] for r in rows) == 66 + 64 + 62


def test_local_report(study):
    root = study.RUNS / "third-teacher-value-r80"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R80 report")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    rows, old, new, folds = study.inputs()
    assert (
        plan["r69"] == study.REPORT
        and plan["folds"] == folds
        and report["cpu_s"] < plan["cpu_limit"]
    )
    assert (old, new) == (plan["original"], plan["remaining"])
    by_road = {
        t: {f"{r['family']}-{r['seed']}" for r in rows if r["track"] == t and r["strict"]}
        for t in old + new
    }
    blocks = [(old, report["original"]), (new, report["remaining"])]
    blocks.extend(
        ([t for t in new if folds[t] != i], report["omit_fold"][str(i)]) for i in range(1, 6)
    )
    for tracks, block in blocks:
        deltas = []
        assert len(tracks) == block["directions"] and len(block["pairs"]) == 9
        for p in block["pairs"]:
            base = {f"eight-{p['eight']}", f"sixteen-{p['sixteen']}"}
            missing = [by_road[t] for t in tracks if base.isdisjoint(by_road[t])]
            assert len(tracks) - len(missing) == p["base"]
            for name, value in {**p["student"], **p["ppo"]}.items():
                assert name not in base and value == sum(name in group for group in missing)
            count = sum(
                7 * sum(name.startswith("student-") for name in group) - 3 * len(group)
                for group in missing
            )
            assert count == p["delta12"]
            deltas.append(count)
        assert block["delta"] == sum(deltas) / 108 and block["positive"] == sum(
            d > 0 for d in deltas
        )
    assert report["pass"] == (
        report["remaining"]["delta"] >= 1
        and report["remaining"]["positive"] >= 6
        and min(b["delta"] for _, b in blocks[2:]) > 0
    )
