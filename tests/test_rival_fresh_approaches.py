"""R106 screened denominators, paired censoring and archived command checks."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_fresh_approaches

    return rival_fresh_approaches


def test_schedule(study):
    starts = study.schedule()
    assert len(starts) == len({tuple(s.values()) for s in starts}) == 36
    assert set(study.ROADS) <= study.DEVELOPMENT and "village_R01" not in study.ROADS
    assert study.CAP == 1024 and study.WINDOW == 96
    with pytest.raises(ValueError, match="missing"):
        study.summarize(starts[:-1])


def branch(lift):
    return {
        "event": {"rival": 1},
        "opening": "a",
        "fixed": "b",
        "commands": [[3, 0 if lift else 3, 3, 3] for _ in range(16)],
        "proposals": [3] * 16,
        "speeds": [30] + [28 if lift else 30] * 15,
        "ticks": [[] for _ in range(32)],
        "frames": [{"active": [True] * 4, "rescues": [0] * 4} for _ in range(17)],
    }


def test_intervention(study):
    a, b = branch(False), branch(True)
    assert study.verify_lift(a, b, 1) == (list(range(16)), -2)
    b["commands"][0][0] = 0
    with pytest.raises(ValueError, match="first edit"):
        study.verify_lift(a, b, 1)
    b["opening"] = "x"
    with pytest.raises(ValueError, match="unmatched"):
        study.verify_lift(a, b, 1)


def test_common_window(study):
    a, b = branch(False), branch(True)
    a["ticks"][2] = [[2, 3, True, True]]
    b["commands"][2][0] = 4
    b["commands"][3][0] = 0
    b["ticks"][7] = [[1, 2, False, True]]
    w = study.common(a, b, 0, 1, [0])
    assert w["offsets"] == [1, 2] and w["stop"] == "contact"
    assert w["changed"]["steer"] == [2] and not w["changed"]["accel"]
    a["frames"][2]["rescues"][0] = 1
    w = study.common(a, b, 0, 1, [0])
    assert not w["offsets"] and w["stop"] == "retirement_or_rescue"


def test_archive(study):
    root = study.RUNS / "rival-fresh-approaches-r106"
    if not (root / "summary.json").exists():
        pytest.skip("private R106 archive required")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", report["plan_sha256"])
    assert report["cpu_s"] < plan["cpu_limit"] and plan["starts"] == study.schedule()
    seen = set(plan["excluded"])
    fixed = set()
    for r in report["rows"]:
        road, n, name, i = (r[k] for k in ("track", "size", "opponent", "slot"))
        records = study.checked(root / f"{road}-{n}-{name}-{i}.json", r["sha256"])
        if r["status"] != "paired":
            assert len(records) == 1
            assert r["status"] != "miss" or r["steps"] == study.CAP
            continue
        assert 128 <= r["event"]["cut"] < 1024
        assert r["opening"] not in seen and r["fixed"] not in fixed
        seen.add(r["opening"])
        fixed.add(r["fixed"])
        a, b = records["normal"], records["lift"]
        for rec in (a, b):
            study.pairs.audit(rec["ticks"], rec["frames"], n)
            assert rec["steps"] == r["event"]["cut"] + len(rec["commands"])
        assert all(r[k] == v for k, v in study.compare(a, b, i).items())
        for k in r["offsets"]:
            assert k > r["edits"][0]
            assert (a["commands"][k][i] != b["commands"][k][i]) == any(
                k in offsets for offsets in r["changed"].values()
            )
    assert all(report[k] == v for k, v in study.summarize(report["rows"]).items())
