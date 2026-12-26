"""R110 frozen schedule, per-event counting and independent archive audit."""

import json
from pathlib import Path

import numpy as np
import pytest

PLAN = "4917d04496f48ac705761c4e2bea0b8ea6868f91844b0e149df52f3e0bd09f11"


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_eight_coverage

    return rival_eight_coverage


def test_schedule_and_cap(study):
    assert study.schedule() == [
        {"track": road, "slot": i, "opponent": "eight-141", "size": 8}
        for road in ("china_R07", "wkc_R04")
        for i in (1, 2, 3, 5, 6)
    ]
    b = study.replication.Budget(study.CAP)
    b.used = 20
    with pytest.raises(ValueError, match="cap"):
        b.branch(None, None, None, None, None, None, None)


def test_events_not_offsets(study, monkeypatch):
    monkeypatch.setattr(study.fresh, "summarize_group", lambda _: {})
    assert study.group([])["heads"]["exceed"]["rate"] is None

    def row(flips):
        p = study.swap.metrics([])
        p["direct"] = []
        p["exceed"]["normal_flip"] = flips
        p["exceed"]["lift_flip"] = flips
        return {"usable": True, "offsets": [45, 46], "probe": p}

    d = study.group([row([45, 46]), row([]), {"stop": "contact", "offsets": []}])
    assert d["heads"]["exceed"]["rate"] == 0.5 and d["heads"]["exceed"]["events"] == 1
    assert d["at46"] == 2 and d["early"] == 1


def test_archive(study):
    root = study.RUNS / "rival-eight-coverage-r110"
    if not (root / "summary.json").exists():
        pytest.skip("requires R110 local panel")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", PLAN)
    assert report["plan_sha256"] == PLAN and plan["reset_cap"] == 20
    assert len(plan["fixed_excluded"]) == 54 and len(plan["excluded"]) == 39
    resets = events = hits = at46 = 0
    for r in report["rows"]:
        record = study.checked(root / f"{r['track']}-8-{r['slot']}.json", r["sha256"])
        resets += 1 + int("lift" in record)
        if r["status"] != "paired":
            assert "lift" not in record
            continue
        a, b = record["normal"], record["lift"]
        assert all(r[k] == v for k, v in study.fresh.compare(a, b, r["slot"]).items())
        for branch in (a, b):
            study.fresh.pairs.audit(branch["ticks"], branch["frames"], 8)
        if not r["usable"]:
            assert "samples" not in record
            continue
        events += 1
        at46 += int(46 in r["offsets"])
        samples = record["samples"]
        assert [s["offset"] for s in samples] == r["offsets"]
        assert study.replication.attribution(samples) == r["probe"]
        changed = False
        for s in samples:
            if s["unresolved"]:
                continue
            for key in ("normal", "lift"):
                scores = s[key]["scores"]
                factual = study.swap.choices(np.asarray(scores["factual"]))
                assert tuple(factual.values()) == study.actions.decode(
                    record[key]["commands"][s["offset"]][r["slot"]]
                )
                changed |= (
                    factual["exceed"] != study.swap.choices(np.asarray(scores["swap"]))["exceed"]
                )
        hits += int(changed)
    assert resets == report["resets"] <= 20
    result = report["groups"]["all"]
    assert (
        events == result["usable"]
        and hits == result["heads"]["exceed"]["events"]
        and at46 == result["at46"]
    )
    assert all(report[k] == v for k, v in study.summarize(report["rows"], plan).items())
