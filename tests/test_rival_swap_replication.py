"""R109: count resets, respect earlier differences and verify stored measurements."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_swap_replication

    return rival_swap_replication


def test_budget_and_schedule(study):
    starts = study.schedule()
    assert len(starts) == 18 and len({tuple(s.values()) for s in starts}) == 18
    assert {s["opponent"] for s in starts} == {"eight-143"}
    budget = study.Budget()
    budget.used = 36
    with pytest.raises(ValueError, match="cap"):
        budget.branch(None, None, None, None, None, None, None)


def test_first_divergence_and_null(study, monkeypatch):
    monkeypatch.setattr(study.swap, "metrics", lambda s: {"unresolved": 0})

    def anchor(value):
        blank = dict.fromkeys(study.actions.HEAD_NAMES, 0)
        return {
            "choices": {
                "factual": {**blank, "exceed": value},
                "swap": {**blank, "exceed": 1 - value},
                **{k: blank.copy() for k in study.swap.NULLS},
            }
        }

    def sample(k):
        return {"offset": k, "unresolved": False, "normal": anchor(0), "lift": anchor(1)}

    a, b = sample(1), sample(2)
    assert study.attribution([a])["direct"] == ["exceed"]
    a["lift"]["choices"]["solo"]["exceed"] = 1
    result = study.attribution([a, b])
    assert result["first"] == 1 and result["direct"] == [] and result["all_hits"] == [[2, "exceed"]]


def test_archive(study):
    root = study.RUNS / "rival-swap-replication-r109"
    if not (root / "summary.json").exists():
        pytest.skip("private R109 archive required")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", report["plan_sha256"])
    assert plan["starts"] == study.schedule() and plan["attribution"] == study.GATE
    assert report["cpu_s"] < plan["cpu_limit"]
    resets = 0
    for row in report["rows"]:
        road, n, i = (row[k] for k in ("track", "size", "slot"))
        record = study.checked(root / f"{road}-{n}-{i}.json", row["sha256"])
        resets += 1 + int("lift" in record)
        if row["status"] != "paired":
            assert "lift" not in record
            continue
        a, b = record["normal"], record["lift"]
        assert all(row[k] == v for k, v in study.fresh.compare(a, b, i).items())
        for arm in (a, b):
            study.fresh.pairs.audit(arm["ticks"], arm["frames"], n)
        if not row["usable"]:
            assert "samples" not in record
            continue
        samples = record["samples"]
        assert row["probe"] == study.attribution(samples)
        assert [s["offset"] for s in samples] == row["offsets"]
        for s in samples:
            if s["unresolved"]:
                continue
            for key in ("normal", "lift"):
                q = s[key]
                assert tuple(q["choices"]["factual"].values()) == study.actions.decode(
                    record[key]["commands"][s["offset"]][i]
                )
                for name, v in q["scores"].items():
                    assert study.swap.choices(np.asarray(v)) == q["choices"][name]
                assert q["heads"] == study.swap.logits.contrasts(
                    q["scores"]["factual"], q["scores"]["swap"]
                )
    assert resets == report["resets"] <= 36
    assert all(report[k] == v for k, v in study.summarize(report["rows"], plan).items())
