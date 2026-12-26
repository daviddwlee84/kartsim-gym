"""R105 factorial contrasts, category-specific gate and private replay checks."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_feedback_heads

    return rival_feedback_heads


def test_interaction(study):
    assert study.effects([10, 12, 9, 11]) == {"steer": 2, "rest": -1, "interaction": 0}
    assert study.effects([10, 12, 9, 15]) == {"steer": 4, "rest": 1, "interaction": 4}
    assert study.effects([10, 12, None, 15]) is None


def test_gate_rejects_partner_substitution(study):
    d = {
        "96": 1,
        "extra_rescue": 0,
        "interrupted": 0,
        "target": {"new": 0, "avoided": 1},
        "other": {"new": 0, "avoided": 0},
    }
    assert study.passes(d)
    for key in ("target", "other"):
        assert not study.passes({**d, key: {"new": 1, "avoided": 2}})
    for change in ({"96": 0}, {"extra_rescue": 1}, {"interrupted": 1}):
        assert not study.passes({**d, **change})


def test_gate_requires_common_arm_and_sensitivity(study):
    def arm(m):
        return {
            "metres": {str(t): m for t in study.feedback.TIMES},
            "complete": True,
            "rescues": 0,
            **{k: {"event": False} for k in study.single.KINDS},
        }

    rows = []
    for n, (count, _) in study.PANEL.items():
        for i in range(count):
            d = {"zero": arm(0), "one": arm(0), "steer": arm(1), "rest": arm(-1), "both": arm(1)}
            rows.append({"size": n, "slot": i, "normal": d, "lift": d.copy()})
    panel = [[r["size"], r["slot"]] for r in rows]
    assert study.summarize(rows, panel)["passed"] == ["steer"]
    for row in rows:
        row["lift"]["steer"] = arm(99 if (row["size"], row["slot"]) == (8, 1) else -1)
        row["lift"]["rest"] = arm(1)
    s = study.summarize(rows, panel)
    assert s["groups"]["all"]["lift"]["steer"]["pass"] and not s["passed"]


def test_archive(study):
    root = study.RUNS / "rival-feedback-heads-r105"
    if not (root / "summary.json").exists():
        pytest.skip("requires R101-R105 archives")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", report["plan_sha256"])
    assert report["cpu_s"] < plan["cpu_limit"] and plan["gate"] == study.GATE
    reports = [
        study.checked(m.ROOT / "summary.json", m.REPORT)["rows"]
        for m in (study.pairs, study.single, study.feedback, study)
    ]
    for row, p, t, o, f in zip(report["rows"], *reports, strict=True):
        n, i = row["size"], row["slot"]
        for branch in ("normal", "lift"):
            controls, zero, one = study.controls(row, branch, p, t, o, f)
            assert all(row[branch][k] == v for k, v in controls.items())
            for mode in study.MODES:
                stats = row[branch][mode]
                saved = study.checked(root / f"{n}-{i}-{branch}-{mode}.json", stats["sha256"])
                rec, log, ticks = saved["record"], saved["log"], saved["ticks"]
                study.pairs.audit(ticks, rec["frames"], n)
                assert study.validate(rec, log, one["record"], zero, i, mode) == stats["edits"]
                assert len(log) == 96
                for k, e in enumerate(log, 1):
                    actual = study.actions.decode(rec["commands"][k - 1][i])
                    if k == 1:
                        assert actual[1] == 0
                        continue
                    for j, value in enumerate(actual):
                        override = k <= 8 and ((mode == "steer") == (j == 0))
                        expected = zero["commands"][k - 1][i] if override else e["proposal"]
                        assert value == study.actions.decode(expected)[j]
                    assert e["echo"] == study.feedback.echo(actual, log[k - 2]["echo"][0])
                check = study.feedback.describe(rec, ticks, i, row["event"]["rival"])
                assert all(stats[k] == v for k, v in check.items())
    for k, v in study.summarize(report["rows"], plan["pairs"]).items():
        assert report[k] == v
