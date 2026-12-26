"""Verify the command echo, release, contact gate and archived outcomes."""

import json
from itertools import pairwise
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_coast_feedback

    return rival_coast_feedback


def test_echo(study):
    assert study.echo((3, 2, 1, 0, 1), 1) == [-2, -1, 1, 0, 1]
    assert study.echo((3, 1, 0, 1, 0), -2) == [-2, 1, 0, 1, 0]
    assert study.echo((3, 0, 0, 0, 0), -1) == [2, 0, 0, 0, 0]
    assert study.echo((1, 0, 0, 0, 0), 2) == [-1, 0, 0, 0, 0]


def test_release_on_nine(study):
    one = {"prefix": "a", "frames": [0, 1], "commands": [[0]] + [[2]] * 8}
    zero = {**one, "commands": [[3]] * 9}
    rec = {**one, "commands": [[0]] + [[3]] * 7 + [[2]]}
    log = [{"step": k, "proposal": 2, "applied": v[0]} for k, v in enumerate(rec["commands"], 1)]
    assert study.validate(rec, log, one, zero, 0) == 7
    rec["commands"][-1] = [3]
    with pytest.raises(ValueError, match="override"):
        study.validate(rec, log, one, zero, 0)


def test_new_contact_cannot_be_offset(study):
    def arm(m, hit):
        return {
            "metres": {str(t): m for t in study.TIMES},
            "rescues": 0,
            "complete": True,
            **{k: {"event": hit} for k in study.single.KINDS},
        }

    a, b = arm(0, True), arm(1, False)
    good = {"edits": 1, "zero": a, "one": a, "feedback": b}
    rows = [{"size": n, "normal": good, "lift": good} for n in (3, 5, 8)]
    assert study.score(rows)["pass"]
    rows[0]["lift"] = {**good, "one": arm(0, False), "feedback": arm(1, True)}
    assert not study.score(rows)["pass"]


def test_archive(study):
    root = study.RUNS / "rival-coast-feedback-r104"
    if not (root / "summary.json").exists():
        pytest.skip("requires private R101-R104 records")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", report["plan_sha256"])
    old = study.checked(study.ROOT / "summary.json", study.REPORT)
    zero_report = study.checked(study.pairs.ROOT / "summary.json", study.pairs.REPORT)
    assert plan["gate"] == study.GATE and report["cpu_s"] < plan["cpu_limit"]
    for r, o, z in zip(report["rows"], old["rows"], zero_report["rows"], strict=True):
        n, i = r["size"], r["slot"]
        for b in ("normal", "lift"):
            name = f"{n}-{i}-{b}.json"
            data = study.checked(root / name, r[b]["sha256"])
            rec, log = data["record"], data["log"]
            one = study.checked(study.ROOT / name, o[b]["one"]["sha256"])["record"]
            zero = study.checked(
                study.pairs.ROOT / f"{n}-{i}-{b}-live.json", z[b]["live"]["sha256"]
            )
            assert study.validate(rec, log, one, zero, i) == r[b]["edits"]
            assert len(log) == 96
            assert [c[i] for c in rec["commands"][1:8]] == [c[i] for c in zero["commands"][1:8]]
            assert [c[i] for c in rec["commands"][8:]] == [e["proposal"] for e in log[8:]]
            for prev, e in pairwise(log):
                assert e["echo"] == study.echo(study.actions.decode(e["applied"]), prev["echo"][0])
            study.pairs.audit(data["ticks"], rec["frames"], n)
            for arm, record in [("zero", zero), ("one", one), ("feedback", rec)]:
                f = record["frames"]
                for t in study.TIMES:
                    assert r[b][arm]["metres"][str(t)] == f[t]["route"][i] - f[0]["route"][i]
    for key, result in study.summarize(report["rows"], plan["pairs"]).items():
        assert result == report[key]
