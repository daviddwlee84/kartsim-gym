"""Separate delayed collisions from new ones; audit local R101 prefixes."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_coast_horizon

    return rival_coast_horizon


def arm(hits, metres=1):
    return {"hits": hits, "progress": metres, "rescues": 0, "field": hits, "complete": True}


def test_delay_vs_new(study):
    old = study.coast.compare(arm(1, 4), arm(0))
    d = study.change(old, arm(2, 5), arm(1, 6))
    assert d["delayed"] and not d["new"] and d["coast"]["late_first"]
    assert d["caught_up"] and d["recovery_m"] == 4
    kept = study.change(old, arm(1), arm(0))
    assert kept["retained"] and not kept["later_avoided"]
    clean = study.coast.compare(arm(0), arm(0))
    new = study.change(clean, arm(0), arm(3))
    assert new["later_new"] and new["new"] and not new["delayed"]
    aborted = study.change(old, arm(1), {**arm(0), "complete": False})
    assert not aborted["retained"] and aborted["recovery_m"] is None


def test_prefix_and_first_hit(study):
    frames = [{"hits": [2]} for _ in range(33)] + [{"hits": [3]}]
    assert study.first_hit(frames, 0) == 33
    assert study.first_hit(frames[:-1], 0) is None
    prior = {
        "opening": "a",
        "prefix": "b",
        "commands": [[1]],
        "frames": frames,
        "proposals": [1],
        "outcomes": [""],
    }
    study.coast.check_prefix(prior, **prior)
    with pytest.raises(ValueError, match="prefix mismatch"):
        study.coast.check_prefix(prior, **{**prior, "commands": [[2]]})


def test_local_archive(study):
    root = study.RUNS / "rival-coast-horizon-r101"
    if not (root / "summary.json").exists():
        pytest.skip("requires local R100 and R101 reports")
    old = study.checked(study.ROOT / "summary.json", study.REPORT)
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", report["plan_sha256"])
    assert plan["r100"] == study.REPORT and report["cpu_s"] < plan["cpu_limit"]
    for r, p in zip(report["rows"], old["rows"], strict=True):
        n, i = r["size"], r["slot"]
        for branch in ("normal", "lift"):
            delta = []
            for a in ("live", "coast"):
                name = f"{n}-{i}-{branch}-{a}.json"
                stats = r[branch][a]
                rec = study.checked(root / name, stats["sha256"])
                prior = study.checked(study.ROOT / name, p[branch][a]["sha256"])
                assert (
                    rec["frames"][:33] == prior["frames"]
                    and rec["commands"][:32] == prior["commands"]
                )
                assert (
                    rec["proposals"][:32] == prior["proposals"] and rec["prefix"] == prior["prefix"]
                )
                f = rec["frames"]
                assert len(f) == stats["steps"] + 1 and len(f) <= 97
                for key in ("hits", "rescues"):
                    assert stats["late_" + key] == f[-1][key][i] - f[32][key][i]
                delta.append(f[-1]["route"][i] - f[32]["route"][i])
            if r[branch]["complete"]:
                assert r[branch]["recovery_m"] == pytest.approx(delta[1] - delta[0])
    assert report["scores"] == study.summarize(report["rows"], plan["pairs"])["scores"]
