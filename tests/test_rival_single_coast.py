"""R103: verify first versus later contact, paired gates and the private run."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_single_coast

    return rival_single_coast


def sample(study, ticks):
    frame = {
        "active": [True] * 3,
        "hits": [0] * 3,
        "rescues": [0] * 3,
        "contacts": 0,
        "tick": 0,
        "route": [0] * 3,
    }
    rec = {"frames": [frame] * 96 + [{**frame, "tick": 192}], "commands": [[]] * 96}
    return study.describe(rec, ticks, 0, 1)


def test_later_is_another_bout(study):
    t = [0, 1, True, True]
    o = [0, 2, True, True]
    row = sample(study, [[t], [t], [o], [t]])
    assert row["target"] == {
        "event": True,
        "first": True,
        "later": True,
        "bouts": 2,
        "pair_ticks": 3,
    }
    assert row["other"]["later"] and not row["other"]["first"]
    assert row["any"]["bouts"] == 3


def test_gate_is_paired(study):
    clean = sample(study, [])
    hit = sample(study, [[[0, 1, True, True]]])
    normal = {"zero": clean, "one": clean, "four": hit}
    lift = {**normal, "zero": hit}
    rows = [{"size": n, "slot": 0, "normal": normal, "lift": lift} for n in (3, 5, 8)]
    assert study.score(rows)["pass"]
    for bad in ({"progress": -1}, {"rescues": 1}, {"complete": False}):
        rows[0]["lift"] = {**lift, "one": {**clean, **bad}}
        assert not study.score(rows)["pass"]
    rows[0]["lift"] = {**lift, "one": sample(study, [[[0, 2, True, True]]])}
    assert not study.score(rows)["pass"]
    rows[0]["lift"] = lift
    rows[0]["normal"] = {**normal, "one": hit}
    rows[1]["normal"] = {**normal, "zero": hit}
    assert not study.score(rows)["pass"]


def test_archive(study):
    root = study.RUNS / "rival-single-coast-r103"
    if not (root / "summary.json").exists():
        pytest.skip("requires private R101-103 inputs")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", report["plan_sha256"])
    old = study.checked(study.pairs.ROOT / "summary.json", study.pairs.REPORT)
    trace = study.checked(study.ROOT / "summary.json", study.REPORT)
    assert plan["pulse"] == 1 and plan["gate"] == study.GATE and report["cpu_s"] < plan["cpu_limit"]
    for row, p, t in zip(report["rows"], old["rows"], trace["rows"], strict=True):
        n, i = row["size"], row["slot"]
        for branch in ("normal", "lift"):
            data = row[branch]
            saved = study.checked(root / f"{n}-{i}-{branch}.json", data["one"]["sha256"])
            rec, ticks = saved["record"], saved["ticks"]
            study.pairs.audit(ticks, rec["frames"], n)
            live = study.baseline(p, t, branch, "live")
            four = study.baseline(p, t, branch, "coast")
            study.verify_start(live[0], rec, four[0], i)
            assert ticks[:2] == four[1][:2]
            for arm, (record, events) in zip(study.ARMS, (live, (rec, ticks), four), strict=True):
                result = study.describe(record, events, i, row["event"]["rival"])
                assert all(data[arm][k] == v for k, v in result.items())
    for key, value in study.summarize(report["rows"], plan["pairs"]).items():
        assert report[key] == value
