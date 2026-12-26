"""Check partner attribution, tick accounting and the pinned local telemetry."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_contact_pairs

    return rival_contact_pairs


def test_concurrent_asymmetric_and_gap(study):
    a = [0, 1, True, False]
    b = [1, 2, True, True]
    data = study.classify([[a, b], [a, b], [], [b]], 1)
    contacts = data["contacts"]
    assert (contacts["ticks"], contacts["pair_ticks"], contacts["bouts"]) == (3, 5, 3)
    assert contacts["first_peers"] == [0, 2]
    assert data["impacts"]["intervals"] == [
        {"peer": 2, "start": 1, "end": 2},
        {"peer": 2, "start": 4, "end": 4},
    ]
    assert study.identity(contacts, data["impacts"], 2) == {"same": None, "target": None}
    assert study.identity(data["impacts"], data["impacts"], 0) == {"same": True, "target": False}


def test_counter_checks(study):
    frames = [
        {"tick": 6, "contacts": 2, "hits": [1, 1]},
        {"tick": 8, "contacts": 3, "hits": [1, 2]},
    ]
    pair = [0, 1, False, True]
    study.audit([[], [pair]], frames, 2)
    with pytest.raises(ValueError, match="invalid pair"):
        study.audit([[pair, pair], []], frames, 2)
    with pytest.raises(ValueError, match="counter"):
        study.audit([[], [[0, 1, True, False]]], frames, 2)
    with pytest.raises(ValueError, match="missing"):
        study.audit([[pair]], frames, 2)


def test_archive(study):
    root = study.RUNS / "rival-contact-pairs-r102"
    if not (root / "summary.json").exists():
        pytest.skip("private R101 and R102 records required")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", report["plan_sha256"])
    prior = study.checked(study.ROOT / "summary.json", study.REPORT)
    assert report["cpu_s"] < plan["cpu_limit"] and len(report["rows"]) == 13
    for r, p in zip(report["rows"], prior["rows"], strict=True):
        n, i = r["size"], r["slot"]
        for b in ("normal", "lift"):
            for a in ("live", "coast"):
                name = f"{n}-{i}-{b}-{a}.json"
                data = r[f"{b}-{a}"]
                trace = study.checked(root / name, data["sha256"])
                assert trace["source"] == p[b][a]["sha256"]
                rec = study.checked(study.ROOT / name, trace["source"])
                ticks = trace["ticks"]
                assert len(ticks) == 192
                study.audit(ticks, rec["frames"], n)
                for kind in ("contacts", "impacts"):
                    expected = {
                        (t, slots[1 - slots.index(i)])
                        for t, pairs in enumerate(ticks, 1)
                        for x, y, left, right in pairs
                        if i in (slots := [x, y])
                        and (kind == "contacts" or [left, right][slots.index(i)])
                    }
                    actual = {
                        (t, interval["peer"])
                        for interval in data[kind]["intervals"]
                        for t in range(interval["start"], interval["end"] + 1)
                    }
                    assert expected == actual and len(expected) == data[kind]["pair_ticks"]
                assert data["impacts"]["pair_ticks"] == p[b][a]["hits"]
    assert study.summarize(report["rows"], plan["pairs"])["totals"] == report["totals"]
