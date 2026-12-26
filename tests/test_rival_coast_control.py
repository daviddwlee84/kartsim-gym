"""R100 intervention, paired denominators and local record audit."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_coast_control

    return rival_coast_control


def test_four_decisions_first_offset_only(study):
    for k in range(0, 7):
        commands = np.ones((3, 5), dtype=int)
        study.intervene(commands, 2, k)
        expected = np.ones_like(commands)
        if k in (1, 2, 3, 4):
            expected[2, 1] = 0
        np.testing.assert_array_equal(commands, expected)


def test_clock_and_interruptions(study):
    frames = [
        {
            "tick": 50 + 2 * i,
            "hits": [5 + i, 1],
            "rescues": [1, 0],
            "contacts": 12 + i,
            "active": [True, i < 2],
            "route": [20 + i, 22],
        }
        for i in range(3)
    ]
    record = {"commands": [[1, 2], [1, 2]], "frames": frames}
    result = study.measure(record, 0, 1)
    assert result == {
        "steps": 2,
        "complete": False,
        "progress": 2,
        "hits": 2,
        "rescues": 0,
        "field": 2,
    }
    pair = study.compare({**result, "complete": True}, {**result, "hits": 0})
    assert not pair["avoided"] and study.totals([pair])["mean_m"] is None
    frames[-1]["tick"] += 2
    with pytest.raises(ValueError, match="clock"):
        study.measure(record, 0, 1)


def test_contact_incidence_not_hit_count(study):
    def arm(hits):
        return {"hits": hits, "rescues": 0, "complete": True, "progress": 10, "field": hits}

    normal = study.compare(arm(0), arm(0))
    lift = study.compare(arm(5), arm(1))
    rows = [
        {"size": n, "slot": i, "normal": normal, "lift": lift}
        for n, (count, _) in study.scale.PANEL.items()
        for i in range(count)
    ]
    panel = [[r["size"], r["slot"]] for r in rows]
    assert not study.summarize(rows, panel)["pass"]
    for row in rows:
        row["lift"] = study.compare(arm(2), arm(0))
    report = study.summarize(rows, panel)
    assert report["pass"] and report["scores"]["all"]["net_lift_specific"] == 13
    rows[0]["normal"] = study.compare(arm(0), arm(1))
    assert not study.summarize(rows, panel)["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1], panel)


def test_local_records(study):
    root = study.scale.RUNS / "rival-coast-control-r100"
    if not (root / "summary.json").exists():
        pytest.skip("private R100 run required")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.scale.checked(root / "plan.json", report["plan_sha256"])
    assert report["cpu_s"] < plan["cpu_limit"]
    for row in report["rows"]:
        n, i = row["size"], row["slot"]
        openings = set()
        for branch in ("normal", "lift"):
            prefixes = set()
            for arm in ("live", "coast"):
                stats = row[branch][arm]
                record = study.scale.checked(root / f"{n}-{i}-{branch}-{arm}.json", stats["sha256"])
                openings.add(record["opening"])
                prefixes.add(record["prefix"])
                frames = record["frames"]
                assert all(frames[-1]["active"]) and frames[0]["rescues"] == frames[-1]["rescues"]
                if arm == "live":
                    original = record["commands"][0].copy()
                    requested = list(study.actions.decode(original[i]))
                    assert requested[1] == 1
                    requested[1] = 0
                    original[i] = int(study.actions.encode(requested))
                else:
                    assert record["proposals"][:4] == [1] * 4
                    assert record["commands"][0] == original
                assert len(frames) == 33 and frames[0]["tick"] == 2 * (row["event"]["cut"] + 1)
                assert stats["hits"] == frames[-1]["hits"][i] - frames[0]["hits"][i]
                assert stats["rescues"] == frames[-1]["rescues"][i] - frames[0]["rescues"][i]
                assert stats["progress"] == frames[-1]["route"][i] - frames[0]["route"][i]
                for k, (cmd, proposed) in enumerate(
                    zip(record["commands"], record["proposals"], strict=True)
                ):
                    assert study.actions.decode(cmd[i])[1] == (
                        0 if arm == "coast" and k < 4 else proposed
                    )
            assert len(prefixes) == 1
        assert len(openings) == 1
    assert report["scores"] == study.summarize(report["rows"], plan["pairs"])["scores"]
