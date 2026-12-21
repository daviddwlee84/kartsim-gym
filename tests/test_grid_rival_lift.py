"""Check identity matching, rival-only edits and post-contact exclusion."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import grid_rival_lift

    return grid_rival_lift


def test_unique_reciprocal_distance(study):
    peers = np.zeros((3, 7, 8))
    mask = np.zeros((3, 7), bool)
    mask[:, :2] = True
    peers[:, :, 0][:, :2] = np.array([[6, 14], [8, 14], [-6, 8]]) / 30
    peers[0, 0, 3] = -2 / 60
    obs = {"peers": peers, "active": np.ones(3, bool), "mask": mask}
    assert study.approach(obs, 0)["rival"] == 2
    peers[1, 0, 0] = 6 / 30
    assert study.approach(obs, 0) is None
    peers[1, 0, 0] = 8 / 30
    peers[0, 0, 3] = 0
    assert study.approach(obs, 0) is None


def example(study):
    records = {}
    details = {}
    for arm in study.ARMS:
        lift = arm.endswith("_lift")
        frames = [
            {
                "active": [True, True],
                "route": [0, 6 + int(arm == "visible_lift" and k > 0)],
                "hits": [0, 0],
                "rescues": [0, 0],
            }
            for k in range(17)
        ]
        commands = [[int(arm == "visible_lift" and k == 2), 0 if lift else 3] for k in range(16)]
        records[arm] = {"frames": frames, "commands": commands}
        details[arm] = {"proposals": [3] * 16, "speeds": [30] + [29 if lift else 30] * 15}
    return records, details, {"cut": 0, "rival": 1}


def test_only_preimpact_responses(study):
    records, details, event = example(study)
    result = study.compare(records, details, 0, event)
    assert result["spacing"] == 1 and result["modes"]["visible"]["response"] == 2
    assert result["modes"]["presence"]["response"] is None
    records["visible_lift"]["frames"][2]["hits"][0] = 1
    assert study.compare(records, details, 0, event)["modes"]["visible"]["response"] is None
    records["visible_lift"]["commands"][0][0] = 1
    with pytest.raises(ValueError, match="rival only"):
        study.compare(records, details, 0, event)


def test_noop_and_missing(study):
    records, _, _ = example(study)
    same = records["visible_lift"]
    assert study.check_lift(same, same, 0, 1, [0] * 16) is None
    rows = [{"size": n, "slot": i, "event": None} for n in (3, 5, 8) for i in range(n)]
    result = study.summarize(rows)
    assert not result["pass"] and sum(s["miss"] for s in result["scores"].values()) == 16
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1])


def test_throttle_change_alone_does_not_prove_slowing(study):
    records, details, event = example(study)
    details["presence_lift"]["speeds"] = details["presence"]["speeds"]
    result = study.compare(records, details, 0, event)
    assert result["modes"]["presence"]["first"] == 0
    assert result["spacing"] is None


def test_each_size_must_retain_all_strict_seats_and_contacts(study):
    rows = []
    for n in (3, 5, 8):
        for i in range(n):
            records, details, event = example(study)
            for arm in study.ARMS:
                details[arm].update(impacts=1, contacts=2, strict=list(range(n)))
            rows.append(
                {
                    "size": n,
                    "slot": i,
                    "event": event,
                    "details": details,
                    **study.compare(records, details, 0, event),
                }
            )
    assert study.summarize(rows)["pass"]
    lifted = rows[0]["details"]["visible_lift"]
    lifted["contacts"] += 1
    assert not study.summarize(rows)["pass"]
    lifted["contacts"] -= 1
    lifted["strict"].remove(2)
    result = study.summarize(rows)
    assert not result["pass"] and result["scores"]["3"]["lost"] == [[0, 2]]


def test_sources(study):
    if not (study.ROOT / "summary.json").is_file():
        pytest.skip("requires R92")
    _, plan, _, _, refs = study.inputs()
    assert plan["pairs"] == [[n, i] for n in (3, 5, 8) for i in range(n)] and len(refs) == 16


def test_archive(study):
    root = study.RUNS / "grid-rival-lift-r93"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R93")
    report = json.loads((root / "summary.json").read_bytes())
    _, plan, _, _, refs = study.inputs()
    assert (
        study.read(root / "plan.json", report["plan_sha256"]) == plan
        and report["cpu_s"] < plan["cpu_limit"]
    )
    for r, ref in zip(report["rows"], refs, strict=True):
        n, i = r["size"], r["slot"]
        assert (n, i) == (ref["size"], ref["slot"])
        if r["event"] is None:
            continue
        event = r["event"]
        j, cut = event["rival"], event["cut"]
        assert cut >= 128 and j != i and 4 <= event["forward"] <= 15 and event["closing"] >= 0.5
        records = {}
        for arm, detail in r["details"].items():
            file = (
                study.grid.order.ROOT / f"{n}-{i}-set.json"
                if arm == "visible"
                else root / f"{n}-{i}-{arm}.json"
            )
            rec = study.read(file, detail["sha256"])
            records[arm] = rec
            assert all(detail[k] == v for k, v in study.grid.order.grid.classify(rec, n, i).items())
        assert r["details"]["visible"]["sha256"] == ref["sha256"]
        assert all(
            v["frames"][: cut + 1] == records["visible"]["frames"][: cut + 1]
            and v["commands"][:cut] == records["visible"]["commands"][:cut]
            for v in records.values()
        )
        for mode in ("visible", "presence"):
            a, b = records[mode], records[mode + "_lift"]
            response = r["modes"][mode]["response"]
            if response is not None:
                assert cut <= r["modes"][mode]["first"] < response < cut + 16
                assert a["commands"][response][i] != b["commands"][response][i]
                assert all(
                    f["frames"][response][key][s] == f["frames"][cut][key][s]
                    for f in (a, b)
                    for key in ("hits", "rescues")
                    for s in (i, j)
                )
        if r["spacing"] is not None:
            gaps = {
                arm: np.mean(
                    [f["route"][j] - f["route"][i] for f in rec["frames"][cut + 1 : cut + 17]]
                )
                for arm, rec in records.items()
            }
            assert r["spacing"] == pytest.approx(
                gaps["visible_lift"] - gaps["visible"] - gaps["presence_lift"] + gaps["presence"]
            )
        assert all(r[k] == v for k, v in study.compare(records, r["details"], i, event).items())
    assert all(report[k] == v for k, v in study.summarize(report["rows"]).items())
