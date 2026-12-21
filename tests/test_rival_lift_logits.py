"""Check matched measurement exchanges, action margins and slot-level replication."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_lift_logits

    return rival_lift_logits


def test_centering_and_margin(study):
    x = np.arange(13, dtype=float)
    y = x + np.repeat([1, -2, 7, 8, 0], study.actions.HEADS)
    assert all(h["delta"] == 0 for h in study.contrasts(x, y).values())
    y[0] += 5
    h = study.contrasts(x, y)["steer"]
    assert h["delta"] == 3.75 and h["margins"] == [1, 2] and h["choices"] == [3, 0]
    with pytest.raises(ValueError, match="invalid"):
        study.contrasts(x, y[:-1])


def test_stop_before_first_impact_or_rescue(study):
    records = [
        {"frames": [{"active": [True] * 3, "rescues": [0] * 3, "hits": [0] * 3} for _ in range(20)]}
        for _ in range(2)
    ]
    event = {"cut": 2, "rival": 1}
    records[0]["frames"][3]["hits"][2] = 1
    assert list(study.offsets(records, 0, event)) == list(range(3, 18))
    records[1]["frames"][6]["hits"][1] = 1
    assert list(study.offsets(records, 0, event)) == [3, 4, 5]
    records[0]["frames"][4]["rescues"][0] = 1
    assert list(study.offsets(records, 0, event)) == [3]


def test_hold_ego_and_count_fixed(study, monkeypatch):
    observed = []

    def fake(_, obs):
        observed.append((obs["state"], obs["mask"].sum(), obs["peers"][0]))
        return np.zeros(13)

    monkeypatch.setattr(study, "query", fake)
    anchors = [{"state": x, "mask": np.array([True]), "peers": np.array([x])} for x in (1, 2)]
    study.probe(None, anchors, [0, 0])
    assert observed == [(x, 1, y) for x in (1, 2) for y in (1, 2, 0, 0)]
    anchors[0]["mask"][0] = False
    with pytest.raises(ValueError, match="count"):
        study.probe(None, anchors, [0, 0])


def test_multiple_samples_cannot_substitute_for_slots(study):
    pairs = [[n, i] for n in (3, 5, 8) for i in (0, 1)]

    def anchor(delta):
        return {
            "heads": {
                k: {"choices": [0, 0], "delta": delta if k == "accel" else 0}
                for k in study.actions.HEAD_NAMES
            }
        }

    rows = [
        {"size": n, "slot": i, "samples": [{"anchors": [anchor(1), anchor(1)]} for _ in range(3)]}
        for n, i in pairs
    ]
    assert study.summarize(rows, pairs)["pass"]
    for r in rows[0]["samples"]:
        r["anchors"][0] = anchor(study.EPS)
    assert not study.summarize(rows, pairs)["pass"]
    with pytest.raises(ValueError, match="panel"):
        study.summarize(rows[:-1], pairs)


def test_local_inputs(study):
    if not (study.ROOT / "summary.json").is_file():
        pytest.skip("requires R93")
    _, plan, _, _, selected = study.inputs()
    assert len(plan["pairs"]) == len(selected) == 13
    assert [sum(r["size"] == n for r in selected) for n in study.SIZES] == [2, 4, 7]


def test_archive(study):
    root = study.RUNS / "rival-lift-logits-r96"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R96")
    report = json.loads((root / "summary.json").read_bytes())
    _, plan, _, _, source = study.inputs()
    assert study.read(root / "plan.json", report["plan_sha256"]) == plan
    assert report["cpu_s"] < plan["cpu_limit"]
    assert sum(len(r["samples"]) for r in report["rows"]) == 184
    for row, original in zip(report["rows"], source, strict=True):
        assert row["cut"] == original["event"]["cut"]
        for k, sample in enumerate(row["samples"], 1):
            assert k == sample["offset"] and len(sample["anchors"]) == 2
            for idx, anchor in enumerate(sample["anchors"]):
                assert anchor["presence"][0] == anchor["presence"][1]
                start = 0
                for h, width, choice in zip(
                    plan["heads"],
                    study.actions.HEADS,
                    study.actions.decode(sample["command"]),
                    strict=True,
                ):
                    parts = np.array(anchor["scores"])[:, start : start + width]
                    start += width
                    delta = parts[1] - parts[0]
                    stats = anchor["heads"][h]
                    assert stats["delta"] == pytest.approx(max(abs(delta - delta.mean())))
                    assert (
                        stats["choices"] == list(parts.argmax(1))
                        and stats["choices"][idx] == choice
                    )
                    for scores, margin in zip(parts, stats["margins"], strict=True):
                        best, second = sorted(scores, reverse=True)[:2]
                        assert margin == pytest.approx(best - second)
    assert all(report[k] == v for k, v in study.summarize(report["rows"], plan["pairs"]).items())
