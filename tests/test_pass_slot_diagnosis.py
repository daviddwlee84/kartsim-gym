"""Check fixed-panel replay gates and independent passing milestones."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_slot_diagnosis

    return pass_slot_diagnosis


def test_four_cells_keep_non_triggers_separate(study):
    histories, rows = [], []
    for close, lead in [(True, True), (True, False), (False, True), (False, False)]:
        case = {"cut": 100 + len(rows), "slot": 0}
        histories.append(case)
        score = {"status": "scored", "clean_pass": close and lead, "steps": 96, "contacts": 0}
        frames = [SimpleNamespace(gap=5, distance=1, moving=True)] * 96
        frames[0] = SimpleNamespace(gap=-2, distance=8 if close else 8.1, moving=True)
        if not lead:
            frames[80] = SimpleNamespace(gap=4.99, distance=1, moving=True)
        row = study.classify({"case": case, "natural": score}, frames)
        assert (row["close"], row["lead"]) == (close, lead)
        assert row["min_final_lead_m"] == (5 if lead else 4.99)
        assert row["min_crossing_distance_m"] == (8 if close else 8.1)
        rows.append(row)
    histories.append({"cut": None, "slot": 1})
    active, missed = study.coverage(histories, rows)
    assert all(active[k] == 1 for k in ("both", "crossing_only", "held_lead_only", "neither"))
    assert missed["starts"] == missed["no_setup"] == 1 and missed["neither"] == 0
    with pytest.raises(ValueError, match="missing"):
        study.coverage(histories, rows[:-1])


@pytest.mark.parametrize("corruption", ["prefix", "outcomes", "miss", "actions"])
def test_late_mismatch_blocks_reproduction(study, monkeypatch, corruption):
    histories = [
        {"slot": 0, "delay": i, "cut": 1 if i < 7 else None, "tape_sha256": "a"} for i in range(16)
    ]
    panel = {"histories": histories, "rows": histories[:7]}
    tapes = [[[0, 0]] for _ in histories]
    race = SimpleNamespace(commands=np.zeros((1, 2, 5), dtype=int), frames=[None] * 98)

    def drive(env, expert, rival, slot, delay):
        h = histories[delay].copy()
        if corruption == "prefix" and delay == 6:
            h["prefix_sha256"] = "changed"
        if corruption == "miss" and delay == 15:
            h["cut"] = 1
        return h, race, 0

    def verify(h, *args):
        return {} if corruption == "outcomes" and h["delay"] == 6 else h

    if corruption == "actions":
        tapes[-1] = [[1, 0]]
    monkeypatch.setattr(study.r27, "drive", drive)
    monkeypatch.setattr(study.r27, "verify", verify)
    with pytest.raises(ValueError, match="different"):
        study.reproduce(None, panel, tapes, None, None)


def test_local_archive_if_present(study):
    if not (study.r27.OUT / "summary.json").exists():
        pytest.skip("no R27 archive")
    plan = json.loads((study.r27.OUT / "plan.json").read_text())
    panel, tapes = study.archive(plan["track_sha256"])
    assert len(tapes) == 16 and len(panel["rows"]) == 7 and panel["non_triggers"] == 9
    with pytest.raises(ValueError, match="incompatible"):
        study.archive("different track")
    if (study.OUT / "summary.json").exists():
        summary = json.loads((study.OUT / "summary.json").read_text())
        proof = study.read(study.OUT / "reproduced.json", summary["reproduced_sha256"])
        frozen = study.read(study.OUT / "plan.json", proof["plan_sha256"])
        assert frozen.items() >= panel.items()
        assert proof["rows"] == panel["rows"] and proof["matched_tapes"] == 16
        assert summary["cpu_seconds"] <= study.BUDGET
        assert summary["coverage"] == study.coverage(panel["histories"], summary["rows"])
        for r, original in zip(summary["rows"], proof["rows"], strict=True):
            assert r.items() >= original["natural"].items()
            distance = r["min_crossing_distance_m"]
            assert r["close"] == (distance is not None and distance <= 8)
            assert r["lead"] == (r["min_final_lead_m"] >= 5)
