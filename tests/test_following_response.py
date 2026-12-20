"""Synthetic tests for the R35 paired training probe; no JS or private inputs."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import following_response

    return following_response


def test_freeze_by_hash_not_projected_lead_or_order(study):
    n = study.registration()["per_slot"]
    starts = [
        {"slot": s, "cut": i, "prefix_sha256": f"{s}{i}", "geometry": {"eligible": i == 4}}
        for s in (1, 0)
        for i in (4, 1, 3, 2)
    ]
    starts.append({"slot": 1, "delay": -1, "cut": None})
    grid = study.select(starts, n)
    assert grid == study.select(starts[::-1], n)
    assert grid[1]["nontriggers"] == [-1]
    for g in grid:
        assert [c["cut"] for c in g["cases"]] == [1, 2, 3]
        assert g["unselected"] == 1
    with pytest.raises(ValueError, match="insufficient"):
        study.select(starts, 5)


@pytest.mark.parametrize("slot", [0, 1])
def test_edit_one_head_on_exact_steps_and_count_no_ops(study, slot):
    command = np.array([[3, 1, 0, 1, 0], [2, 0, 1, 0, 1]])
    expected = command.copy()
    expected[1 - slot, 1] = 2
    for t in (0, 17, 96):
        assert not study.intervene(command, slot, t)
    for t in (1, 16):
        live = command.copy()
        assert study.intervene(live, slot, t)
        np.testing.assert_array_equal(live, expected)
        assert not study.intervene(live, slot, t)


@pytest.mark.parametrize("slot", [0, 1])
def test_measure_excludes_cut_and_keeps_disqualified_streak(study, slot):
    infos, frames = [], []
    for step in range(97):
        route = np.array([100 + step, 120 + step], dtype=np.float32)
        infos.append({"route_m": route[::-1] if slot else route})
        frames.append(SimpleNamespace(distance=22 if step <= 15 else 23, gap=-20))
    result = {"contacts": 0, "first_interruption": None, "clean_pass": False}
    assert not study.measure(infos, frames, slot, result)["streak"]
    frames[16].distance = 22
    infos[16]["route_m"][1 - slot] -= 2
    frames[16].gap = -18
    values = study.measure(infos, frames, slot, result)
    assert values["following"] and values["gap16"] == 18
    assert values["rival16"] == 14 and values["ego16"] == 16
    assert values["ego96"] == values["rival96"] == 96
    result["first_interruption"] = {"step": 96}
    values = study.measure(infos, frames, slot, result)
    assert values["streak"] and not values["following"]


def pair(study):
    def arm(progress, following):
        values = dict.fromkeys(study.METRES + study.COUNTS, 0)
        values.update(rival16=progress, following=following, streak=following)
        return {"values": values, "edits": [1]}

    return {
        "control": {"visible": arm(19, True), "masked": arm(16, False)},
        "pulse": {"visible": arm(17, True), "masked": arm(15, False)},
    }


def test_gate_uses_own_control_not_raw_pulse(study):
    row = pair(study)
    report = study.compare([row])
    assert report["contrast"]["rival16"] == -1
    assert report["signs"]["following"] == [0, 1, 0]
    assert not report["pass"]
    row["control"]["visible"]["values"]["following"] = False
    assert study.compare([row])["pass"]
    for key in ("contacts", "interrupted"):
        row["pulse"]["visible"]["values"][key] = 1
        assert not study.compare([row])["pass"]
        row["pulse"]["visible"]["values"][key] = 0
    row["pulse"]["masked"] = {**row["control"]["masked"], "edits": []}
    report = study.compare([row])
    assert report["masked"]["no_edits"] == 1
    assert report["masked"]["signs"]["rival16"] == [0, 1, 0]
    assert not report["pass"]


def test_missing_not_imputed_or_replaced(study):
    row = pair(study)
    row["pulse"]["visible"]["values"] = None
    report = study.compare([row])
    assert report["planned"] == report["visible"]["missing"] == 1
    assert report["complete"] == 0 and report["masked"]["missing"] == 0
    assert report["contrast"]["following"] is None and not report["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize([{"slot": 1, "prefix_sha256": "a"}], [])


def test_reject_drift_before_pulse(study, monkeypatch):
    key = {"slot": 0, "prefix_sha256": "a"}
    monkeypatch.setattr(study, "restore", lambda *_: (object(), {}))
    calls = []

    def drive(*args, pulse):
        calls.append(pulse)
        return {"original": {}, "result": {"contacts": 1}}

    monkeypatch.setattr(study, "drive", drive)
    reference = {"controls": [key], "rows": [{**key, "seed": 161, "visible": {}, "masked": {}}]}
    with pytest.raises(ValueError, match="unreproduced"):
        study.controls(None, [key], None, None, {161: None}, reference, reference)
    assert calls == [False, False]


def test_local_recount(study):
    if not (study.OUT / "summary.json").is_file() or not (study.r23.R22 / "panel.json").is_file():
        pytest.skip("requires the local R22 panel and R35 run")
    study.verify_archive(study.OUT)
