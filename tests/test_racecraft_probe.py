"""Behavioral denominators and observation-only interventions on synthetic races."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import racecraft_probe

    return racecraft_probe


def frame(probe, gap):
    return probe.Frame(gap, -gap, 0, 0, 1, 0, True)


def setup_run(probe, side):
    return [frame(probe, side * gap) for gap in np.linspace(12, 8, probe.HOLD).tolist()]


def test_presence_keeps_mask_and_records_true_geometry(probe):
    obs = {
        "active": np.ones(2, dtype=bool),
        "mask": np.array([[True, False], [True, False]]),
        "peers": np.ones((2, 2, 8)),
        "state": np.ones((2, 82)),
    }
    obs["peers"][1, 0, :3] = [0.25, 0, 0]
    race = probe.ObservedRace(None, slot=1, presence=True)
    info = {"route_m": np.array([8, 0]), "rescues": np.zeros(2), "contacts": 0}
    race.observe(obs, info)
    view = race.observe(obs, {**info, "route_m": np.array([9, 1])})
    assert race.frames[-1].trailing and race.frames[-1].forward == 7.5
    assert view["mask"] is obs["mask"] and view["state"] is obs["state"]
    assert not view["peers"][1].any() and obs["peers"][1].any()
    np.testing.assert_array_equal(view["peers"][0], obs["peers"][0])
    race.observe(obs, {**info, "route_m": np.array([10, 2]), "rescues": np.array([1, 0])})
    assert not race.frames[-1].moving
    race.observe({**obs, "active": np.array([False, True])}, info)
    assert len(race.frames) == 3


def test_following_requires_unbroken_alignment_not_just_route_order(probe):
    f = frame(probe, -10)
    for off in (replace(f, right=3), replace(f, forward=-10), replace(f, alignment=0.5)):
        stats = probe.measure([f] * 15 + [off] + [f] * 16)
        assert stats["behind"] == 32
        assert (stats["following"], stats["bouts"], stats["longest"]) == (16, 1, 16)
    assert probe.measure([replace(f, moving=False)] * 20)["behind"] == 0


def test_pass_requires_closing_real_crossover_and_held_lead(probe):
    setup = setup_run(probe, -1)
    cross, lead = frame(probe, 0), frame(probe, 8)
    future = [cross] + [lead] * 95
    assert probe.measure(setup + future)["pass"] == [
        {"start": 0, "status": "scored", "success": True, "clean": True}
    ]
    assert not probe.measure(setup[::-1] + future)["pass"]
    assert not probe.measure(setup + [lead] * 96)["pass"][0]["success"]
    assert not probe.measure(setup + [cross] * 81 + [lead] * 15)["pass"][0]["success"]
    contact = probe.measure(setup + future[:-1] + [replace(lead, contacts=1)])
    assert contact["pass"][0]["success"] and not contact["pass"][0]["clean"]


def test_defense_censors_interruptions_and_rejects_a_retake(probe):
    setup = setup_run(probe, 1)
    lead, lost = frame(probe, 7), frame(probe, -6)
    assert probe.measure(setup + [lead] * 95)["retain"][0]["status"] == "short"
    stopped = setup + [replace(lead, moving=False)] + [lead] * 95
    assert probe.measure(stopped)["retain"][0]["status"] == "interrupted"
    assert not probe.measure(setup + [lost] * 16 + [lead] * 80)["retain"][0]["success"]
    events = probe.measure((setup + [lead] * 96) * 2)["retain"]
    assert [e["start"] for e in events if e["success"]] == [0, 112]


def test_historical_control_gate_checks_entire_rows(probe):
    rows = [
        {"draft": True, "rival": i, "slot": slot, "mode": mode, "contacts": 1}
        for i, slot, mode in product(range(4), (0, 1), ("visible", "masked"))
    ]
    reference = {"rows": [*rows, {"draft": False}]}
    probe.verify_controls(reference, rows[::-1])
    for bad in (rows[:-1], [*rows[:-1], {**rows[-1], "contacts": 0}]):
        with pytest.raises(ValueError, match="controls differ"):
            probe.verify_controls(reference, bad)


def test_rival_dnf_never_earns_credit_and_removes_matched_pair(probe):
    rows = [
        {
            "rival": i,
            "slot": slot,
            "mode": mode,
            "ms": {"driver": 100, "rival": 99},
            "winner": "rival",
            "contacts": 1,
            "behavior": probe.measure([]),
        }
        for i, slot, mode in product(range(4), (0, 1), probe.MODES)
    ]
    rows[0]["ms"]["rival"] = None
    rows[0]["winner"] = "driver"
    for row in rows[:2]:
        row["behavior"] = probe.measure(setup_run(probe, 1) + [frame(probe, 8)] * 96)
    stats = probe.summarize(rows)
    assert stats["visible"]["rival_dnf"] == 1
    for cell in stats.values():
        assert cell["wins_both_finish"] == 0 and cell["matched"] == 7
        assert cell["retain"]["exposed"] == cell["retain"]["success"] == 0
        assert cell["contacts"] == 8
    with pytest.raises(ValueError, match="duplicate"):
        probe.summarize([*rows[:-1], rows[0]])
