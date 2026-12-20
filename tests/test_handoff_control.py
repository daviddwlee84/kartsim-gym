"""Separate handoff motion failures from ordinary pass misses."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import handoff_control

    return handoff_control


@pytest.mark.parametrize("slot", [0, 1])
def test_interruption_side_and_threshold(study, slot):
    before = {"route_m": np.zeros(2), "rescues": np.array([1, 1])}
    after = {"route_m": np.full(2, 0.32), "rescues": np.array([1, 1])}
    assert study.interruption_flags(before, after, slot) == []
    after["route_m"][slot] = 0.319
    after["rescues"][1 - slot] += 1
    assert study.interruption_flags(before, after, slot) == ["ego_progress", "rival_rescue"]
    assert study.interruption_flags(before, after, 1 - slot) == ["ego_rescue", "rival_progress"]


@pytest.mark.parametrize("reason", ["clean", "contact", "no_lead", "no_crossing", "interrupted"])
def test_non_overlapping_reasons(study, reason):
    frames = [SimpleNamespace(moving=True, gap=5, distance=8) for _ in range(study.HORIZON)]
    if reason != "no_crossing":
        frames[0].gap = -2
    if reason == "no_lead":
        frames[-study.HOLD].gap = 4.99
    if reason == "interrupted":
        frames[-1].moving = False
    score = {
        "steps": study.HORIZON,
        "contacts": int(reason == "contact"),
        "status": "interrupted" if reason == "interrupted" else "scored",
        "clean_pass": reason == "clean",
    }
    assert study.diagnose(frames, score)["reason"] == reason
    with pytest.raises(ValueError, match="inconsistent"):
        study.diagnose(frames, {**score, "clean_pass": not score["clean_pass"]})
    with pytest.raises(ValueError, match="incomplete"):
        study.diagnose(frames[:-1], score)


def test_do_not_drop_or_reuse_prefix(study):
    case = {"slot": 0, "prefix_sha256": "a"}
    for cases, rows in [
        ([case], []),
        ([case, case], [case, case]),
        ([case], [{**case, "slot": 1}]),
    ]:
        with pytest.raises(ValueError, match="grid"):
            study.summarize(cases, rows)
