"""Offline R32 attribution and archive integrity tests."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import transfer_interruptions

    return transfer_interruptions


def arm(step=None, *flags, lead=False):
    return {
        "first_interruption": None if step is None else {"step": step, "flags": list(flags)},
        "lead": lead,
        "reason": "interrupted" if step else "no_crossing",
        "contacts": 0,
        "rescues": {"ego": int("ego_rescue" in flags), "rival": int("rival_rescue" in flags)},
    }


def test_first_step_only_and_mode_specific_leads(study):
    early = arm(80, "ego_progress", "ego_rescue", lead=True)
    early["rescues"]["rival"] = 1  # Later rescue does not make a tie.
    tie = arm(81, "rival_rescue", "ego_progress", lead=True)
    result = study.attribute(
        [
            {"visible": early, "masked": arm()},
            {"visible": arm(96, "rival_progress"), "masked": tie},
            {"visible": arm(1, "ego_progress"), "masked": arm(lead=True)},
        ]
    )
    assert result["visible_masked"] == {"ego/uninterrupted": 2, "rival/tie": 1}
    visible, masked = (result[m]["held_lead"] for m in study.MODES)
    assert visible["n"] == visible["before_step_81"]["ego"] == 1
    assert visible["rescues"] == {"ego": 1, "rival": 1}
    assert masked["n"] == 2
    assert masked["steps_81_96"]["tie"] == masked["driver"]["uninterrupted"] == 1


@pytest.mark.parametrize("event", [(0, "ego_progress"), (97, "rival_rescue"), (5,), (3, "other")])
def test_reject_invalid_first_event(study, event):
    with pytest.raises(ValueError, match="invalid first"):
        study.driver(arm(*event))


@pytest.mark.parametrize("change", ["plan", "last_cell", "gate", "overall", "missing_row"])
def test_verify_before_attribution(study, monkeypatch, change):
    spec = study.registration()
    r31 = study.transfer_lead
    result = {
        "pass": False,
        "overall": {"pairs": 180},
        "cells": [{"pairs": n, "crossing": 0} for n in spec["cell_pairs"]],
    }
    saved = {**deepcopy(result), "plan_sha256": "plan", "replay_sha256": "replay"}
    plan = {"r22_plan_sha256": "parent", "r22": {}}
    ledger = {"rival": {"rows": [{}] * 180}}
    files = {spec["r31_sha256"]: saved, "plan": plan, "replay": ledger}
    monkeypatch.setattr(study, "read", lambda path, digest: files[digest])
    monkeypatch.setattr(r31, "registration", dict)
    monkeypatch.setattr(r31, "inputs", lambda spec: ({"plan_sha256": "parent"}, {}, {}))
    monkeypatch.setattr(r31, "analyze", lambda *_: result)
    monkeypatch.setattr(study, "attribute", lambda _: pytest.fail("premature attribution"))
    if change == "plan":
        plan["r22"] = {"seed": 0}
    elif change == "last_cell":
        saved["cells"][-1]["crossing"] += 1
    elif change == "gate":
        saved["pass"] = True
    elif change == "overall":
        saved["overall"]["pairs"] -= 1
    else:
        ledger["rival"]["rows"].pop()
    with pytest.raises(ValueError, match="R31"):
        study.recount(spec)


def test_local_recount_and_published_cells(study):
    r31 = study.transfer_lead
    if not all((root / "summary.json").is_file() for root in (r31.OUT, r31.R22)):
        pytest.skip("requires local R22 and R31 archives")
    result = study.recount(study.registration())
    assert not result["pass"] and not any(c["pass"] for c in result["cells"])
    lines = study.PROTOCOL.read_text().splitlines()
    for group in [*result["cells"], result["overall"]]:
        fields = [
            group.get("rival", "Total"),
            str(group.get("slot", chr(0x2013))),
            str(group["pairs"]),
        ]
        for who in ("ego", "rival", "tie", "uninterrupted"):
            fields.append(" / ".join(str(group[m]["all"]["driver"][who]) for m in study.MODES))
        assert "| " + " | ".join(fields) + " |" in lines
        assert sum(group["visible_masked"].values()) == group["pairs"]
    for mode, n in zip(study.MODES, (9, 8), strict=True):
        held = result["overall"][mode]["held_lead"]
        assert held["n"] == n
        assert held["before_step_81"] == {"ego": 2, "rival": 4, "tie": 0}
        assert not any(held["steps_81_96"].values())
        assert held["driver"]["uninterrupted"] == n - 6
