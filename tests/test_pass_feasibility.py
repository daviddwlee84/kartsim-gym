"""Exercise the training-only feasibility ledger without driving or loading checkpoints."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_feasibility

    return pass_feasibility


def test_pulses_are_short_legal_and_hand_back_to_live_expert(study):
    assert len(set(study.PULSES.values())) == len(study.PULSES) == 12
    assert study.PULSES["R2-return"] == (2, 2, 1, 1)
    for tape in (*study.PULSES.values(), ()):
        assert len(tape) <= 16 and set(tape) <= {1, 2}
        driver = study.assisted(np.asarray, tape)
        for step in range(96):
            state = np.array([[0, 0, step % 2, 1, 0]])
            command = driver(state)
            assert (command < actions.HEADS).all() and (command >= 0).all()
            assert not state[0, :2].any()
            if step < len(tape):
                assert command.tolist() == [[tape[step], 1, step % 2, 1, 0]]
            else:
                np.testing.assert_array_equal(command, state)


@pytest.fixture
def panel(study):
    histories = [
        {"hold": h, "slot": s, "included": [10] if not h else [], "omitted": []}
        for h, s in product(study.HOLDS, study.SLOTS)
    ]
    cases = [
        {"slot": s, "hold": 0, "start": 10, "cut": 25, "prefix_sha256": str(s)} for s in (0, 1)
    ]
    miss = {"status": "scored", "steps": 96, "contacts": 0, "clean_pass": False}
    rows = [
        {
            **case,
            **{k: miss.copy() for k in study.calibration.ARMS},
            "pulses": {k: miss.copy() for k in study.PULSES},
        }
        for case in cases
    ]
    return histories, cases, rows


def test_oracle_is_not_a_fixed_control_and_yield_vetoes(study, panel):
    _, _, rows = panel
    rows[0]["pulses"]["L2"]["clean_pass"] = True
    rows[1]["pulses"]["R2"]["clean_pass"] = True
    result = study.summarize(*panel)
    assert [s["oracle_clean"] for s in result["coverage"]] == [1, 1]
    assert [s["no_setup"] for s in result["coverage"]] == [8, 8]
    assert not result["pass"] and not result["both_slots"]
    rows[1]["pulses"]["L2"]["clean_pass"] = True
    result = study.summarize(*panel)
    assert result["both_slots"] == ["L2"] and result["pass"]
    assert result["coverage"][1]["oracle_clean"] == 1
    rows[0]["yield"]["clean_pass"] = True
    assert not study.summarize(*panel)["pass"]


def test_no_gate_from_missing_or_unmatched_windows(study, panel):
    histories, cases, rows = panel
    with pytest.raises(ValueError):
        study.summarize(histories, cases, rows[:1])
    with pytest.raises(ValueError, match="frozen scenario"):
        study.summarize(histories, cases, rows[::-1])
    del rows[1]["pulses"]["L2"]
    with pytest.raises(ValueError, match="incomplete pulse menu"):
        study.summarize(*panel)


@pytest.mark.parametrize(
    "status,steps,cost", [("short", 95, 0), ("interrupted", 96, 0), ("scored", 96, 1)]
)
def test_invalid_clean_rejected(study, panel, status, steps, cost):
    panel[2][0]["pulses"]["R8"].update(status=status, steps=steps, contacts=cost, clean_pass=True)
    with pytest.raises(ValueError, match="invalid pass outcome"):
        study.summarize(*panel)
