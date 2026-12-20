"""Keep the selected directions, exact controls and kart-specific rescue counts."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import strict_stability

    return strict_stability


def test_screen_keeps_only_recurring_unopposed_changes(study):
    signs = [(1, 1, 1), (-1, 0, -1), (1, 1, -1), (0, 1, 0)] + [(0, 0, 0)] * 55
    rows = []
    for i, values in enumerate(signs):
        changes = dict(zip(study.SEEDS, values, strict=True))
        rows.append({"track": str(i), "changes": changes, "category": study.classify(changes)})
    reference = {"report_sha256": study.REPORT, "rows": rows}
    assert set(study.selection(reference)) == {"0", "1"}
    rows[0]["category"] = "unchanged"
    with pytest.raises(ValueError, match="category"):
        study.selection(reference)
    rows.pop()
    with pytest.raises(ValueError, match="grid"):
        study.selection(reference)


@pytest.fixture
def grid(study):
    selected = {"road": dict.fromkeys(study.SEEDS, 1)}
    rows = [
        {
            "track": "road",
            "kart": kart,
            "seed": seed,
            "model": arm,
            "outcome": "finished",
            "rescues": int(arm == "parent" and (kart != 83 or seed == 221)),
        }
        for kart, seed, arm in product(study.KARTS, study.SEEDS, study.MODELS)
    ]
    return rows, selected


def test_absolute_success_does_not_imply_repeated_advantage(study, grid):
    cells = study.summarize(*grid)["road"]
    assert cells[0]["same_direction"] and cells[1398]["same_direction"]
    assert not cells[83]["same_direction"]
    assert cells[83]["category"] == "single_gain"
    assert cells[83]["strict"]["candidate"] == list(study.SEEDS)


def test_reject_malformed_or_unmatched_controls(study, grid):
    rows, selected = grid
    for bad in (rows[1:], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="grid"):
            study.summarize(bad, selected)
    rows[0]["rescues"] = False
    with pytest.raises(ValueError, match="rescue"):
        study.summarize(rows, selected)
    rows[0]["rescues"] = 0
    with pytest.raises(ValueError, match="practice"):
        study.summarize(rows, selected)


@pytest.mark.parametrize("field,value", [("kart", 1398), ("end", 0), ("events", [4]), ("steps", 3)])
def test_reject_bad_terminal_log(study, field, value):
    log = {"kart": 83, "steps": 2, "ticks": 4, "start": 0, "end": 1, "events": [3]}
    assert study.check_counter(log, 83, 2) == [3]
    with pytest.raises(ValueError, match="counter"):
        study.check_counter({**log, field: value}, 83, 2)


def test_practice_finish_requires_exact_actions_and_rescues(study):
    row = {"seconds": 1.0, "outcome": "finished", "progress_m": 35.0, "decisions": 2, "rescues": 0}
    ref = {**row, "actions": [3, 4]}
    study.check_control(row, [3, 4], ref)
    for bad, cmd in [
        ({**row, "rescues": 1}, [3, 4]),
        (row, [3, 5]),
        ({**row, "seconds": 1.1}, [3, 4]),
    ]:
        with pytest.raises(ValueError, match="practice"):
            study.check_control(bad, cmd, ref)
