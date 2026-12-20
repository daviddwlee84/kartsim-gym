"""Disjoint selection and both parts of the R36 paired gate."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import absolute_following

    return absolute_following


def test_exclude_before_ranking_per_slot(study):
    histories = [
        {"slot": s, "prefix_sha256": f"{s}{i}", "cut": 100 - i}
        for s in (1, 0)
        for i in reversed(range(7))
    ]
    histories.append({"slot": 0, "delay": 13, "cut": None})
    excluded = [f"{s}{i}" for s in (0, 1) for i in (0, 2, 4)]
    grid = study.select(histories, excluded)
    assert grid == study.select(histories[::-1], excluded[::-1])
    assert grid[0]["nontriggers"] == [13]
    for s, group in enumerate(grid):
        assert [c["prefix_sha256"] for c in group["cases"]] == [f"{s}{i}" for i in (1, 3, 5)]
        assert group["unselected"] == 1
    for invalid in (excluded[:-1], [*excluded[:-1], "00"], [*excluded[:-1], "99"]):
        with pytest.raises(ValueError, match="six distinct"):
            study.select(histories, invalid)
    with pytest.raises(ValueError, match="insufficient"):
        study.select(histories[2:], excluded)


@pytest.fixture
def grid(study):
    def arm(pulse, following=False):
        values = dict.fromkeys(study.r35.METRES + study.r35.COUNTS, 0)
        values.update(rival16=18 if pulse else 20, streak=following, following=following)
        return {"values": values, "edits": [1] if pulse else []}

    selected = [{"slot": s, "prefix_sha256": f"{s}{i}"} for s in (0, 1) for i in range(3)]
    rows = [
        {
            **case,
            "seed": seed,
            "control": {"visible": arm(False), "masked": arm(False)},
            "pulse": {"visible": arm(True, seed == 161), "masked": arm(True)},
        }
        for case in selected
        for seed in study.r35.SEEDS
    ]
    return selected, rows


def test_both_following_comparisons_required_in_each_slot(study, grid):
    selected, rows = grid
    assert study.summarize(*grid)["pass"]
    for r in rows[9:]:
        r["control"]["masked"]["values"]["following"] = True
        r["pulse"]["masked"]["values"]["following"] = r["seed"] == 161
    result = study.summarize(selected, rows)
    first, second = result["slots"]
    assert first["pass"] and not second["pass"] and not result["pass"]
    assert second["contrast"]["following"] > 0 and second["absolute"]["following"] == 0
    for r in rows[9:]:
        r["control"]["masked"]["values"]["following"] = False
        r["pulse"]["masked"]["values"]["following"] = False
        r["control"]["visible"]["values"]["following"] = r["seed"] == 161
    second = study.summarize(*grid)["slots"][1]
    assert second["absolute"]["following"] > 0 and second["contrast"]["following"] == 0
    assert not second["pass"]


@pytest.mark.parametrize("key", ["contacts", "interrupted"])
@pytest.mark.parametrize("failure", ["absolute", "contrast"])
def test_extra_cost_cannot_hide_in_other_comparison(study, grid, key, failure):
    row = grid[1][1]
    if failure == "absolute":
        row["control"]["visible"]["values"][key] = 1
        row["pulse"]["visible"]["values"][key] = 1
    else:
        row["control"]["masked"]["values"][key] = 1
    result = study.summarize(*grid)
    slot = result["slots"][0]
    assert slot[failure][key] == 1
    assert slot["absolute"][key] + slot["contrast"][key] == 1
    assert not slot["pass"] and not result["pass"]


def test_no_ops_stay_and_incomplete_blocks_without_imputation(study, grid):
    rows = grid[1]
    rows[1]["pulse"] = rows[1]["control"].copy()
    slot = study.summarize(*grid)["slots"][0]
    assert slot["pass"] and slot["complete"] == 9 and slot["visible"]["no_edits"] == 1
    missing = {"missing_at": 32, "values": None, "edits": [1]}
    rows[2]["pulse"]["masked"] = missing
    slot = study.summarize(*grid)["slots"][0]
    assert slot["complete"] == 8 and slot["absolute"]["following"] == 3 and not slot["pass"]
    for r in rows[:9]:
        r["pulse"]["masked"] = missing
    slot = study.summarize(*grid)["slots"][0]
    assert slot["planned"] == slot["masked"]["missing"] == 9 and slot["complete"] == 0
    assert slot["absolute"]["following"] is None and not slot["pass"]
    rows.pop()
    with pytest.raises(ValueError, match="grid"):
        study.summarize(*grid)


@pytest.mark.parametrize("mode", ["visible", "masked"])
def test_slowing_must_hold_in_each_mode(study, grid, mode):
    for row in grid[1][:9]:
        row["pulse"][mode]["values"]["rival16"] = row["control"][mode]["values"]["rival16"]
    slot = study.summarize(*grid)["slots"][0]
    assert slot[mode]["delta"]["rival16"] == 0 and not slot["pass"]


def test_local_recount(study):
    required = (
        study.OUT / "summary.json",
        study.r35.OUT / "summary.json",
        study.r35.OUT / "plan.json",
        study.r35.r23.R22 / "panel.json",
    )
    if not all(path.is_file() for path in required):
        pytest.skip("requires private R22 panel and R35/R36 archives")
    study.recount(study.OUT)
