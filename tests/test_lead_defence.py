"""Verify the lead trigger, clean outcome and paired inventory."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import lead_defence

    return lead_defence


def frame(gap: float = 5, contacts=0, moving=True):
    return SimpleNamespace(gap=gap, contacts=contacts, moving=moving, distance=22)


def test_closing_requires_past_only(study):
    window = [frame(7)] + [frame() for _ in range(16)]
    assert study.closing(window)
    assert not study.closing(window[:-1])
    assert not study.closing([frame(6.99), *window[1:]])
    for bad in (frame(4.99), frame(5, 1), frame(moving=False)):
        assert not study.closing([*window[:-1], bad])


def test_lead_cannot_be_regained_or_assisted(study):
    future = [frame() for _ in range(96)]
    assert study.score(frame(), future)["clean"]
    for step, bad in [
        (0, frame(0)),
        (80, frame(4.99)),
        (95, frame(5, 1)),
        (22, frame(moving=False)),
    ]:
        trial = future.copy()
        trial[step] = bad
        assert not study.score(frame(), trial)["clean"]
    with pytest.raises(ValueError, match="short"):
        study.score(frame(), future[1:])


def test_misses_cannot_pass(study):
    histories = [
        {"slot": s, "delay": d, "status": "miss"} for s in study.SLOTS for d in study.DELAYS
    ]
    assert not study.summarize(histories, [])["pass"]
    histories[0]["status"] = "trigger"
    with pytest.raises(ValueError, match="missing"):
        study.summarize(histories, [])


@pytest.mark.parametrize("expert", [False, True])
def test_local_archive(study, expert):
    folder = study.RUNS / ("lead-defence-expert-r41" if expert else "lead-defence-r41")
    if not (folder / "summary.json").exists():
        pytest.skip("needs local paired defence runs")
    result = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(study.checked(folder / "plan.json", result["plan_sha256"]).read_bytes())
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["base"] == study.BASE
    assert plan["rival"] == (study.PARENT if expert else study.TRAINER)
    assert plan["delays"] == list(study.DELAYS) and result["cpu_s"] < plan["cpu_limit"]
    h = result["histories"]
    assert len(h) == 32 and all(len(x["commands"]) == x["steps"] <= 512 for x in h)
    totals = study.summarize(h, result["rows"])
    assert totals == {k: result[k] for k in totals}
    for row in result["rows"]:
        for m in study.MODES:
            arm = row[m]
            assert len(arm["commands"]) == 96
            assert arm["clean"] == (arm["held"] and not arm["contacts"] and not arm["interrupted"])
