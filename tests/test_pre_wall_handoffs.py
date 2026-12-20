"""Verify pre-wall timing, student resumption and the paired gate."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pre_wall_handoffs

    return pre_wall_handoffs


def test_first_observation_not_first_disagreement(study):
    states = np.zeros((140, 82), dtype=np.float32)
    with pytest.raises(ValueError, match="missing"):
        study.first_wall(states)
    states[[119, 136], study.WALL] = 1
    assert study.first_wall(states) == 119
    states[63, study.WALL] = 1
    with pytest.raises(ValueError, match="early"):
        study.first_wall(states)


@pytest.mark.parametrize("duration", [1, 8, 32, None])
def test_exact_return_to_live_student(study, duration):
    def student(obs):
        return np.asarray([study.actions.decode(int(obs[0]))])

    def teacher(obs):
        return student([obs[0] + 1])

    driver = study.Intervention([2, 3, 0], 2, duration, student, teacher)
    got = [int(study.actions.encode(driver([i]))[0]) for i in range(40)]
    end = 40 if duration is None else 2 + duration
    assert got == [2, 3, *range(3, end + 1), *range(end, 40)]
    assert driver.changes == list(range(2, end))
    noop = study.Intervention([0], 0, duration, student, student)
    noop([0])
    assert not noop.changes


def test_common_clock_includes_reference_step_and_censors_short_runs(study):
    packets = [(0, np.zeros(82, dtype=np.float32), float(i)) for i in range(201)]
    for i in (99, 100, 196, 197):
        packets[i][1][study.WALL] = 1
    result = study.window(packets, [391, 392], 100)
    assert result == {
        "first_wall": 99,
        "observed": 196,
        "flags": 3,
        "early_rescues": 1,
        "progress_m": 196.0,
    }
    assert study.window(packets[:196], [], 100)["progress_m"] is None


def synthetic(study):
    bases = [
        {
            "seed": s,
            "outcome": "noProgress",
            "wall": 120,
            "prefixes": {str(lead): str(120 - lead) for lead in study.LEADS},
        }
        for s in study.SEEDS
    ]
    rows = [
        {
            "seed": s,
            "lead": lead,
            "duration": d,
            "cut": 120 - lead,
            "prefix": str(120 - lead),
            "decisions": 300,
            "outcome": "finished" if d is None else "noProgress",
            "events": [],
            "changes": [120 - lead],
        }
        for s, lead, d in product(study.SEEDS, study.LEADS, study.DURATIONS)
    ]
    return bases, rows


def test_bounded_gain_needs_same_cell_and_two_resumptions(study):
    bases, rows = synthetic(study)
    assert not study.summarize(bases, rows)["pass"]
    trial = [r for r in rows if r["duration"] == 8 and r["lead"] == 32]
    for r in trial[:2]:
        r["outcome"] = "finished"
    assert study.summarize(bases, rows)["pass"]
    trial[1]["decisions"] = trial[1]["cut"] + 8
    assert not study.summarize(bases, rows)["pass"]
    trial[1]["decisions"] = 300
    trial[1]["events"] = [250]
    assert not study.summarize(bases, rows)["pass"]
    trial[1]["events"] = []
    next(r for r in rows if r["duration"] == 8 and r["lead"] == 0 and r["seed"] == 283)[
        "outcome"
    ] = "finished"
    assert not study.summarize(bases, rows)["pass"]
    with pytest.raises(ValueError, match="missing"):
        study.summarize(bases, rows[:-1])
    trial[0]["prefix"] = "wrong"
    with pytest.raises(ValueError, match="prefix"):
        study.summarize(bases, rows)


def test_local_panel_if_present(study):
    root = study.RUNS / "pre-wall-handoffs-r57"
    if not (root / "summary.json").exists():
        pytest.skip("requires local R57 branch archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["prior"] == study.REFERENCE
    assert report["cpu_s"] < plan["cpu_limit"]
    assert [plan["markers"][str(s)]["wall"] for s in study.SEEDS] == [121, 119, 121]
    assert [plan["markers"][str(s)]["disagreement"] for s in study.SEEDS] == [121, 136, 121]
    all_runs = []
    for base in report["controls"]:
        all_runs.extend([base, *[r for r in report["rows"] if r["seed"] == base["seed"]]])
    assert len(all_runs) == 63
    from pass_forks import checked

    logs = checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    originals = {}
    for r, line in zip(all_runs, logs, strict=True):
        tape = study.read(root / (r["model"] + ".json"), r["tape_sha256"])
        assert len(tape) == r["decisions"]
        assert study.check_counter(json.loads(line), 0, len(tape)) == r["events"]
        s = r["seed"]
        if "cut" not in r:
            originals[s] = tape
            continue
        cut = r["cut"]
        assert cut == plan["markers"][str(s)]["wall"] - r["lead"]
        assert tape[:cut] == originals[s][:cut]
        if r["changes"]:
            first = r["changes"][0]
            assert tape[:first] == originals[s][:first] and tape[first] != originals[s][first]
        else:
            assert tape == originals[s]
    result = study.summarize(report["controls"], report["rows"])
    assert result == {k: report[k] for k in result}
