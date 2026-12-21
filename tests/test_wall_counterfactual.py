"""Test paired wall-contact windows, strict conversions and the retained controls."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import wall_counterfactual

    return wall_counterfactual


def test_first_wall_one_pulse(study):
    actor = study.AtWall(lambda obs: np.array([[1, 1, 0, 0, 0]]))
    tape = []
    for i in range(24):
        obs = np.zeros((1, 82))
        obs[0, study.wall.WALL] = i in (2, 4, 20)
        tape.append(actor(obs)[0, 1])
    assert actor.pulse.cut == 2 and tape == [1] * 2 + [2] * 16 + [1] * 6


def test_unassisted_window_uses_completed_ticks(study):
    row = {"decisions": 101, "events": []}
    data = [[0] * 102, list(range(102))]
    assert study.local(None, [], row, row, data) == ("miss", None)
    assert study.local(5, [], row, row, data) == ("noop", None)
    assert study.local(6, [6], row, row, data) == ("short", None)
    assert study.local(5, [5], row, {**row, "events": [201]}, data) == ("assisted", None)
    assert study.local(5, [5], row, {**row, "events": [202]}, data) == ("paired", 93.5)
    with pytest.raises(ValueError, match="truncated"):
        study.local(5, [5], row, row, [[], []])


def test_different_roads_not_repeated_seeds(study):
    pairs = [("one", "a"), ("two", "a"), ("one", "b")]
    rows = [
        {
            "model": m,
            "track": t,
            "status": "short",
            "cut": 5,
            "changes": [5],
            "live": {"outcome": "fell"},
            "back": {"decisions": 22, "outcome": "finished", "events": []},
        }
        for m, t in pairs
    ]
    assert study.summarize(rows, pairs)["pass"]
    rows[-1]["back"]["decisions"] = 21
    assert not study.summarize(rows, pairs)["pass"]
    rows[-1]["back"].update(decisions=22, events=[1])
    assert not study.summarize(rows, pairs)["pass"]
    with pytest.raises(ValueError, match="panel"):
        study.summarize(rows[:-1], pairs)


def test_sources(study):
    if not (study.RUNS / "shared-dnf-clusters-r70/summary.json").is_file():
        pytest.skip("requires R70")
    _, actors, plan, refs = study.inputs()
    assert set(actors) == set(study.wall.MODELS) and len(plan["tracks"]) == 18
    assert len(refs) == 54 and sum(r["decisions"] for r in refs.values()) == 96803


def test_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "wall-counterfactual-r85"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R85")
    d = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", d["plan_sha256"])
    _, _, spec, refs = study.inputs()
    assert plan == json.loads(json.dumps(spec)) and d["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.wall.LOG, d["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == 108
    wins = []
    for i, (r, (m, t)) in enumerate(zip(d["rows"], spec["pairs"], strict=True)):
        assert (r["model"], r["track"]) == (m, t)
        assert all(refs[m, t][k] == v for k, v in r["live"].items())
        detail = study.read(root / f"{m}-{t}-detail.json", r["detail_sha256"])
        cut = next((j for j, hit in enumerate(detail["wall"]) if hit), None)
        assert cut == r["cut"] and len(detail["wall"]) == r["live"]["decisions"]
        tapes = []
        for j, a in enumerate(("live", "back")):
            run = r[a]
            tape = study.read(root / f"{m}-{t}-{a}.json", run["tape_sha256"])
            assert len(detail["progress"][j]) == len(tape) + 1 == run["decisions"] + 1
            assert check_counter(json.loads(logs[i * 2 + j]), 0, len(tape)) == run["events"]
            tapes.append(tape)
        if cut is None:
            assert detail["state"] is None and tapes[0] == tapes[1] and r["status"] == "miss"
            continue
        assert len(detail["state"]) == 82 and detail["state"][study.wall.WALL]
        assert tapes[0][:cut] == tapes[1][:cut]
        edits = study.approach.check_pulse(tapes[1], detail["proposals"], cut, "back")
        assert edits == r["changes"]
        if (
            edits
            and len(tapes[1]) > cut + 16
            and not r["back"]["events"]
            and r["back"]["outcome"] == "finished"
        ):
            wins.append([m, t])
        eligible = (
            bool(edits)
            and min(map(len, tapes)) >= cut + 96
            and not any(e < 2 * (cut + 96) for a in ("live", "back") for e in r[a]["events"])
        )
        assert eligible == (r["status"] == "paired")
        if eligible:
            x, y = [mean(p[cut + 81 : cut + 97]) for p in detail["progress"]]
            assert r["gain_m"] == pytest.approx(y - x)
        else:
            assert r["gain_m"] is None
    assert wins == d["wins"] and d["pass"] == (len({t for _, t in wins}) >= 2)
