"""Check oracle timing, strict conversion and all assisted controls."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import assisted_conversion

    return assisted_conversion


def test_panel_and_clock(study):
    rows = [
        {"track": t, "family": "eight", "seed": i, "finished": ok, "strict": strict}
        for i, (t, ok, strict) in enumerate(
            [("a", True, False), ("a", True, True), ("b", True, False), ("c", False, False)]
        )
    ]
    assert study.select(rows) == [("eight-2", "b")]
    assert [study.cut_at([t]) for t in (1, 192, 193, 194, 195)] == [0, 0, 0, 1, 1]


def test_same_arm_distinct_directions_after_release(study):
    pairs = [("one", "a"), ("two", "a"), ("one", "b")]
    rows = [
        {
            "model": m,
            "track": t,
            "cut": 4,
            "live": {"outcome": "finished", "events": [201]},
            "neutral": {"outcome": "finished", "events": [], "decisions": 21, "changes": [4]},
            "back": {"outcome": "finished", "events": [200], "decisions": 125, "changes": [5]},
        }
        for m, t in pairs
    ]
    assert study.summarize(rows, pairs)["pass"]
    item = rows[-1]
    item["neutral"]["decisions"] = 20
    item["back"]["events"] = []
    result = study.summarize(rows, pairs)
    assert not result["pass"] and result["scores"]["neutral"]["short"] == 1
    item["neutral"].update(decisions=125, changes=[])
    assert not study.summarize(rows, pairs)["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[::-1], pairs)
    item["cut"] = 5
    with pytest.raises(ValueError, match="clock"):
        study.summarize(rows, pairs)


def test_local_sources(study):
    if not (study.teachers.R69 / "summary.json").is_file():
        pytest.skip("requires R69 sources")
    _, actors, plan, refs = study.inputs()
    assert len(refs) == 10 and sum(r["rescues"] for r in refs.values()) == 16
    assert set(plan["tracks"]) == {"mine_R06", "china_R09", "china_R01", "gold_R03", "ice_R03"}
    assert all(m in actors for m, t in plan["pairs"])
    assert sum("actions" in ref for ref in refs.values()) == 6


def test_local_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "assisted-conversion-r81"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R81 races")
    result = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", result["plan_sha256"])
    _, _, registration, refs = study.inputs()
    assert plan == json.loads(json.dumps(registration)) and result["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.LOG, result["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == 30
    wins = {"neutral": [], "back": []}
    for i, (r, (m, t)) in enumerate(zip(result["rows"], registration["pairs"], strict=True)):
        assert (r["model"], r["track"]) == (m, t)
        cut = max(0, r["live"]["events"][0] // 2 - 96)
        assert r["cut"] == cut
        live = []
        for j, arm in enumerate(("live", "neutral", "back")):
            run = r[arm]
            tape = study.read(root / f"{m}-{t}-{arm}.json", run["tape_sha256"])
            assert len(tape) == run["decisions"]
            assert check_counter(json.loads(logs[i * 3 + j]), 0, len(tape)) == run["events"]
            if not j:
                live = tape
                study.check_control(run, tape, refs[m, t])
                continue
            assert tape[:cut] == live[:cut]
            assert len(run["proposals"]) == len(tape[cut : cut + 16])
            edits = []
            for step, proposal in enumerate(run["proposals"], cut):
                wanted = list(study.approach.actions.decode(proposal))
                wanted[1] = 0 if arm == "neutral" else 2
                assert list(study.approach.actions.decode(tape[step])) == wanted
                if proposal != tape[step]:
                    edits.append(step)
            assert edits == run["changes"]
            if not edits:
                assert tape == live
            elif len(tape) > cut + 16 and run["outcome"] == "finished" and not run["events"]:
                wins[arm].append([m, t])
    assert all(result["scores"][a]["wins"] == wins[a] for a in wins)
    assert result["pass"] == any(len({t for _, t in group}) >= 2 for group in wins.values())
