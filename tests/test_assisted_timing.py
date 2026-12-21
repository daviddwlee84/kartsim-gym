"""Test R81 retention without replacing a fragile start with another winner."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import assisted_timing

    return assisted_timing


def test_replacement_and_short_pulses_do_not_count(study):
    pairs = [("a", "x"), ("b", "y"), ("c", "y")]
    targets = [["a", "x"], ["b", "y"]]
    rows = [
        {
            "model": m,
            "track": t,
            "cut": 10,
            "live": {"events": [213]},
            **{
                a: {
                    "outcome": "finished",
                    "events": [35] if m == "c" else [],
                    "changes": [10 + o],
                    "decisions": 55,
                }
                for a, o in study.OFFSETS.items()
            },
        }
        for m, t in pairs
    ]
    assert study.summarize(rows, pairs, targets)["pass"]
    rows[1]["late"]["decisions"] = 34
    rows[2]["late"]["events"] = []
    result = study.summarize(rows, pairs, targets)
    assert len(result["scores"]["late"]["wins"]) == 2 and not result["pass"]
    assert result["retained"] == [["a", "x"]]
    rows[0]["early"]["changes"] = []
    assert not study.summarize(rows, pairs, targets)["retained"]
    with pytest.raises(ValueError, match="center"):
        study.summarize(rows, pairs, targets[:1])
    with pytest.raises(ValueError, match="reference"):
        study.check_repeat(rows[0], {**rows[0], "cut": 11})


def test_local_source(study):
    if not (study.R81 / "summary.json").is_file():
        pytest.skip("requires R81 races")
    _, _, plan, _, rows = study.inputs()
    assert len(rows) == 10 and plan["targets"] == [
        ["sixteen-152", "china_R01"],
        ["student-281", "china_R09"],
    ]
    assert min(r["cut"] for r in rows) > 8


def test_local_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "assisted-timing-r82"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R82 races")
    result = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", result["plan_sha256"])
    _, _, registration, _, original = study.inputs()
    assert plan == json.loads(json.dumps(registration)) and result["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.LOG, result["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == 40
    wins = {a: [] for a in ("early", "back", "late")}
    for i, (r, old) in enumerate(zip(result["rows"], original, strict=True)):
        study.check_repeat(r, old)
        m, t = r["model"], r["track"]
        tapes = {}
        for j, a in enumerate(("live", "early", "back", "late")):
            run = r[a]
            tape = study.read(root / f"{m}-{t}-{a}.json", run["tape_sha256"])
            tapes[a] = tape
            assert len(tape) == run["decisions"]
            assert check_counter(json.loads(logs[4 * i + j]), 0, len(tape)) == run["events"]
            if a == "live":
                continue
            start = r["live"]["events"][0] // 2 - 96 + (j - 2) * 8
            assert tape[:start] == tapes["live"][:start]
            edits = []
            for k, (proposed, actual) in enumerate(
                zip(run["proposals"], tape[start : start + 16], strict=True), start
            ):
                expected = list(study.search.approach.actions.decode(proposed))
                expected[1] = 2
                assert list(study.search.approach.actions.decode(actual)) == expected
                if proposed != actual:
                    edits.append(k)
            assert edits == run["changes"]
            if (
                edits
                and len(tape) > start + 16
                and run["outcome"] == "finished"
                and not run["events"]
            ):
                wins[a].append([m, t])
    assert all(result["scores"][a]["wins"] == wins[a] for a in wins)
    retained = [p for p in plan["targets"] if all(p in group for group in wins.values())]
    assert result["retained"] == retained and result["pass"] == (len(retained) == 2)
