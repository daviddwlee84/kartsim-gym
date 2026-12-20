"""Check the fixed input hold, matched release and censoring in R34."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import transfer_feedback

    return transfer_feedback


@pytest.fixture
def trace(study):
    from donor_recovery import Trace

    def make(commands, outcome="stuck", events=()):
        n = len(commands)
        race = study.evaluate.Race(outcome, None, 0.0, n, actions=commands.copy())
        return Trace(race, [b"obs"] * (n + 1), [0.0] * n), {"events": list(events)}

    return make


def test_hold_previous_and_resume_at_same_index(study, trace):
    donor = [1] * 399 + [7] + [3] * 8 + [4, 5, 6]
    assert study.held(donor[:390]) is None
    assert study.held(donor[:408]) is None
    tape = study.held(donor)
    assert tape == [1] * 399 + [7] * 9 + [4, 5, 6]
    assert donor[400] == 3
    live = trace([*tape[:408], 4, 1, 2, 6])
    result = study.compare(trace(donor), live, trace(tape, study.CUTOFF))
    assert result["changed"] == 8 and result["status"] == "changed"
    assert result["first_tail_difference"] == 409 and result["tail_differences"] == 2
    with pytest.raises(ValueError, match="tail"):
        study.compare(trace(donor), live, trace(tape[:408] + donor[400:403]))
    with pytest.raises(ValueError, match="cutoff"):
        study.compare(trace(donor), live, trace(tape[:-1], study.CUTOFF))


def test_actual_prefix_release_and_history(study, trace):
    donor = [1] * 400 + [2] * 20
    tape = study.held(donor)
    live, frozen = trace(tape), trace(tape)
    frozen[0].observations[408] = b"different"
    with pytest.raises(RuntimeError, match="prefix"):
        study.compare(trace(donor), live, frozen)
    with pytest.raises(ValueError, match="rescue history"):
        study.compare(trace(donor), live, trace(tape, events=[815]))
    with pytest.raises(RuntimeError, match="prefix"):
        study.compare(trace(donor), live, trace(donor))
    with pytest.raises(ValueError, match="hold"):
        study.compare(trace(donor), trace(donor), trace(donor))
    live[0].race.actions[399] = 0
    with pytest.raises(RuntimeError, match="prefix"):
        study.compare(trace(donor), live, trace(tape))


def test_noop_and_pre_release_terminal(study, trace):
    commands = [5] * 430
    donor = trace(commands)
    assert study.compare(donor, donor, donor)["status"] == "no_op"
    with pytest.raises(ValueError, match="no-op"):
        study.compare(donor, donor, trace(commands, "fell"))
    original = trace(commands[:400] + [6] * 30)
    early = trace(commands[:405])
    assert study.compare(original, early, early) == {"status": "short", "changed": 5}


def test_shared_horizon_not_eventual_or_assisted(study):
    def finish(n, *events):
        return {"steps": n, "outcome": "finished", "events": events}

    tracks = list("abcdefghij")
    rows = [
        {"track": t, "donor": finish(500), "status": "changed", "live": a, "frozen": b}
        for t, a, b in (
            ("a", finish(500), finish(500, 1)),
            ("b", finish(501), {"steps": 500, "outcome": study.CUTOFF}),
            ("c", finish(499, 900), finish(499)),
            ("d", finish(498), finish(500)),
        )
    ]
    rows.extend({"track": t, "status": "short"} for t in tracks[4:9])
    rows.append({"track": "j", "status": "no_op"})
    scores = study.summarize(rows, tracks)
    assert scores["changed"] == list("abcd")
    assert scores["live"] == ["a", "d"] and scores["frozen"] == ["c", "d"]
    assert scores["eventual"] == ["a", "b", "d"] and scores["exhausted"] == ["b"]
    with pytest.raises(ValueError, match="panel"):
        study.summarize(rows[:-1], tracks)


def test_private_lineage_and_results_if_present(study):
    root = study.RUNS / "width-transfer-r29-retry"
    if not (root / "summary.json").exists():
        pytest.skip("requires private R29 inputs")
    _, plan, refs, _ = study.inputs()
    assert list(refs) == list(plan["tracks"]) and len(refs) == 10
    assert refs["china_R13"][0]["steps"] == 390
    out = study.RUNS / "transfer-feedback-r34"
    if not (out / "summary.json").exists():
        return
    report = json.loads((out / "summary.json").read_bytes())
    frozen = json.loads(study.checked(out / "plan.json", report["plan_sha256"]))
    assert frozen["tracks"] == plan["tracks"] and frozen["archive"] == study.ARCHIVE
    assert frozen["actor"] == plan["models"]["w256-281"] and frozen["hold"] == [400, 408]
    assert report["cpu_s"] < frozen["cpu_limit"] == 320
    assert report["scores"] == study.summarize(report["rows"], plan["tracks"])
    for row in report["rows"]:
        track = row["track"]
        assert row["donor"]["counter"] == refs[track][1]
        commands = {}
        for arm in ("donor", "live", "frozen"):
            if arm not in row:
                continue
            race = row[arm]
            raw = study.checked(out / f"{track}-{arm}.json", race["tape_sha256"])
            tape = json.loads(raw)
            commands[arm] = tape["actions"]
            assert tape["track"] == track and len(commands[arm]) == race["steps"]
            assert tape["outcome"] == race["outcome"] and tape["seconds"] == race["seconds"]
            assert study.check_counter(race["counter"], 0, race["steps"]) == race["events"]
        expected = study.held(commands["donor"])
        if expected is None:
            assert row["status"] == "short" and set(commands) == {"donor"}
        else:
            assert commands["live"][:408] == expected[:408]
            assert commands["frozen"] == expected[: len(commands["frozen"])]
