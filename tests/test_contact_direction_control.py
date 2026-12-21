"""Check the R98 first-contact intervention and independently audit its archive."""

import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import contact_direction_control

    return contact_direction_control


def test_miss_only_reuses_live(study):
    old = {"cut": None, "live": {"events": []}}
    row = study.trial(None, None, old, [False], [0])
    assert row["left"] == old["live"] and row["source"] == "r88-live"
    assert row["left_changes"] == row["left_proposals"] == []


@pytest.mark.parametrize("case", ["changed", "noop", "prefix", "proposal", "event", "result"])
def test_online_left_and_prefix_checks(study, tmp_path, case):
    flags = [False, True, False, False] + [True] * 8
    live = {"events": [], "decisions": len(flags)}
    choices = np.array([[1, i % 2, 0, 1, 0] for i in range(len(flags))])
    if case not in ("noop", "result"):
        choices[3:, 0] = 2
    tape = actions.encode(choices).tolist()
    old = {"model": "m", "track": "t", "cut": 1, "live": live, "proposals": tape[1:9]}
    if case == "proposal":
        old["proposals"][0] += 1

    class Ledger:
        out = tmp_path

        def drive(self, track, model, actor, arm):
            assert (track, model, arm) == ("t", "m", "left")
            packets, commands = [], []
            for i, flag in enumerate(flags):
                obs = np.zeros((1, 82))
                obs[0, study.WALL] = flag or (case == "prefix" and i == 2)
                packets.append((None, obs[0], None))
                command = actor(obs)[0]
                assert command.tolist() == [1 if 1 <= i < 9 else choices[i, 0], i % 2, 0, 1, 0]
                commands.append(int(actions.encode(command[None])[0]))
            run = {**live, "events": [3] if case == "event" else []}
            if case == "result":
                run["outcome"] = "noProgress"
            return run, [*packets, None], commands, {}

    stream = iter(choices)

    def policy(_):
        return next(stream)[None]

    if case not in ("changed", "noop"):
        with pytest.raises(ValueError, match="drift"):
            study.trial(Ledger(), policy, old, flags, tape)
        return
    row = study.trial(Ledger(), policy, old, flags, tape)
    assert row["source"] == "stock-replayed" and row["left_proposals"] == tape[1:9]
    assert row["left_changes"] == (list(range(3, 9)) if case == "changed" else [])


def test_all_patterns_and_rescue_exclusion(study):
    rows = []
    for i, bits in enumerate(product((0, 1), repeat=3)):
        row = {"model": "m", "track": str(i)}
        for arm, bit in zip(("live", "right", "left"), bits, strict=True):
            row[arm] = {"outcome": "finished", "events": [] if bit else [1]}
        rows.append(row)
    score = study.coverage(rows)
    assert len(score["strict_patterns"]) == 8 and set(score["strict_patterns"].values()) == {1}
    assert score["only_left"] == [["m", "1"]]
    assert score["hindsight"] == {
        "live+right": 6,
        "live+left": 6,
        "right+left": 6,
        "live+right+left": 7,
    }


def test_frozen_panel(study):
    if not (study.archive.R88 / "summary.json").is_file():
        pytest.skip("requires R88")
    stock, source, actors, panel = study.archive.inputs()
    plan = study.registration(source, panel)
    assert plan["steer"] == "left" and plan["duration"] == 8
    assert len(actors) == 3 and all(stock.is_ready(t) for t in plan["tracks"])
    assert sum(r["cut"] is None for r, _, _ in panel) == 12
    assert sum(len(tape) + r["right"]["decisions"] for r, _, tape in panel) == 491349
    with pytest.raises(ValueError, match="panel"):
        study.registration(source, panel[:-1])
    # Use Right as a synthetic duplicate to test conversion accounting before a run.
    rows = [{**r, "left": r["right"], "left_changes": r["changes"]} for r, _, _ in panel]
    scores = study.summarize(rows, plan["clean"])
    assert scores["arms"]["left"] == scores["arms"]["right"]
    assert scores["clean"]["strict_patterns"]["100"] == 3
    with pytest.raises(ValueError, match="conversion"):
        study.summarize([{**rows[0], "left_changes": []}, *rows[1:]], plan["clean"])
    rows[0]["left"] = {**rows[0]["left"], "decisions": rows[0]["cut"] + 8}
    with pytest.raises(ValueError, match="conversion"):
        study.summarize(rows, plan["clean"])


def audit_scores(result):
    rows = result["rows"]
    arms = ["live", "right", "left"]
    assert result["pattern_order"] == arms
    passed = {}
    for arm in arms:
        passed[arm] = {
            i
            for i, r in enumerate(rows)
            if r[arm]["outcome"] == "finished" and not r[arm]["events"]
        }
        score = result["arms"][arm]
        losses = [
            [r["model"], r["track"]] for i, r in enumerate(rows[3:], 3) if i not in passed[arm]
        ]
        assert score["losses"] == losses and score["retained"] == 48 - len(losses)
        assert score["strict"] == len(passed[arm])
        assert score["conversions"] == [rows[i]["model"] for i in range(3) if i in passed[arm]]
        if arm != "live":
            key = "changes" if arm == "right" else "left_changes"
            assert score["edits"] == sum(len(r[key]) for r in rows)
            assert score["changed"] == sum(bool(r[key]) for r in rows)
            assert score["changed"] + score["noop"] == 39
            for i in passed[arm] & {0, 1, 2}:
                assert rows[i][key] and rows[i][arm]["decisions"] > rows[i]["cut"] + 8
    live, right, left = (passed[a] for a in arms)
    assert live == set(range(3, 51)) and len(right) == 48 and {0, 1, 2} <= right
    for name, indices in (("all", range(51)), ("target", range(3)), ("clean", range(3, 51))):
        score = result[name]
        patterns = Counter("".join("1" if i in passed[a] else "0" for a in arms) for i in indices)
        assert score["strict_patterns"] == {f"{k:03b}": patterns[f"{k:03b}"] for k in range(8)}
        assert score["only_left"] == []
        assert score["hindsight"] == {
            "live+right": len(indices),
            "live+left": len((live | left).intersection(indices)),
            "right+left": len((right | left).intersection(indices)),
            "live+right+left": len(indices),
        }


def test_r98_archive(study):
    archive = study.archive
    root = study.RUNS / "contact-direction-control-r98"
    if not (root / "summary.json").is_file():
        pytest.skip("requires completed R98")
    result = json.loads((root / "summary.json").read_bytes())
    plan = archive.read(root / "plan.json", result["plan_sha256"])
    _, source, _, panel = archive.inputs()
    assert plan == study.registration(source, panel)
    assert 0 < result["cpu_s"] < plan["cpu_limit"] and 0 < result["wall_s"] < math.inf
    logs = archive.checked(root / study.LOG, result["counters_sha256"]).read_bytes().splitlines()
    races = decisions = misses = 0
    for row, (old, flags, tape) in zip(result["rows"], panel, strict=True):
        assert all(row[k] == v for k, v in old.items())
        m, t = old["model"], old["track"]
        cut = flags.index(True) if any(flags) else None
        assert row["cut"] == cut
        run = row["left"]
        assert (run["model"], run["track"]) == (m, t) and math.isfinite(run["progress_m"])
        if run["outcome"] == "finished":
            assert 0 < run["seconds"] < math.inf
        else:
            assert run["seconds"] is None
        if cut is None:
            misses += 1
            assert row["source"] == "r88-live" and run == old["live"]
            assert row["left_changes"] == row["left_proposals"] == []
            continue
        assert row["source"] == "stock-replayed"
        observed = archive.read(root / f"{m}-{t}-flags.json", row["left_flags_sha256"])
        commands = archive.read(root / f"{m}-{t}-left.json", run["tape_sha256"])
        assert len(observed) == len(commands) == run["decisions"]
        assert archive.check_counter(json.loads(logs[races]), 0, len(commands)) == run["events"]
        assert observed.index(True) == cut and commands[:cut] == tape[:cut]
        proposals = row["left_proposals"]
        assert len(proposals) == 8 and proposals[0] == old["proposals"][0] == tape[cut]
        edits = []
        for i, proposal in enumerate(proposals, cut):
            if not edits:
                assert proposal == tape[i] and observed[i] == flags[i]
            assert actions.decode(commands[i]) == (1, *actions.decode(proposal)[1:])
            if commands[i] != proposal:
                edits.append(i)
        assert edits == row["left_changes"]
        first = edits[0] if edits else len(commands)
        assert all(e >= 2 * first for e in run["events"])
        if not edits:
            assert commands == tape and observed == flags and run == old["live"]
        decisions += len(commands)
        races += 1
    assert races == len(logs) == result["new_races"] == 39
    assert misses == result["miss"] == 12 and decisions == result["new_decisions"]
    audit_scores(result)
