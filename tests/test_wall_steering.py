"""Check steering-only interventions and matched library comparisons."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import wall_steering

    return wall_steering


@pytest.mark.parametrize("arm,code", [("left", 1), ("right", 2)])
def test_one_steering_pulse(study, arm, code):
    original = np.array([[0, 1, 1, 0, 1]])
    actor = study.Steer(lambda _: original, arm)
    tape = []
    for i in range(15):
        obs = np.zeros((1, 82))
        obs[0, study.WALL] = i in (2, 12)
        a = actor(obs)
        assert a[0].tolist() == [code if 2 <= i < 10 else 0, 1, 1, 0, 1]
        tape.append(int(study.actions.encode(a)[0]))
    live = [tape[0]] * 15
    assert study.check_actions(arm, 2, actor.proposals, tape, live) == list(range(2, 10))
    tape[3] = 0
    with pytest.raises(ValueError, match="steering-only"):
        study.check_actions(arm, 2, actor.proposals, tape, live)


def test_separate_directions_and_complete_windows(study):
    pairs = [("a", "x"), ("b", "x"), ("b", "y")]
    rows = [
        {
            "model": m,
            "track": t,
            "cut": 10,
            "back_gain_m": 2,
            **{
                a: {
                    "changes": [10],
                    "outcome": "finished",
                    "decisions": 19,
                    "events": [],
                    "gain_m": 5 if a == "left" else -1,
                    "status_local": "short",
                }
                for a in study.ARMS
            },
        }
        for m, t in pairs
    ]
    rows[-1]["right"].update(events=[5], gain_m=None)
    score = study.summarize(rows, pairs)
    assert score["pass"] and score["common"] == 2
    assert score["mean_m"]["new_oracle"] == 5 and score["mean_m"]["old_oracle"] == 2
    rows[-1]["left"]["decisions"] = 18
    assert not study.summarize(rows, pairs)["pass"]
    rows[-1]["left"].update(decisions=19, changes=[])
    assert not study.summarize(rows, pairs)["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[::-1], pairs)


def test_local_sources(study):
    if not (study.archive.R85 / "summary.json").is_file():
        pytest.skip("requires R85")
    plan, old, _, _ = study.archive.inputs()
    assert len(plan["tracks"]) == 18 and len(old) == 54
    assert all(r["cut"] is not None for r in old)


def test_local_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "wall-steering-r87"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R87")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    spec, old, _, _ = study.archive.inputs()
    assert (
        plan["r85"] == study.archive.REPORT
        and spec["pairs"] == plan["pairs"]
        and report["cpu_s"] < plan["cpu_limit"]
    )
    logs = checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == 108
    gains = []
    wins = set()
    for i, (r, prev) in enumerate(zip(report["rows"], old, strict=True)):
        m, t, cut = r["model"], r["track"], r["cut"]
        assert (m, t, cut, r["back_gain_m"]) == (
            prev["model"],
            prev["track"],
            prev["cut"],
            prev["gain_m"],
        )
        live = prev["live"]
        tape = study.read(study.archive.R85 / f"{m}-{t}-live.json", live["tape_sha256"])
        before = study.read(study.archive.R85 / f"{m}-{t}-detail.json", prev["detail_sha256"])[
            "progress"
        ][0]
        for j, a in enumerate(("left", "right")):
            run = r[a]
            cmd = study.read(root / f"{m}-{t}-{a}.json", run["tape_sha256"])
            progress = study.read(root / f"{m}-{t}-{a}-progress.json", run["progress_sha256"])
            assert len(progress) == len(cmd) + 1 == run["decisions"] + 1
            assert progress[: cut + 1] == before[: cut + 1] and cmd[:cut] == tape[:cut]
            assert check_counter(json.loads(logs[i * 2 + j]), 0, len(cmd)) == run["events"]
            edits = []
            for k, (proposed, actual) in enumerate(
                zip(run["proposals"], cmd[cut : cut + 8], strict=True), cut
            ):
                assert study.actions.decode(actual) == (j + 1, *study.actions.decode(proposed)[1:])
                if proposed != actual:
                    edits.append(k)
            assert edits == run["changes"]
            if edits and len(cmd) > cut + 8 and not run["events"] and run["outcome"] == "finished":
                wins.add(t)
            paired = (
                bool(edits)
                and min(len(tape), len(cmd)) >= cut + 96
                and not any(e < 2 * (cut + 96) for branch in (live, run) for e in branch["events"])
            )
            assert paired == (run["gain_m"] is not None)
            if paired:
                assert run["gain_m"] == pytest.approx(
                    mean(progress[cut + 81 : cut + 97]) - mean(before[cut + 81 : cut + 97])
                )
        values = [r["back_gain_m"], r["left"]["gain_m"], r["right"]["gain_m"]]
        if None not in values:
            gains.append(max(0, *values))
    assert report["directions"] == sorted(wins) and report["pass"] == (len(wins) >= 2)
    assert len(gains) == report["common"] and report["mean_m"]["new_oracle"] == (
        mean(gains) if gains else None
    )
