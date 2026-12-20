"""Check confirmed-stall interventions, release timing and escape denominators."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ice_stall_escape

    return ice_stall_escape


@pytest.mark.parametrize(
    ("arm", "back", "forward"), [("straight", 0, 0), ("left-right", 1, 2), ("right-left", 2, 1)]
)
def test_pulse_and_live_return(study, arm, back, forward):
    calls = []

    def policy(obs):
        calls.append(obs)
        return study.actions.decode_many([obs])

    actor = study.Pulse(policy, 3, arm)
    choices = [actor(i)[0].tolist() for i in range(38)]
    assert calls == [0, 1, 2, 35, 36, 37]
    assert choices[3:19] == [[back, 2, 0, 0, 0]] * 16
    assert choices[19:35] == [[forward, 1, 0, 0, 0]] * 16
    assert choices[35:] == study.actions.decode_many([35, 36, 37]).tolist()


def test_endpoints_and_rescues_are_inclusive(study):
    cut = 4
    progress = [100.0] * (cut + 97) + [130.0] * 16
    end = 2 * (cut + 112)
    assert study.measure(progress, [end], cut)["escape"]
    assert not study.measure(progress, [end - 1], cut)["escape"]
    prior = study.measure(progress, [2 * cut - 1], cut)
    assert not prior["escape"] and prior["rescues_before"] == 1
    assert study.measure(progress, [2 * cut], cut)["rescues_before"] == 0
    assert study.measure(progress[:-1], [], cut)["short"]
    assert not study.measure(progress[:-1], [], cut)["escape"]
    for step in (97, 103, 112):
        dip = progress.copy()
        dip[cut + step] = 129.99
        assert not study.measure(dip, [], cut)["escape"]
    with pytest.raises(ValueError, match="progress"):
        study.measure([np.nan], [], 0)


def test_same_maneuver_in_each_family_and_no_losses(study):
    rows = [
        {
            "model": name,
            "arm": arm,
            "prefix": name,
            "cut": 10,
            "rescues_before": 0,
            "rescues_through": 0,
            "short": False,
            "outcome": "noProgress",
            "events": [],
            "changed": arm != "live",
            "escape": False,
        }
        for name, arm in product(study.ice.NAMES, study.ARMS)
    ]
    for r in rows:
        family = r["model"].partition("-")[0]
        r["escape"] = r["arm"] == ("straight" if family == "student" else "left-right")
    assert not study.summarize(rows)["pass"]
    for r in rows:
        if r["arm"] == "straight":
            r["escape"] = r["model"] not in ("eight-153", "sixteen-153", "student-283")
    assert study.summarize(rows)["pass"]
    a = next(r for r in rows if r["arm"] == "straight" and r["model"] == "student-281")
    a["changed"] = False
    assert not study.summarize(rows)["pass"]
    a["changed"] = True
    next(r for r in rows if r["arm"] == "live" and r["model"] == "student-283")["escape"] = True
    assert not study.summarize(rows)["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1])
    a["prefix"] = "different"
    with pytest.raises(ValueError, match="prefix"):
        study.summarize(rows)


def test_r72_cuts_if_present(study):
    if not (study.R72 / "summary.json").is_file():
        pytest.skip("requires R72 and private controls")
    _, _, _, _, histories, cuts = study.inputs()
    assert len(cuts) == 9 and all(len(histories[n]) > cut + 112 for n, cut in cuts.items())
    assert sum(histories[n][cut]["rescues"] > 0 for n, cut in cuts.items()) == 1


def test_complete_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "ice-stall-escape-r73"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R73 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    _, _, _, registration, histories, cuts = study.inputs()
    assert (
        plan["cuts"] == cuts
        and plan["r72"] == study.REPORT
        and plan["models"] == registration["models"]
    )
    assert plan["window"] == [97, 112] and plan["phase"] == 16 and plan["distance"] == 30
    assert report["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == len(report["rows"]) == 36
    rows = {}
    for r, line, (name, arm) in zip(
        report["rows"], logs, product(study.ice.NAMES, study.ARMS), strict=True
    ):
        assert (r["model"], r["arm"], r["cut"]) == (name, arm, cuts[name])
        cut = cuts[name]
        tape = study.read(root / f"{name}-{study.ice.TRACK}-{arm}.json", r["tape_sha256"])
        progress = study.read(root / f"{name}-{arm}-progress.json", r["progress_sha256"])
        events = check_counter(json.loads(line), 0, len(tape))
        assert events == r["events"] and len(progress) == len(tape) + 1 == r["decisions"] + 1
        donor = [s["action"] for s in histories[name][1:]]
        assert tape[:cut] == donor[:cut]
        assert progress[: cut + 1] == [s["progress_m"] for s in histories[name][: cut + 1]]
        if arm == "live":
            assert tape == donor and r["outcome"] == "noProgress"
        else:
            assert r["prefix"] == rows[name, "live"]["prefix"]
            assert tape[cut : cut + 32] == study.maneuver(arm)[: len(tape) - cut]
        stop = min(cut + 32, len(tape))
        assert r["changed"] == (tape[cut:stop] != donor[cut:stop])
        window = progress[cut + 97 : cut + 113]
        passed = (
            len(window) == 16
            and all(p - progress[cut] >= 30 for p in window)
            and not any(t < 2 * (cut + 112) for t in events)
        )
        assert passed == r["escape"] and r["short"] == (len(window) < 16)
        rows[name, arm] = r
    for arm in study.STEERING:
        gains = [
            n
            for n in cuts
            if rows[n, arm]["changed"] and rows[n, arm]["escape"] and not rows[n, "live"]["escape"]
        ]
        losses = [n for n in cuts if rows[n, "live"]["escape"] and not rows[n, arm]["escape"]]
        counts = Counter(n.partition("-")[0] for n in gains)
        score = report["scores"][arm]
        assert sorted(gains) == sorted(score["gains"]) and sorted(losses) == sorted(score["losses"])
        assert score["pass"] == (
            not losses and all(counts[f] >= 2 for f in ("eight", "sixteen", "student"))
        )
        assert score["strict_finishes"] == [
            n
            for n in study.ice.NAMES
            if rows[n, arm]["outcome"] == "finished" and not rows[n, arm]["events"]
        ]
    assert report["pass"] == any(s["pass"] for s in report["scores"].values())
