"""Check the approach trigger, live action edits and unassisted clearance."""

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
    import ice_approach

    return ice_approach


@pytest.mark.parametrize(("arm", "accel"), [("neutral", 0), ("forward", 1), ("back", 2)])
def test_only_accel_changes_and_live_control_resumes(study, arm, accel):
    x = np.array([[i % 4, i % 3, i % 2, (i // 2) % 2, (i // 4) % 2] for i in range(23)])
    original = x.copy()
    actor = study.Approach(lambda i: x[i : i + 1], 3, arm)
    result = np.concatenate([actor(i) for i in range(len(x))])
    np.testing.assert_array_equal(x, original)
    expected = original.copy()
    expected[3:19, 1] = accel
    np.testing.assert_array_equal(result, expected)
    tape = study.actions.encode(result).tolist()
    assert actor.proposals == study.actions.encode(x[3:19]).tolist()
    assert study.check_pulse(tape, actor.proposals, 3, arm) == [
        i for i in range(3, 19) if x[i, 1] != accel
    ]
    result[18, 2] ^= 1
    with pytest.raises(ValueError, match="non-acceleration"):
        study.check_pulse(study.actions.encode(result).tolist(), actor.proposals, 3, arm)
    with pytest.raises(ValueError, match="missing"):
        study.check_pulse(tape, actor.proposals[:-1], 3, arm)


def test_cut_and_full_clearance_window(study):
    assert study.crossing([0, 139, 140]) is None
    assert study.crossing([0, 140, 135, 146]) == 1
    cut = 2
    progress = [0.0, 139.0, 140.0, *([180.0] * 96), *([224.0] * 16)]
    end = 2 * (cut + 112)
    assert study.measure(progress, [end], cut)["clear"]
    assert not study.measure(progress, [end - 1], cut)["clear"]
    assert study.measure(progress, [3], cut)["rescues_before"] == 1
    assert study.measure(progress, [4], cut)["rescues_before"] == 0
    assert study.measure(progress[:-1], [], cut)["short"]
    assert not study.measure(progress[:-1], [], cut)["clear"]
    for i in (97, 104, 112):
        dipped = progress.copy()
        dipped[cut + i] = 223.99
        assert not study.measure(dipped, [], cut)["clear"]
    with pytest.raises(ValueError, match="cut"):
        study.measure(progress, [], cut + 1)
    with pytest.raises(ValueError, match="progress"):
        study.measure([*progress, float("nan")], [], cut)


def test_same_arm_two_seeds_in_every_family(study):
    rows = [
        {
            "model": model,
            "arm": arm,
            "cut": 1,
            "prefix": model,
            "rescues_before": 0,
            "rescues_through": 0,
            "short": False,
            "events": [],
            "outcome": "noProgress",
            "changes": [] if arm == "live" else [1],
            "clear": arm == ("neutral" if model.startswith("student") else "back"),
        }
        for model, arm in product(study.ice.NAMES, study.ARMS)
    ]
    assert not study.summarize(rows)["pass"]
    for r in rows:
        if r["arm"] == "forward":
            r["clear"] = r["model"] not in ("eight-153", "sixteen-153", "student-283")
    assert study.summarize(rows)["pass"]
    win = next(r for r in rows if r["model"] == "student-281" and r["arm"] == "forward")
    win["changes"] = []
    assert not study.summarize(rows)["pass"]
    win["changes"] = [1]
    next(r for r in rows if r["model"] == "student-283" and r["arm"] == "live")["clear"] = True
    assert not study.summarize(rows)["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1])
    win["prefix"] = "wrong"
    with pytest.raises(ValueError, match="prefix"):
        study.summarize(rows)


def test_local_controls(study):
    if not (study.R73 / "summary.json").is_file():
        pytest.skip("requires R73 controls")
    _, _, _, histories, controls, cuts = study.inputs()
    assert len(cuts) == 9
    for name, cut in cuts.items():
        progress = [s["progress_m"] for s in histories[name]]
        assert max(progress[:cut]) < 140 <= progress[cut]
        assert cut < controls[name]["cut"] and len(progress) > cut + 112


def test_local_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "ice-approach-r74"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R74 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    _, _, registration, histories, controls, cuts = study.inputs()
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["r73"] == study.REPORT
    assert plan["models"] == registration["models"] and plan["cuts"] == cuts
    assert (plan["start_m"], plan["duration"], plan["window"], plan["clear_m"]) == (
        140,
        16,
        [97, 112],
        224,
    )
    assert report["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == len(report["rows"]) == 36
    rows = {}
    for r, line, (name, arm) in zip(
        report["rows"], logs, product(study.ice.NAMES, study.ARMS), strict=True
    ):
        cut = cuts[name]
        assert (r["model"], r["arm"], r["cut"]) == (name, arm, cut)
        tape = study.read(root / f"{name}-{study.ice.TRACK}-{arm}.json", r["tape_sha256"])
        p = study.read(root / f"{name}-{arm}-progress.json", r["progress_sha256"])
        events = check_counter(json.loads(line), 0, len(tape))
        assert len(p) == len(tape) + 1 == r["decisions"] + 1 and events == r["events"]
        base = [s["action"] for s in histories[name][1:]]
        assert (
            p[: cut + 1] == [s["progress_m"] for s in histories[name][: cut + 1]]
            and tape[:cut] == base[:cut]
        )
        assert [t for t in events if t < 2 * cut] == [
            t for t in controls[name]["events"] if t < 2 * cut
        ]
        if arm == "live":
            assert tape == base and events == controls[name]["events"] and not r["proposals"]
        else:
            assert r["prefix"] == rows[name, "live"]["prefix"]
            proposed = study.actions.decode_many(r["proposals"])
            applied = study.actions.decode_many(tape[cut : cut + 16])
            np.testing.assert_array_equal(proposed[:, [0, 2, 3, 4]], applied[:, [0, 2, 3, 4]])
            assert np.all(applied[:, 1] == plan["accel"][arm])
            changes = (np.flatnonzero(proposed[:, 1] != applied[:, 1]) + cut).tolist()
            assert changes == r["changes"]
            if changes:
                first = changes[0]
                assert tape[:first] == base[:first] and tape[first] != base[first]
            else:
                assert tape == base
        window = p[cut + 97 : cut + 113]
        assert r["short"] == (len(window) < 16)
        assert r["clear"] == (
            len(window) == 16
            and min(window) >= 224
            and not any(t < 2 * (cut + 112) for t in events)
        )
        rows[name, arm] = r
    for arm in study.ACCEL:
        gains = [
            n
            for n in cuts
            if rows[n, arm]["clear"] and rows[n, arm]["changes"] and not rows[n, "live"]["clear"]
        ]
        losses = [n for n in cuts if rows[n, "live"]["clear"] and not rows[n, arm]["clear"]]
        counts = Counter(n.partition("-")[0] for n in gains)
        score = report["scores"][arm]
        assert score["pass"] == (
            not losses and all(counts[f] >= 2 for f in ("eight", "sixteen", "student"))
        )
        assert score["strict_finishes"] == [
            n for n in cuts if rows[n, arm]["outcome"] == "finished" and not rows[n, arm]["events"]
        ]
    assert report["pass"] == any(s["pass"] for s in report["scores"].values())
