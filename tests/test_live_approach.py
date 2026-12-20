"""Check the causal ray trigger, matched controls and fixed scoring clock."""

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
    import live_approach

    return live_approach


def test_signal_units_and_censoring(study):
    assert study.signal([40 / 60, 40 / 80, 0, 0, 0])
    for x in ([39 / 60, 0.1, 0, 0, 0], [1, 0.751, 0, 0, 0], [2, 1, 0, 0, 0], [1, 0, 0, 0, 0]):
        assert not study.signal(x)
    for i in (2, 3, 4):
        x = [1.0, 0.5, 0, 0, 0]
        x[i] = 1
        assert not study.signal(x)
    for height in (1.0430812658057675e-08, 0.03904877230525017, 0.5):
        assert not study.signal([1, 0.2, 0, height, 0])
    for bad in (
        [float("nan"), 0.5, 0, 0, 0],
        [1, 1.1, 0, 0, 0],
        [1, 0.2, 0, -0.1, 0],
        [1, 0.2, 0, 1.1, 0],
        [1, 0.2, 0, float("nan"), 0],
        [1, 0.2, 0.5, 0, 0],
        [1, 0.2, 0, 0, 0.5],
    ):
        with pytest.raises(ValueError, match="invalid ray"):
            study.signal(bad)


def test_only_second_consecutive_sample_triggers_once(study):
    assert study.FIELDS == (
        "forward_speed",
        "ray+0_distance",
        "ray+0_drop",
        "airborne",
        "wall_contact",
    )

    def policy(obs):
        return np.array([[int(obs[0, 1]) % 3, 1, 1, 0, 1]])

    actor = study.RayDriver(policy)
    frames = np.zeros((24, 82), np.float32)
    frames[:, 1] = np.arange(24)
    frames[:, study.COLUMNS] = [1, 0.5, 0, 0, 0]
    frames[1, study.COLUMNS[-1]] = 1
    original = frames.copy()
    choices = np.concatenate([actor(x[None]) for x in frames])
    assert actor.pulse is not None and actor.pulse.cut == 3
    assert study.first_signal(frames[:, study.COLUMNS]) == 3
    assert choices[:, 1].tolist() == [1] * 3 + [2] * 16 + [1] * 5
    np.testing.assert_array_equal(choices[:, 0], np.arange(24) % 3)
    np.testing.assert_array_equal(frames, original)
    assert len(actor.pulse.proposals) == 16
    assert study.first_signal([[1, 0.5, 0, 0, 0], [1, 1, 0, 0, 0], [1, 0.5, 0, 0, 0]]) is None


def test_fixed_clock_and_rescue_boundary(study):
    clock = 10
    progress = [0.0] * (clock + 97) + [224.0] * 16
    end = 2 * (clock + 112)
    assert study.measure(progress, [end], clock, 5)["clear"]
    assert not study.measure(progress, [end - 1], clock, 5)["clear"]
    assert not study.measure(progress[:-1], [], clock, 5)["clear"]
    assert not study.measure(progress, [], clock, clock + 81)["late"]
    assert study.measure(progress, [], clock, clock + 82)["late"]
    progress[clock + 97] = 223.99
    assert not study.measure(progress, [], clock, clock + 10)["clear"]


def test_family_gains_and_fixed_retention_required(study):
    rows = [
        {
            "model": n,
            "arm": a,
            "clock": 100,
            "expected_trigger": 10,
            "cut": 10,
            "changes": [10],
            "short": False,
            "late": False,
            "events": [],
            "rescues_through": 0,
            "outcome": "noProgress",
            "clear": a == "ray" or (a == "back" and n == "eight-151"),
        }
        for n, a in product(study.ice.NAMES, study.ARMS)
    ]
    assert study.summarize(rows)["pass"]
    lookup = {(r["model"], r["arm"]): r for r in rows}
    lookup["eight-151", "ray"]["clear"] = False
    result = study.summarize(rows)
    assert not result["pass"] and result["fixed_losses"] == ["eight-151"]
    lookup["eight-151", "ray"]["clear"] = True
    lookup["student-281", "ray"]["late"] = True
    lookup["student-282", "ray"].update(changes=[], clear=False)
    lookup["student-283", "ray"].update(changes=[], cut=None, clear=False)
    lookup["student-283", "live"]["expected_trigger"] = None
    result = study.summarize(rows)
    assert (
        not result["pass"]
        and result["noops"] == ["student-282"]
        and result["misses"] == ["student-283"]
    )
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1])
    rows[-1]["clock"] = 101
    with pytest.raises(ValueError, match="clock"):
        study.summarize(rows)


def test_local_controls(study):
    if not (study.R75 / "summary.json").is_file():
        pytest.skip("requires R75 controls")
    _, actors, old, refs = study.inputs()
    assert set(actors) == set(study.ice.NAMES) == set(old["cuts"])
    assert len(refs) == 18 and refs["eight-151", "back"]["clear"]


def test_local_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "live-approach-r76-retry"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R76 retry archive")
    original = study.RUNS / "live-approach-r76"
    if original.is_dir():
        for filename in ("plan.json", "eight-151-signals.json"):
            assert (original / filename).read_bytes() == (root / filename).read_bytes()
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    _, _, old, refs = study.inputs()
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["r75"] == study.REPORT
    assert plan["models"] == old["models"] and plan["clocks"] == old["cuts"]
    assert (plan["speed_mps"], plan["gap_seconds"], plan["duration"], plan["consecutive"]) == (
        40,
        1,
        16,
        2,
    )
    assert report["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(report["rows"]) == len(logs) == 27
    data = {}
    for r, line, (name, arm) in zip(
        report["rows"], logs, product(study.ice.NAMES, study.ARMS), strict=True
    ):
        clock = old["cuts"][name]
        assert (r["model"], r["arm"], r["clock"]) == (name, arm, clock)
        tape = study.read(root / f"{name}-{study.ice.TRACK}-{arm}.json", r["tape_sha256"])
        p = study.read(root / f"{name}-{arm}-progress.json", r["progress_sha256"])
        events = check_counter(json.loads(line), 0, len(tape))
        assert events == r["events"] and len(tape) == r["decisions"] == len(p) - 1
        w = p[clock + 97 : clock + 113]
        assert r["clear"] == (
            len(w) == 16 and min(w) >= 224 and not any(t < 2 * (clock + 112) for t in events)
        )
        if arm in ("live", "back"):
            ref = refs[name, arm]
            assert all(
                r[k] == ref[k]
                for k in ("tape_sha256", "progress_sha256", "outcome", "events", "clear", "changes")
            )
        if arm == "live":
            signals = study.read(root / f"{name}-signals.json", r["signals_sha256"])
            assert len(signals) == len(tape)
            hits = [
                speed * 60 >= 40
                and 0 < gap < 1
                and gap * 80 <= speed * 60
                and not (drop or air or wall)
                for speed, gap, drop, air, wall in signals
            ]
            cut = next((i for i in range(1, len(hits)) if hits[i - 1] and hits[i]), None)
            assert r["expected_trigger"] == cut
        else:
            live, original, progress = data[name, "live"]
            cut = r["cut"]
            assert cut == (clock if arm == "back" else live["expected_trigger"])
            if cut is not None:
                assert tape[:cut] == original[:cut] and p[: cut + 1] == progress[: cut + 1]
                before = study.approach.actions.decode_many(r["proposals"])
                after = study.approach.actions.decode_many(tape[cut : cut + 16])
                np.testing.assert_array_equal(before[:, [0, 2, 3, 4]], after[:, [0, 2, 3, 4]])
                assert np.all(after[:, 1] == 2)
                assert r["changes"] == (np.flatnonzero(before[:, 1] != 2) + cut).tolist()
            if not r["changes"]:
                assert tape == original and events == live["events"]
        data[name, arm] = (r, tape, p)
    gains = []
    losses = []
    for name in study.ice.NAMES:
        live, back, ray = [data[name, a][0] for a in study.ARMS]
        if (
            ray["clear"]
            and not live["clear"]
            and ray["changes"]
            and ray["cut"] + 16 <= live["clock"] + 97
        ):
            gains.append(name)
        if back["clear"] and not ray["clear"]:
            losses.append(name)
    assert (gains, losses) == (report["gains"], report["fixed_losses"])
    counts = Counter(n.partition("-")[0] for n in gains)
    assert report["pass"] == (
        not losses and all(counts[f] >= 2 for f in ("eight", "sixteen", "student"))
    )
