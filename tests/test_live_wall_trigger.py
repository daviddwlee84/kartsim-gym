"""Test detector isolation, causal triggers, release and paired scoring."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import live_wall_trigger

    return live_wall_trigger


def test_detector_never_fits_held_seed_or_target(study):
    rows = [{"seed": s, "track": t} for s, t in product(study.SEEDS, study.SOURCES)]
    for seed in study.SEEDS:
        fit = study.split(rows, seed)
        assert len(fit) == 10
        assert all(r["seed"] != seed and r["track"] != study.TARGET for r in fit)
        with pytest.raises(ValueError, match="split"):
            study.split([*rows, fit[0]], seed)
    assert not {"race_start", "wall_contact", "km_to_finish", "last_lap"} & set(study.FEATURES)
    assert len(study.COLUMNS) == len(set(study.COLUMNS)) == 58


def test_next_sixteen_excludes_current_wall_and_short_tail(study):
    states = np.zeros((36, 82), np.float32)
    states[:, study.COLUMNS[0]] = np.arange(36)
    states[17, study.WALL] = 1
    x, y = study.examples(states)
    assert x[:, 0].tolist() == [i for i in range(20) if i != 17]
    assert x[y, 0].tolist() == list(range(1, 17))
    with pytest.raises(ValueError, match="trajectory"):
        study.examples(states[:16])


def make_driver(study, arm, scores):
    def student(obs):
        return np.zeros((1, 5), dtype=int)

    def teacher(obs):
        return np.ones((1, 5), dtype=int)

    values = iter(scores)
    return study.Driver(student, teacher, arm, lambda _: next(values))


def test_predictive_fires_once_and_releases_even_if_wall_occurs(study):
    driver = make_driver(study, "predictive", [0.49, 0.5])
    obs = np.zeros((12, 82), np.float32)
    obs[[4, 10], study.WALL] = 1
    assert [int(driver(x[None])[0, 0]) for x in obs] == [0] + [1] * 8 + [0] * 3
    assert driver.trigger == 1 and driver.changes == list(range(1, 9))
    assert driver.trigger_score == 0.5


def test_first_wall_disarms_prediction_but_starts_reactive(study):
    obs = np.zeros((13, 82), np.float32)
    obs[[1, 11], study.WALL] = 1
    for arm in study.ARMS:
        driver = make_driver(study, arm, [0.1] if arm == "predictive" else [])
        got = [int(driver(x[None])[0, 0]) for x in obs]
        assert got == ([0] + [1] * 8 + [0] * 4 if arm == "reactive" else [0] * 13)
        assert driver.trigger == (1 if arm == "reactive" else None)


def test_alert_uses_unmodified_timeline(study):
    assert study.alert(4, 20, 40) == "hit"
    assert study.alert(3, 20, 40) == "false_alarm"
    assert study.alert(None, 20, 40) == "miss"
    assert study.alert(None, None, 40) == "clear"
    assert study.alert(24, None, 40) == "censored"
    assert study.alert(23, None, 40) == "false_alarm"
    with pytest.raises(ValueError, match="anticipatory"):
        study.alert(20, 20, 40)


def test_two_changed_released_wins_and_retention_are_required(study):
    rows = []
    for seed, t in product(study.SEEDS, study.SOURCES):
        row = {"seed": seed, "track": t, "alert": "hit"}
        for arm in study.ARMS:
            win = t != study.TARGET or (arm == "predictive" and seed != 283)
            row[arm] = {
                "outcome": "finished" if win else "noProgress",
                "events": [],
                "trigger": None if arm == "student" else 10,
                "changes": [] if arm == "student" else [10],
                "decisions": 50,
            }
        rows.append(row)
    assert study.summarize(rows)["pass"]
    target = next(r for r in rows if r["track"] == study.TARGET)
    for invalid in ({"changes": []}, {"events": [50]}, {"decisions": 18}):
        old = target["predictive"]
        target["predictive"] = {**old, **invalid}
        assert not study.summarize(rows)["pass"]
        target["predictive"] = old
    target["reactive"]["outcome"] = "finished"
    assert not study.summarize(rows)["pass"]
    target["reactive"]["outcome"] = "noProgress"
    next(r for r in rows if r["track"] != study.TARGET)["predictive"]["events"] = [40]
    assert not study.summarize(rows)["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1])


def test_local_archive_if_present(study):
    root = study.RUNS / "live-wall-trigger-r58"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R58 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["source"] == study.LABELS
    assert (plan["duration"], plan["horizon"], plan["threshold"]) == (8, 16, 0.5)
    assert plan["features"] == list(study.FEATURES) and report["cpu_s"] < plan["cpu_limit"]
    exports = study.read(root / "exports.json", report["exports_sha256"])
    source = study.read(study.COLLECTION / "summary.json", study.LABELS)
    for seed in study.SEEDS:
        key = str(seed)
        inputs = [
            r["data_sha256"]
            for r in source["rows"]
            if r["track"] != study.TARGET and r["seed"] != seed
        ]
        assert len(inputs) == 10 and inputs == exports[key]["inputs"] == plan["training"][key]
        study.checked(root / f"risk-{seed}.pt", exports[key]["sha256"])
    logs = study.checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == 54
    for i, (row, ref) in enumerate(zip(report["rows"], source["rows"], strict=True)):
        assert (row["seed"], row["track"]) == (ref["seed"], ref["track"])
        base = row["student"]
        original = study.read(
            study.COLLECTION / "{model}-{track}.json".format(**ref), ref["tape_sha256"]
        )
        assert row["alert"] == study.alert(
            row["predictive"]["trigger"], base["first_wall"], base["decisions"]
        )
        assert row["reactive"]["trigger"] == base["first_wall"]
        for j, arm in enumerate(study.ARMS):
            branch = row[arm]
            tape = study.read(root / "{model}-{track}.json".format(**branch), branch["tape_sha256"])
            assert len(tape) == branch["decisions"]
            assert (
                study.check_counter(json.loads(logs[i * 3 + j]), 0, len(tape)) == branch["events"]
            )
            cut = branch["trigger"]
            if not branch["changes"]:
                assert tape == original
            else:
                first = branch["changes"][0]
                assert tape[:first] == original[:first] and tape[first] != original[first]
                assert all(cut <= k < cut + 8 for k in branch["changes"])
    result = study.summarize(report["rows"])
    assert result == {k: report[k] for k in result}


def test_frozen_alarm_reproduces_first_threshold_crossing(study):
    root = study.RUNS / "live-wall-trigger-r58"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R58 archive")
    report = json.loads((root / "summary.json").read_bytes())
    exports = study.read(root / "exports.json", report["exports_sha256"])
    source = study.read(study.COLLECTION / "summary.json", study.LABELS)
    models = {}
    for seed in study.SEEDS:
        path = study.checked(root / f"risk-{seed}.pt", exports[str(seed)]["sha256"])
        net = study.Risk()
        net.load_state_dict(study.torch.load(path, map_location="cpu", weights_only=True))
        models[seed] = net.eval()

    def strict(branch):
        return branch["outcome"] == "finished" and not branch["events"]

    gains, losses = [], []
    for row, ref in zip(report["rows"], source["rows"], strict=True):
        seed, track = row["seed"], row["track"]
        path = study.COLLECTION / "{model}-{track}.npz".format(**ref)
        with np.load(study.checked(path, ref["data_sha256"]), allow_pickle=False) as data:
            states = data["states"]
        wall = int(np.flatnonzero(states[:, study.WALL])[0])
        assert wall == row["student"]["first_wall"]
        # Use single observations as in the live controller. No assisted states here.
        scores = [models[seed].risk(x[None]) for x in states[:wall]]
        cut = next((i for i, score in enumerate(scores) if score >= 0.5), None)
        predictive = row["predictive"]
        assert cut == predictive["trigger"]
        if cut is None:
            assert row["alert"] == "miss"
        else:
            assert scores[cut] == pytest.approx(predictive["trigger_score"], abs=1e-6)
            assert row["alert"] == ("hit" if 1 <= wall - cut <= 16 else "false_alarm")
        if track == study.TARGET:
            if (
                cut is not None
                and predictive["changes"]
                and predictive["decisions"] > cut + 8
                and strict(predictive)
                and not strict(row["student"])
                and not strict(row["reactive"])
            ):
                gains.append(seed)
        elif strict(row["student"]) and not strict(predictive):
            losses.append([seed, track])
    assert (gains, losses) == (report["gains"], report["losses"])
    assert report["pass"] == (len(gains) >= 2 and not losses)
