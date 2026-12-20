"""Check strict retention, matched interventions and R77's frozen source grid."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ray_retention

    return ray_retention


def pair(name, track):
    return {
        "model": name,
        "track": track,
        "cut": 10,
        "changes": [10],
        "live": {"outcome": "noProgress", "events": [], "decisions": 50},
        "ray": {"outcome": "finished", "events": [], "decisions": 50},
    }


def test_requires_change_release_and_retention(study):
    r = pair("eight-151", "a")
    assert study.counts([r])["pass"]
    r["ray"]["decisions"] = 26
    assert study.counts([r])["short"] == 1 and not study.counts([r])["gains"]
    r["ray"]["decisions"] = 27
    assert study.counts([r])["pass"]
    r["changes"] = []
    assert study.counts([r])["noop"] == 1 and not study.counts([r])["pass"]
    r["cut"] = None
    assert study.counts([r])["miss"] == 1 and not study.counts([r])["noop"]
    r.update(cut=10, changes=[10])
    extra = pair("eight-151", "b")
    extra["ray"]["events"] = [11]
    assert not study.counts([r, extra])["pass"]
    extra["live"]["outcome"] = "finished"
    extra["ray"].update(events=[], outcome="fell")
    assert study.counts([r, extra])["losses"] == ["b"]
    assert not study.counts([r, extra])["pass"]


def test_each_seed_must_pass_on_complete_panels(study):
    panels = [list("abcdefghij"), list("klmnopqrst")]
    rows = [pair(m, t) for m, t in product(study.MODELS, panels[0] + panels[1])]
    assert study.summarize(rows, panels)["pass"]
    for r in rows[-20:]:
        r["ray"]["outcome"] = "noProgress"
    assert not study.summarize(rows, panels)["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize([*rows[:-1], rows[0]], panels)
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows, [panels[0], panels[0]])


def test_control_checks_dnf_progress_and_strict(study):
    old = {
        "track": "a",
        "status": "evaluated",
        "outcome": "noProgress",
        "seconds": None,
        "progress_m": 10.0,
        "decisions": 3,
    }
    row = {**old, "events": []}
    ref = (old, {"strict": False}, None)
    study.check_control(row, [1] * 3, ref)
    with pytest.raises(ValueError, match="mismatch"):
        study.check_control({**row, "progress_m": 11.0}, [1] * 3, ref)
    with pytest.raises(ValueError, match="mismatch"):
        study.check_control(row, [1] * 3, (old, {"strict": True}, None))


def test_local_sources(study):
    if not (study.R76 / "summary.json").is_file():
        pytest.skip("requires verified R76 archive")
    _, plan, refs, actors = study.inputs()
    assert len(refs) == 60 and set(actors) == set(study.MODELS)
    assert len(plan["tracks"]) == 20 and study.ray.ice.TRACK not in plan["tracks"]
    assert [
        sum(refs[m, t][1]["strict"] for m, t in product(study.MODELS, p)) for p in plan["panels"]
    ] == [13, 8]
    assert all(refs[m, t][0]["model"] == "parent" for m, t in refs)


def test_local_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "ray-retention-r77"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R77 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    _, expected, refs, _ = study.inputs()
    assert plan == expected and report["cpu_s"] < plan["cpu_limit"]
    logs = checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    rows = report["rows"]
    assert len(rows) == 60 and len(logs) == 120
    for i, (r, (name, t)) in enumerate(
        zip(rows, product(study.MODELS, plan["tracks"]), strict=True)
    ):
        assert (r["model"], r["track"]) == (name, t)
        tapes = {}
        for j, arm in enumerate(("live", "ray")):
            branch = r[arm]
            tape = study.read(root / f"{name}-{t}-{arm}.json", branch["tape_sha256"])
            assert len(tape) == branch["decisions"]
            assert check_counter(json.loads(logs[2 * i + j]), 0, len(tape)) == branch["events"]
            tapes[arm] = tape
        live, ray = tapes["live"], tapes["ray"]
        study.check_control(r["live"], live, refs[name, t])
        signals = study.read(root / f"{name}-{t}-signals.json", r["signals_sha256"])
        assert len(signals) == len(live)
        hits = [
            v * 60 >= 40 and 0 < d < 1 and d * 80 <= v * 60 and not (drop or air or wall)
            for v, d, drop, air, wall in signals
        ]
        cut = next((k for k in range(1, len(hits)) if hits[k - 1] and hits[k]), None)
        assert cut == r["cut"]
        if cut is not None:
            assert live[:cut] == ray[:cut]
            assert [x for x in r["live"]["events"] if x < 2 * cut] == [
                x for x in r["ray"]["events"] if x < 2 * cut
            ]
            before = study.ray.approach.actions.decode_many(r["proposals"])
            after = study.ray.approach.actions.decode_many(ray[cut : cut + 16])
            np.testing.assert_array_equal(before[:, [0, 2, 3, 4]], after[:, [0, 2, 3, 4]])
            assert np.all(after[:, 1] == 2)
            assert (np.flatnonzero(before[:, 1] != 2) + cut).tolist() == r["changes"]
        if not r["changes"]:
            assert live == ray and r["live"] == r["ray"]
        else:
            first = r["changes"][0]
            assert live[:first] == ray[:first] and live[first] != ray[first]
    passes = []
    for model in study.MODELS:
        group = [r for r in rows if r["model"] == model]
        a, b = [
            {r["track"] for r in group if r[k]["outcome"] == "finished" and not r[k]["events"]}
            for k in ("live", "ray")
        ]
        released = {
            r["track"]
            for r in group
            if r["changes"] and r["cut"] is not None and r["ray"]["decisions"] > r["cut"] + 16
        }
        rescues = [sum(len(r[k]["events"]) for r in group) for k in ("live", "ray")]
        score = report["scores"][model]
        assert set(score["gains"]) == (b - a) & released and set(score["losses"]) == a - b
        assert score["strict"] == [len(a), len(b)] and score["rescues"] == rescues
        passes.append(bool((b - a) & released) and a <= b and rescues[1] <= rescues[0])
        assert score["pass"] == passes[-1]
        for panel, split in zip(plan["panels"], score["panels"], strict=True):
            roads = set(panel)
            subset = [r for r in group if r["track"] in roads]
            assert len(subset) == 10
            assert set(split["gains"]) == (b - a) & released & roads
            assert set(split["losses"]) == (a - b) & roads
            assert split["strict"] == [len(a & roads), len(b & roads)]
            assert split["finished"] == [
                sum(r[arm]["outcome"] == "finished" for r in subset) for arm in ("live", "ray")
            ]
            assert split["rescues"] == [
                sum(len(r[arm]["events"]) for r in subset) for arm in ("live", "ray")
            ]
            assert split["miss"] == sum(r["cut"] is None for r in subset)
            assert split["noop"] == sum(r["cut"] is not None and not r["changes"] for r in subset)
            assert split["short"] == sum(
                r["cut"] is not None and r["ray"]["decisions"] <= r["cut"] + 16 for r in subset
            )
    assert report["pass"] == all(passes)
