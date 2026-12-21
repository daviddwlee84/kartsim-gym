"""Check detector separation, online triggering, controls and archived scores."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rescue_warning

    return rescue_warning


def test_training_window_and_exclusions(study):
    states = np.zeros((130, 82), np.float32)
    states[120:] = 1
    x, y = study.examples("mine_R06", states, [241])
    assert len(x) == 120 and not x.any() and np.flatnonzero(y).tolist() == list(range(16, 33))
    for road in ("china_R01", "china_R09", "beach_R04"):
        with pytest.raises(ValueError, match="training"):
            study.examples(road, states, [241])
    assert not set(study.wall.FEATURES) & {"last_lap", "km_to_finish", "race_start"}


def test_online_first_pair_only(study):
    class Net:
        def risk(self, obs):
            return obs[0, 0]

    def policy(_):
        return np.array([[1, 1, 0, 0, 0]])

    scores = [0.8, 0.1, 0.5, 0.6] + [1.0] * 20
    actor = study.Driver(policy, Net())
    tape = [actor(np.array([[s]]))[0].tolist() for s in scores]
    assert actor.pulse.cut == study.alarm(scores) == 3
    assert [i for i, a in enumerate(tape) if a[1] == 2] == list(range(3, 19))
    assert all(a[0] == 1 for a in tape)
    assert study.alarm([0.51, 0.49, 0.9]) is None
    with pytest.raises(ValueError, match="scores"):
        study.alarm([float("nan")])


def test_clean_alarm_fails_even_if_no_action_changes(study):
    pairs = [("a", "china_R01"), ("b", "china_R09"), ("a", study.CLEAN)]
    plan = {"targets": [list(p) for p in pairs[:2]], "test": pairs}
    rows = [
        {
            "model": m,
            "track": t,
            "live": {"outcome": "finished", "events": [] if t == study.CLEAN else [200]},
            "cut": None if t == study.CLEAN else 4,
            "changes": [] if t == study.CLEAN else [4],
            "warning": {"outcome": "finished", "events": [], "decisions": 21},
        }
        for m, t in pairs
    ]
    assert study.summarize(rows, plan)["pass"]
    rows[2]["cut"] = 0
    assert not study.summarize(rows, plan)["pass"]
    rows[2]["cut"] = None
    rows[0]["warning"]["decisions"] = 20
    assert not study.summarize(rows, plan)["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1], plan)


def test_local_sources(study):
    if not (study.R82 / "summary.json").is_file():
        pytest.skip("requires R82")
    _, actors, plan, refs, _ = study.inputs()
    assert len(plan["train"]) == 6 and len(plan["test"]) == 13 and len(actors) == 9
    assert {t for _, t in plan["train"]}.isdisjoint(t for _, t in plan["test"])
    assert len(refs) == 19 and all(refs[m, study.CLEAN]["rescues"] == 0 for m in actors)


def test_local_archive(study):
    from pass_forks import checked
    from recovery_rescues import check_counter

    root = study.RUNS / "rescue-warning-r83"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R83 archive")
    d = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", d["plan_sha256"])
    _, _, spec, refs, old = study.inputs()
    assert plan == json.loads(json.dumps(spec)) and d["cpu_s"] < plan["cpu_limit"]
    checked(root / "warning.pt", d["training"]["sha256"])
    logs = checked(root / study.LOG, d["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == 32 and len(d["controls"]) == 6
    for i, ((m, t), live) in enumerate(zip(spec["train"], d["controls"], strict=True)):
        assert live == old[m, t]
        tape = study.read(root / f"{m}-{t}-live.json", live["tape_sha256"])
        assert check_counter(json.loads(logs[i]), 0, len(tape)) == live["events"]
    assert d["training"]["positive"] == 102
    assert d["training"]["negative"] == sum(r["events"][0] // 2 - 17 for r in d["controls"])
    for i, ((m, t), row) in enumerate(zip(spec["test"], d["rows"], strict=True)):
        scores = study.read(root / f"{m}-{t}-scores.json", row["scores_sha256"])
        assert len(scores) == row["live"]["decisions"]
        cut = next(
            (k for k in range(1, len(scores)) if scores[k] >= 0.5 and scores[k - 1] >= 0.5), None
        )
        assert cut == row["cut"]
        tapes = []
        for j, a in enumerate(("live", "warning")):
            run = row[a]
            tape = study.read(root / f"{m}-{t}-{a}.json", run["tape_sha256"])
            assert check_counter(json.loads(logs[6 + i * 2 + j]), 0, len(tape)) == run["events"]
            tapes.append(tape)
        study.search.check_control(row["live"], tapes[0], refs[m, t], assisted=t != study.CLEAN)
        if cut is None:
            assert tapes[0] == tapes[1] and not row["changes"]
        else:
            assert tapes[0][:cut] == tapes[1][:cut]
            assert (
                study.search.approach.check_pulse(tapes[1], row["proposals"], cut, "back")
                == row["changes"]
            )
    assert all(d[k] == v for k, v in study.summarize(d["rows"], spec).items())
