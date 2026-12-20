"""Verify source-only queries, the rescue boundary and student action provenance."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import student_state_labels

    return student_state_labels


def test_pre_action_boundary(study):
    assert study.label_count(5, []) == 5
    for tick in range(10):
        assert study.label_count(5, [tick]) == tick // 2
    assert study.label_count(5, [3, 8]) == 1
    for bad in ([-1], [10], [1, 1], [4, 2]):
        with pytest.raises(ValueError, match="rescue"):
            study.label_count(5, bad)


def test_complete_grid_keeps_failures(study):
    rows = [
        {
            "seed": seed,
            "track": t,
            "model": f"w256-{seed}",
            "teacher": study.teacher_for(t),
            "outcome": "noProgress",
            "verified": True,
            "decisions": 10,
            "labels": 10,
            "events": [],
            "data_sha256": "states",
            "tape_sha256": "tape",
            "disagreements": 2,
        }
        for seed, t in product(study.SEEDS, study.SOURCES)
    ]
    assert study.validate_grid(rows) == {"labels": 180, "disagreements": 36, "pass": True}
    rows[0].update(events=[0], labels=0, disagreements=0)
    assert not study.validate_grid(rows)["pass"]
    with pytest.raises(ValueError, match="missing"):
        study.validate_grid(rows[:-1])
    with pytest.raises(ValueError, match="source"):
        study.teacher_for("unregistered")
    rows[0]["teacher"] = "unknown"
    with pytest.raises(ValueError, match="visit"):
        study.validate_grid(rows)


def test_parent_and_counter_match(study):
    row = {
        "model": "w256-281",
        "track": study.TARGET,
        "outcome": "noProgress",
        "seconds": None,
        "decisions": 2,
    }
    ref = {**row, "steps": 2, "rescues": 1}
    counter = {"steps": 2, "ticks": 4, "events": [2], "kart": 0, "start": 0, "end": 1}
    assert study.verify_parent(row, [1, 1], counter, ref, counter) == [2]
    for wrong in ({"steps": 3}, {"outcome": "fell"}, {"rescues": 2}):
        with pytest.raises(ValueError, match="R28"):
            study.verify_parent(row, [1, 1], counter, {**ref, **wrong}, counter)
    with pytest.raises(ValueError, match="mismatch"):
        study.verify_parent(row, [1, 1], counter, ref, {**counter, "events": [3]})


def test_local_ledger(study):
    root = study.RUNS / "student-state-labels-r55"
    if not (root / "summary.json").is_file():
        pytest.skip("requires local R55 collection")
    report = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", report["plan_sha256"]).read_bytes())
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["r28"] == study.REFERENCE
    assert report["cpu_s"] < plan["cpu_limit"]
    _, paths, weights = study.sources()
    assert weights == plan["teachers"]
    teachers = {
        k: study.policy(
            study.torch.load(study.checked(paths[k], sha), map_location="cpu", weights_only=True)
        )
        for k, sha in weights.items()
    }
    events = study.checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    for row, line in zip(report["rows"], events, strict=True):
        stem = "{model}-{track}".format(**row)
        tape = json.loads(study.checked(root / f"{stem}.json", row["tape_sha256"]).read_bytes())
        assert len(tape) == row["decisions"]
        assert study.check_counter(json.loads(line), 0, len(tape)) == row["events"]
        with np.load(
            study.checked(root / f"{stem}.npz", row["data_sha256"]), allow_pickle=False
        ) as d:
            n = row["labels"]
            assert d["states"].shape == (n, 82) and d["logits"].shape == (n, 13)
            teacher = teachers[row["teacher"]]
            with study.torch.no_grad():
                y = teacher.actor(teacher.norm(study.torch.from_numpy(d["states"])))
            np.testing.assert_array_equal(y.numpy(), d["logits"])
            proposed = study.actions.encode(study.greedy(y).numpy())
            assert np.count_nonzero(proposed != np.asarray(tape[:n])) == row["disagreements"]
    result = study.validate_grid(report["rows"])
    assert result == {k: report[k] for k in result}
