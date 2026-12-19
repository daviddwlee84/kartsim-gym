"""Exercise the offline audit with byte fixtures, without torch or a simulator."""

import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def summarize(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from scripts.summarize_dagger import summarize

    return summarize


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def races(progress):
    return {
        case: {
            "progress_m": progress,
            "outcome": "stuck",
            "decisions": 108,
            "seconds": None,
            "forced": 0 if case == "none" else 8,
            "changed": 3 if case == "left" else 0,
        }
        for case in ("none", "left", "right")
    }


def study(path, seed=101, score=50):
    path.mkdir()

    def save(name):
        (path / f"{name}.pt").write_bytes(name.encode())
        return digest(name)

    base = [
        {
            "file": f"race-{i}.npz",
            "outcome": "finished",
            "seconds": 1.9,
            "sha256": digest(f"{seed}-{i}"),
            "split": split,
            "teacher_greedy": i == 0,
            "seed": 71 + i,
            "decisions": 60,
        }
        for i, split in enumerate(("train", "validation"))
    ]
    report = {
        "schema": "camera-dagger-v1",
        "seed": seed,
        "track": "test",
        "base": {
            "schema": "aligned-teacher-v1",
            "track": "test",
            "teacher_sha256": digest("ppo"),
            "pin": "a" * 40,
            "checkout": "a" * 40,
            "races": base,
        },
        "epochs_per_round": 2,
        "budget_per_round": 4,
        "batch": 64,
        "lr": 0.0003,
        "torch": "test",
        "device": "cpu",
        "initial_sha256": save("initial"),
        "initial_races": races(1),
        "rounds": [],
    }
    for i, beta in enumerate((0.75, 0.5, 0.25), 1):
        entry = {}
        for arm in ("teacher_only", "dagger"):
            name = f"{arm}-{i}"
            entry[arm] = {
                "beta": beta if arm == "dagger" else 1.0,
                "parent": digest("initial" if i == 1 else f"{arm}-{i - 1}"),
                "additional": [
                    {
                        "file": f"{name}-0.npz",
                        "decisions": 4,
                        "student_steps": i if arm == "dagger" else 0,
                        "split": "train",
                        "sha256": digest(name + "-data"),
                    }
                ],
                "fit": {
                    "sha256": save(name),
                    "parameters": 2,
                    "train_samples": 60 + i * 4,
                    "validation_samples": 60,
                    "updates": 2 if i == 1 else 4,
                },
                "races": races(1000 if i < 3 else score if arm == "dagger" else 50),
            }
        report["rounds"].append(entry)
    (path / "summary.json").write_text(json.dumps(report))
    return report


def test_final_pairs(summarize, tmp_path):
    a, b, c = (tmp_path / str(s) for s in (101, 201, 301))
    study(a, 101, 10)
    study(b, 201, 50)
    report = study(c, 301, 90)
    final = report["rounds"][-1]["dagger"]["races"]
    final["none"].update(outcome="finished", seconds=10)
    final["left"] = final["none"] | {"forced": 8}
    final["right"]["changed"] = 1
    (c / "summary.json").write_text(json.dumps(report))
    result = summarize([c, a, b])
    assert [s["seed"] for s in result["studies"]] == [101, 201, 301]
    assert result["studies"][2]["rounds"][-1]["dagger"]["races"] == final
    clean = result["final"]["none"]
    assert clean["pairs"] == 3 and clean["ties"] == 1
    assert clean["dagger"]["wins"] == clean["teacher_only"]["wins"] == 1
    assert clean["dagger"]["median_progress_m"] == 50
    assert clean["dagger"]["finishes"] == 1
    left = result["final"]["left"]
    assert left["pairs"] == 2 and left["excluded_no_op"] == 1
    assert left["dagger"]["median_progress_m"] == 30
    assert left["dagger"]["changed_all"] == 6 and left["teacher_only"]["changed_all"] == 9
    right = result["final"]["right"]
    assert right["pairs"] == 0 and right["dagger"]["median_progress_m"] is None
    assert right["dagger"]["finishes"] == 0


def test_single_and_duplicate(summarize, tmp_path):
    path = tmp_path / "study"
    study(path)
    result = summarize([path])
    assert result["final"]["none"]["ties"] == 1
    assert [r["dagger"]["student_steps"] for r in result["studies"][0]["rounds"]] == [1, 2, 3]
    with pytest.raises(ValueError, match="duplicate seed"):
        summarize([path, path])


def test_round_seed_boundaries(summarize, tmp_path):
    a, b, c = (tmp_path / str(seed) for seed in (7, 9, 10))
    for path in (a, b, c):
        study(path, int(path.name))
    with pytest.raises(ValueError, match="round seed overlap"):
        summarize([b, a])
    assert len(summarize([a, c])["studies"]) == 2


@pytest.mark.parametrize("seed", [69, 71])
def test_validation_seed_overlap(summarize, tmp_path, seed):
    path = tmp_path / "study"
    study(path, seed)  # Validation seed 72 is the last or first round seed.
    with pytest.raises(ValueError, match="validation seed overlap"):
        summarize([path])


def test_additional_files_not_contents_must_be_unique(summarize, tmp_path):
    path = tmp_path / "study"
    report = study(path)
    rows = report["rounds"][0]["teacher_only"]["additional"]
    rows[0]["decisions"] = 2
    rows.append(rows[0].copy())
    (path / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="duplicate file"):
        summarize([path])
    rows[1]["file"] = "teacher_only-1-1.npz"
    (path / "summary.json").write_text(json.dumps(report))
    summarize([path])


def test_initial_races_match_per_checkpoint(summarize, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    study(a)
    report = study(b, 201)
    report["initial_races"]["left"]["progress_m"] += 1
    (b / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="inconsistent initial races"):
        summarize([a, b])
    (b / "initial.pt").write_bytes(b"other")
    report["initial_sha256"] = digest("other")
    for arm in report["rounds"][0].values():
        arm["parent"] = report["initial_sha256"]
    (b / "summary.json").write_text(json.dumps(report))
    summarize([a, b])


@pytest.mark.parametrize("change", [{"seconds": 1.91}, {"outcome": "stuck", "seconds": None}])
def test_base_results_must_match(summarize, tmp_path, change):
    a, b = tmp_path / "a", tmp_path / "b"
    study(a)
    report = study(b, 201)
    report["base"]["races"][1].update(change)
    (b / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="incompatible settings or split"):
        summarize([a, b])


def test_no_op_must_match_finish_time(summarize, tmp_path):
    path = tmp_path / "study"
    report = study(path)
    final = report["rounds"][-1]["dagger"]["races"]
    final["none"].update(outcome="finished", seconds=3.45)
    final["right"].update(outcome="finished", seconds=3.46)
    (path / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="no-op differs from clean"):
        summarize([path])


def test_unchanged_before_intervention_only(summarize, tmp_path):
    path = tmp_path / "study"
    report = study(path)
    for row in report["initial_races"].values():
        row.update(decisions=100, forced=0, changed=0)
    (path / "summary.json").write_text(json.dumps(report))
    summarize([path])
    for case, row in report["initial_races"].items():
        row.update(decisions=101, forced=int(case != "none"))
    (path / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="both directions unchanged"):
        summarize([path])


@pytest.mark.parametrize("pin", ["a" * 39, "z" * 40])
def test_matching_but_invalid_pin(summarize, tmp_path, pin):
    path = tmp_path / "study"
    report = study(path)
    report["base"].update(pin=pin, checkout=pin)
    (path / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="pin SHA"):
        summarize([path])


@pytest.mark.parametrize("name", ["initial.pt", "teacher_only-1.pt", "dagger-3.pt"])
def test_checkpoint(summarize, tmp_path, name):
    path = tmp_path / "study"
    study(path)
    (path / name).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        summarize([path])
    (path / name).unlink()
    with pytest.raises(ValueError, match="missing"):
        summarize([path])


@pytest.mark.parametrize(
    ("keys", "bad"),
    [
        (("base", "races", 1, "split"), "train"),
        (("base", "races", 0, "file"), "teacher_only-1-0.npz"),
        (("base", "races", 0, "outcome"), "unknown"),
        (("base", "races", 0, "seconds"), True),
        (("base", "races", 1, "seconds"), None),
        (("base", "races"), {}),
        (("torch",), []),
        (("rounds",), {"a": {}, "b": {}, "c": {}}),
        (("initial_races",), ["none", "left", "right"]),
        (("initial_races", "right", "progress_m"), 2),
        (("initial_races", "right", "outcome"), "fell"),
        (("initial_races", "right", "decisions"), 109),
        (("initial_races", "left"), races(1)["left"] | {"outcome": "finished", "seconds": True}),
        (("rounds", 0, "teacher_only", "beta"), True),
        (("rounds", 0, "dagger", "additional"), {}),
        (("rounds", 0, "dagger", "additional", 0, "file"), "dagger-1-1.npz"),
        (("rounds", 0, "dagger", "additional", 0, "file"), "teacher_only-1-0.npz"),
        (("rounds", 0), {}),
        (("rounds", 1, "dagger", "parent"), digest("teacher_only-1")),
        (("rounds", 0, "dagger", "beta"), 0.25),
        (("rounds", 1, "teacher_only", "additional", 0, "student_steps"), 1),
        (("rounds", 1, "dagger", "additional", 0, "decisions"), 3),
        (("rounds", 1, "dagger", "additional", 0, "split"), "validation"),
        (("rounds", 1, "dagger", "fit", "train_samples"), 64),
        (("rounds", 1, "dagger", "fit", "validation_samples"), 61),
        (("rounds", 1, "dagger", "fit", "updates"), 3),
        (("rounds", 2, "dagger", "races", "left", "changed"), 9),
        (("rounds", 2, "teacher_only", "races", "none", "progress_m"), float("nan")),
    ],
)
def test_reject_invalid(summarize, tmp_path, keys, bad):
    path = tmp_path / "study"
    report = study(path)
    node = report
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = bad
    (path / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        summarize([path])


@pytest.mark.parametrize("key", ["teacher_sha256", "seed", "device"])
def test_reject_incompatible(summarize, tmp_path, key):
    a, b = tmp_path / "a", tmp_path / "b"
    study(a)
    report = study(b, 201)
    if key == "teacher_sha256":
        report["base"][key] = digest("other")
    elif key == "seed":
        report["base"]["races"][0][key] = 70
    else:
        report[key] = "cuda"
    (b / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="incompatible settings or split"):
        summarize([a, b])
