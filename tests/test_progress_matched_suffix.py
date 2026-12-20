"""Check per-draw progress matching, donor exclusion and uncovered bands."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import progress_matched_suffix

    return progress_matched_suffix


@pytest.fixture
def progress(study):
    a, b, c = study.recovery.STUDENTS
    return {
        study.DONOR: np.array([0.0, 499.0, 500.0, 1000.0]),
        a: np.array([0.0]),
        b: np.array([501.0, 1001.0]),
        c: np.array([999.0, 1200.0]),
    }


def test_no_self_or_out_of_band_replacements(study, progress):
    student, b, c = study.recovery.STUDENTS
    q = study.torch.arange(40).reshape(1, -1) / 40
    idx, stats = study.replacements(student, progress, q, 281)
    pool = np.concatenate([progress[b], progress[c]])
    assert stats["donors"] == [b, c]
    assert stats["kept"] == stats["replaced"] == 20
    assert sum(stats["by_donor"].values()) == 20
    assert (idx[0, :20] == -1).all()
    assert (idx[0, 20:] >= 0).all()
    assert (pool[idx[0, 20:30].numpy()] // 500 == 1).all()
    assert (pool[idx[0, 30:].numpy()] // 500 == 2).all()
    assert stats["kept_by_band"][1] == 20
    repeat, other = study.replacements(student, progress, q, 281)
    assert study.torch.equal(idx, repeat) and other == stats


def test_target_only_and_labels_travel_with_states(study, progress):
    torch = study.torch
    student = study.recovery.STUDENTS[0]

    def pair(values):
        x = torch.as_tensor(values, dtype=torch.float32)
        return x, x + 10000

    bank = {t: pair(progress[study.DONOR]) for t in study.SOURCES}
    demos = {s: pair(progress[s]) for s in study.recovery.STUDENTS}
    q = torch.arange(40).repeat(1, len(study.SOURCES), 1) / 40
    idx, _ = study.replacements(student, progress, q[:, -1, :], 281)
    sampler = study.Matched(student, demos, q, idx)
    a, ya = study.training.batches(bank, demos, student, q[0], "ordinary")
    b, yb = sampler(bank, demos, student, q[0], "matched")
    assert torch.equal(a[:220], b[:220]) and torch.equal(ya[:220], yb[:220])
    assert (a[220:] != b[220:]).all()
    assert torch.equal(a // 500, b // 500) and torch.equal(yb, b + 10000)
    with pytest.raises(ValueError, match="paired"):
        sampler(bank, demos, student, q[0], "matched")


def test_missing_bands_and_invalid_draws(study, progress):
    student = study.recovery.STUDENTS[0]
    q = study.torch.zeros((3, 40))
    idx, stats = study.replacements(student, progress, q, 281)
    assert (idx == -1).all() and stats["kept"] == 120 and stats["replaced"] == 0
    for invalid in (q[:, :39], q + 1, q - 1, q + float("nan")):
        with pytest.raises(ValueError, match="quantiles"):
            study.replacements(student, progress, invalid, 281)
    progress[study.DONOR][0] = np.nan
    with pytest.raises(ValueError, match="progress"):
        study.replacements(student, progress, q, 281)


def test_private_matched_panel_if_present(study):
    from matched_target_dose import summarize
    from recovery_rescues import check_counter

    root = study.RUNS / "progress-matched-suffix-r34"
    if not (root / "summary.json").is_file():
        pytest.skip("requires the private R34 progress comparison")
    report = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", report["plan_sha256"]))
    stats = json.loads(study.checked(root / "selection.json", report["selection_sha256"]))
    exports = json.loads(study.checked(root / "exports.json", report["exports_sha256"]))
    baseline = json.loads(
        study.checked(study.RUNS / "suffix-imitation-r33/summary.json", study.coverage.REFERENCE)
    )
    prior = json.loads(
        study.checked(study.RUNS / "suffix-coverage-r33/summary.json", study.COVERAGE)
    )
    assert plan["baseline"] == study.coverage.REFERENCE and plan["coverage"] == study.COVERAGE
    assert tuple(plan["edges"]) == study.coverage.EDGES and tuple(plan["seeds"]) == study.SEEDS
    assert set(stats) == set(study.recovery.STUDENTS)
    for student, record in stats.items():
        ref = prior["students"][student]
        assert record["donors"] == ref["donors"] and student not in record["donors"]
        assert record["ordinary"] == ref["ordinary"]
        assert record["kept_by_band"] == [
            n if count == 0 else 0
            for n, count in zip(ref["ordinary"], ref["available"], strict=True)
        ]
        assert sum(record["kept_by_band"]) == record["kept"]
        assert sum(record["by_donor"].values()) == record["replaced"] == 10240 - record["kept"]
    names = [f"{arm}-{seed}" for seed in study.SEEDS for arm in study.ARMS]
    assert set(exports) == set(names) and len(set(exports.values())) == 6
    for name, digest in exports.items():
        study.checked(root / f"{name}.pt", digest)
    rows = report["rows"]
    assert [(r["model"], r["track"]) for r in rows] == [
        (n, t) for n in names for t in study.SOURCES
    ]
    logs = (root / "workspace/webclone/KartSim-src/client/counts.jsonl").read_text().splitlines()
    for row, line in zip(rows, logs, strict=True):
        assert len(check_counter(json.loads(line), 0, row["steps"])) == row["rescues"]
        if row["model"].startswith("ordinary-"):
            assert row in baseline["rows"]
        if row["outcome"] == "finished":
            tape = json.loads(
                study.checked(root / "{model}-{track}.json".format(**row), row["tape_sha256"])
            )
            assert (tape["track"], tape["outcome"], tape["seconds"], len(tape["actions"])) == (
                row["track"],
                "finished",
                row["seconds"],
                row["steps"],
            )
    result = summarize(rows, study.ARMS)
    assert json.loads(json.dumps(result)) == {k: report[k] for k in result}
    assert study.decision(result["pairs"]) == {k: report[k] for k in ("pass", "passed_seeds")}
