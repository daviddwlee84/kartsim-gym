"""Keep rescue-free handoff labels separate from autonomous driving scores."""

import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import suffix_imitation

    return suffix_imitation


def test_only_target_block_changes_and_no_self_examples(study):
    torch = study.torch

    def example(k):
        x = k * 100 + torch.arange(k + 5)
        return x, x + 1

    bank = {t: example(i) for i, t in enumerate(study.SOURCES)}
    demos = {n: example(i + 6) for i, n in enumerate(study.recovery.STUDENTS)}
    q = torch.rand((6, 40), generator=torch.Generator().manual_seed(33281))
    for i, student in enumerate(study.recovery.STUDENTS):
        (a, ya), (b, yb) = [study.batches(bank, demos, student, q, arm) for arm in study.ARMS]
        assert torch.equal(a[:200], b[:200]) and torch.equal(ya[:200], yb[:200])
        assert torch.equal(a + 1, ya) and torch.equal(b + 1, yb)
        assert torch.bincount(a // 100).tolist() == [40] * 6
        counts = torch.bincount(b // 100, minlength=9).tolist()
        assert counts[:5] == [40] * 5 and counts[5] == 0
        assert counts[6:] == [0 if j == i else 20 for j in range(3)]


def test_missing_or_unknown_donor_is_rejected(study):
    demos = dict.fromkeys(study.recovery.STUDENTS)
    with pytest.raises(ValueError, match="donor"):
        study.donors("unknown", demos)
    del demos[study.recovery.STUDENTS[-1]]
    with pytest.raises(ValueError, match="donor"):
        study.donors(study.recovery.STUDENTS[0], demos)


def test_gate_requires_target_gain_and_no_strict_loss(study):
    from matched_target_dose import summarize

    rows = []
    for seed in study.SEEDS:
        for arm in study.ARMS:
            for track in study.SOURCES:
                win = track != study.TARGET or arm == "suffix"
                rows.append(
                    {
                        "model": f"{arm}-{seed}",
                        "track": track,
                        "outcome": "finished" if win else "stuck",
                        "tape_sha256": "verified" if win else None,
                        "rescues": 0,
                    }
                )

    def gate():
        return study.decision(summarize(rows, study.ARMS)["pairs"])

    assert gate()["pass"]
    next(r for r in rows if r["model"] == "suffix-281" and r["track"] != study.TARGET)[
        "rescues"
    ] = 1
    next(r for r in rows if r["model"] == "suffix-282" and r["track"] == study.TARGET)[
        "rescues"
    ] = 1
    assert gate() == {"pass": False, "passed_seeds": [283]}


def test_private_bank_if_present(study):
    root = study.RUNS / "student-recovery-coverage-r32"
    if not (root / "summary.json").is_file():
        pytest.skip("requires the local R32 demonstration bank")
    _, tracks, _, _, teacher, _, actors = study.recovery.inputs()
    demos = study.verified_suffixes(root, teacher, actors, tracks)
    assert {name: len(x) for name, (x, _) in demos.items()} == {
        "quarter-281": 2103,
        "quarter-282": 3637,
        "quarter-283": 1902,
    }


def test_local_autonomous_scores_if_present(study):
    from matched_target_dose import summarize
    from recovery_rescues import check_counter

    root = study.RUNS / "suffix-imitation-r33"
    if not (root / "summary.json").is_file():
        pytest.skip("requires the private R33 evaluation")
    report = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", report["plan_sha256"]))
    exports = json.loads(study.checked(root / "exports.json", report["exports_sha256"]))
    assert plan["archive"] == study.ARCHIVE and tuple(plan["arms"]) == study.ARMS
    assert plan["updates"] == 256 and plan["per_road"] == 40
    assert tuple(plan["tracks"]) == study.SOURCES and tuple(plan["seeds"]) == study.SEEDS
    names = [f"{arm}-{seed}" for seed in study.SEEDS for arm in study.ARMS]
    assert set(exports) == set(names) and len(set(exports.values())) == 6
    for seed in study.SEEDS:
        parent = f"quarter-{seed}"
        assert plan["donors"][parent] == [s for s in study.recovery.STUDENTS if s != parent]
        q = study.torch.rand(
            (256, 6, 40), generator=study.torch.Generator().manual_seed(33000 + seed)
        )
        assert hashlib.sha256(q.numpy().tobytes()).hexdigest() == plan["draws"][str(seed)]
    for name, digest in exports.items():
        study.checked(root / f"{name}.pt", digest)
    logs = (root / "workspace/webclone/KartSim-src/client/counts.jsonl").read_text().splitlines()
    rows = report["rows"]
    assert [(r["model"], r["track"]) for r in rows] == [
        (name, t) for name in names for t in study.SOURCES
    ]
    for row, line in zip(rows, logs, strict=True):
        assert len(check_counter(json.loads(line), 0, row["steps"])) == row["rescues"]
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
    scores = summarize(rows, study.ARMS)
    assert json.loads(json.dumps(scores)) == {k: report[k] for k in scores}
    assert study.decision(scores["pairs"]) == {k: report[k] for k in ("pass", "passed_seeds")}
