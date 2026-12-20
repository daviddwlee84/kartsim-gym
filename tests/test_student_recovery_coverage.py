"""Check exact prefix reconstruction and the boundary of admissible teacher labels."""

import io
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import student_recovery_coverage

    return student_recovery_coverage


def packets():
    return [
        (a, np.full(82, i, dtype=np.float32), float(i)) for i, a in enumerate(("start", 1, 2, 0, 0))
    ]


def test_prefix_includes_takeover_observation_not_teacher_actions(study):
    expected = study.prefix(packets(), 2)
    action, state, progress = packets()[2]
    for replacement in (
        (1, state, progress),
        (action, np.ones_like(state), progress),
        (action, state, 1.5),
    ):
        trace = packets()
        trace[2] = replacement
        assert study.prefix(trace, 2) != expected
    trace = packets()
    trace[3] = (1, trace[3][1], 5.0)
    assert study.prefix(trace, 2) == expected
    with pytest.raises(ValueError, match="incomplete"):
        study.prefix(trace[:2], 2)
    trace[2][1][0] = np.nan
    with pytest.raises(ValueError, match="invalid"):
        study.prefix(trace, 2)


def test_handoff_calls_live_teacher_after_last_student_action(study):
    seen = []

    def live(obs):
        seen.append(int(obs[0, 0]))
        return np.zeros((1, 5), dtype=np.int64)

    policy = study.Handoff([1, 2], live)
    commands = [int(study.actions.encode(policy(obs[None, :]))[0]) for _, obs, _ in packets()[:-1]]
    assert commands == [1, 2, 0, 0]
    assert seen == [2, 3]


def test_suffix_uses_pre_action_states_only(study):
    class Teacher:
        def norm(self, x):
            return x

        def actor(self, x):
            return study.torch.zeros((len(x), sum(study.actions.HEADS)))

    trace = packets()
    states, logits = study.suffix(trace, 2, Teacher())
    assert states[:, 0].tolist() == [2, 3]
    assert logits.shape == (2, 13)
    with pytest.raises(ValueError, match="empty"):
        study.suffix(trace, 4, Teacher())
    trace[3] = (1, trace[3][1], 3.0)
    with pytest.raises(ValueError, match="commands"):
        study.suffix(trace, 2, Teacher())


@pytest.fixture
def grid(study):
    expected = {
        (model, cut): f"{model}-{cut}" for model, cut in product(study.STUDENTS, study.CUTS)
    }
    rows = [
        {
            "model": name,
            "cut": cut,
            "prefix": digest,
            "decisions": cut + 5,
            "status": "evaluated",
            "outcome": "finished",
            "rescues": 0,
            "examples": 5,
            "tape_sha256": "tape",
            "demo_sha256": "demo",
        }
        for (name, cut), digest in expected.items()
    ]
    return rows, expected


def test_separate_assisted_and_unfinished(study, grid):
    rows, expected = grid
    rows[0].update(rescues=1, examples=0, demo_sha256=None)
    rows[1].update(outcome="stuck", examples=0, demo_sha256=None, tape_sha256=None)
    result = study.summarize(rows, expected)
    assert result[study.CUTS[0]] == {"finished": 3, "strict": 2, "examples": 10}
    assert result[study.CUTS[1]] == {"finished": 2, "strict": 2, "examples": 10}
    for invalid in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="grid"):
            study.summarize(invalid, expected)


@pytest.mark.parametrize(
    "change",
    [
        {"rescues": 1},
        {"rescues": False},
        {"status": "error"},
        {"tape_sha256": None},
        {"prefix": "wrong"},
        {"examples": 6},
    ],
)
def test_no_unverified_suffixes(study, grid, change):
    rows, expected = grid
    rows[0].update(change)
    with pytest.raises(ValueError):
        study.summarize(rows, expected)


def test_local_suffix_archive_if_present(study):
    root = study.RUNS / "student-recovery-coverage-r32"
    if not (root / "summary.json").is_file():
        pytest.skip("requires private R32 archive")
    report = json.loads(
        study.checked(
            root / "summary.json",
            "6b7802379b9d5e88af56ca3d19c400f211e25d6887f2967972abf5c56fe42b3c",
        )
    )
    plan = json.loads(study.checked(root / "plan.json", report["plan_sha256"]))
    frozen = json.loads(study.checked(root / "prefixes.json", report["prefixes_sha256"]))
    _, tracks, refs, donor_tape, teacher, _, actors = study.inputs()
    assert plan["actors"] == actors and plan["tracks"] == tracks
    assert tuple(plan["cuts"]) == study.CUTS
    expected = {(r["model"], r["cut"]): r["sha256"] for r in frozen["prefixes"]}
    results = study.summarize(report["rows"], expected)
    assert {str(k): v for k, v in results.items()} == report["by_cut"]
    controls = {r["model"]: r for r in frozen["controls"]}
    assert set(controls) == {study.DONOR, *study.STUDENTS}
    assert (
        json.loads(study.checked(root / "teacher.json", controls[study.DONOR]["tape_sha256"]))
        == donor_tape
    )
    logs = (root / "workspace/webclone/KartSim-src/client/counts.jsonl").read_text().splitlines()
    for r, line in zip(frozen["controls"] + report["rows"], logs, strict=True):
        assert len(study.check_counter(json.loads(line), 0, r["decisions"])) == r["rescues"]
    total = 0
    for r in report["rows"]:
        name, cut = r["model"], r["cut"]
        assert controls[name]["decisions"] == refs[name]["steps"]
        if not r["examples"]:
            continue
        base = json.loads(study.checked(root / f"{name}.json", controls[name]["commands_sha256"]))
        tape = json.loads(study.checked(root / f"{name}-{cut}.json", r["tape_sha256"]))
        assert tape[:cut] == base[:cut] and len(tape) == r["decisions"]
        raw = study.checked(root / f"{name}-{cut}.npz", r["demo_sha256"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            x, y = data["states"], data["logits"]
        assert x.shape == (r["examples"], 82) and y.shape == (r["examples"], 13)
        assert x.dtype == y.dtype == np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
        with study.torch.inference_mode():
            logits = teacher.actor(teacher.norm(study.torch.from_numpy(x)))
        np.testing.assert_allclose(logits.numpy(), y, rtol=1e-5, atol=1e-6)
        assert study.actions.encode(study.greedy(logits).numpy()).tolist() == tape[cut:]
        total += len(x)
    assert total == 7642
