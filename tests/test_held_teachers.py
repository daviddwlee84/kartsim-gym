"""Check exactly which post-release commands qualify for training."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import held_teachers

    return held_teachers


def test_previous_action_and_release(study):
    actor = study.Held(lambda i: np.array([i]), 2)
    assert [actor(i)[0] for i in range(11)] == [0, 1, *([1] * 8), 10]
    assert actor.changed == 8
    with pytest.raises(ValueError, match="previous"):
        study.Held(lambda _: np.zeros(1), 0)(0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("rescues", 1),
        ("verified", False),
        ("decisions", 359),
        ("changed", 0),
        ("cut", None),
        ("outcome", "noProgress"),
    ],
)
def test_reject_nonlabels(study, field, value):
    row = {
        "cut": 256,
        "outcome": "finished",
        "rescues": 0,
        "changed": 1,
        "decisions": 360,
        "verified": True,
    }
    assert study.eligible(row)
    assert not study.eligible({**row, field: value})


def test_private_archive(study):
    root = study.RUNS / "held-teachers-r43"
    if not (root / "summary.json").exists():
        pytest.skip("requires R43 teacher archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", report["plan_sha256"]).read_bytes())
    assert (
        plan["pin"] == study.KARTSIM_COMMIT
        and plan["cuts"] == [256, 768]
        and report["cpu_s"] < plan["cpu_limit"]
    )
    assert study.summarize(report["rows"]) == {k: report[k] for k in ("pass", "roads", "labels")}
    for row in report["rows"]:
        stem = "{track}-{cut}".format(**row)
        tape = json.loads(study.checked(root / f"{stem}.json", row["tape_sha256"]).read_bytes())
        assert len(tape) == row["decisions"]
        if not study.eligible(row):
            assert not (root / f"{stem}.npz").exists()
            continue
        t = row["cut"]
        assert tape[t : t + 8] == [tape[t - 1]] * 8
        with np.load(
            study.checked(root / f"{stem}.npz", row["demo_sha256"]), allow_pickle=False
        ) as d:
            assert d["states"].shape == (96, 82) and d["logits"].shape == (96, 13)
            assert np.isfinite(d["states"]).all()
            choices = study.greedy(study.torch.from_numpy(d["logits"]))
            assert study.actions.encode(choices.numpy()).tolist() == tape[t + 8 : t + 104]
