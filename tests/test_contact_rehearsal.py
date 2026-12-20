"""Verify signal boundaries and paired evidence for post-impact PPO."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import contact_rehearsal

    return contact_rehearsal


def test_training_windows_keep_first_focal_hit(study):
    frames = [{"hits": [int(i > 0), int(i >= 160)]} for i in range(353)]
    assert study.starts(frames, 1) == {"fixed": 256, "contact": 160}
    with pytest.raises(ValueError, match="windows"):
        study.starts(frames[:-1], 1)
    frames[160]["hits"][1] = 0
    with pytest.raises(ValueError, match="overlapping"):
        study.starts(frames, 1)
    with pytest.raises(ValueError, match="missing"):
        study.starts([{"hits": [0]}] * 353, 0)


def test_only_focal_actions_and_last_bootstrap(study, monkeypatch):
    torch = study.torch
    slot = 3
    obs = {"active": np.ones(8, dtype=bool), "counter": np.zeros(8)}
    info = {"kart_impacts": np.zeros(8, dtype=int)}
    monkeypatch.setattr(study, "restore", lambda *_: (obs, info))
    monkeypatch.setattr(
        study,
        "distribution",
        lambda _: (torch.ones((1, 5), dtype=torch.long), torch.zeros(1), None),
    )

    class Model:
        def encode(self, state):
            assert state["active"].shape == (1,)
            return torch.as_tensor(state["counter"], dtype=torch.float32)

        def __call__(self, x):
            return None, x

    class Race:
        def step(self, cmd):
            assert cmd[slot].sum() == 5 and cmd.sum() == 5
            obs["counter"] += 1
            return obs, np.arange(8), None, None, info

    run = {"cuts": {"contact": 11}, "slot": slot, "commands": np.zeros((107, 8, 5), dtype=int)}
    batch, hits = study.rollout(Race(), Model(), run, "contact", 2)
    assert len(batch) == 96 and hits == 0 and not run["commands"].any()
    assert [bool(b[-1]) for b in batch] == [False] * 95 + [True]
    assert batch[-1][5].item() == 96 and all(b[4].item() == 1.5 for b in batch)


def test_gain_must_beat_both_controls_without_added_impacts(study):
    rows = [{"slot": i, "status": "miss"} for i in range(8)]
    assert not study.summarize(rows)["pass"]
    rows[0].update(
        status="tested",
        fixed={"metres": 1, "impacts": 1},
        parent={"metres": 2, "impacts": 1},
        contact={"metres": 2, "impacts": 1},
    )
    result = study.summarize(rows)
    assert result["tested"] == 1 and result["fixed"]["pass"] and not result["pass"]
    assert result["parent"]["ties"] == 1
    rows[0]["contact"]["metres"] = 3
    assert study.summarize(rows)["pass"]
    rows[0]["contact"]["impacts"] = 2
    assert not study.summarize(rows)["pass"]
    rows[0]["contact"]["impacts"] = 0
    rows[1]["status"] = "ineligible"
    assert not study.summarize(rows)["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1])


def test_local_archive(study):
    root = study.RUNS / "contact-rehearsal-r49"
    if not (root / "summary.json").is_file():
        pytest.skip("requires the local R49 contact archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    exports = study.read(root / "exports.json", report["exports_sha256"])
    assert (plan["training"], plan["evaluation"], plan["window"]) == (
        study.REFERENCE,
        study.REPORT,
        96,
    )
    assert report["cpu_s"] < plan["cpu_limit"]
    train = study.read(study.ARCHIVE / "summary.json", study.REFERENCE)["rows"][::2]
    eval_rows = study.read(study.SOURCE / "summary.json", study.REPORT)["rows"]
    training_hashes = {r["tape_sha256"] for r in train}
    assert len(training_hashes) == 8
    for seed, arm in product(study.SEEDS, study.ARMS):
        name = f"{arm}-{seed}"
        study.checked(root / f"{name}.pt", exports[name]["sha256"])
        logs = exports[name]["rollouts"]
        assert [(r["slot"], r["cut"], r["samples"]) for r in logs] == [
            (i, c[arm], 96) for i, c in enumerate(plan["cuts"])
        ]
    passes = []
    for order in ("3", "5"):
        group = report["orders"][order]
        assert set(group["rows"]) == set(map(str, study.SEEDS))
        for seed, rows in group["rows"].items():
            score = study.summarize(rows)
            assert score == group["scores"][seed]
            passes.append(score["pass"])
        for i, original in enumerate(eval_rows[order]):
            assert original["sha256"] not in training_hashes
            race = study.read(study.SOURCE / order / f"{i}-visible.json", original["sha256"])
            for seed, rows in group["rows"].items():
                row = rows[i]
                assert row["cut"] == original["cut"]
                if row["cut"] is None:
                    assert row["status"] == "miss"
                    continue
                assert row["parent"] == original["live"]
                for arm in study.ARMS:
                    tape = study.read(
                        root / f"{order}-{i}-{seed}-{arm}.json", row[arm]["tape_sha256"]
                    )
                    diff = np.asarray(tape) != np.asarray(race["commands"][: len(tape)])
                    assert not diff[: row["cut"]].any() and not np.delete(diff, i, axis=1).any()
                    assert int(diff.sum()) == row[arm]["changed"]
                    assert len(tape) == row["cut"] + row[arm]["steps"]
    assert report["pass"] == all(passes)
