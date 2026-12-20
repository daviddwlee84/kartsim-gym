"""Check first-disagreement intervention and paired post-impact scoring."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import peer_first_action

    return peer_first_action


@pytest.mark.parametrize("offset", [None, 0, 3, 95])
def test_switch_once_then_use_live_nearest(study, offset):
    reversed_queries = []

    class Adapter:
        def greedy(self, ego):
            step, live = ego["state"][0]
            reverse = ego["peers"][0, 0, 0] == 6
            assert ego["mask"][0].tolist() == [v < 3 for v in ego["peers"][0, :, 0]]
            if reverse:
                reversed_queries.append(step)
            change = reverse and offset is not None and step >= offset
            return np.array([[int((live + change) % 4), 1, 0, 0, 0]])

    actor = study.FirstChange(Adapter())
    value = 0
    for step in range(96):
        ego = {
            "state": np.array([[step, value]]),
            "peers": np.arange(7).reshape(1, 7, 1),
            "mask": np.arange(7)[None] < 3,
        }
        choice = actor.greedy(ego)
        assert choice[0, 0] == (value + int(step == offset)) % 4
        value = (int(choice[0, 0]) + 2) % 4
    assert actor.steps == 96 and actor.offset == offset
    assert reversed_queries == list(range(96 if offset is None else offset + 1))


def test_class_boundary(study):
    assert [study.classify(v, 0) for v in (-0.101, -0.1, 0, 0.1, 0.101)] == [-1, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="nonfinite"):
        study.classify(float("nan"), 0)


def test_gate_requires_every_class_and_impact(study):
    rows = []
    for slot in range(8):
        if slot == 1:
            rows.append({"slot": slot, "status": "miss"})
            continue
        rows.append(
            {
                "slot": slot,
                "status": "complete",
                "first_offset": 3,
                "visible": {"metres": 101.0, "impacts": 1},
                "reversed": {"metres": 100.0, "impacts": 1},
                "once": {"metres": 99.0, "impacts": 1},
            }
        )
    assert study.summarize(3, rows)["pass"]
    rows[0]["once"]["metres"] = 101.0
    rows[2]["once"]["impacts"] = 2
    rows[3]["once"]["impacts"] = 0
    scores = study.summarize(3, rows)
    assert scores["progress_mismatch"] == [0] and scores["impact_mismatch"] == [2, 3]
    assert not scores["pass"]
    for row in rows:
        if row["status"] == "complete":
            row["once"] = row["reversed"].copy()
    rows[4]["status"] = "interrupted"
    assert not study.summarize(3, rows)["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(3, rows[:-1])


def test_local_r62_reference(study):
    if not (study.R62 / "summary.json").is_file():
        pytest.skip("requires R62 controls")
    refs = study.reference()
    assert [sum(r["status"] == "complete" for r in refs[k]) for k in ("3", "5")] == [7, 5]
    assert [sum(r.get("first_offset") is not None for r in refs[k]) for k in ("3", "5")] == [7, 3]


def test_local_archive(study):
    root = study.RUNS / "peer-first-action-r63"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R63 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", report["plan_sha256"]).read_bytes())
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["r62"] == study.REPORT
    assert report["cpu_s"] < plan["cpu_limit"] and (plan["horizon"], plan["tie_m"]) == (96, 0.1)
    refs = study.reference()
    peers = study.audit.reference()
    archive = study.control.SOURCE
    original = json.loads(
        study.checked(archive / "summary.json", study.control.REPORT).read_bytes()
    )

    def direction(delta):
        return int(delta > 0.1) - int(delta < -0.1)

    for k in ("3", "5"):
        rows = report["rows"][k]
        progress, impacts, interrupted = [], [], []
        for slot, (row, ref) in enumerate(zip(rows, refs[k], strict=True)):
            if ref["status"] == "miss":
                assert row == ref
                continue
            assert all(
                row[key] == ref[key]
                for key in ("slot", "cut", "visible", "reversed", "first_offset")
            )
            _, base = study.audit.source(int(k), original["rows"][k][slot], peers[k][slot])
            assert base is not None
            cut, offset, tape = row["cut"], row["first_offset"], row["tape"]
            once = row["once"]
            assert tape[:cut] == base[:cut] and len(tape) == cut + once["steps"]
            assert all(
                len(cmd) == 8 and all(cmd[j] == base[i][j] for j in range(8) if j != slot)
                for i, cmd in enumerate(tape)
            )
            differences = [i - cut for i, cmd in enumerate(tape) if cmd[slot] != base[i][slot]]
            assert len(differences) == once["changed"]
            if offset is None:
                assert not differences and once == row["visible"] == row["reversed"]
            else:
                assert (
                    differences[0] == offset
                    and tape[: cut + offset + 1] == ref["tape"][: cut + offset + 1]
                )
            if once["steps"] != 96 or once["retired"] or any(once["rescues"]):
                interrupted.append(slot)
                continue
            nearest = row["visible"]["metres"]
            if direction(nearest - once["metres"]) != direction(
                nearest - ref["reversed"]["metres"]
            ):
                progress.append(slot)
            if once["impacts"] != ref["reversed"]["impacts"]:
                impacts.append(slot)
        score = report["scores"][k]
        assert (score["progress_mismatch"], score["impact_mismatch"], score["interrupted"]) == (
            progress,
            impacts,
            interrupted,
        )
        assert score["pass"] == (not (progress or impacts or interrupted))
        assert study.summarize(int(k), rows) == score
    assert report["pass"] == all(s["pass"] for s in report["scores"].values())
