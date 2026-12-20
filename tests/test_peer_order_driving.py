"""Verify closed-loop peer reversal, fixed traffic, and matched progress scoring."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import peer_order_driving

    return peer_order_driving


def test_only_first_divergence_is_fixed(study):
    record = {"cut": 1, "slot": 1, "visible": [1, 2, 3], "reversed": [1, 4, 5]}
    tape = [[0, 0], [0, 1], [0, 4], [0, 6]]
    assert study.divergence(record, tape) == 1
    for changed in (tape[:2], [[0, 0], [0, 4], [0, 4], [0, 6]], [[0, 0], [0, 1], [0, 3], [0, 6]]):
        with pytest.raises(ValueError, match="first divergence"):
            study.divergence(record, changed)
    record["visible"] = record["reversed"]
    with pytest.raises(ValueError, match="no-op"):
        study.divergence(record, tape)
    tape[-1][1] = 5
    assert study.divergence(record, tape) is None


@pytest.mark.parametrize("reverse", [False, True])
def test_live_feedback_and_fixed_traffic(study, monkeypatch, reverse):
    commands = np.tile(np.arange(8), (5, 1))
    base = study.actions.decode_many(commands)
    seen = []

    class Adapter:
        def greedy(self, ego):
            order = list(range(7))[:: -1 if reverse else 1]
            assert ego["peers"][0, :, 0].tolist() == order
            assert ego["mask"][0].tolist() == [i < 4 for i in order]
            last = int(ego["state"][0, 0])
            seen.append(last)
            return study.actions.decode_many([last + 1])

    def trace(_env, n, act, *, limit):
        assert limit == study.LIMIT
        tape = []
        state = np.zeros((8, 1), dtype=int)
        peers = np.tile(np.arange(7), (8, 1))
        for i in range(n):
            action = act({"state": state, "peers": peers[:, :, None], "mask": peers < 4}, i)
            ids = study.actions.encode(action).tolist()
            assert ids[:2] + ids[3:] == [0, 1, 3, 4, 5, 6, 7]
            tape.append(ids)
            state[:, 0] = ids
        return {"tape": tape}

    monkeypatch.setattr(study, "trace", trace)
    result = study.drive(None, Adapter(), base, 2, 2, reverse)
    assert seen == [2, 3, 4]
    assert [c[2] for c in result["tape"]] == [2, 2, 3, 4, 5]
    np.testing.assert_array_equal(study.actions.encode(base), commands)


def test_replay_mismatch_fails_closed(study, monkeypatch):
    reports = iter([{"tape": [[0] * 8]}, {"tape": [[1] * 8]}])
    monkeypatch.setattr(study, "trace", lambda *args, **kwargs: next(reports))
    with pytest.raises(ValueError, match="replay mismatch"):
        study.drive(None, None, study.actions.decode_many([[0] * 8]), 0, 1, False)


def test_gate_counts_ties_misses_safety_and_interruptions(study):
    rows = []
    for slot in range(8):
        if slot in (2, 5, 6):
            rows.append({"slot": slot, "status": "miss"})
            continue
        delta = {0: 0.0, 1: 0.1, 3: -0.1, 4: 0.11, 7: 0.12}[slot]
        rows.append(
            {
                "slot": slot,
                "status": "complete",
                "first_offset": None if slot == 0 else 4,
                "visible": {"metres": delta, "impacts": 0},
                "reversed": {"metres": 0.0, "impacts": 0},
            }
        )
    score = study.summarize(5, rows)
    assert score["pass"] and score["noops"] == [0] and score["ties"] == 3 and score["up"] == 2
    rows[7]["visible"]["metres"] = -0.12
    assert not study.summarize(5, rows)["pass"]
    rows[7]["visible"]["metres"] = 0.12
    rows[4]["visible"]["impacts"] = 1
    assert not study.summarize(5, rows)["pass"]
    rows[4]["status"] = "interrupted"
    assert not study.summarize(5, rows)["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(5, rows[:-1])


def test_r61_lineage(study):
    if not (study.R61 / "summary.json").exists():
        pytest.skip("requires R61 windows")
    windows = study.reference()
    assert [sum(r["status"] == "matched" for r in windows[k]) for k in ("3", "5")] == [7, 5]


def test_local_archive(study):
    root = study.RUNS / "peer-order-driving-r62"
    if not (root / "summary.json").exists():
        pytest.skip("requires R62 driving archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", report["plan_sha256"]).read_bytes())
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["r61"] == study.REPORT
    assert report["cpu_s"] < plan["cpu_limit"] and (plan["tie_m"], plan["horizon"]) == (0.1, 96)
    controls = study.audit.reference()
    windows = study.reference()
    source = study.control.SOURCE
    frozen = json.loads(study.checked(source / "summary.json", study.control.REPORT).read_bytes())
    for k in ("3", "5"):
        rows = report["rows"][k]
        assert len(rows) == 8
        for slot, row in enumerate(rows):
            ref = windows[k][slot]
            peer = controls[k][slot]
            event, base = study.audit.source(int(k), frozen["rows"][k][slot], peer)
            if base is None:
                assert row == event == ref
                continue
            cut = event["cut"]
            assert row["cut"] == cut == ref["cut"] and row["visible"] == peer["visible"]
            tape = row["tape"]
            assert len(tape) == cut + row["reversed"]["steps"] and tape[:cut] == base[:cut]
            diffs = []
            for i, cmd in enumerate(tape):
                assert len(cmd) == 8 and all(cmd[j] == base[i][j] for j in range(8) if j != slot)
                if cmd[slot] != base[i][slot]:
                    diffs.append(i - cut)
            expected = next((i for i in range(96) if ref["visible"][i] != ref["reversed"][i]), None)
            assert (diffs[0] if diffs else None) == expected == row["first_offset"]
            assert len(diffs) == row["reversed"]["changed"]
            if expected is None:
                assert row["reversed"] == row["visible"]
            else:
                assert tape[cut + expected][slot] == ref["reversed"][expected]
            complete = all(
                r["steps"] == 96 and not r["retired"] and not any(r["rescues"])
                for r in (row["visible"], row["reversed"])
            )
            assert row["status"] == ("complete" if complete else "interrupted")
        assert study.summarize(int(k), rows) == report["scores"][k]
    assert report["pass"] == all(report["scores"][k]["pass"] for k in ("3", "5"))
