"""Exercise the matched window gate, replay inputs and archived controls."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import peer_order_window

    return peer_order_window


def test_all_commands_and_both_first_step_controls_required(study):
    first = {"slot": 1, "cut": 2, "visible": 1, "reversed": 1}
    tape = [[0, 1]] * 98
    ids = [1] * 96
    with pytest.raises(ValueError, match="incomplete"):
        study.compare(first, tape, ids, ids[:-1])
    with pytest.raises(ValueError, match="Visible command"):
        study.compare(first, tape, [*ids[:-1], 2], ids)
    for field in ("visible", "reversed"):
        with pytest.raises(ValueError, match="R60 first"):
            study.compare({**first, field: 2}, tape, ids, ids)


def test_last_decision_counts_once_even_if_two_heads_change(study):
    tape = [[0] * 8] * 97
    ids = [0] * 96
    rows = []
    for slot in range(8):
        if slot in (2, 5, 6):
            rows.append({"slot": slot, "cut": None, "status": "miss"})
            continue
        first = {"slot": slot, "cut": 1, "visible": 0, "reversed": 0}
        rows.append({**first, "status": "matched", **study.compare(first, tape, ids, ids)})
    assert study.summarize(5, rows)["pass"]
    last = {"slot": 7, "cut": 1, "visible": 0, "reversed": 0}
    rows[7].update(study.compare(last, tape, ids, [*ids[:-1], 4]))
    score = study.summarize(5, rows)
    assert score["decisions"] == 480 and score["changed"] == 1
    assert score["changed_slots"] == [7] and not score["pass"]
    assert score["heads"] == {"steer": 1, "accel": 1, "drift": 0, "booster": 0, "exceed": 0}
    with pytest.raises(ValueError, match="incomplete order"):
        study.summarize(5, rows[:-1])


def test_replay_only_drives_the_visible_tape(study, monkeypatch):
    event = {"slot": 2, "cut": 2, "status": "ready"}
    tape = [[0] * 8 for _ in range(98)]
    first = {**event, "status": "matched", "visible": 0, "reversed": 0, "visible_digest": "d"}
    peer = {"visible": {"digest": "d"}}
    monkeypatch.setattr(study.audit, "source", lambda *_: (event, tape))
    monkeypatch.setattr(study, "outcome", lambda *_: peer["visible"])
    queries = []

    class Adapter:
        def greedy(self, ego):
            step = ego["state"][0, 0]
            assert ego["state"].tolist() == [[step, 2]]
            order = ego["peers"][0, :, 0].tolist()
            assert ego["mask"][0].tolist() == [x < 4 for x in order]
            queries.append((step, order))
            return study.actions.decode_many([int(step > 2 and order[0] == 6)])

    def trace(env, n, act, *, limit):
        for i in range(n):
            peers = np.tile(np.arange(7), (8, 1))
            obs = {
                "state": np.array([[i, slot] for slot in range(8)]),
                "peers": peers[:, :, None],
                "mask": peers < 4,
            }
            assert study.actions.encode(act(obs, i)).tolist() == tape[i]
        return {"tape": tape}

    monkeypatch.setattr(study, "trace", trace)
    row = study.window(None, Adapter(), 3, {}, peer, first)
    assert row["changed"] == 95
    assert queries == [(i, list(range(7))[::d]) for i in range(2, 98) for d in (1, -1)]


def test_local_archives(study):
    if not (study.R60 / "summary.json").exists():
        pytest.skip("requires the local R60 first-step audit")
    first = study.reference()
    peers = study.audit.reference()
    control = study.control
    frozen = json.loads(study.checked(control.SOURCE / "summary.json", control.REPORT).read_bytes())
    folder = study.RUNS / "peer-order-window-r61"
    if not (folder / "summary.json").is_file():
        pytest.skip("requires the complete R61 peer-order window archive")
    report = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(study.checked(folder / "plan.json", report["plan_sha256"]).read_bytes())
    assert plan["r60"] == study.REPORT and plan["horizon"] == 96
    assert report["cpu_s"] < plan["cpu_limit"] == 180
    for k, misses in (("3", [1]), ("5", [2, 5, 6])):
        for slot, check in enumerate(first[k]):
            row = frozen["rows"][k][slot]
            event, commands = study.audit.source(int(k), row, peers[k][slot])
            saved = report["rows"][k][slot]
            if slot in misses:
                assert commands is None and event == check == saved
                continue
            cut = event["cut"]
            assert commands is not None and cut is not None
            assert len(commands) == cut + 96 and check["cut"] == cut
            assert commands[cut][slot] == check["visible"] == check["reversed"]
            assert check["visible_digest"] == row["live"]["digest"]
            result = study.compare(check, commands, saved["visible"], saved["reversed"])
            assert saved == {**check, **result}
        assert study.summarize(int(k), report["rows"][k]) == report["scores"][k]
    assert report["pass"] == all(report["scores"][k]["changed"] == 0 for k in ("3", "5"))
