"""Check the focal permutation, release instant and frozen R44/R45 panel."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import peer_order_audit

    return peer_order_audit


def test_reverse_preserves_each_row_and_its_presence(study):
    ego = {
        "state": np.array([[42]]),
        "active": np.array([True]),
        "peers": np.arange(21).reshape(1, 7, 3),
        "mask": np.array([[True, True, False, False, False, False, False]]),
    }
    rev = study.reverse_peers(ego)
    assert rev["state"] is ego["state"] and rev["active"] is ego["active"]
    for key in ("peers", "mask"):
        assert rev[key].flags.c_contiguous
        assert np.array_equal(rev[key][:, ::-1], ego[key])
        assert not np.array_equal(rev[key], ego[key])


def test_pair_queries_only_the_focal_cut_and_never_drives_reversed(study, monkeypatch):
    event = {"slot": 2, "cut": 1, "status": "ready"}
    commands = [[0] * 8 for _ in range(3)]
    commands[1][2] = 1
    peer = {"visible": {"digest": "verified"}}
    monkeypatch.setattr(study, "source", lambda *_: (event, commands))
    monkeypatch.setattr(study, "outcome", lambda *_: peer["visible"])

    def trace(env, n, act, *, limit):
        for i in range(n):
            obs = {
                "state": np.arange(8)[:, None] + 10 * i,
                "peers": np.tile(np.arange(7)[None, :, None], (8, 1, 1)),
                "mask": np.ones((8, 7), dtype=bool),
            }
            assert study.actions.encode(act(obs, i)).tolist() == commands[i]

    class Adapter:
        def greedy(self, ego):
            assert ego["state"].tolist() == [[12]]
            first = ego["peers"][0, 0, 0]
            return study.actions.decode_many([1 if first == 0 else 2])

    monkeypatch.setattr(study, "trace", trace)
    row = study.pair(None, Adapter(), 3, {}, peer)
    assert (row["visible"], row["reversed"]) == (1, 2)
    commands[1][2] = 0
    with pytest.raises(ValueError, match="Visible command"):
        study.pair(None, Adapter(), 3, {}, peer)


@pytest.mark.parametrize(("stride", "misses"), [(3, [1]), (5, [2, 5, 6])])
def test_one_change_fails_and_misses_cannot_replace_matches(study, stride, misses):
    rows = [
        {"slot": i, "cut": None, "status": "miss"}
        if i in misses
        else {"slot": i, "cut": 401, "status": "matched", "visible": 1, "reversed": 1}
        for i in range(8)
    ]
    assert study.summarize(stride, rows)["pass"]
    rows[0]["reversed"] = 2
    score = study.summarize(stride, rows)
    assert not score["pass"] and score["changed_slots"] == [0]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(stride, rows[:-1])
    rows[0]["status"] = "miss"
    with pytest.raises(ValueError, match="missing matched"):
        study.summarize(stride, rows)


def test_local_archives(study):
    if not (study.R45 / "summary.json").exists():
        pytest.skip("requires local R44 and R45 archives")
    control = study.control
    original = json.loads(
        study.checked(control.SOURCE / "summary.json", control.REPORT).read_bytes()
    )
    peers = study.reference()
    folder = study.RUNS / "peer-order-audit-r60"
    report = None
    if (folder / "summary.json").exists():
        report = json.loads((folder / "summary.json").read_bytes())
        plan = json.loads(study.checked(folder / "plan.json", report["plan_sha256"]).read_bytes())
        assert (plan["r44"], plan["r45"]) == (control.REPORT, study.REPORT)
        assert report["cpu_s"] < plan["cpu_limit"] == 180
    for k, misses in (("3", [1]), ("5", [2, 5, 6])):
        assert len(peers[k]) == 8
        for slot, (row, peer) in enumerate(zip(original["rows"][k], peers[k], strict=True)):
            event, commands = study.source(int(k), row, peer)
            assert event["slot"] == slot
            assert (commands is None) == (slot in misses)
            if report is None:
                continue
            saved = report["rows"][k][slot]
            if commands is None:
                assert saved == event
            else:
                assert saved["cut"] == event["cut"]
                assert saved["visible"] == commands[event["cut"]][slot]
                assert saved["visible_digest"] == peer["visible"]["digest"]
        if report is not None:
            assert study.summarize(int(k), report["rows"][k]) == report["scores"][k]
    if report is not None:
        assert report["pass"] == all(report["scores"][k]["pass"] for k in ("3", "5"))
