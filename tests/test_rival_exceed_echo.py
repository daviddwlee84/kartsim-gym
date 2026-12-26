"""Audit R111 without starting a simulator or sampling a new case."""

import json
from pathlib import Path

import numpy as np
import pytest

PLAN = "6747808cbf33b2374af91019d0a7ce7fed238e1e177e37eb1f606d5317032ec6"


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_exceed_echo

    return rival_exceed_echo


def test_policy_copy_isolated(study):
    obs = {"state": np.zeros((5, 82)), "peers": np.ones((5, 7, 8))}
    q = study.policy_copy(obs, 1)
    assert np.flatnonzero(q["state"]).tolist() == [study.fork.ECHO]
    assert not obs["state"].any()
    assert np.array_equal(q["peers"], obs["peers"][4:])
    assert not np.shares_memory(q["peers"], obs["peers"])


def test_preregistered_cross(study):
    assert study.CELLS[:2] == ((0, 0), (1, 1))
    assert set(study.CELLS) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert study.first_difference([1, 2], [1, 3]) == 1
    assert study.first_difference([1, 2], [1, 2]) is None


def test_known_case_archive(study):
    root = study.RUNS / "rival-exceed-echo-r111"
    if not (root / "summary.json").exists():
        pytest.skip("private R108 and R111 records required")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", PLAN)
    assert report["plan_sha256"] == PLAN and plan["gate"] == study.GATE
    assert report["cpu_s"] < plan["cpu_limit"] and len(report["hashes"]) == 8
    old = study.checked(study.ROOT / "summary.json", study.REPORT)
    for b in study.BRANCHES:
        cells = {}
        for e, o in study.CELLS:
            key = f"{b}-{e}{o}"
            data = study.checked(root / f"{key}.json", report["hashes"][key])
            cells[e, o] = data
            rec, log = data["record"], data["log"]
            study.fork.pairs.audit(rec["ticks"], rec["frames"], 5)
            assert len(data["bodies"]) == 143
            if e == o:
                ref = b + ("-flip" if e != int(b == "lift") else "-live")
                prior = study.checked(study.ROOT / f"{ref}.json", old["hashes"][ref])
                assert all(data[k] == v for k, v in prior.items())
            for k, r in enumerate(log):
                scores = data["query"]["scores"] if k == 47 else r["scores"]
                choice = list(study.fork.attribution.choices(np.array(scores)).values())
                if k == 46:
                    choice[4] = e
                assert choice == r["applied"] == list(study.actions.decode(rec["commands"][k][4]))
                if k:
                    assert r["state"][study.fork.ECHO] == log[k - 1]["applied"][4]
            assert data["query"]["input"][study.fork.ECHO] == o
            assert log[47]["applied"][2] == log[49]["applied"][1] == o
        assert study.summarize(cells) == report["rows"][b]
        for bit in (0, 1):
            a, c = cells[0, bit], cells[1, bit]
            assert a["bodies"] == c["bodies"] and a["record"]["frames"] == c["record"]["frames"]
            assert a["record"]["ticks"] == c["record"]["ticks"] and a["query"] == c["query"]
            assert a["record"]["commands"][47:] == c["record"]["commands"][47:]
            assert [
                k for k, (x, y) in enumerate(zip(a["packets"], c["packets"], strict=True)) if x != y
            ] == [47]
            assert study.first_difference(cells[bit, 0]["bodies"], cells[bit, 1]["bodies"]) == 49
        cells[0, 1]["query"]["input"][0] += 1
        with pytest.raises(ValueError, match="isolation"):
            study.verify_run(cells[0, 1], 0, 1)
