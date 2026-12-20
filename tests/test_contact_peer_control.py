"""Check the same live starts, focal role and immediate post-impact comparison."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import contact_peer_control

    return contact_peer_control


def test_gate_requires_complete_orders_and_changed_cases(study):
    rows = [
        {
            "slot": i,
            "section": i % 2,
            "status": "changed" if i < 4 else "miss",
            "visible": {"metres": 2, "impacts": 0},
            "masked": {"metres": 1, "impacts": 0},
        }
        for i in range(8)
    ]
    assert study.summarize(rows)["pass"]
    rows[0]["status"] = "noop"
    assert not study.summarize(rows)["pass"]
    rows[0]["status"] = "changed"
    rows[0]["visible"]["impacts"] = 1
    assert not study.summarize(rows)["pass"]
    with pytest.raises(ValueError, match="order"):
        study.summarize(rows[1:])


def test_recorded_comparison(study):
    folder = study.RUNS / "contact-peer-control-r45"
    if not (folder / "summary.json").exists():
        pytest.skip("requires local peer branches")
    report = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(study.checked(folder / "plan.json", report["plan_sha256"]).read_bytes())
    assert plan["reference"] == study.REPORT and report["cpu_s"] < plan["cpu_limit"]
    original = json.loads(study.checked(study.SOURCE / "summary.json", study.REPORT).read_bytes())
    for k in ("3", "5"):
        rows = report["rows"][k]
        assert study.summarize(rows) == report["scores"][k]
        for r, v in zip(rows, original["rows"][k], strict=True):
            slot, cut = r["slot"], r["cut"]
            assert (slot, cut) == (v["slot"], v["cut"])
            if cut is None:
                assert r["status"] == v["status"] == "miss"
                continue
            assert r["visible"] == v["live"]
            tape = json.loads(
                study.checked(study.SOURCE / k / f"{slot}-visible.json", v["sha256"]).read_bytes()
            )["commands"]
            assert tape[:cut] == r["tape"][:cut]
            for i, c in enumerate(r["tape"]):
                assert c[:slot] + c[slot + 1 :] == tape[i][:slot] + tape[i][slot + 1 :]
            assert r["masked"]["changed"] == sum(
                c[slot] != tape[i][slot] for i, c in enumerate(r["tape"])
            )
    assert report["pass"] == all(z["pass"] for z in report["scores"].values())
