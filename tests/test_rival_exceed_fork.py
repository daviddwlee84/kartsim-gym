"""Check the reciprocal intervention and its command feedback pathway."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_exceed_fork

    return rival_exceed_fork


def test_bidirectional_and_complete(study):
    rows = {
        b: {"accel49": a, "windows": {"46": {"delta_m": 0}}}
        for b, a in [("normal", [0, 1]), ("lift", [1, 0])]
    }
    assert study.passes(rows)
    rows["lift"]["accel49"] = [1, 1]
    assert not study.passes(rows)
    rows["lift"]["accel49"] = [1, 0]
    rows["normal"]["windows"]["46"]["delta_m"] = None
    assert not study.passes(rows)


def test_frame_boundaries(study):
    rec = {
        "frames": [
            {"route": [k] * 5, "active": [True] * 5, "rescues": [0] * 5, "contacts": k}
            for k in range(143)
        ],
        "ticks": [[] for _ in range(284)],
    }
    rec["ticks"][91] = [[2, 4, True, True]]
    rec["ticks"][283] = [[0, 4, True, True]]
    first = study.window(rec, 0)
    last = study.window(rec, 46)
    assert first["target"] and not first["other"] and last["other"] and not last["target"]
    assert first["progress"] == last["progress"] == 96
    rec["frames"].pop()
    assert not study.window(rec, 46)["complete"]


def test_archive(study):
    root = study.RUNS / "rival-exceed-fork-r108"
    if not (root / "summary.json").exists():
        pytest.skip("requires R106-R108 archives")
    summary = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", summary["plan_sha256"])
    assert summary["cpu_s"] < plan["cpu_limit"] and plan["gate"] == study.GATE
    runs = {k: study.checked(root / f"{k}.json", v) for k, v in summary["hashes"].items()}
    name = study.attribution.FOCUS
    prior = study.checked(study.attribution.ROOT / "summary.json", study.attribution.REPORT)
    ref = next(
        r for r in prior["rows"] if r.get("opening") == runs["normal-live"]["record"]["opening"]
    )
    old = study.checked(study.attribution.ROOT / f"{name}.json", ref["sha256"])
    report = study.checked(study.ROOT / "summary.json", study.REPORT)
    digest = next(r["sha256"] for r in report["rows"] if r["id"] == name)
    anchor = next(
        s for s in study.checked(study.ROOT / f"{name}.json", digest) if s["offset"] == 46
    )
    for branch in ("normal", "lift"):
        a, b = runs[branch + "-live"], runs[branch + "-flip"]
        study.verify_baseline(a["record"], a["log"], old[branch], anchor[branch])
        for run in (a, b):
            rec = run["record"]
            study.pairs.audit(rec["ticks"], rec["frames"], 5)
            assert len(rec["commands"]) == 142
            for k, (cmd, e) in enumerate(zip(rec["commands"], run["log"], strict=True)):
                assert study.actions.decode(cmd[4]) == tuple(e["applied"])
                if k != 46 or run is a:
                    assert e["proposal"] == e["applied"]
                if k:
                    assert e["state"][study.ECHO] == run["log"][k - 1]["applied"][4]
        d = study.compare(a, b)
        assert d == summary["rows"][branch] and d["echo_reconstructs"]
        assert d["changes"][1]["state"] == ["prev_exceed"]
        assert d["changes"][2]["state"] == ["prev_drift"]
        assert [x["heads"] for x in d["changes"][:4]] == [
            ["exceed"],
            ["drift"],
            ["steer", "exceed"],
            ["accel"],
        ]
    for a, b in [("normal-live", "lift-flip"), ("lift-live", "normal-flip")]:
        for x, y in zip(runs[a]["log"], runs[b]["log"], strict=True):
            assert x["applied"] == y["applied"] and x["state"] == y["state"]
    assert study.passes(summary["rows"])
    runs["normal-flip"]["record"]["commands"][46][1] ^= 1
    with pytest.raises(ValueError, match="isolated"):
        study.verify_edit(runs["normal-live"], runs["normal-flip"])
