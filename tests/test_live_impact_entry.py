"""Keep the first eligible live hit and distinguish changed commands from gains."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import live_impact_entry

    return live_impact_entry


def test_selection_does_not_replace_short_or_repeated_contact(study):
    frames = [
        {"hits": [sum(x <= i for x in (400, 432, 465, 501))], "route": [1000], "active": [True]}
        for i in range(562)
    ]
    assert study.select(frames[:465], 0)["status"] == "miss"
    assert study.select(frames[:-1], 0)["status"] == "short"
    assert study.select(frames, 0) == {
        "slot": 0,
        "status": "ready",
        "cut": 465,
        "metres": 1000,
        "section": 2,
    }
    frames[-1]["active"] = [False]
    assert study.select(frames, 0)["status"] == "short"


def test_sections_and_impacts_are_independent_requirements(study):
    rows: list[dict] = [
        {
            "slot": i,
            "status": "changed",
            "section": 1,
            "live": {"metres": 2, "impacts": 1},
            "held": {"metres": 1, "impacts": 1},
        }
        for i in range(8)
    ]
    assert not study.summarize(rows)["pass"]
    rows[0]["section"] = 2
    assert study.summarize(rows)["pass"]
    rows[0]["live"]["impacts"] = 2
    assert not study.summarize(rows)["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[1:])


def test_local_inputs_and_traffic(study):
    root = study.RUNS / "live-impact-entry-r42"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R42 live contact archive")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]).read_bytes())
    assert plan["source"] == study.REFERENCE and plan["hold"] == 8 and plan["horizon"] == 96
    cuts = json.loads(study.checked(root / "cuts.json", result["cuts_sha256"]).read_bytes())
    assert result["scores"] == study.summarize(result["rows"])
    for i, (row, cut) in enumerate(zip(result["rows"], cuts, strict=True)):
        src = json.loads(
            study.checked(study.ARCHIVE / f"{i}-visible.json", cut["sha256"]).read_bytes()
        )
        assert {**study.select(src["frames"], i), "sha256": cut["sha256"]} == cut
        if cut["status"] != "ready":
            assert row == cut
            continue
        t = cut["cut"]
        held = row["tape"]
        orig = src["commands"]
        assert held[:t] == orig[:t]
        assert all(cmd[i] == orig[t - 1][i] for cmd in held[t : t + 8])
        assert row["changed"] == sum(
            a[i] != b[i] for a, b in zip(held[t : t + 8], orig[t : t + 8], strict=True)
        )
        assert all(
            a[:i] + a[i + 1 :] == b[:i] + b[i + 1 :]
            for a, b in zip(held, orig[: len(held)], strict=True)
        )
        assert row["live"]["metres"] == src["frames"][t + 96]["route"][i] - cut["metres"]
