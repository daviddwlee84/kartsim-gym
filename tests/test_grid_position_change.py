"""Check sustained holds and pair-specific exclusions in the R79 audit."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import grid_position_change

    return grid_position_change


def frames(gaps):
    return [
        {"active": [True] * 3, "route": [g, 0, 0], "hits": [0] * 3, "rescues": [0] * 3}
        for g in [0, *gaps]
    ]


def test_must_hold_both_sides_and_take_first_only(study):
    history = frames([-5] * 16 + [5] * 15 + [0] + [5] * 16 + [-6] * 20)
    assert study.first(history[:48], 0, 1)["kind"] == "none"
    gain = study.first(history, 0, 1)
    assert (gain["kind"], gain["start"], gain["end"], gain["clean"]) == ("gain", 1, 48, True)
    assert study.first(history, 1, 0)["kind"] == "loss"
    history[47]["active"][1] = False
    assert study.first(history, 0, 1)["kind"] == "none"


def test_latest_prior_hold_includes_first_tick_and_both_seats(study):
    history = frames([-6] * 20 + [6] * 16)
    for i, f in enumerate(history):
        f["hits"][0] = int(i >= 4)
        f["hits"][2] = int(i >= 10)
    assert study.first(history, 0, 1)["start"] == 5
    assert study.first(history, 0, 1)["clean"]
    history[4]["hits"][0] = 0
    assert not study.first(history, 0, 1)["clean"]
    history[4]["hits"][0] = 1
    history[-1]["rescues"][1] = 1
    assert not study.first(history, 0, 1)["clean"]


def test_pair_slots_not_just_totals(study):
    rows = [
        {
            "size": n,
            "slot": i,
            "arm": a,
            "contacts": 1,
            "events": [
                {"rival": j, "kind": "gain", "clean": a == "set"} for j in range(n) if j != i
            ],
        }
        for n, i, a in study.grid.schedule()
    ]
    assert study.summarize(rows)["pass"]
    rows[1]["contacts"] = 2
    assert not study.summarize(rows)["pass"]
    rows[1]["events"].pop()
    with pytest.raises(ValueError, match="rival"):
        study.summarize(rows)
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[1:])


def test_sources(study):
    if not (study.ROOT / "summary.json").is_file():
        pytest.skip("requires R79")
    _, rows = study.inputs()
    assert len(rows) == 32 and sum(r["size"] - 1 for r in rows) == 164


def test_archive(study):
    root = study.RUNS / "grid-position-change-r89"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R89")
    d = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", d["plan_sha256"])
    assert plan["r79"] == study.REPORT and d["cpu_s"] < plan["cpu_limit"]
    _, rows = study.inputs()
    for r, old in zip(d["rows"], rows, strict=True):
        n, i, a = r["size"], r["slot"], r["arm"]
        f = study.read(study.ROOT / f"{n}-{i}-{a}.json", old["sha256"])["frames"]
        for e in r["events"]:
            j = e["rival"]
            gaps = []
            for frame in f[1:]:
                if not (frame["active"][i] and frame["active"][j]):
                    break
                gaps.append(frame["route"][i] - frame["route"][j])
            holds = []
            for end in range(16, len(gaps) + 1):
                window = gaps[end - 16 : end]
                side = 1 if min(window) >= 5 else -1 if max(window) <= -5 else 0
                if side:
                    holds.append((end, side))
                    if side != holds[0][1]:
                        break
            if not holds or holds[0][1] == holds[-1][1]:
                assert e["kind"] == "none"
                continue
            start, end = holds[-2][0] - 15, holds[-1][0]
            assert (e["start"], e["end"]) == (start, end)
            assert e["kind"] == ("gain" if holds[-1][1] == 1 else "loss")
            assert e["clean"] == all(
                f[start - 1][key][s] == f[end][key][s]
                for s in (i, j)
                for key in ("hits", "rescues")
            )
    assert all(d[k] == v for k, v in study.summarize(d["rows"]).items())
