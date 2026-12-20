"""Test rescue accounting on the shared physics clock and unmatched tails."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ray_common_clock

    return ray_common_clock


def example(live, ray, cut=1):
    row = {"model": "eight-151", "track": "test", "cut": cut, "changes": [1]}
    logs = []
    for arm, (ticks, events) in zip(("live", "ray"), (live, ray), strict=True):
        steps = (ticks + 1) // 2
        row[arm] = {
            "model": row["model"],
            "track": "test",
            "decisions": steps,
            "events": events,
            "outcome": "noProgress",
        }
        logs.append(
            {
                "steps": steps,
                "ticks": ticks,
                "events": events,
                "kart": 0,
                "start": 0,
                "end": len(events),
            }
        )
    return row, logs


def test_partial_terminal_decision_uses_actual_ticks(study):
    row, logs = example((6, [4, 5]), (5, [4]))
    pair = study.split(row, logs)
    assert pair["stop"] == 5 and pair["full"] == [2, 1]
    assert pair["common"] == [1, 1] and pair["tail"] == [1, 0]
    reverse = study.split(*example((5, [4]), (6, [4, 5])))
    assert reverse["common"] == [1, 1] and reverse["tail"] == [0, 1]
    total = study.totals([pair, reverse])
    assert total["shared_ticks"] == 10 and not total["pass"]


def test_prefix_miss_and_counter_integrity(study):
    with pytest.raises(ValueError, match="prefix"):
        study.split(*example((6, [1]), (6, [])))
    row, logs = example((6, [2]), (6, []))
    assert study.split(row, logs)["common"] == [1, 0]
    row["changes"] = []
    with pytest.raises(ValueError, match="no-op"):
        study.split(row, logs)
    row, logs = example((5, []), (5, []))
    row["changes"] = []
    assert study.split(row, logs)["status"] == "noop"
    row["cut"] = None
    assert study.split(row, logs)["status"] == "miss"
    row["ray"]["events"] = [3]
    with pytest.raises(ValueError, match="counter"):
        study.split(row, logs)
    with pytest.raises(ValueError, match="two counter"):
        study.split(row, logs[:1])


def test_gate_requires_all_seeds_and_both_panels(study):
    panels = [list("abcdefghij"), list("klmnopqrst")]
    rows = [
        {**study.split(*example((6, [3]), (6, []))), "model": model, "track": t}
        for model, t in product(study.retention.MODELS, panels[0] + panels[1])
    ]
    assert study.summarize(rows, panels)["pass"]
    for r in rows:
        if r["track"] in panels[1]:
            r.update(common=[0, 0], full=[0, 0])
    result = study.summarize(rows, panels)
    assert result["all"]["pass"] and not result["pass"]
    assert all(x["pass"] for x in result["models"].values())
    for r in rows:
        n = int(r["model"] != study.retention.MODELS[-1])
        r.update(common=[n, 0], full=[n, 0])
    result = study.summarize(rows, panels)
    assert all(x["pass"] for x in result["panels"]) and not result["pass"]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1], panels)
    with pytest.raises(ValueError, match="grid"):
        study.summarize([*rows[1:], rows[0]], panels)


def test_local_r77_inputs(study):
    if not (study.R77 / "summary.json").is_file():
        pytest.skip("requires verified R77 archive")
    plan, report, rows = study.inputs()
    assert len(rows) == len(report["rows"]) == 60 and len(plan["tracks"]) == 20
    assert [sum(r["full"][i] for r in rows) for i in (0, 1)] == [43, 33]
    assert sum(r["status"] == "miss" for r in rows) == 6
    assert sum(r["status"] == "noop" for r in rows) == 4


def test_complete_archive(study):
    from pass_forks import checked

    root = study.RUNS / "ray-common-clock-r78"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R78 audit")
    result = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", result["plan_sha256"])
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["r77"] == study.REPORT
    assert result["cpu_s"] < plan["cpu_limit"]
    source = study.read(study.R77 / "summary.json", study.REPORT)
    protocol = study.read(study.R77 / "plan.json", source["plan_sha256"])
    logs = (
        checked(study.R77 / study.retention.LOG, source["counters_sha256"])
        .read_bytes()
        .splitlines()
    )
    assert len(logs) == 120 and len(result["rows"]) == 60
    for i, (r, old) in enumerate(zip(result["rows"], source["rows"], strict=True)):
        assert (r["model"], r["track"]) == (old["model"], old["track"])
        pair = [json.loads(x) for x in logs[2 * i : 2 * i + 2]]
        end = min(a["ticks"] for a in pair)
        assert r["stop"] == end and r["ticks"] == [a["ticks"] for a in pair]
        for j, log in enumerate(pair):
            assert r["common"][j] == len(set(log["events"]).intersection(range(end)))
            assert r["tail"][j] == len(log["events"]) - r["common"][j]
            assert r["full"][j] == len(log["events"])
    splits = [(result["all"], result["rows"])]
    splits.extend(
        (result["models"][m], [r for r in result["rows"] if r["model"] == m])
        for m in study.retention.MODELS
    )
    splits.extend(
        (score, [r for r in result["rows"] if r["track"] in tracks])
        for score, tracks in zip(result["panels"], protocol["panels"], strict=True)
    )
    for score, rows in splits:
        for key in ("common", "tail", "full", "ticks"):
            assert score[key] == [sum(r[key][i] for r in rows) for i in (0, 1)]
        assert score["pass"] == (score["common"][1] < score["common"][0])
    assert result["pass"] == all(s["pass"] for s, _ in splits[1:])
