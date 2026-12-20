"""Test pre-action wall timing, release and strict paired outcomes."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import transfer_wall_response

    return transfer_wall_response


def test_cut_uses_first_pre_action_flag(study):
    packets = [(0, np.zeros(82, np.float32), 0.0) for _ in range(15)]
    packets[-1][1][study.WALL] = 1
    assert study.select(packets, []) == (None, "miss")
    for i in (4, 5, 9):
        packets[i][1][study.WALL] = 1
    assert study.select(packets, [7]) == (4, "assisted")
    assert study.select(packets, [8]) == (4, "ready")
    assert study.select(packets[:13], []) == (4, "short")
    assert study.select(packets[:14], []) == (4, "ready")
    packets[0][1][study.WALL] = 1
    assert study.select(packets, []) == (0, "short")


def test_release_uses_current_observation(study):
    called = []

    def policy(obs):
        called.append(obs)
        return study.actions.decode_many([obs])

    with pytest.raises(ValueError, match="previous"):
        study.Hold([], policy)
    actor = study.Hold([3, 7], policy)
    got = [int(study.actions.encode(actor(i))[0]) for i in range(13)]
    assert got == [3, 7, *([7] * 8), 10, 11, 12] and called == [10, 11, 12]


def test_pair_rejects_prefix_and_noop_drift(study):
    live = {
        "prefix": "x",
        "events": [],
        "decisions": 15,
        "tape_sha256": "a",
        "outcome": "finished",
        "seconds": 0.48,
        "progress_m": 10.0,
    }
    assert study.compare(live, live, 4) == "noop"
    assert study.compare(live, {**live, "decisions": 12, "tape_sha256": "b"}, 4) == "short"
    assert study.compare(live, {**live, "events": [8], "tape_sha256": "b"}, 4) == "changed"
    for bad in ({"events": [7]}, {"prefix": "y"}):
        with pytest.raises(ValueError, match="prefix"):
            study.compare(live, {**live, **bad}, 4)
    with pytest.raises(ValueError, match="no-op drift"):
        study.compare(live, {**live, "events": [9]}, 4)


def test_per_seed_gate_and_inventory(study):
    tracks = list("abcdefghij")
    win = {"outcome": "finished", "events": []}
    loss = {"outcome": "noProgress", "events": []}
    rows = [
        {
            "model": m,
            "track": t,
            "live": win,
            "held": loss if t == "a" else win,
            "status": "changed" if t < "e" else "noop",
        }
        for m, t in product(study.MODELS, tracks)
    ]
    assert study.summarize(rows, tracks)["pass"]
    rows[3]["status"] = "short"
    assert not study.summarize(rows, tracks)["pass"]
    rows[3]["status"] = "changed"
    rows[1]["live"] = loss
    assert not study.summarize(rows, tracks)["pass"]
    rows[1].update(live={"outcome": "finished", "events": [10]}, held=loss)
    assert not study.summarize(rows, tracks)["pass"]
    rows[1]["held"] = {"outcome": "finished", "events": [11]}
    assert study.summarize(rows, tracks)["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1], tracks)


def test_archive(study):
    from pass_forks import checked

    root = study.RUNS / "transfer-wall-response-r64"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R64 wall-response archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["archive"] == study.transfer.ARCHIVE
    assert plan["hold"] == 8 and report["cpu_s"] < plan["cpu_limit"]
    assert len(report["rows"]) == 30
    logs = checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == report["races"]
    refs = {m: study.transfer.inputs(m)[2] for m in study.MODELS}
    n = 0
    for row in report["rows"]:
        model, track, cut = row["model"], row["track"], row["cut"]
        tapes = {}
        for arm in ("live", "held"):
            if arm not in row:
                assert arm == "held" and row["status"] in ("assisted", "miss", "short")
                continue
            entry = row[arm]
            assert (entry["model"], entry["track"]) == (model, track)
            tape = study.read(root / f"{model}-{track}-{arm}.json", entry["tape_sha256"])
            tapes[arm] = tape
            assert len(tape) == entry["decisions"]
            counter = json.loads(logs[n])
            n += 1
            assert study.check_counter(counter, 0, len(tape)) == entry["events"]
            if arm == "live":
                study.check_original(entry, tape, counter, refs[model][track])
        live = tapes["live"]
        if "held" not in tapes:
            if cut is None:
                assert row["status"] == "miss"
            elif any(t < 2 * cut for t in row["live"]["events"]):
                assert row["status"] == "assisted"
            else:
                assert row["status"] == "short" and (cut == 0 or len(live) <= cut + 8)
            continue
        held = tapes["held"]
        assert cut > 0 and len(live) > cut + 8 and live[:cut] == held[:cut]
        assert row["live"]["prefix"] == row["held"]["prefix"]
        assert all(t >= cut * 2 for arm in ("live", "held") for t in row[arm]["events"])
        assert held[cut : cut + 8] == [live[cut - 1]] * min(8, len(held) - cut)
        if len(held) <= cut + 8:
            assert row["status"] == "short"
        elif held == live:
            assert row["status"] == "noop" and row["live"] == row["held"]
        else:
            assert row["status"] == "changed" and held[cut : cut + 8] != live[cut : cut + 8]
    assert n == len(logs)
    passes = []
    for model in study.MODELS:
        group = [r for r in report["rows"] if r["model"] == model]
        assert [r["track"] for r in group] == list(refs[model])
        changed = [r for r in group if r["status"] == "changed"]
        eligible = {
            arm: {
                r["track"]
                for r in changed
                if r[arm]["outcome"] == "finished" and not r[arm]["events"]
            }
            for arm in ("live", "held")
        }
        live_only = eligible["live"] - eligible["held"]
        held_only = eligible["held"] - eligible["live"]
        rescues = [sum(len(r[a]["events"]) for r in changed) for a in ("live", "held")]
        score = report["scores"][model]
        assert set(score["live_only"]) == live_only and set(score["held_only"]) == held_only
        assert score["rescues"] == rescues
        assert score["strict"] == [len(eligible[arm]) for arm in ("live", "held")]
        passed = len(changed) >= 4 and len(live_only) > len(held_only) and rescues[0] <= rescues[1]
        assert score["pass"] == passed
        passes.append(passed)
    assert report["pass"] == all(passes)
    verdict = study.summarize(report["rows"], plan["tracks"])
    assert verdict == {k: report[k] for k in verdict}
