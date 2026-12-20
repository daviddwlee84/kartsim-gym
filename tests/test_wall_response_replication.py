"""Check second-panel isolation, paired control reuse and the R66 archive."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import wall_response_replication

    return wall_response_replication


def test_excludes_old_and_revised_proxies_and_bytes(study):
    groups = {
        f"{fold}-{i}": {"fold": fold, "proxy": f"g{fold}-{i}"}
        for fold in range(1, 6)
        for i in range(2)
    }
    valid = set(groups)
    for name, proxy in [
        ("old", "merged"),
        ("alias", "merged"),
        ("old-proxy", "new"),
        ("same-bytes", "other"),
        ("source-proxy", "train"),
    ]:
        groups[name] = {"fold": 1, "proxy": proxy}
    ledger = [{"id": t, "proxy": "before" if t in ("old", "old-proxy") else t} for t in groups]
    ledger.append({"id": "train", "proxy": "train"})
    hashes = {t: t for t in groups}
    hashes["same-bytes"] = "old"
    args = (ledger, {"train": "train"}, {"old": "old"}, hashes)
    chosen = study.select(groups, *args)
    assert set(chosen) == valid
    assert list(study.select(dict(reversed(list(groups.items()))), *args)) == list(chosen)
    hashes["1-0"] = "train"
    with pytest.raises(ValueError, match="not enough"):
        study.select(groups, *args)
    hashes["1-0"] = "1-1"
    with pytest.raises(ValueError, match="duplicate"):
        study.select(groups, *args)


def test_one_live_control_for_both_interventions(study):
    calls = []
    packets = [("start" if not i else 1, np.zeros(82, np.float32), float(i)) for i in range(15)]
    packets[3][1][study.wall.WALL] = 1

    class Ledger:
        def drive(self, track, model, policy, arm):
            calls.append(arm)
            return {"events": []}, packets, [1] * 14, None

        def branch(self, item, tape, policy, arm):
            assert item["status"] == "ready" and item["cut"] == 3 and len(tape) == 14
            calls.append((arm, item["live"]))
            return {
                **item,
                arm: {},
                "flags": [3],
                "changes": [],
                "status": "noop" if arm == "masked" else "changed",
            }

    row = study.trial(Ledger(), "m", "road", None)
    assert calls == ["live", ("held", row["live"]), ("masked", row["live"])]
    assert row["held_status"] == "changed" and row["masked_status"] == "noop"
    packets[3][1][study.wall.WALL] = 0
    calls.clear()
    assert study.trial(Ledger(), "m", "road", None)["status"] == "miss"
    assert calls == ["live"]


def test_independent_gates_and_incomplete_panel(study):
    tracks = list("abcdefghij")
    strict = {"outcome": "finished", "events": []}
    failed = {"outcome": "noProgress", "events": []}
    rows = [
        {
            "model": m,
            "track": t,
            "status": "ready",
            "live": strict,
            "held": failed,
            "masked": failed,
            "held_status": "changed",
            "masked_status": "changed",
        }
        for m, t in product(study.wall.MODELS, tracks)
    ]
    assert study.summarize(rows, tracks)["pass"]
    for row in rows[:7]:
        row.update(masked_status="noop", masked=strict)
    result = study.summarize(rows, tracks)
    assert result["contrasts"]["held"]["pass"]
    assert not result["contrasts"]["masked"]["pass"] and not result["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1], tracks)
    del rows[0]["masked"]
    with pytest.raises(ValueError, match="unpaired"):
        study.summarize(rows, tracks)


def test_registered_panel(study):
    if not (study.RUNS / "wall-flag-ablation-r65/summary.json").exists():
        pytest.skip("requires local development archives")
    _, plan, policies = study.inputs()
    assert tuple(policies) == study.wall.MODELS
    assert len(plan["training"]) == 16 and len(plan["previous"]) == len(plan["tracks"]) == 10
    assert [g["fold"] for g in plan["groups"].values()] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    _, groups, _, _ = study.r29.panel(study.RUNS / "fold-screen-a", study.RUNS / "fold-drive-a")
    records = study.read(study.RUNS / "fold-audit.json", study.r29.LEDGER)["ledger"]
    original = {r["id"]: r["proxy"] for r in records}
    blocked = {**plan["training"], **plan["previous"]}
    used = {original[t] for t in blocked} | {groups[t]["proxy"] for t in plan["previous"]}
    for t, h in plan["tracks"].items():
        assert t not in blocked and h not in blocked.values()
        family = {original[t], groups[t]["proxy"]}
        assert not used & family
        used.update(family)


def test_complete_archive(study):
    from pass_forks import checked

    root = study.RUNS / "wall-response-replication-r66"
    if not (root / "summary.json").is_file():
        pytest.skip("requires completed R66 run")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan == study.inputs()[1]
    logs = checked(root / study.wall.LOG, report["counters_sha256"]).read_bytes().splitlines()
    rows = report["rows"]
    assert len(rows) == 30 and report["cpu_s"] < plan["cpu_limit"]
    assert report["races"] == len(logs) == 30 + 2 * sum(r["status"] == "ready" for r in rows)
    n = 0
    for row in rows:
        model, track, cut = row["model"], row["track"], row["cut"]
        tapes = {}
        for arm in ("live", "held", "masked"):
            if arm not in row:
                assert arm != "live" and row["status"] in ("miss", "short", "assisted")
                continue
            run = row[arm]
            assert (run["model"], run["track"]) == (model, track)
            tape = study.read(root / f"{model}-{track}-{arm}.json", run["tape_sha256"])
            assert len(tape) == run["decisions"]
            assert study.wall.check_counter(json.loads(logs[n]), 0, len(tape)) == run["events"]
            tapes[arm] = tape
            n += 1
        live = tapes["live"]
        if row["status"] != "ready":
            expected = (
                "miss"
                if cut is None
                else "assisted"
                if any(t < 2 * cut for t in row["live"]["events"])
                else "short"
            )
            assert row["status"] == expected
            if expected == "short":
                assert cut is not None and (cut == 0 or len(live) <= cut + 8)
            continue
        assert cut is not None and cut > 0 and len(live) > cut + 8
        assert all(t >= 2 * cut for a in tapes for t in row[a]["events"])
        for arm in ("held", "masked"):
            tape = tapes[arm]
            assert row[arm]["prefix"] == row["live"]["prefix"] and tape[:cut] == live[:cut]
            expected = "short" if len(tape) <= cut + 8 else "noop" if tape == live else "changed"
            assert row[arm + "_status"] == expected
            if arm == "held":
                assert tape[cut : cut + 8] == [live[cut - 1]] * min(8, len(tape) - cut)
            else:
                assert row["flags"][0] == cut and set(row["changes"]) <= set(row["flags"])
                assert all(cut <= i < min(cut + 8, len(tape)) for i in row["flags"])
                if row["changes"]:
                    i = row["changes"][0]
                    assert tape[:i] == live[:i] and tape[i] != live[i]
                else:
                    assert tape == live
    assert n == len(logs)
    for arm in ("held", "masked"):
        passed = []
        for model in study.wall.MODELS:
            changed = [
                r for r in rows if r["model"] == model and r.get(arm + "_status") == "changed"
            ]
            counts = [
                sum(r[a]["outcome"] == "finished" and not r[a]["events"] for r in changed)
                for a in ("live", arm)
            ]
            rescues = [sum(len(r[a]["events"]) for r in changed) for a in ("live", arm)]
            score = report["contrasts"][arm]["scores"][model]
            assert score["strict"] == counts and score["rescues"] == rescues
            passed.append(len(changed) >= 4 and counts[0] > counts[1] and rescues[0] <= rescues[1])
        assert all(passed) == report["contrasts"][arm]["pass"]
    assert report["pass"] == all(c["pass"] for c in report["contrasts"].values())
