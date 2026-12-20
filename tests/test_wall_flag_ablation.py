"""Test live wall-feature masking independently of command holding."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import transfer_wall_response

    return transfer_wall_response


def test_mask_only_flag_for_eight_decisions(study):
    states = np.arange(14 * 82, dtype=np.float32).reshape(14, 82)
    states[:, study.WALL] = 0
    states[[2, 4, 9, 10, 12], study.WALL] = 1
    original = states.copy()
    actor = study.MaskWall(lambda obs: obs.copy())
    got = np.concatenate([actor(state[None]) for state in states])
    np.testing.assert_array_equal(states, original)
    original[2:10, study.WALL] = 0
    np.testing.assert_array_equal(got, original)
    assert actor.cut == 2 and actor.flags == actor.changes == [2, 4, 9]
    assert actor.step == 14


def test_mask_distinguishes_exposure_from_changed_choice(study):
    states = np.zeros((14, 82), dtype=np.float32)
    states[:, 0] = np.arange(14)
    states[[2, 5, 7, 10], study.WALL] = 1
    actor = study.MaskWall(lambda obs: (obs[:, 0] == 5) & (obs[:, study.WALL] > 0))
    commands = [int(actor(x[None])[0]) for x in states]
    assert actor.flags == [2, 5, 7] and actor.changes == [5]
    packets = [(0, x, 0.0) for x in states]
    tape = commands.copy()
    tape[5] = 1
    study.check_mask(actor, 2, packets, tape, commands)
    tape[3] = 1
    with pytest.raises(ValueError, match="first masked command"):
        study.check_mask(actor, 2, packets, tape, commands)
    actor.changes = [3]
    with pytest.raises(ValueError, match="invalid masked"):
        study.check_mask(actor, 2, packets, tape, commands)
    actor.changes = []
    with pytest.raises(ValueError, match="no-op"):
        study.check_mask(actor, 2, packets, tape, commands)


def test_masked_scores_do_not_reuse_hold_results(study):
    tracks = list("abcdefghij")
    rows = []
    for model in study.MODELS:
        for t in tracks:
            win = {"outcome": "finished", "events": []}
            fail = {"outcome": "noProgress", "events": []}
            rows.append(
                {
                    "model": model,
                    "track": t,
                    "status": "changed" if t < "e" else "noop",
                    "live": win,
                    "masked": fail if t == "a" else win,
                    "held": win,
                }
            )
    assert not study.summarize(rows, tracks)["pass"]
    score = study.summarize(rows, tracks, alternative="masked")
    assert score["pass"] and score["scores"][study.MODELS[0]]["masked_only"] == []
    with pytest.raises(ValueError, match="unknown comparison"):
        study.summarize(rows, tracks, alternative="live")


def test_frozen_panel(study):
    if not (study.R64 / "summary.json").is_file():
        pytest.skip("requires R64 controls")
    _, source, _, _ = study.transfer.inputs()
    refs = study.r64_controls(source)
    assert len(refs) == 30 and sum("held" in r for r in refs.values()) == 28
    assert refs["w256-283", "china_R02_rvs"]["status"] == "noop"
    with pytest.raises(ValueError, match="R64 plan drift"):
        study.r64_controls({**source, "tracks": {}})


def test_local_ablation_archive(study):
    from pass_forks import checked

    root = study.RUNS / "wall-flag-ablation-r65"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R65 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["r64"] == study.REFERENCE and plan["pin"] == study.KARTSIM_COMMIT
    assert (plan["mask_steps"], plan["column"]) == (8, study.WALL) and "hold" not in plan
    assert report["cpu_s"] < plan["cpu_limit"]
    refs = study.r64_controls(plan)
    logs = checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(logs) == report["races"] == 58
    rows = report["rows"]
    assert [(r["model"], r["track"]) for r in rows] == list(refs)
    n = 0
    for r in rows:
        model, t, cut = r["model"], r["track"], r["cut"]
        old = refs[model, t]
        assert r["live"] == old["live"] and cut == old["cut"]
        assert ("masked" in r) == ("held" in old) and "held" not in r
        tapes = {}
        for arm in ("live", "masked"):
            if arm not in r:
                assert r["status"] == old["status"] == "miss"
                continue
            entry = r[arm]
            tape = study.read(root / f"{model}-{t}-{arm}.json", entry["tape_sha256"])
            assert len(tape) == entry["decisions"]
            assert study.check_counter(json.loads(logs[n]), 0, len(tape)) == entry["events"]
            n += 1
            tapes[arm] = tape
        if "masked" not in r:
            continue
        a, b = tapes["live"], tapes["masked"]
        assert a[:cut] == b[:cut] and r["live"]["prefix"] == r["masked"]["prefix"]
        assert cut == r["flags"][0] and r["flags"] == sorted(set(r["flags"]))
        assert all(cut <= i < min(cut + 8, len(b)) for i in r["flags"])
        assert r["changes"] == sorted(set(r["changes"])) and set(r["changes"]) <= set(r["flags"])
        if r["changes"]:
            first = r["changes"][0]
            assert a[:first] == b[:first] and a[first] != b[first]
        else:
            assert a == b and r["live"] == r["masked"]
        assert r["status"] == ("short" if len(b) <= cut + 8 else "changed" if a != b else "noop")
    assert n == len(logs)
    passes = []
    for model in study.MODELS:
        changed = [r for r in rows if r["model"] == model and r["status"] == "changed"]
        successes = [
            {
                r["track"]
                for r in changed
                if r[arm]["outcome"] == "finished" and not r[arm]["events"]
            }
            for arm in ("live", "masked")
        ]
        live, masked = successes
        rescues = [sum(len(r[a]["events"]) for r in changed) for a in ("live", "masked")]
        score = report["scores"][model]
        assert (
            set(score["live_only"]) == live - masked and set(score["masked_only"]) == masked - live
        )
        assert score["strict"] == [len(live), len(masked)] and score["rescues"] == rescues
        assert score["pass"] == (
            len(changed) >= 4 and len(live) > len(masked) and rescues[0] <= rescues[1]
        )
        passes.append(score["pass"])
    assert report["pass"] == all(passes)
