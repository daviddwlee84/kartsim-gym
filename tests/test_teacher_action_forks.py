"""Check pre-rescue selection and distinguish a one-step swap from takeover."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import teacher_action_forks

    return teacher_action_forks


def test_only_labelled_pre_action_states_are_eligible(study):
    tape = [0, 0, 0, 0]
    assert study.select(tape, [1, 0, 2], [0, 1, 1]) == {"first": 0, "wall": 2}
    assert study.select(tape, [1, 0, 2], [1, 0, 1]) == {"first": 0, "wall": 0}
    assert study.select(tape, [0, 0], [1, 1]) == {"first": None, "wall": None}
    assert study.select(tape, [0, 1], [0, 0]) == {"first": 1, "wall": None}
    with pytest.raises(ValueError, match="misaligned"):
        study.select(tape, [1], [0, 0])


@pytest.mark.parametrize("arm,expected", [("once", [2, 3, 11, 8]), ("takeover", [2, 3, 11, 12])])
def test_fork_uses_live_observations_after_prefix(study, arm, expected):
    def policy(offset):
        return lambda obs: np.asarray([study.actions.decode(int(obs[0]) + offset)])

    fork = study.Fork([2, 3, 0, 0], 2, policy(0), policy(4), arm)
    assert [int(study.actions.encode(fork([i]))[0]) for i in (5, 6, 7, 8)] == expected


def test_window_excludes_cut_and_keeps_late_rescue(study):
    obs = np.zeros(82, dtype=np.float32)
    obs[study.WALL] = 1
    packets = [("start", obs, 0.0)] + [(1, np.zeros_like(obs), float(i)) for i in range(1, 99)]
    row = {"outcome": "finished", "decisions": 98, "seconds": 3.136}
    measured = study.measure(row, packets, [192], 0)
    assert (measured["steps"], measured["metres"], measured["wall_flags"]) == (96, 96.0, 0)
    assert measured["early_rescues"] == 0 and measured["rescues"] == 1 and not measured["strict"]
    assert study.measure(row, packets, [], 97)["steps"] == 1
    with pytest.raises(ValueError, match="prefix"):
        study.measure(row, packets, [1], 1)


def fake_case(study):
    return {
        arm: {
            "prefix": "same",
            "action": int(arm != "student"),
            "strict": arm == "takeover",
            "steps": 96,
            "metres": 1.0,
            "rescues": 0,
            "early_rescues": 0,
            "wall_flags": 0,
        }
        for arm in study.ARMS
    }


def test_takeover_and_short_windows_do_not_manufacture_gains(study):
    rows = [
        {
            "seed": s,
            "track": t,
            "cuts": {"first": 0, "wall": None},
            "forks": {"0": fake_case(study)},
        }
        for s, t in product(study.SEEDS, study.SOURCES)
    ]
    rows[0]["cuts"]["wall"] = 0
    rows[0]["forks"]["0"]["once"]["steps"] = 95
    result = study.summarize(rows)
    assert not result["pass"]
    assert result["panels"]["first"]["takeover"]["gains"] == 18
    assert result["panels"]["first"]["once"]["gains"] == 0
    assert result["panels"]["first"]["full"] == 17
    assert result["panels"]["wall"]["missed"] == 17 and result["panels"]["wall"]["full"] == 0
    rows[0]["forks"]["0"]["once"]["strict"] = True
    assert study.summarize(rows)["pass"]
    rows[1]["forks"]["0"]["student"]["strict"] = True
    assert not study.summarize(rows)["pass"]
    rows[1]["forks"]["0"]["takeover"]["prefix"] = "different"
    with pytest.raises(ValueError, match="unmatched"):
        study.summarize(rows)
    with pytest.raises(ValueError, match="missing"):
        study.summarize(rows[:-1])


def test_local_archive(study):
    root = study.RUNS / "teacher-action-forks-r56"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R56 action fork archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["source"] == study.LABELS and plan["pin"] == study.KARTSIM_COMMIT
    assert report["cpu_s"] < plan["limit"]
    frozen = study.read(root / "cuts.json", report["cuts_sha256"])
    bank, _, weights, parents, _, _, _, selected = study.prepare()
    assert frozen == {"teachers": weights, "parents": parents, "rows": selected}
    logs = study.checked(root / study.LOG, report["counters_sha256"]).read_bytes().splitlines()
    ledger = {}
    for row, line in zip(report["ledger"], logs, strict=True):
        name, track = row["model"], row["track"]
        tape = study.read(root / f"{name}-{track}.json", row["tape_sha256"])
        assert len(tape) == row["decisions"]
        assert study.check_counter(json.loads(line), 0, len(tape)) == row["events"]
        ledger[name, track] = tape
    assert len(ledger) == len(report["ledger"]) == 18 + 2 * sum(len(x["actions"]) for x in selected)
    for item, result in zip(selected, report["rows"], strict=True):
        assert item == {k: result[k] for k in item}
        name, track = f"w256-{item['seed']}", item["track"]
        assert result["forks"].keys() == item["actions"].keys()
        for key, action in item["actions"].items():
            cut = int(key)
            original = ledger[name, track]
            for arm in ("once", "takeover"):
                tape = ledger[f"{name}-{cut}-{arm}", track]
                assert tape[:cut] == original[:cut] and tape[cut] == action != original[cut]
                if arm == "takeover" and cut == item["cuts"]["first"]:
                    assert (
                        tape == study.actions.encode(study.greedy(bank[track][1]).numpy()).tolist()
                    )
    summary = study.summarize(report["rows"])
    assert summary == {k: report[k] for k in summary}

    # Reconstruct strict outcomes from terminal records, not the fork scorer.
    terminal = {(r["model"], r["track"]): r for r in report["ledger"]}
    passes = []
    for panel in study.PANELS:
        strict = {arm: set() for arm in study.ARMS}
        triggered = 0
        for item in report["rows"]:
            cut = item["cuts"][panel]
            if cut is None:
                continue
            triggered += 1
            seed, track = item["seed"], item["track"]
            for arm in study.ARMS:
                name = f"w256-{seed}" if arm == "student" else f"w256-{seed}-{cut}-{arm}"
                record = terminal[name, track]
                case = item["forks"][str(cut)][arm]
                assert case["action"] == ledger[name, track][cut]
                assert case["rescues"] == len(record["events"])
                assert case["steps"] == min(study.HORIZON, record["decisions"] - cut)
                assert not any(t < 2 * cut for t in record["events"])
                if record["outcome"] == "finished" and not record["events"]:
                    strict[arm].add((seed, track))
        result = report["panels"][panel]
        assert (result["triggered"], result["missed"]) == (triggered, 18 - triggered)
        for arm, successes in strict.items():
            assert result[arm]["strict"] == len(successes)
            assert result[arm]["gains"] == len(successes - strict["student"])
            assert result[arm]["losses"] == len(strict["student"] - successes)
        passes.append(strict["once"] > strict["student"])
        assert result["pass"] == passes[-1]
    assert report["pass"] == all(passes)
