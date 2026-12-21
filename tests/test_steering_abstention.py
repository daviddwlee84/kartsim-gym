"""Check the online R94 rule and audit each paired start offline."""

import json
import math
from itertools import pairwise, product
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from kartsim_gym import actions


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import steering_abstention

    return steering_abstention


@pytest.mark.parametrize(
    ("flags", "cut"),
    [([0, 0], None), ([1, 0, 1], None), ([1, 1], 1), ([1, 0, 1, 1], 3)],
)
def test_online_wait_reset_and_single_eight_step_pulse(study, flags, cut):
    if cut is not None:
        flags += [0] * 4 + [1] * 10
    calls = []

    def policy(obs):
        calls.append(int(obs[0, study.WALL]))
        return np.array([[1, len(calls) % 3, 1, calls[-1], 0]])

    actor = study.WaitForTwo(policy)
    for i, flag in enumerate(flags):
        obs = np.zeros((1, 82))
        obs[0, study.WALL] = flag
        steer = 2 if cut is not None and cut <= i < cut + 8 else 1
        assert actor(obs).tolist() == [[steer, (i + 1) % 3, 1, flag, 0]]
    assert calls == flags and actor.step == len(flags)
    assert actor.cut == study.trigger(flags) == cut
    assert len(actor.proposals) == (0 if cut is None else 8)


def test_no_pair_reuses_live_without_simulation(study):
    old = {"model": "m", "track": "t", "live": {}, "right": {"events": [1]}, "cut": 0}
    row = study.trial(None, None, old, [True, False, True], [1, 2, 3])
    assert row["source"] == "r88-live" and row["right"] == old["live"]
    assert not row["changes"] and not row["proposals"]


def test_clean_and_conversion_gates_are_independent(study):
    clean = [f"t{i}" for i in range(16)]
    finish = {"outcome": "finished", "seconds": 10, "events": [], "decisions": 20}
    dnf = {**finish, "outcome": "noProgress", "seconds": None}
    target = study.retention.TARGET
    rows = [
        {
            "model": m,
            "track": t,
            "first": 0,
            "cut": 1,
            "changes": [1],
            "live": dnf if t == target else finish,
            "r88": finish,
            "right": finish,
        }
        for t, m in product([target, *clean], study.MODELS)
    ]
    assert study.summarize(rows, clean)["pass"]
    rows[0].update(cut=None, changes=[], right=dnf)
    rows[1].update(changes=[], right=dnf)
    rows[2]["right"] = {**finish, "decisions": 9}
    result = study.summarize(rows, clean)
    assert result["all"]["strict"] == 48 and not result["conversions"] and not result["pass"]
    for r in rows[:3]:
        r.update(cut=1, changes=[1], right=finish)
    rows[3]["right"] = {**finish, "events": [4]}
    rows[4].update(cut=None, changes=[])
    rows[5].update(first=None, cut=None, changes=[])
    rows[6].update(changes=[])
    result = study.summarize(rows, clean)
    assert not result["pass"] and len(result["conversions"]) == 3
    score = result["all"]
    assert score["strict"] == 47 and score["new_losses"] == ["t0"]
    assert score["miss"] == 2 and score["noop"] == 1
    assert score["isolated_only"] == score["no_contact"] == 1
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1] + rows[:1], clean)


def test_bound_r88_inputs(study):
    if not (study.R88 / "summary.json").is_file():
        pytest.skip("requires R88")
    stock, plan, actors, panel = study.inputs()
    assert len(panel) == 51 and tuple(actors) == study.MODELS
    assert all(stock.is_ready(t) for t in plan["tracks"])
    assert sum(len(tape) + r["right"]["decisions"] for r, _, tape in panel) == 491349
    study.checked((study.R88 / study.LOG).with_name("env-server.mjs"), study.COUNTER)


def test_r94_archive_every_start(study):
    root = study.RUNS / "steering-abstention-r94"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R94")
    result = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", result["plan_sha256"])
    _, expected, _, panel = study.inputs()
    assert plan == expected and 0 < result["cpu_s"] < plan["cpu_limit"]
    assert 0 < result["wall_s"] < math.inf
    logs = study.checked(root / study.LOG, result["counters_sha256"]).read_bytes().splitlines()
    races = decisions = 0
    conversions = []
    for r, (old, flags, tape) in zip(result["rows"], panel, strict=True):
        m, t = r["model"], r["track"]
        assert (m, t, r["first"]) == (old["model"], old["track"], old["cut"])
        assert r["live"] == old["live"] and r["r88"] == old["right"]
        cut = next((i for i, pair in enumerate(pairwise(flags), 1) if all(pair)), None)
        assert r["cut"] == cut
        run = r["right"]
        assert (run["model"], run["track"]) == (m, t) and math.isfinite(run["progress_m"])
        assert (run["seconds"] is not None) == (run["outcome"] == "finished")
        if run["seconds"] is not None:
            assert 0 < run["seconds"] < math.inf
        if cut is None:
            assert r["source"] == "r88-live" and run == old["live"]
            assert not r["changes"] and not r["proposals"]
            continue
        assert r["source"] == "stock-replayed"
        observed = study.read(root / f"{m}-{t}-flags.json", r["flags_sha256"])
        commands = study.read(root / f"{m}-{t}-right.json", run["tape_sha256"])
        assert len(commands) == len(observed) == run["decisions"]
        assert study.check_counter(json.loads(logs[races]), 0, len(commands)) == run["events"]
        assert all(e >= 2 * cut for e in run["events"])
        assert observed[: cut + 1] == flags[: cut + 1] and commands[:cut] == tape[:cut]
        edits = []
        for i, (proposal, command) in enumerate(
            zip(r["proposals"], commands[cut : cut + 8], strict=True), cut
        ):
            if not edits:
                assert proposal == tape[i]
            assert actions.decode(command) == (2, *actions.decode(proposal)[1:])
            if proposal != command:
                edits.append(i)
        assert edits == r["changes"]
        if not edits:
            assert commands == tape and observed == flags and run == r["live"]
        if t == plan["target"] and edits and len(commands) > cut + 8 and study.strict(run):
            conversions.append(m)
        races += 1
        decisions += len(commands)
    assert races == len(logs) == result["new_races"] and decisions == result["new_decisions"]
    assert conversions == result["conversions"]
    clean = result["rows"][3:]
    for model in (None, *study.MODELS):
        group = [r for r in clean if not model or r["model"] == model]
        score = result["models"][model] if model else result["all"]
        retained = [r for r in group if study.strict(r["right"])]
        assert score["strict"] == len(retained)
        assert score["losses"] == [r["track"] for r in group if r not in retained]
        assert score["recovered"] == [r["track"] for r in retained if not study.strict(r["r88"])]
        assert score["new_losses"] == [
            r["track"] for r in group if r not in retained and study.strict(r["r88"])
        ]
        assert score["miss"] == sum(r["cut"] is None for r in group)
        assert score["no_contact"] == sum(r["first"] is None for r in group)
        assert score["miss"] == score["isolated_only"] + score["no_contact"]
        assert score["changed"] == sum(bool(r["changes"]) for r in group)
        assert score["miss"] + score["noop"] + score["changed"] == len(group)
        assert score["edits"] == sum(len(r["changes"]) for r in group)
        deltas = [round((r["right"]["seconds"] - r["live"]["seconds"]) * 1000) for r in retained]
        assert score["median_delta_ms"] == (median(deltas) if deltas else None)
    assert result["pass"] == (result["all"]["strict"] == 48 and len(conversions) == 3)
