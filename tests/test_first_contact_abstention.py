"""Test the first-contact selector and independently audit the private R95 archive."""

import hashlib
import json
import math
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kartsim_gym import observation


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import first_contact_abstention

    return first_contact_abstention


class Stock:
    def __init__(self, states):
        self.states = iter(states)
        self.sent = []

    def reset(self):
        return next(self.states)[None, :]

    def step(self, command):
        self.sent.extend(command.tolist())
        return SimpleNamespace(obs=self.reset(), done=[False], steps=[len(self.sent)])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


@pytest.mark.parametrize(("drop", "arm"), [(0, "right"), (1, "live"), (-0.25, "live")])
def test_decide_before_contact_action_and_never_retrigger(study, monkeypatch, tmp_path, drop, arm):
    obs = np.zeros(82)
    obs[study.WALL] = 1
    for angle in (12, 25, 40):
        obs[observation.index(f"ray+{angle}_distance")] = 0.25
    obs[observation.index("ray+25_drop")] = drop
    obs[observation.index("ray-40_distance")] = 0.5
    obs[observation.index("ray-60_distance")] = 1
    proc = Stock([np.zeros(82), obs])
    monkeypatch.setattr(study, "KRL1Process", lambda *args, **kwargs: proc)
    monkeypatch.setattr(study, "budget", lambda limit: None)
    old = {"model": "m", "track": "t", "cut": 1, "changes": [2], "live": 1, "right": 2}
    row = study.trial(None, tmp_path, old, [False, True, True], [7, 8, 9])
    assert proc.sent == [7]
    assert row["left"] == 0.5 and row["right"] == (0.5 if drop else 0.75)
    assert row["arm"] == arm and row["selected"] == old[arm]
    assert row["changes"] == ([2] if arm == "right" else [])


def test_reset_contact_and_prefix_mismatch(study):
    hit = np.zeros(82)
    hit[study.WALL] = 1
    assert study.prefix(Stock([hit]), [4], [True], 0)["flags"] == [True]
    with pytest.raises(ValueError, match="prefix drift"):
        study.prefix(Stock([hit]), [4, 5], [False, True], 1)
    with pytest.raises(ValueError, match="prefix drift"):
        study.prefix(Stock([np.zeros(82)]), [4], [True], 0)
    hit[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        study.prefix(Stock([hit]), [4], [True], 0)


def test_no_contact_is_live_without_js(study):
    old = {"model": "m", "track": "t", "cut": None, "live": {}}
    row = study.trial(None, None, old, [False], [2])
    assert row["arm"] == "live" and row["selected"] == old["live"]
    assert row["prefix_sha256"] is row["left"] is row["right"] is None


def test_independent_gates_and_branch_binding(study):
    clean = [f"t{i}" for i in range(16)]
    finish = {"outcome": "finished", "events": [], "seconds": 1, "decisions": 20}
    dnf = {**finish, "outcome": "noProgress", "seconds": None}
    panel, rows = [], []
    for t, m in product([study.retention.TARGET, *clean], study.MODELS):
        base = {"model": m, "track": t, "cut": 1, "changes": [1]}
        live = dnf if t == study.retention.TARGET else finish
        panel.append(({**base, "live": live, "right": finish}, [], []))
        rows.append({**base, "left": 0, "right": 1, "arm": "right", "selected": finish})
    assert study.summarize(rows, panel, clean)["pass"]
    lost = {**rows[0], "left": 2, "arm": "live", "selected": dnf, "changes": []}
    score = study.summarize([lost, *rows[1:]], panel, clean)
    assert not score["pass"] and score["strict"] == 48 and len(score["conversions"]) == 2
    panel[3][0]["right"] = {**finish, "events": [3]}
    with pytest.raises(ValueError, match="selection"):
        study.summarize(rows, panel, clean)
    rows[3]["selected"] = panel[3][0]["right"]
    score = study.summarize(rows, panel, clean)
    assert not score["pass"] and score["strict"] == 47 and len(score["conversions"]) == 3
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1], panel[:-1], clean)


def test_registered_inputs(study):
    if not (study.prior.R88 / "summary.json").is_file():
        pytest.skip("requires private R88 inputs")
    stock, source, _, panel = study.prior.inputs()
    plan = study.registration(source)
    assert plan["r88"] == "d1d8400a187fdd3ca93ed959a13c46bca6d03a22860282a87d5c754c2907e726"
    assert plan["r88"] in plan["protocol"]
    assert len(panel) == 51 and sum(old["cut"] is None for old, _, _ in panel) == 12
    assert all(stock.is_ready(t) for t in plan["tracks"])


def test_archive(study):
    root = study.RUNS / "first-contact-abstention-r95"
    if not (root / "summary.json").is_file():
        pytest.skip("requires private R95 archive")
    note = study.NOTE.read_text(encoding="utf-8")
    raw = (root / "summary.json").read_bytes()
    assert f"Summary SHA-256: `{hashlib.sha256(raw).hexdigest()}`" in note
    result = json.loads(raw)
    assert f"Plan SHA-256: `{result['plan_sha256']}`" in note
    assert (
        f"{result['strict']}/48 strict finishes and {len(result['conversions'])}/3 conversions"
        in note
    )
    plan = study.prior.read(root / "plan.json", result["plan_sha256"])
    _, source, _, panel = study.prior.inputs()
    assert plan == study.registration(source)
    assert 0 < result["cpu_s"] < plan["cpu_limit"] and 0 < result["wall_s"] < math.inf
    prefixes = decisions = abstained = noop = changed = 0
    conversions, losses = [], []
    for row, (old, flags, tape) in zip(result["rows"], panel, strict=True):
        m, t = old["model"], old["track"]
        cut = flags.index(True) if any(flags) else None
        assert (row["model"], row["track"], row["cut"]) == (m, t, cut)
        arm = "live"
        if cut is None:
            assert row["prefix_sha256"] is row["left"] is row["right"] is None
        else:
            record = study.prior.read(root / f"{m}-{t}-prefix.json", row["prefix_sha256"])
            assert record["commands_sha256"] == hashlib.sha256(bytes(tape[:cut])).hexdigest()
            assert record["flags"] == flags[: cut + 1] == [False] * cut + [True]
            x = record["observation"]
            assert len(x) == 82 and all(map(math.isfinite, x)) and x[15]
            # Independent KRL1 offsets: 58 state/gate values, 11 distances, then 11 drops.
            left = sum(x[i] for i in (62, 61, 60) if not x[i + 11])
            right = sum(x[i] for i in (64, 65, 66) if not x[i + 11])
            assert (row["left"], row["right"]) == (left, right)
            arm = "right" if right > left else "live"
            prefixes += 1
            decisions += cut
            abstained += arm == "live"
            noop += arm == "right" and not old["changes"]
            changed += arm == "right" and bool(old["changes"])
        assert row["arm"] == arm and row["selected"] == old[arm]
        assert row["changes"] == (old["changes"] if arm == "right" else [])
        run = old[arm]
        strict = run["outcome"] == "finished" and not run["events"]
        if t == plan["target"]:
            if strict and row["changes"] and run["decisions"] > cut + 8:
                conversions.append(m)
        elif not strict:
            losses.append([m, t])
    assert result["prefixes"] == prefixes == 39 and result["no_contact"] == 12
    assert result["new_decisions"] == decisions
    assert (result["abstained"], result["noop"], result["changed"]) == (abstained, noop, changed)
    assert result["losses"] == losses and result["strict"] == 48 - len(losses)
    assert result["conversions"] == conversions
    assert result["pass"] == (not losses and len(conversions) == 3)
