"""Exercise same-weight substitution without reading any experiment artifacts."""

from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import peer_substitution

    return peer_substitution


CLEAN = {"steps": 96, "status": "scored", "contacts": 0, "clean_pass": True}
MISS = {**CLEAN, "clean_pass": False}


def test_both_slots_need_advantage_and_no_extra_ticks(study):
    cases = [{"slot": s, "prefix_sha256": str(s)} for s in study.SLOTS]
    rows = [
        {**case, "seed": seed, "visible": CLEAN, "masked": MISS}
        for case, seed in product(cases, study.SEEDS)
    ]
    assert study.summarize(cases, rows)["pass"]
    rows[-1]["visible"] = {**MISS, "contacts": 1, "status": "interrupted"}
    summary = study.summarize(cases, rows)
    assert not summary["pass"]
    assert summary["slots"][1]["visible"] == {"clean": 2, "contacts": 1, "interrupted": 1}
    rows[-1]["masked"] = {**MISS, "contacts": 1}
    assert study.summarize(cases, rows)["pass"]
    for row in rows[:3]:
        row["masked"] = CLEAN
    assert not study.summarize(cases, rows)["pass"]
    with pytest.raises(ValueError, match="prefix grid"):
        study.summarize(cases, rows[:-1] + rows[:1])
    with pytest.raises(ValueError, match="prefix grid"):
        study.summarize(cases, rows[1:])
    rows[0]["visible"] = {**MISS, "steps": 95}
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(cases, rows)


def test_exact_control_and_isolated_forks(study):
    from test_pass_geometry import Race, drive

    class MaskRace(Race):
        def observe(self):
            obs, info = super().observe()
            obs["mask"] = np.ones((2, 1), bool)
            return obs, info

    class Model:
        def __init__(self):
            self.seen = []

        def greedy(self, ego):
            self.seen.append(bool(ego["mask"].any()))
            return drive(ego["state"]) if self.seen[-1] else study.neutral(ego["state"])

    env = MaskRace()
    source = study.RecordedRace(env, 0)
    obs, _ = source.reset(seed=study.RESET)
    for step in range(113):
        obs, *_ = source.step(study.delayed(obs, drive, drive, 0, 1, step))
    history = {
        "slot": 0,
        "delay": 1,
        "case": {"cut": 17},
        "prefix_sha256": sha256(b"".join(source.packets[:18])).hexdigest(),
    }
    ref = {
        "natural": CLEAN,
        "yield": {**MISS, "status": "interrupted"},
        "continuation_sha256": sha256(b"".join(source.packets[18:])).hexdigest(),
    }
    tape = study.actions.encode(source.commands).tolist()
    prefix, _ = study.restore(env, history, ref, tape, drive, drive)
    assert len(prefix.commands) == 17 and len(prefix.packets) == 18
    model = Model()
    arms = study.paired(prefix, model, drive)
    assert arms == {"visible": CLEAN, "masked": ref["yield"]}
    assert model.seen == [True] * 96 + [False] * 96
    bad = replace(prefix, packets=(*prefix.packets[:-1], b"wrong"))
    with pytest.raises(RuntimeError, match="prefix diverged"):
        study.paired(bad, model, drive)
    with pytest.raises(RuntimeError, match="score mismatch"):
        study.restore(env, history, {**ref, "natural": MISS}, tape, drive, drive)
    with pytest.raises(RuntimeError, match="history mismatch"):
        study.restore(env, history, ref, tape[:-1], drive, drive)
