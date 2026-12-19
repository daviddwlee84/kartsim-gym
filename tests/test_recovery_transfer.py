"""Offline checks for the paired changing-queue screen."""

import time
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def rt(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery_transfer

    return recovery_transfer


@pytest.fixture
def trial(rt):
    class Env:
        def reset(self, *, seed):
            assert seed == 20700
            self.i = 0
            self.obs = np.zeros(82, dtype=np.float32)
            return self.obs, {}

        def step(self, applied):
            self.i += 1
            self.obs = rt.lag.dr.forecast(self.obs, [applied])
            info = {"progress": self.i, "outcome": "finished", "race_time": self.i * 0.032}
            return self.obs, 0, self.i == self.stop, False, info

    def run(policy, prefix, stop=400):
        env = Env()
        env.stop = stop
        return rt.drive(env, time.monotonic(), policy, prefix)

    return run


def left(obs):
    assert obs.shape == (1, 82)
    return [(1, 1, 0, 1, 0)]


def test_matched_prefix_and_aligned_tape(rt, trial):
    tape, donor = trial(left, ())
    assert rt.PROFILE == ((0, 2), (173, 5), (593, 1), (1231, 4))
    assert rt.fork(trial, left, tape, donor, "left")["status"] == "no_op"
    calls = []

    def live(obs):
        calls.append(obs.copy())
        return left(obs)

    def inspect(policy, prefix):
        assert prefix[:240] == tape[:240]
        assert prefix[240:248] == [(2, 1, 0, 1, 0)] * 8
        assert prefix[248:] == ([] if policy else tape[248:])
        return trial(policy, prefix)

    row = rt.fork(inspect, live, tape, donor, "right")
    assert len(calls) == 400 - 248
    assert row["changed"] == 8
    assert row["live"] == row["fixed"]
    assert row["live"]["peak_gain_12s_m"] == 152
    fifo = row["live"]["snapshots"][248]["fifo"]
    assert fifo == [(i, (2, 1, 0, 1, 0)) for i in range(242, 248)]


@pytest.mark.parametrize("cut", [240, 248])
def test_reject_divergence(rt, trial, cut):
    tape, donor = trial(left, ())

    def corrupt(policy, prefix):
        commands, row = trial(policy, prefix)
        if policy is not None:
            row["snapshots"][cut]["fifo"].pop()
        return commands, row

    with pytest.raises(RuntimeError, match="prefix"):
        rt.fork(corrupt, left, tape, donor, "right")


def test_early_and_censored_are_not_game_losses(rt, trial):
    short, donor = trial(left, (), 240)
    assert rt.fork(trial, left, short, donor, "right")["status"] == "donor_early"
    tape, donor = trial(left, ())
    early = rt.fork(lambda p, t: trial(p, t, 247), left, tape, donor, "right")
    assert early["status"] == "early_terminal"
    assert early["live"]["local_100m"] is None
    _, cutoff = trial(None, tape[:300])
    assert cutoff["outcome"] == "tape_exhausted" and cutoff["local_100m"] is None
    _, hit = trial(None, tape[:348])
    assert hit["local_100m"] is True
    _, miss = trial(left, (), 347)
    assert miss["local_100m"] is False


def test_gate_requires_matched_deadlines_and_all_strata(rt):
    finish = {"steps": 500, "outcome": "finished", "local_100m": True}
    dnf = {**finish, "outcome": "stuck"}
    rows = [
        {
            "seed": s,
            "track": t,
            "kart": k,
            "side": d,
            "donor": finish,
            "status": "changed",
            "live": finish,
            "fixed": dnf,
        }
        for s in rt.ACTORS
        for t, k in rt.PAIRS
        for d in rt.SIDES
    ]
    assert rt.score(rows)["gate"] == "pass"
    for r in rows[::2]:
        r["live"] = {**finish, "steps": 501}
    rows[0]["donor"] = rows[1]["donor"] = dnf
    rows[2]["status"] = "no_op"
    summary = rt.score(rows)
    assert summary["gate"] == "fail"
    assert summary["primary"]["live"]["outcomes"] == {"finished": 33}
    assert summary["primary"]["live_only"] == 17
    assert summary["donor_dnf_changed"]["pairs"] == 2
    assert summary["starts"] == 90
    for broken in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="panel"):
            rt.score(broken)


def test_cpu_stop(rt, monkeypatch):
    monkeypatch.setattr(rt.lag.ld, "cpu_seconds", lambda: 161)
    with pytest.raises(TimeoutError):
        rt.guard(time.monotonic(), 0)


@pytest.mark.parametrize(("at", "n"), [(240, 5), (400, 5), (800, 1)])
def test_registered_delays_at_release(rt, at, n):
    assert rt.pending_at_release(at) == n
    tape = [(0, 1, 0, 0, 0)] * 1000
    out, changed = rt.override(tape, "right", at)
    assert changed == 8 and out[:at] == tape[:at] and out[at + 8 :] == tape[at + 8 :]
    with pytest.raises(ValueError, match="unregistered"):
        rt.pending_at_release(350)


def test_previous_process_cpu_not_charged_to_new_drive(rt, trial, monkeypatch):
    monkeypatch.setattr(rt.lag.ld, "cpu_seconds", lambda: 500.0)
    _, row = trial(left, ())
    assert row["steps"] == 400
    rt.guard(time.monotonic(), 500.0)
    with pytest.raises(TimeoutError, match="CPU reserve"):
        rt.guard(time.monotonic(), 339.0)
