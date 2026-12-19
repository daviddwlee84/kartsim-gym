"""Offline checks for the fixed three-seed recovery comparison."""

from pathlib import Path

import pytest


@pytest.fixture
def recovery(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import scratch_recovery

    return scratch_recovery


@pytest.fixture
def rows(recovery):
    return [
        {
            "seed": seed,
            "track": track,
            "kart": kart,
            "profile": profile,
            "mode": mode,
            "outcome": "noProgress",
            "trace_sha256": "same",
            "first_slow_contact": None,
            "verified_steps": 1,
        }
        for seed in recovery.ACTORS
        for track, kart in recovery.PAIRS
        for profile in recovery.PROFILES
        for mode in recovery.MODES
    ]


def test_fixed_panel(recovery, rows):
    assert len(rows) == 108
    assert set(recovery.PAIRS) == set(recovery.lag.ad.PAIRS) | {("village_R01", 83)}
    assert recovery.PROFILES == {
        "clean": ((0, 0),),
        "surge": ((0, 0), (211, 5), (683, 2), (1471, 0)),
        "dip": ((0, 4), (307, 1), (919, 5), (1597, 2)),
    }
    for invalid in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError, match="panel"):
            recovery.score(invalid)
    rows[0]["trace_sha256"] = "other"
    with pytest.raises(ValueError, match="clean"):
        recovery.score(rows)


def test_paired_gate_and_contact_denominators(recovery, rows):
    for row in rows:
        if row["profile"] == "surge" and row["kart"] == 0 and row["mode"] == "adaptive":
            row["outcome"] = "finished"
        if row["profile"] == "dip" and row["track"] == "village_R12":
            row["first_slow_contact"] = {"local_100m": True, "outcome": "noProgress"}
    assert recovery.score(rows)["passed"]
    for row in rows:
        if (
            row["seed"] == 143
            and row["profile"] == "dip"
            and row["kart"] == 0
            and row["mode"] == "raw"
        ):
            row["outcome"] = "finished"
    result = recovery.score(rows[::-1])
    assert not result["passed"]  # Positive pooled change but seed 143 tied.
    assert result["verified_steps"] == 108
    changing = result["changing"]
    assert len(changing["gains"]) == 6
    assert len(changing["losses"]) == 2
    assert changing["adaptive"]["races"] == 36
    assert changing["adaptive"]["dnfs"] == {"noProgress": 30}
    assert changing["adaptive"]["after_contact"] == {"noProgress": 3}
    assert changing["adaptive"]["local_100m"] == 3


def test_wrong_digest_stops_before_load(recovery, monkeypatch):
    def audit(*args):
        return {"eight": {"actor_sha256": recovery.ACTORS[142]}}

    monkeypatch.setattr(recovery.fresh_score, "audit", audit)
    monkeypatch.setattr(recovery.fresh_score, "policy", lambda _: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="141"):
        recovery.load(Path("unused"), {}, "counterpart")


def test_budget_stops_before_inference(recovery, monkeypatch):
    monkeypatch.setattr(recovery.lag.ld, "cpu_seconds", lambda: 149)
    with pytest.raises(TimeoutError):
        recovery.guarded(lambda _: pytest.fail("called"))(None)


def test_freeze_boundary(monkeypatch):
    import numpy as np

    pytest.importorskip("torch")
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from scratch_contact import Cut

    live = Cut(lambda x: x, 3, False)
    stale = Cut(lambda x: x, 3, True)
    for i in range(36):
        v = np.array([[i]])
        assert live(v)[0, 0] == i
        assert stale(v)[0, 0] == (3 if 3 <= i < 35 else i)
    assert live.digest.digest() == stale.digest.digest()
    assert stale.changed == 31 and not live.changed
