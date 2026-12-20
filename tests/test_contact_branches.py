"""R22 contact evidence, paired history, counters and censoring."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import contact_branches

    return contact_branches


def test_new_contact_not_continuous_grind_or_speed(study):
    record = {"walls": [798, 799, 800, 805], "ticks": 806, "terminal": True}
    assert study.contacts(record, {400, 401, 403}, "noProgress") == {"early": 400, "late": 403}
    assert study.contacts({**record, "walls": []}, set(), "finished") == {
        "early": None,
        "late": None,
    }
    with pytest.raises(ValueError, match="physical"):
        study.contacts(record, {400, 401}, "finished")
    with pytest.raises(ValueError, match="terminal"):
        study.contacts(record, {400, 401, 403}, study.rt.CUTOFF)


def test_counter_at_unfinished_boundary(study):
    record = {
        "walls": [1],
        "steps": 3,
        "ticks": 6,
        "events": [5],
        "start": 2,
        "end": 3,
        "terminal": False,
        "kart": 83,
    }
    race = {"steps": 3, "outcome": study.rt.CUTOFF}
    assert study.contacts(record, {1}, study.rt.CUTOFF)["early"] == 1
    assert study.audit.check_replay(race, race, record, 83) == [5]
    with pytest.raises(ValueError, match="counter"):
        study.audit.check_replay(race, race, {**record, "end": 2}, 83)


def test_match_checks_impact_release_queue_and_ticks(study):
    arm = {
        "prefixes": {2: "impact"},
        "steps": 14,
        "events": [5],
        "walls": [3],
        "snapshots": {"2": {"fifo": [1]}, "10": {"trace": "x", "fifo": [9]}},
    }
    assert study.match(arm, arm, {**arm, "events": [5, 20]}, 2)
    for change in (
        {"prefixes": {2: "other"}},
        {"events": []},
        {"walls": [2]},
        {"snapshots": {"2": {"fifo": [1]}, "10": {"trace": "x", "fifo": []}}},
    ):
        with pytest.raises(ValueError, match="different"):
            study.match(arm, arm, {**arm, **change}, 2)


def test_fork_stops_for_nontriggers_and_releases_only_live(study):
    tape = [(0, 1, 0, 0, 0)] * 16
    forced, _ = study.rt.override(tape, "left", 2)
    calls = []
    donor = {
        "steps": 16,
        "walls": [3],
        "events": [],
        "prefixes": {2: "impact"},
        "snapshots": {"2": {}, "10": {}},
    }

    def trial(actor, proposals, cut):
        calls.append((actor, proposals, cut))
        return donor, proposals + ([(2, 1, 0, 0, 0)] * 6 if actor else [])

    def fork(commands, cut):
        return study.fork(trial, "actor", commands, donor, cut, "left")

    assert fork(tape, None)["status"] == "no_contact"
    assert fork(tape, 8)["status"] == "short_tape"
    assert fork(forced, 2)["status"] == "no_op"
    assert not calls
    assert fork(tape, 2)["first_applied_difference"] == 10
    assert calls == [("actor", forced[:10], 2), (None, forced, 2)]


def test_failures_censoring_and_late_finishes_by_kart(study):
    donors = {
        (141, "home", 0): {"outcome": "finished"},
        (142, "home", 83): {"outcome": "noProgress"},
    }
    rows = []
    for (seed, track, kart), donor in donors.items():
        for window in study.WINDOWS:
            for side in study.rt.SIDES:
                rows.append(
                    {
                        "seed": seed,
                        "track": track,
                        "kart": kart,
                        "donor_outcome": donor["outcome"],
                        "window": window,
                        "side": side,
                        "deadline": 12,
                        "first_applied_difference": 10,
                        "status": "no_contact" if window == "early" else "changed",
                        "live": {
                            "steps": 12 if side == "left" else 13,
                            "outcome": "finished",
                            "events": [],
                        },
                        "fixed": {
                            "steps": 12,
                            "outcome": "noProgress" if side == "left" else study.rt.CUTOFF,
                            "events": [20],
                        },
                    }
                )
    scores = study.summarize(donors, rows)
    group = scores["groups"]["noProgress/83"]
    assert group["slots"] == {"no_contact": 2, "changed": 2}
    assert group["fixed"]["rescues"] == {"noProgress": 1, study.rt.CUTOFF: 1}
    assert group["live"]["zero_finishes"] == 2
    assert group["by_deadline"] == {"live_only": 1, "neither": 1}
    for invalid in (rows[:-1], [*rows, rows[-1]]):
        with pytest.raises(ValueError, match="duplicate"):
            study.summarize(donors, invalid)
