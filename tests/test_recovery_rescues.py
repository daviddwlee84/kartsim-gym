"""R21 must not infer assistance or turn repeated slots into extra donors."""

from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery_rescues

    return recovery_rescues


RACE = {
    "steps": 4,
    "trace": "full",
    "outcome": "finished",
    "finish_s": 0.112,
    "snapshots": {"1": {"trace": "prefix"}},
}
LOG = {"steps": 4, "kart": 83, "start": 2, "end": 4, "ticks": 7, "events": [0, 6]}


@pytest.mark.parametrize(
    "change",
    [{"trace": "wrong"}, {"snapshots": {}}, {"outcome": "fell"}, {"finish_s": 0.128}],
)
def test_exact_history_required(audit, change):
    with pytest.raises(ValueError, match="R17"):
        audit.check_replay({**RACE, **change}, RACE, LOG, 83)


@pytest.mark.parametrize(
    "change",
    [{"kart": 0}, {"ticks": 6}, {"steps": 3}, {"events": [0, 0]}, {"events": [1, 7]}, {"end": 3}],
)
def test_direct_counter_and_kart(audit, change):
    assert audit.check_replay(RACE, RACE, LOG, 83) == [0, 6]
    with pytest.raises(ValueError, match="counter"):
        audit.check_replay(RACE, RACE, {**LOG, **change}, 83)


def test_zero_based_ticks_and_prefix(audit):
    assert audit.phases([479, 480, 495, 496], [479, 513], 240) == {
        "before": 1,
        "during": 2,
        "after": 1,
    }
    with pytest.raises(ValueError, match="pre-override"):
        audit.phases([479], [478], 240)


def test_split_by_unique_donor_and_keep_unmeasured_slots(audit):
    donors = {}
    changed = []
    rows = []
    for seed, outcome in ((141, "finished"), (142, "noProgress")):
        key = {"seed": seed, "track": "village_R01", "kart": 83}
        donors[seed, "village_R01", 83] = {"outcome": outcome}
        base = {**key, "donor_outcome": outcome, "events": []}
        rows.append({**base, "side": None, "offset": None})
        for offset in (240, 400):
            slot = {**key, "side": "left", "offset": offset}
            live = "finished" if offset == 240 else outcome
            changed.append({**slot, "donor": {"outcome": outcome}, "live": {"outcome": live}})
            if live == "finished":
                events = [850] if seed == 142 else []
                phases = audit.phases(events, [], offset)
                rows.append({**base, **slot, **phases, "events": events, "timely": True})
    groups = audit.summarize(donors, changed, rows)
    assert groups["finished"]["donors"] == groups["dnf"]["donors"] == 1
    assert groups["finished"]["live_zero"] == 2
    assert groups["dnf"]["live_zero"] == 0
    assert groups["dnf"]["live_rescues"] == groups["dnf"]["live_dnf_not_measured"] == 1
    for invalid in (rows[:-1], [*rows, rows[-1]]):
        with pytest.raises(ValueError, match="duplicate"):
            audit.summarize(donors, changed, invalid)
