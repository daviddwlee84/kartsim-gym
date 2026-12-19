"""Regression tests for the second, paired teammate-marker permutation."""

from pathlib import Path

import numpy as np
import pytest

from test_partner_placebo import PositionDriver
from test_team_transfer import FakeEnv, fixed, observation


@pytest.fixture
def rotation(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import partner_rotation

    return partner_rotation


@pytest.mark.parametrize(
    ("valid", "source", "target"),
    [([0, 1, 2], 0, 2), ([0, 1, 2], 2, 1), ([0, 2], 2, 0), ([1], 1, 1), ([0, 1], None, None)],
)
def test_reverse_is_inverse_on_live_valid_peers_only(rotation, valid, source, target):
    obs = observation()
    obs["mask"][1] = False
    obs["mask"][1, valid] = True
    obs["teammates"][1] = False
    if source is not None:
        obs["teammates"][1, source] = True
    own = rotation.transfer.context(obs, {"route_m": [0, 30, 10, 5]}, (1, 3), True)
    original = {k: v.copy() for k, v in own.items()}
    rotation.rotate_back(own)
    assert np.flatnonzero(own["teammates"][0]).tolist() == ([] if target is None else [target])
    np.testing.assert_array_equal(own["peers"][0, -2, :7], own["teammates"][0])
    rotation.placebo.permute_focal(own)
    for key, value in original.items():
        np.testing.assert_array_equal(own[key], value)
    own["active"][0] = False
    rotation.rotate_back(own)
    np.testing.assert_array_equal(own["teammates"], original["teammates"])


@pytest.mark.parametrize("expert", [True, False])
def test_reverse_drives_only_focal_seat(rotation, expert):
    env = FakeEnv()
    driver = rotation.ReverseDriver(PositionDriver())
    mate = fixed(3) if expert else None
    rotation.transfer.race(env, driver, fixed(2), mate, (1, 3), masked=False)
    assert env.commands[0][:, 0].tolist() == [2, 0, 2, 3 if expert else 2]
    assert env.commands[1][:, 0].tolist() == [2, 0, 2, 0]


def test_lineage_and_exact_keyed_match(rotation):
    rows = [
        {"partner": p, "seed": s, "rival": r, "team": list(t), "normal": {"contacts": 5}}
        for p, s, r, t in rotation.placebo.PANEL
    ]
    hashes = {"expert": "a"}
    original = {
        "schema": "team-transfer-v1",
        "track": rotation.transfer.TRACK,
        "pin": rotation.KARTSIM_COMMIT,
        "sha256": hashes,
        "rows": rows,
    }
    source = {
        **original,
        "schema": "partner-placebo-v1",
        "reference_sha256": "ref",
        "matched_controls": 24,
        "rows": [
            {**r, "normal": {"contacts": 5, "changes": 1}, "wrong": {}} for r in reversed(rows)
        ],
    }
    assert rotation.controls(source, original, "ref", hashes) == source["rows"][::-1]
    with pytest.raises(ValueError, match="incompatible"):
        rotation.controls(source, original, "other", hashes)
    with pytest.raises(ValueError, match="incompatible"):
        rotation.controls(source, original, "ref", {"expert": "b"})
    source["rows"][0]["normal"]["contacts"] += 1
    with pytest.raises(ValueError, match="control mismatch"):
        rotation.controls(source, original, "ref", hashes)
    source["rows"][0] = source["rows"][1]
    with pytest.raises(ValueError, match="duplicate"):
        rotation.controls(source, original, "ref", hashes)


def test_common_denominator_and_gate(rotation):
    normal = {"points": [16, 12], "dnf": [0, 0], "contacts": 8}
    wrong = {**normal, "points": [14, 14], "contacts": 5}
    row = {"partner": "expert", "normal": normal, "wrong": wrong, "reverse": wrong}
    assert rotation.summarize([row])["gate_passed"]
    for arm in ("wrong", "reverse"):
        assert not rotation.summarize([{**row, arm: normal}])["gate_passed"]
    rows = [row]
    for arm in rotation.ARMS:
        for dnf in ([1, 0], [0, 1]):
            rows.append({**row, arm: {**row[arm], "dnf": dnf}})
    assert not rotation.summarize(rows[:2])["gate_passed"]
    summary = rotation.summarize(rows)
    assert summary["pooled"]["setups"] == 7
    assert summary["pooled"]["reverse"]["dnf"] == [1, 1]
    clean = summary["all_finished"]
    assert clean["setups"] == 1
    assert clean["true_minus"]["reverse"] == {
        "better_equal_worse": [1, 0, 0],
        "delta_points": 2,
        "delta_contacts": 3,
    }
