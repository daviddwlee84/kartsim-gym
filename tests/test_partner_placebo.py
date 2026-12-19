"""Count-preserving control tests without a JS workspace or checkpoints."""

from pathlib import Path

import numpy as np
import pytest

from test_team_transfer import FakeEnv, FlagDriver, fixed, observation


@pytest.fixture
def placebo(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import partner_placebo

    return partner_placebo


@pytest.mark.parametrize(
    ("valid", "source", "target"),
    [([0, 1, 2], 1, 2), ([0, 1, 2], 2, 0), ([0, 2], 0, 2), ([0], 0, 0), ([0, 1], None, None)],
)
def test_only_valid_focal_marker_moves(placebo, valid, source, target):
    obs = observation()
    obs["mask"][1] = False
    obs["mask"][1, valid] = True
    obs["teammates"][1] = False
    if source is not None:
        obs["teammates"][1, source] = True
    own = placebo.transfer.context(obs, {"route_m": [0, 35, 20, 5]}, (1, 3), True)
    expected = {k: v.copy() for k, v in own.items()}
    if source != target:
        expected["teammates"][0, [source, target]] = [False, True]
        expected["peers"][0, -2, [source, target]] = [0, 1]
    assert placebo.permute_focal(own) is (source != target)
    for key, value in expected.items():
        np.testing.assert_array_equal(own[key], value)
    if source is not None:
        assert obs["teammates"][1, source]
    own["active"][0] = False
    assert not placebo.permute_focal(own)


class PositionDriver:
    def greedy(self, own):
        picks = np.zeros((2, 5), dtype=int)
        picks[:, 0] = own["peers"][:, -2].argmax(axis=1)
        return picks


@pytest.mark.parametrize("expert", [True, False])
@pytest.mark.parametrize(("driver", "changes"), [(FlagDriver(), 0), (PositionDriver(), 1)])
def test_replay_matches_mask_probe_but_counts_identity_only(placebo, expert, driver, changes):
    env = FakeEnv()
    args = env, driver, fixed(2), fixed(3) if expert else None, (1, 3)
    expected = placebo.transfer.race(*args, masked=False)
    assert expected["changes"] == 1
    normal, wrong = placebo.pair(*args, expected)
    assert (normal["changes"], normal["exposures"]) == (changes, 1)
    assert "changes" not in wrong
    mate = 3 if expert else 1 + changes
    assert env.commands[0][:, 0].tolist() == [2, 1 + changes, 2, mate]
    assert env.commands[1][:, 0].tolist() == [2, 0, 2, 0]
    with pytest.raises(ValueError, match="control mismatch"):
        placebo.pair(*args, {**expected, "contacts": 8})


def test_reference_requires_exact_panel_and_hashes(placebo):
    rows = [
        {"partner": p, "seed": s, "rival": r, "team": list(t), "normal": {}}
        for p, s, r, t in reversed(placebo.PANEL)
    ]
    ref = {
        "pin": placebo.KARTSIM_COMMIT,
        "track": "village_R01",
        "schema": "team-transfer-v1",
        "sha256": {"expert": "a"},
        "rows": rows,
    }
    assert len(placebo.controls(ref, ref["sha256"])) == 24
    with pytest.raises(ValueError, match="incompatible"):
        placebo.controls(ref, {"expert": "b"})
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="duplicate"):
        placebo.controls(ref, ref["sha256"])


def test_exclude_whole_pair_for_either_side_in_either_arm(placebo):
    normal = {"points": [12, 16], "contacts": 5, "dnf": [0, 0], "changes": 1, "exposures": 3}
    wrong = {"points": [14, 14], "contacts": 2, "dnf": [0, 0]}
    clean = {"normal": normal, "wrong": wrong}
    rows = [clean]
    for arm in clean:
        for dnf in ([1, 0], [0, 1]):
            rows.append({**clean, arm: {**clean[arm], "dnf": dnf}})
    summary = placebo.summarize(rows)
    assert summary["all"]["pairs"] == 5
    assert summary["all"]["wrong"]["dnf"] == [1, 1]
    kept = summary["all_finished"]
    assert kept["pairs"] == 1
    assert (kept["delta_points"], kept["delta_contacts"]) == (-2, 3)
    assert (kept["changes"], kept["exposures"]) == (1, 3)
