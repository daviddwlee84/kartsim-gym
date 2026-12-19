"""Check the fixed inference rule and paired reporting without local checkpoints."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def roads(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import road_vote

    return road_vote


def test_vote(roads):
    # First head: 3-3-1, parent outside tie. Second: 3-3-1, parent wins tie.
    ballots = np.array(
        [
            [0, 2, 0, 1, 0],
            [3, 2, 1, 0, 0],
            [3, 2, 1, 0, 0],
            [3, 1, 1, 0, 0],
            [1, 1, 1, 0, 1],
            [1, 1, 0, 1, 1],
            [1, 0, 0, 1, 1],
        ]
    )
    observation = object()

    def policy(row):
        def predict(obs):
            assert obs is observation
            return row[None, :]

        return predict

    drivers = {str(i): policy(row) for i, row in enumerate(ballots[1:])}
    drivers["parent"] = policy(ballots[0])
    voter = roads.RoadVote(drivers)
    np.testing.assert_array_equal(voter(observation), [[1, 2, 1, 0, 0]])
    assert voter.decisions == voter.changed == voter.synthetic == 1
    with pytest.raises(ValueError, match="seven"):
        roads.vote(ballots[:-1])


def test_exact_control_includes_dnf_and_tape_digest(roads):
    rows = [{"model": "parent", "track": i, "progress_m": 3.0} for i in range(11)]
    rows[0]["verified_actions_sha256"] = "known"
    reference = [*rows, {"model": "default-61"}]
    roads.check_parent(rows, reference)
    for i, change in [(0, {"verified_actions_sha256": "new"}), (2, {"progress_m": 3.001})]:
        altered = rows.copy()
        altered[i] = {**rows[i], **change}
        with pytest.raises(ValueError, match="differs"):
            roads.check_parent(altered, reference)


def test_gains_and_losses_do_not_cancel(roads):
    models = ["parent", "vote"]
    tracks = ["a", "b"]
    rows = [
        {
            "model": model,
            "track": track,
            "status": "evaluated",
            "outcome": "finished" if i == j else "stuck",
            "verified_actions_sha256": "digest" if i == j else None,
        }
        for i, model in enumerate(models)
        for j, track in enumerate(tracks)
    ]
    result = roads.compare(rows, tracks, models)
    assert result["vote"] == {"finishes": 1, "gains": 1, "losses": 1}
    for invalid in [rows[:-1], [*rows, rows[0]]]:
        with pytest.raises(ValueError, match="incomplete"):
            roads.compare(invalid, tracks, models)
    rows[0].pop("verified_actions_sha256")
    with pytest.raises(ValueError, match="unverified"):
        roads.compare(rows, tracks, models)


def test_archived_controls_exclude_mixtures_and_reject_drift(roads):
    screen = {"hashes": {"home": "road"}}
    hashes = {"parent": "p", "default-61": "d"}
    archive = {
        "schema": "retention-probe-v1",
        "pin": roads.KARTSIM_COMMIT,
        "engine": "js",
        "seed": roads.evaluate.EVAL_SEED,
        "parent": "p",
        **screen,
        "control_mismatches": [{"track": "unrelated"}],
        "rows": [
            {
                "track": "home",
                "arm": "default",
                "seed": 61,
                "child": "d",
                "parent_finish": 110,
                "child_finish": None,
                "mixed_finish": 95,
            }
        ],
    }
    assert roads.retention_times(archive, ["home"], hashes, screen) == {
        "home": {"parent": 110, "default-61": None}
    }
    with pytest.raises(ValueError, match="inconsistent"):
        roads.retention_times(archive, ["home"], {**hashes, "default-61": "x"}, screen)
    archive["control_mismatches"].append({"track": "home"})
    with pytest.raises(ValueError, match="incompatible"):
        roads.retention_times(archive, ["home"], hashes, screen)
