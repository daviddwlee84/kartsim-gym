"""Validate first-impact selection and matched traffic controls."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pack_contact_feedback

    return pack_contact_feedback


def test_only_first_focal_hit_through_decision_400(study):
    frames = [{"impacts": [0, 0]}] + [{"impacts": [1, i >= 400]} for i in range(1, 402)]
    assert study.first_hit(frames, 0) == 1
    assert study.first_hit(frames, 1) == 400
    frames[400]["impacts"][1] = 0
    assert study.first_hit(frames, 1) is None


def test_focal_only_mask_does_not_mutate_traffic(study):
    class Adapter:
        def greedy(self, ego):
            return np.full((1, 5), int(ego["mask"].any()))

    obs = {"mask": np.ones((8, 7), dtype=bool)}
    base = np.zeros((8, 5), dtype=int)
    visible = study.command(obs, base, 4, "visible", Adapter())
    masked = study.command(obs, base, 4, "masked", Adapter())
    assert visible[4].all() and visible.sum() == 5
    assert not masked.any() and not base.any() and obs["mask"].all()


def sample(slot):
    def score(m, h):
        return {"metres": m, "impacts": h, "steps": 96, "retired": [], "rescues": [0] * 8}

    return {
        "slot": slot,
        "status": "complete",
        "on": {"fixed": score(10, 3), "visible": score(12, 3), "masked": score(11, 2)},
        "off": {"fixed": score(14, 0), "visible": score(14, 0), "masked": score(12, 0)},
    }


def test_peer_contrast_subtracts_collision_free_effect(study):
    rows = [sample(i) for i in range(8)]
    assert study.contrast(rows[0]) == {"live_m": 2, "live_hits": 0, "peer_m": -1, "peer_hits": 1}
    report = study.summarize(rows)
    assert report["live"]["pass"] and not report["peer"]["pass"]
    rows[0]["on"]["visible"]["impacts"] += 1
    assert not study.summarize(rows)["live"]["pass"]
    rows[0] = {"status": "miss", "slot": 0}
    assert not study.summarize(rows)["live"]["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[1:])


def test_reject_donor_drift_and_early_retirements(study):
    r = sample(0)
    r["off"]["visible"]["metres"] += 1
    with pytest.raises(ValueError, match="reproduce"):
        study.contrast(r)
    for bad in ({"retired": [1]}, {"rescues": [1] + [0] * 7}, {"steps": 95}):
        r = sample(0)
        r["on"]["fixed"].update(bad)
        with pytest.raises(ValueError, match="ineligible"):
            study.contrast(r)


def test_inconsistent_release_or_changed_traffic(study):
    tape = [[0] * 8 for _ in range(2)]
    ref = {"frames": [{}, {"digest": "reset"}]}
    run = {"tape": tape, "frames": [{}, {"digest": "other"}, {}]}
    with pytest.raises(ValueError, match="history"):
        study.outcome(run, ref, study.actions.decode_many(tape), 0, 1)
    run["frames"][1] = ref["frames"][1]
    run["tape"] = [[0] * 8, [1] * 8]
    with pytest.raises(ValueError, match="traffic"):
        study.outcome(run, ref, study.actions.decode_many(tape), 0, 1)


@pytest.mark.parametrize(
    "hits,expected",
    [([400, 432], None), ([400, 433], 433), ([401], 401), ([1200], 1200), ([1201], None)],
)
def test_mid_race_requires_clear_history(study, hits, expected):
    frames = [{"impacts": [sum(j <= i for j in hits)]} for i in range(1202)]
    assert study.first_hit(frames, 0, True) == expected


def test_mid_race_needs_four_changed_grids(study):
    rows = [sample(i) for i in range(8)]
    for i, row in enumerate(rows):
        row["peer_changed"] = False
        row["on"]["visible"]["changed"] = int(i < 3)
        if i >= 3:
            row["on"]["visible"]["metres"] = row["on"]["fixed"]["metres"]
    assert not study.summarize(rows, True)["live"]["pass"]
    rows[3]["on"]["visible"]["changed"] = 1
    assert study.summarize(rows, True)["live"]["pass"]


@pytest.mark.parametrize("late", [False, True])
def test_archive_if_present(study, late):
    folder = study.RUNS / (
        "pack-contact-feedback-r41" if late else "pack-contact-feedback-r40-retry"
    )
    if not (folder / "summary.json").is_file():
        pytest.skip("requires the local traffic archive")
    report = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(study.checked(folder / "plan.json", report["plan_sha256"]).read_bytes())
    assert (plan["search"], plan["horizon"], plan["grid"]) == (
        1200 if late else 400,
        96,
        study.GRID_PLAN,
    )
    assert report["cpu_s"] < plan["cpu_limit"]
    assert study.summarize(report["rows"], late) == report["summary"]
    archives = {}
    for key, sha in report["archives"].items():
        records = json.loads(study.checked(folder / f"{key}.json", sha).read_bytes())
        archives[key] = {(i, m): (t, d) for i, m, t, d in records}
        assert len(archives[key]) == len(records)
    for i, row in enumerate(report["rows"]):
        donor, _ = archives["off"][i, "donor"]
        search, digest = archives["on"][i, "search"]
        assert search == donor[: row["observed"]] and row["search_sha256"] == digest
        if row["status"] != "complete":
            continue
        assert (401 if late else 1) <= row["cut"] <= plan["search"]
        assert row["at_hit"]["impacts"][i] >= 1
        if late:
            assert row["peer_changed"] == (
                archives["on"][i, "visible"][0] != archives["on"][i, "masked"][0]
            )
        for mode in study.ARMS:
            for key in ("on", "off"):
                tape, digest = archives[key][i, mode]
                score = row[key][mode]
                assert digest == score["digest"] and len(tape) == row["cut"] + 96
                diff = np.array(tape) != np.array(donor[: len(tape)])
                assert not diff[: row["cut"]].any() and not np.delete(diff, i, axis=1).any()
                assert diff.sum() == score["changed"]
                if mode == "fixed" or (key, mode) == ("off", "visible"):
                    assert not diff.any()
