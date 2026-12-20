"""Check seat balance, the visibility intervention and synchronized grid results."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pack_mixed_grid

    return pack_mixed_grid


def test_every_driver_occupies_every_slot(study):
    grids = study.schedule()
    assert len(grids) == 8
    for i, grid in enumerate(grids):
        assert grid[i] == study.FOCAL and set(grid) == set(study.ROSTER)
    for column in zip(*grids, strict=True):
        assert len(set(column)) == 8


def test_only_adapter_mask_changes_and_retired_seats_are_neutral(study):
    class Adapter:
        def greedy(self, ego):
            return np.array([[int(ego["mask"].any()), 1, 0, 0, 0]])

    obs = {
        "state": np.arange(8).reshape(-1, 1),
        "active": np.array([True] * 7 + [False]),
        "mask": np.ones((8, 7), dtype=bool),
    }

    def solo(state):
        assert int(state[0, 0]) != 7
        return np.array([[2, 1, 0, 0, 0]])

    grid = study.schedule()[3]
    actors = {n: solo for n in grid if n != study.FOCAL}
    a, b = [study.choose(obs, grid, m, actors, Adapter()) for m in study.MODES]
    assert np.argwhere(a != b).tolist() == [[3, 0]]
    assert a[3, 0] == 1 and b[3, 0] == 0 and obs["mask"].all()
    assert not a[7].any() and not b[7].any()


def sample():
    final = {
        "tick": 2,
        "active": [False] * 8,
        "ms": [16, 16, 32, 32, 32, 32, 32, 32],
        "rescues": [0] * 8,
        "hits": [0] * 8,
        "bursts": [0] * 8,
    }
    return {
        "frames": [{}, final],
        "commands": [[0] * 8],
        "outcomes": ["finished"] * 7 + ["timeout"],
    }


def test_ties_do_not_use_seat_as_a_tiebreaker(study):
    race = sample()
    grid = study.ROSTER
    result = study.classify(race, grid)
    assert [result[n]["rank"] for n in grid] == [1, 1, 3, 3, 3, 3, 3, None]
    assert result[grid[-1]]["finish_ms"] is None
    race["frames"][-1]["active"][2] = True
    with pytest.raises(ValueError, match="incomplete"):
        study.classify(race, grid)


def test_missing_or_unverified_pairs_rejected(study):
    rows = []
    for i, grid in enumerate(study.schedule()):
        for mode in study.MODES:
            rows.append(
                {
                    "drivers": study.classify(sample(), grid),
                    "mode": mode,
                    "rotation": i,
                    "contacts": 1,
                    "verified": True,
                }
            )
    result = study.summarize(rows)
    assert result["rank_results"] == {"tie": 7, "unpaired": 1}
    assert result["pairs"][-1]["delta_ms"] is None
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1])
    rows[1]["verified"] = False
    with pytest.raises(ValueError, match="rotation"):
        study.summarize(rows)
    rows[1]["verified"] = True
    rows[1]["drivers"][study.FOCAL]["slot"] = 1
    with pytest.raises(ValueError, match="rotation"):
        study.summarize(rows)


def test_resume_requires_same_plan_and_contiguous_recordings(study, tmp_path):
    digest = study.freeze(tmp_path / "plan.json", {"reset": 999})
    first = study.freeze(tmp_path / "0-visible.json", sample())
    assert study.recover_prefix(tmp_path, digest) == {"0-visible.json": first}
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        study.recover_prefix(tmp_path, "0" * 64)
    study.freeze(tmp_path / "1-visible.json", sample())
    with pytest.raises(ValueError, match="contiguous"):
        study.recover_prefix(tmp_path, digest)
    study.freeze(tmp_path / "0-masked.json", sample())
    study.freeze(tmp_path / "summary.json", {})
    with pytest.raises(ValueError, match="contiguous"):
        study.recover_prefix(tmp_path, digest)


def test_resume_rechecks_original_actor_before_step(study, monkeypatch):
    class Race:
        def reset(self, seed):
            assert seed == 999
            return {"active": np.ones(8, dtype=bool)}, {}

    monkeypatch.setattr(study, "audit", lambda *_: None)
    monkeypatch.setattr(study, "snapshot", lambda *_: {})
    with pytest.raises(ValueError, match="frozen policy"):
        study.drive(Race(), controller=lambda _: np.ones((8, 5), dtype=int), tape=[[0] * 8])


def test_private_grid_if_present(study):
    original = study.RUNS / "pack-mixed-grid-r38"
    resumed = study.RUNS / "pack-mixed-grid-r38-resumed"
    folder = resumed if resumed.exists() else original
    if not (folder / "summary.json").is_file():
        pytest.skip("requires local R38 shared grids")
    report = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(study.checked(folder / "plan.json", report["plan_sha256"]).read_bytes())
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["track"] == study.TRACK
    assert plan["grids"] == [list(grid) for grid in study.schedule()]
    assert (
        plan["weights"][study.FOCAL] == study.ADAPTER and plan["weights"]["expert"] == study.PARENT
    )
    assert len(set(plan["weights"].values())) == 8
    assert plan["collisions"] and plan["slipstream"] and not plan["catchup"]
    assert (plan["kart"], plan["reset"], plan["modes"]) == (0, 999, list(study.MODES))
    assert 0 < report["cpu_s"] < plan["cpu_limit"] == 480
    assert (
        plan["track_sha256"] == "85f4bccb58587fa3e6d384e8af1f26606d3693a1085cceef00858bdc0d45f994"
    )
    if folder == resumed:
        assert report["recovered"] == study.recover_prefix(original, report["plan_sha256"])
        for name, digest in report["recovered"].items():
            study.checked(folder / name, digest)
    raw = {mode: {n: [] for n in study.ROSTER} for mode in study.MODES}
    for row in report["rows"]:
        assert row["verified"] is True
        path = folder / "{rotation}-{mode}.json".format(**row)
        source = json.loads(study.checked(path, row["tape_sha256"]).read_bytes())
        assert study.classify(source, plan["grids"][row["rotation"]]) == row["drivers"]
        assert source["frames"][-1]["contacts"] == row["contacts"]
        assert len(source["commands"]) == row["decisions"]
        for i, (frame, cmd) in enumerate(
            zip(source["frames"][:-1], source["commands"], strict=True)
        ):
            assert frame["tick"] == 2 * i and len(cmd) == 8
            assert all(a == 0 for a, active in zip(cmd, frame["active"], strict=True) if not active)
            assert all(
                before or not after
                for before, after in zip(
                    frame["active"], source["frames"][i + 1]["active"], strict=True
                )
            )
        final = source["frames"][-1]
        assert final["tick"] in (2 * row["decisions"] - 1, 2 * row["decisions"])
        assert sum(final["hits"]) == 2 * final["contacts"]
        times = sorted(
            ms
            for ms, outcome in zip(final["ms"], source["outcomes"], strict=True)
            if outcome == "finished"
        )
        for slot, name in enumerate(plan["grids"][row["rotation"]]):
            rank = (
                times.index(final["ms"][slot]) + 1
                if source["outcomes"][slot] == "finished"
                else None
            )
            assert row["drivers"][name]["rank"] == rank
            raw[row["mode"]][name].append(
                (rank, final["rescues"][slot], final["hits"][slot], final["bursts"][slot])
            )
    for mode, drivers in raw.items():
        for name, records in drivers.items():
            ranks = [r for r, _, _, _ in records if r is not None]
            assert len(records) == 8
            assert report["totals"][mode]["drivers"][name] == {
                "finished": len(ranks),
                "strict": sum(r is not None and not s for r, s, _, _ in records),
                "wins": ranks.count(1),
                "mean_finish_rank": np.mean(ranks) if ranks else None,
                "rescues": sum(s for _, s, _, _ in records),
                "impacts": sum(h for _, _, h, _ in records),
                "bursts": sum(b for _, _, _, b in records),
            }
    result = study.summarize(report["rows"])
    assert result == {k: report[k] for k in result}
