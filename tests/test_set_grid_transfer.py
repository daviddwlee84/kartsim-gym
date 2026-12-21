"""Matched grid, counterfactual order and seat-level retention checks."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import set_grid_transfer

    return set_grid_transfer


def observations(n):
    mask = np.tile(np.arange(7) < n - 1, (n, 1))
    peers = np.zeros((n, 7, 8), dtype=np.float32)
    peers[:, : n - 1, 0] = np.arange(1, n)
    return {
        "active": np.ones(n, dtype=bool),
        "mask": mask,
        "peers": peers,
        "state": np.zeros((n, 82), dtype=np.float32),
    }


def test_only_normal_command_drives_and_retirements_are_neutral(study):
    seen = []

    class FirstPeer:
        def greedy(self, ego):
            seen.append((ego["peers"][0, :, 0].tolist(), ego["mask"][0].tolist()))
            return np.array([[int(ego["peers"][0, 0, 0]), 0, 0, 0, 0]])

    actor = study.Focal(FirstPeer(), lambda states: np.ones((len(states), 5), dtype=int), 1)
    obs = observations(3)
    assert actor(obs).tolist() == [[1] * 5, [1, 0, 0, 0, 0], [1] * 5]
    assert seen[0][0] == [1, 2, 0, 0, 0, 0, 0] and seen[1][0] == [2, 1, 0, 0, 0, 0, 0]
    assert seen[2][0] == seen[0][0][::-1] and seen[2][1] == seen[0][1][::-1]
    assert actor.probe == {
        "samples": 1,
        "multiple": 1,
        "padded": 1,
        "valid_changes": 1,
        "all_changes": 1,
    }
    obs["active"][1:] = False
    assert actor(obs).tolist() == [[1] * 5, [0] * 5, [0] * 5] and len(seen) == 3
    assert obs["peers"][1, 0, 0] == 1


def test_three_seat_replay_rejects_retired_commands(study, monkeypatch):
    import pack_mixed_grid

    class Race:
        def reset(self, seed):
            assert seed == 999
            self.step_id = 0
            return observations(3), {"decision_id": 0}

        def step(self, cmd):
            self.step_id += 1
            obs = observations(3)
            obs["active"][:] = [False, self.step_id == 1, self.step_id == 1]
            obs["mask"][:] = False
            obs["peers"][:] = 0
            obs["mask"][obs["active"], 0] = True
            return (
                obs,
                np.zeros(3),
                ~obs["active"],
                np.zeros(3, bool),
                {"decision_id": self.step_id, "outcome": np.array(["finished"] * 3)},
            )

    monkeypatch.setattr(pack_mixed_grid, "snapshot", lambda info, active: active.tolist())
    tape = [[0, 0, 0], [0, 0, 0]]
    result = study.drive(Race(), tape=tape)
    assert result["frames"] == [[True] * 3, [False, True, True], [False] * 3]
    tape[1][0] = 1
    with pytest.raises(ValueError, match="retired input"):
        study.drive(Race(), tape=tape)


def test_tie_dnf_and_assisted_finish(study):
    last: dict = {
        "tick": 2,
        "active": [False] * 3,
        "ms": [32, 32, 0],
        "hits": [1, 1, 0],
        "contacts": 1,
        "rescues": [0, 1, 0],
    }
    record = {
        "frames": [{}, last],
        "commands": [[0] * 3],
        "outcomes": ["finished", "finished", "fell"],
        "packet_sha256": "test",
    }
    assert study.classify(record, 3, 1)["rank"] == 1
    assert study.classify(record, 3, 2)["rank"] is None
    assert study.classify(record, 3, 0)["strict"] == [0]
    last["ms"][0] = 33
    with pytest.raises(ValueError, match="finish time"):
        study.classify(record, 3, 1)
    last["active"][2] = True
    with pytest.raises(ValueError, match="incomplete"):
        study.classify(record, 3, 1)


def panel(study) -> list[dict]:
    return [
        {
            "size": n,
            "slot": i,
            "arm": a,
            "verified": True,
            "rank": 1 if a == "set" else 2,
            "strict": list(range(n)),
            "finished": n,
            "decisions": 10,
            "impacts": 2,
            "contacts": 3,
            "rescues": 0,
            "probe": {
                "samples": 10,
                "multiple": 8,
                "padded": 2,
                "valid_changes": 0,
                "all_changes": 0,
            },
        }
        for n, i, a in study.schedule()
    ]


def test_each_size_requires_rank_and_both_contact_checks(study):
    rows = panel(study)
    assert len(rows) == 32 and study.summarize(rows)["pass"]
    for key in ("contacts", "impacts"):
        rows[1][key] += 1
        assert not study.summarize(rows)["driving"]
        rows[1][key] -= 1
    rows[1]["rank"] = 3
    rows[3]["rank"] = 2
    result = study.summarize(rows)
    assert result["invariant"] and not result["driving"]
    assert result["scores"]["3"]["ties"] == 1
    rows[1]["rank"] = None
    rows[0]["rank"] = None
    assert study.summarize(rows)["scores"]["3"]["ties"] == 2


def test_invariance_and_strict_seat_identity_are_separate(study):
    rows = panel(study)
    rows[1]["probe"]["all_changes"] = 1
    result = study.summarize(rows)
    assert result["driving"] and not result["invariant"] and not result["pass"]
    rows[0]["strict"] = [0, 1]
    rows[1]["strict"] = [0, 2]
    result = study.summarize(rows)
    assert not result["driving"] and result["scores"]["3"]["lost_strict"] == [[0, 1]]
    with pytest.raises(ValueError, match="panel"):
        study.summarize(rows[:-1] + rows[:1])
    rows[0]["verified"] = False
    with pytest.raises(ValueError, match="unverified"):
        study.summarize(rows)


def test_local_pilot(study):
    if not (study.SOURCE / "summary.json").is_file():
        pytest.skip("requires frozen four-seat adapters")
    rival, models, hashes = study.inputs()
    assert len(set(hashes.values())) == 2
    for n in study.SIZES:
        for model in models.values():
            assert not any(p.requires_grad for p in model.parameters())
            assert study.Focal(model, rival, n - 1)(observations(n)).shape == (n, 5)


def test_local_archive(study):
    root = study.RUNS / "set-grid-transfer-r79"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R79 archive")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]).read_bytes())
    assert plan["pilot"] == study.REPORT and plan["parent"] == study.PARENT
    assert plan["pin"] == study.KARTSIM_COMMIT and result["cpu_s"] < plan["cpu_limit"]
    assert plan["adapters"] == study.inputs()[2]
    assert plan["schedule"] == [
        [n, i, a] for n in (3, 5, 8) for i in range(n) for a in ("flat", "set")
    ]
    assert plan["collisions"] and plan["slipstream"] and not plan["catchup"]
    assert plan["track"] == "village_R01" and plan["reset"] == 999 and plan["seed"] == 41
    starts = {}
    rows = result["rows"]
    for r, (n, i, a) in zip(rows, plan["schedule"], strict=True):
        assert r["verified"] and [r["size"], r["slot"], r["arm"]] == [n, i, a]
        record = json.loads(study.checked(root / f"{n}-{i}-{a}.json", r["sha256"]).read_bytes())
        frames = record["frames"]
        last = frames[-1]
        assert not any(last["active"]) and record["packet_sha256"] == r["packet_sha256"]
        assert len(frames) == r["decisions"] + 1 == len(record["commands"]) + 1
        active = [sum(f["active"]) for f in frames[:-1] if f["active"][i]]
        assert r["probe"]["samples"] == len(active)
        assert r["probe"]["multiple"] == sum(k >= 3 for k in active)
        assert r["probe"]["padded"] == sum(k < 8 for k in active)
        finished = {j: last["ms"][j] for j, o in enumerate(record["outcomes"]) if o == "finished"}
        assert r["strict"] == [j for j in finished if last["rescues"][j] == 0]
        assert r["rank"] == (
            sorted(finished.values()).index(finished[i]) + 1 if i in finished else None
        )
        assert frames[0] == starts.setdefault((n, i), frames[0])
        assert sum(last["hits"]) == 2 * last["contacts"]
        assert r["contacts"] == last["contacts"] and r["impacts"] == last["hits"][i]
        assert r["rescues"] == sum(last["rescues"]) and r["ms"] == finished.get(i)
        assert r["finished"] == len(finished)
    for n in (3, 5, 8):
        score = result["scores"][str(n)]
        flat, pooled = [
            [r for r in rows if r["size"] == n and r["arm"] == a] for a in ("flat", "set")
        ]
        diffs = [
            (x["rank"] or n + 1) - (y["rank"] or n + 1) for x, y in zip(flat, pooled, strict=True)
        ]
        assert score["better"] == [i for i, d in enumerate(diffs) if d > 0]
        assert score["worse"] == [i for i, d in enumerate(diffs) if d < 0]
        assert score["ties"] == diffs.count(0)
        assert score["lost_strict"] == [
            [x["slot"], j]
            for x, y in zip(flat, pooled, strict=True)
            for j in x["strict"]
            if j not in y["strict"]
        ]
    assert all(result[k] == v for k, v in study.summarize(rows).items())
