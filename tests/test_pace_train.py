import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pace_train

    return pace_train


def test_tensor_only_wrapper(study, tmp_path):
    src, dest = tmp_path / "flat.pt", tmp_path / "wrapped.pt"
    data = study.Policy().state_dict()
    study.torch.save(data, src)
    with pytest.raises(ValueError, match="source"):
        study.wrap(src, "wrong", dest)
    assert not dest.exists()
    assert study.wrap(src, study.file_sha256(src), dest) == study.file_sha256(dest)
    result = study.torch.load(dest, weights_only=True, map_location="cpu")
    assert result.keys() == {"policy"}
    assert all(study.torch.equal(t, result["policy"][k]) for k, t in data.items())


def test_pairing(study, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(study, "wrap", lambda path, h, d: h)

    def train(left, out, **kw):
        calls.append((kw["seed"], kw["blind"]))
        assert kw["rollout"] * kw["rounds"] == 16384 and kw["racers"] == 2
        assert len(kw["opponents"]) == 1
        return {
            "parent_sha256": study.BASE,
            "opponents_sha256": [study.TRAINER],
            "active_decisions": 16384,
            "updates": 512,
            "reward_scale": 1.0,
            "last_sha256": out.name,
        }

    monkeypatch.setattr(study, "train", train)
    study.run(tmp_path, tmp_path, tmp_path / "run")
    assert sorted(calls) == [(s, b) for s in study.SEEDS for b in (False, True)]
    assert len(json.loads((tmp_path / "run/summary.json").read_text())) == 6


def test_observation_intersection(study):
    from itertools import product

    from pace_score import MODES, summarize

    behavior = {
        "pass": {"clean_success": 1, "clean": 1},
        "retain": {"clean_success": 0, "clean": 0},
        "following": 0,
        "behind": 10,
    }
    rows = [
        {
            "arm": a,
            "slot": slot,
            "rival": "r",
            "seed": 1,
            "ms": {"driver": 1, "rival": 2},
            "winner": "driver",
            "contacts": 4,
            "draft_bursts": 0,
            "behavior": behavior,
        }
        for a, slot in product(MODES, (0, 1))
    ]
    rows[0]["ms"]["rival"] = None
    scores = summarize(rows, (1,), ("r",))
    assert scores["blind"]["wins"] == 1 and scores["visible"]["wins"] == 2
    assert all(
        r["common"] == 1 and r["contacts"] == 8 and r["pass"] == [1, 1] for r in scores.values()
    )
    with pytest.raises(ValueError, match="missing"):
        summarize(rows[:-1], (1,), ("r",))


def test_prefix_cap_and_interrupted_windows(study, monkeypatch):
    from types import SimpleNamespace

    import racecraft_probe
    from pace_score import closing_sources

    events = [{"start": i * 112, "status": "interrupted"} for i in range(5)]
    monkeypatch.setattr(racecraft_probe, "encounters", lambda frames, side: events)
    assert closing_sources(SimpleNamespace(frames=[])) == ([0, 112, 224], 2)
