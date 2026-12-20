"""Reject mismatched ancestry, training sources, worker settings and budgets."""

from pathlib import Path

import pytest


@pytest.fixture
def lineage(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import scratch_lineage as study

    roads = list(study.BASE)
    plan = {
        "parent": None,
        "seeds": {"eight": 143},
        "hashes": {t: str(i) for i, t in enumerate(roads)},
    }
    args = {
        "init": None,
        "seed": 143,
        "track": roads[0],
        "extra_tracks": roads[1:],
        "kart": None,
        "extra_karts": [],
        "num_workers": 8,
        "envs_per_worker": 20,
    }
    totals = {
        "decisions": study.DECISIONS,
        "decisions_by_track": dict.fromkeys(roads, study.DECISIONS // 8),
    }
    envs = []
    for mode in ["train", "eval"] * 2:
        workers = [
            {"track": t, "engine": "native", "argv": ["0"] * 14, "seed": 999}
            for t in (roads if mode == "train" else roads[:1])
        ]
        envs.append(
            {
                "mode": mode,
                "track": roads[0],
                "engine_fallback": False,
                "engines": ["native"],
                "config": {"kart": 0},
                "processes": workers,
            }
        )
    record = {
        "command": {"args": args},
        "seeds": {"numpy": 143, "torch": 143},
        "envs": envs,
        "kartsim": {
            "pinned_commit": study.KARTSIM_COMMIT,
            "checkout_commit": study.KARTSIM_COMMIT,
            "checkout_dirty": False,
        },
        "training_tracks": [{"id": t, "track_1s_sha256": plan["hashes"][t]} for t in roads],
        "results": totals.copy(),
        "totals": {"decisions": study.DECISIONS + 24000},
        "transfer_controls": {"warmup_per_env": 150},
    }
    return study, record, plan, totals


def test_extra_parent_rejected(lineage):
    study, record, plan, totals = lineage
    assert study.validate(record, plan, totals) == 24000
    record["command"]["args"]["init"] = "other"
    with pytest.raises(ValueError, match="origin"):
        study.validate(record, plan, totals)


def test_source_hash_and_worker_kart(lineage):
    study, record, plan, totals = lineage
    record["envs"][2]["processes"][1]["argv"][13] = "83"
    with pytest.raises(ValueError, match="worker"):
        study.validate(record, plan, totals)
    record["training_tracks"][1]["track_1s_sha256"] = "invalid"
    with pytest.raises(ValueError, match="source"):
        study.validate(record, plan, totals)


def test_warmup_not_learner_decisions(lineage):
    study, record, plan, totals = lineage
    record["totals"]["decisions"] = study.DECISIONS
    with pytest.raises(ValueError, match="budget"):
        study.validate(record, plan, totals)
