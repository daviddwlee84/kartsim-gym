import json
from dataclasses import asdict
from pathlib import Path

import pytest

from kartsim_gym.baselines.args import PpoArgs


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import road_updates

    return road_updates


def test_one_factor_only(study, tmp_path):
    base = PpoArgs(lr=1e-4, out=tmp_path / "default")
    arms = study.variants(base)
    for name, changed in [("slow", "lr"), ("quiet", "entropy")]:
        assert {k for k, v in asdict(arms[name]).items() if v != getattr(arms["control"], k)} == {
            changed,
            "out",
        }
    assert len(set(study.EXTRA)) == 11


def test_retention_is_not_net_gain(study):
    win = {"seconds": 123, "outcome": "finished"}
    loss = {"seconds": None, "outcome": "fell"}
    assert study.delta({"a": win, "b": loss}, {"a": loss, "b": win}, ["a", "b"]) == {
        "finished": 1,
        "lost": ["a"],
        "gained": ["b"],
    }
    with pytest.raises(ValueError, match="inconsistent"):
        study.delta({"a": win}, {"a": dict(loss, seconds=1)}, ["a"])


def test_audit_rejects_swapped_weights(study, tmp_path):
    from score_updates import ARMS, audit, file_sha256

    plan = {"training": ["home"]}
    (tmp_path / "plan.json").write_text(json.dumps({**plan, "seed": 91}))
    report = {}
    for name in ARMS:
        folder = tmp_path / name
        folder.mkdir()
        for f in ("last.pt", "actor.pt"):
            (folder / f).write_text(name + f)
        (folder / "summary.json").write_text(json.dumps({"decisions_by_track": {"home": 32768}}))
        report[name] = {
            "sha256": file_sha256(folder / "last.pt"),
            "actor_sha256": file_sha256(folder / "actor.pt"),
            "decisions": 524288,
        }
    (tmp_path / "summary.json").write_text(json.dumps(report))
    assert len(audit(tmp_path, 91, plan)) == 3
    with pytest.raises(ValueError, match="plan mismatch"):
        audit(tmp_path, 92, plan)
    (tmp_path / "slow/actor.pt").write_text("replacement")
    with pytest.raises(ValueError, match="invalid checkpoint"):
        audit(tmp_path, 91, plan)
