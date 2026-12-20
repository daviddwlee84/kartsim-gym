"""Budget, exposure accounting and comparison criteria for the rescue-cost pairs."""

from pathlib import Path

import pytest


@pytest.fixture
def score(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import incentive_score

    return incentive_score


def test_sources_and_budget(score):
    from road_diversity import BASE

    assert score.TRACKS == BASE
    assert len(BASE) * score.STEPS * score.SLOTS * score.ROUNDS == 524288
    assert score.ARMS == {"control": 0, "extra": 0.375}


def test_exposures_are_per_worker_and_exclude_warmup(score, tmp_path):
    path = tmp_path / "worker.jsonl"
    path.write_text('{"index":1199,"delta":1}\n{"index":1200,"delta":2}\n')
    assert score.event_counts([path], 32) == {"warmup": 1, "learner": 2}
    assert score.event_counts([], 32) == {"warmup": 0, "learner": 0}
    path.write_text('{"index":1200,"delta":1}\n{"index":1200,"delta":1}\n')
    with pytest.raises(ValueError, match="event"):
        score.event_counts([path], 32)


@pytest.mark.parametrize(
    ("section", "metric", "bad"),
    [
        ("standard", "finishes", 19),
        ("standard", "primary", 0.1),
        ("metrics", "finishes", 15),
        ("metrics", "primary", 0.1),
    ],
)
def test_no_regression_gate(score, section, metric, bad):
    pair = {
        "standard": {
            "parent": {"finishes": 20, "primary": 0.2},
            "candidate": {"finishes": 20, "primary": 0.2},
        },
        "metrics": {
            "parent": {"finishes": 15, "primary": 0.2},
            "candidate": {"finishes": 16, "primary": 0.2},
        },
    }
    assert score.passes(pair)
    pair[section]["candidate"][metric] = bad
    assert not score.passes(pair)


def test_reject_unregistered_or_wrong_weights(score, tmp_path):
    from rescue_incentive import run

    p = tmp_path / "actor.pt"
    p.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="seed"):
        run(p, tmp_path, 2220)
    with pytest.raises(ValueError, match="actor"):
        run(p, tmp_path, 221)


def test_local_smoke_manifest_when_available(score):
    import json

    root = Path("runs/incentive-smoke-r22")
    if not (root / "pair.json").exists():
        pytest.skip("local smoke archive not available")
    tracks = json.loads((root / "plan.json").read_bytes())["tracks"]
    with pytest.raises(ValueError, match="registration"):
        score.audit(root, tracks)
    plan, report, actors = score.audit(root, tracks, smoke=True)
    assert plan["rounds"] == 1 and plan["seed"] == 221
    assert actors["control"] == actors["extra"]
    assert all(a["events"]["learner"] == 0 for a in report["arms"].values())


def test_registration_rejects_seed_reuse_and_changed_charge(score):
    hashes = {t: str(i) for i, t in enumerate(score.TRACKS)}
    plan = {
        "seed": 221,
        "rounds": score.ROUNDS,
        "smoke": False,
        "charges": score.ARMS,
        "tracks": hashes,
        "pin": score.KARTSIM_COMMIT,
        "parent": score.PARENT,
        "gate": score.GATE,
    }
    report = {"arms": {arm: {"extra": cost} for arm, cost in score.ARMS.items()}}
    assert score.validate_registration(plan, report, hashes, expected_seed=221) == (221, 32)
    with pytest.raises(ValueError, match="seed"):
        score.validate_registration(plan, report, hashes, expected_seed=222)
    report["arms"]["extra"]["extra"] = 0
    with pytest.raises(ValueError, match="charge"):
        score.validate_registration(plan, report, hashes)


@pytest.mark.parametrize("commands", [[0], [0, 96], [False, 0], []])
def test_bad_tape_with_matching_digest(score, tmp_path, commands):
    digest = score.freeze(tmp_path / "road-parent.json", {"actions": commands})
    with pytest.raises(ValueError, match="finish tape"):
        score.verify_tape(
            tmp_path, {"track": "road", "model": "parent", "tape_sha256": digest, "decisions": 2}
        )


def test_rescue_transitions_preserve_all_directions(score):
    rows = [
        {"model": "parent", "track": "a", "rescues": 2},
        {"model": "candidate", "track": "a", "rescues": 0},
        {"model": "parent", "track": "b", "rescues": 1},
        {"model": "candidate", "track": "c", "rescues": 1},
        {"model": "parent", "track": "d", "rescues": 0},
        {"model": "candidate", "track": "d", "rescues": 2},
    ]
    table = score.transitions(["a", "b", "c", "d", "e"], rows)
    assert table["assisted"] == {"strict": 1, "assisted": 0, "dnf": 1}
    assert table["dnf"] == {"strict": 0, "assisted": 1, "dnf": 1}
    assert table["strict"] == {"strict": 0, "assisted": 1, "dnf": 0}


def test_export_inventory(score):
    plans = [
        {
            "training": {"seed": seed, "training": "worker", "stock": "server"},
            "source": {"arms": {a: {"files": {"actor.pt": str(seed)}} for a in score.ARMS}},
        }
        for seed in score.SEEDS
    ]
    score.validate_exports(plans)
    with pytest.raises(ValueError, match="seed"):
        score.validate_exports(plans[:-1])
    plans[-1]["training"]["training"] = "other"
    with pytest.raises(ValueError, match="worker"):
        score.validate_exports(plans)
    plans[-1]["training"]["training"] = "worker"
    plans[-1]["source"]["arms"]["extra"]["files"]["actor.pt"] = "221"
    with pytest.raises(ValueError, match="actor reused"):
        score.validate_exports(plans)


@pytest.mark.parametrize(
    "field", ["seed", "pin", "stock", "raw", "normalized", "line", "malformed"]
)
def test_rebuild_binding(score, field):
    plans = [
        {
            "training": {"seed": seed, "training": str(seed), "stock": "stock"},
            "source": {"arms": {a: {"files": {"actor.pt": str(seed)}} for a in score.ARMS}},
        }
        for seed in score.SEEDS
    ]
    workers = {
        str(seed): {"raw": str(seed), "line": 18, "normalized": "f" * 64} for seed in score.SEEDS
    }
    evidence = {"pin": score.KARTSIM_COMMIT, "stock": "stock", "workers": workers}
    with pytest.raises(ValueError, match="mixed training"):
        score.validate_exports(plans)
    score.validate_exports(plans, evidence)
    if field == "seed":
        del workers["221"]
    elif field in ("pin", "stock"):
        evidence[field] = "other"
    elif field == "malformed":
        for proof in workers.values():
            proof["normalized"] = "not-a-digest"
    else:
        workers["221"][field] = {"line": 19, "normalized": "e" * 64, "raw": "222"}[field]
    with pytest.raises(ValueError, match="worker"):
        score.validate_exports(plans, evidence)
