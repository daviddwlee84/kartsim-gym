"""Keep kart identity, road exposure, and the paired transfer rule separate."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import kart_diversity_score

    return kart_diversity_score


def test_grid(study):
    assert len(set(study.PANEL)) == 15
    assert not set(study.PANEL).intersection(study.TRACKS)
    assert not set(study.HELD).intersection(study.ARMS["mixed"])
    assert study.ROUNDS * study.STEPS * study.WORKERS * study.SLOTS == 524288


@pytest.fixture
def fleet(study):
    return [
        [
            {"track": t + "-track.1s", "seed": 24100000 + i, "requested": k, "actual": k}
            for _ in range(study.SLOTS)
        ]
        for i, (k, t) in enumerate(product((0, 354), study.TRACKS))
    ]


def test_fleet_requires_actual_karts(study, fleet):
    assert study.verify_workers(fleet, "mixed", 241) == {0: 8, 354: 8}
    for bad in (fleet[:-1], [*fleet[:-1], fleet[0]], [fleet[0][:-1], *fleet[1:]]):
        with pytest.raises(ValueError):
            study.verify_workers(bad, "mixed", 241)
    for row in fleet[-1]:
        row["actual"] = 0
    with pytest.raises(ValueError, match="wrong worker"):
        study.verify_workers(fleet, "mixed", 241)


@pytest.fixture
def grid(study):
    return [
        {
            "kart": k,
            "track": t,
            "arm": a,
            "outcome": "finished",
            "tape_sha256": "verified",
            "rescues": int(k == 83 and a == "practice" and t == study.PANEL[0]),
        }
        for k, a, t in product(study.KARTS, study.ARMS, study.PANEL)
    ]


def test_pooled_gain_cannot_hide_loss_on_other_kart(study, grid):
    assert study.summarize(grid)["pass"]
    for r in grid:
        if r["arm"] == "practice" and r["kart"] == 83:
            r["rescues"] = 1
        if r["arm"] == "mixed" and r["kart"] == 1398 and r["track"] == study.PANEL[0]:
            r["rescues"] = 1
    assert not study.summarize(grid)["pass"]


def test_practice_standard_retention_is_required(study, grid):
    for r in grid:
        if r["kart"] == 0 and r["track"] == study.PANEL[0]:
            if r["arm"] == "mixed":
                r.update(outcome="stuck", tape_sha256=None)
            else:
                r["rescues"] = 1
    assert not study.summarize(grid)["pass"]


def test_no_gain_or_missing_grid(study, grid):
    for r in grid:
        r["rescues"] = 0
    assert not study.summarize(grid)["pass"]
    for bad in (grid[:-1], [*grid, grid[0]]):
        with pytest.raises(ValueError, match="grid"):
            study.summarize(bad)
    grid[0]["tape_sha256"] = None
    with pytest.raises(ValueError, match="tape"):
        study.summarize(grid)


def test_local_registration(study):
    root = Path("runs/kart-smoke-registered-r24")
    if not (root / "pair.json").is_file():
        pytest.skip("requires the optional local paired smoke")
    roads, groups, _, hashes = study.panel(
        study.RUNS / "fold-screen-a", study.RUNS / "fold-drive-a"
    )
    assert study.directions(groups) == list(study.PANEL)
    profiles = study.profile_hashes(roads, (*study.ARMS["mixed"], *study.HELD))
    with pytest.raises(ValueError, match="registration"):
        study.audit(root, hashes, profiles)
    plan, pair, actors = study.audit(root, hashes, profiles, smoke=True)
    assert plan["rounds"] == 1 and pair["arms"]["mixed"]["workers"] == {"0": 8, "354": 8}
    assert actors["mixed"] != actors["practice"]


@pytest.mark.parametrize(
    "field", ["smoke", "rounds", "held", "profiles", "tracks", "fleet", "panel"]
)
def test_registration_drift(study, field):
    hashes = {t: str(i) for i, t in enumerate(study.TRACKS)}
    profiles = {str(k): str(k) for k in (0, 354, 83, 1398)}
    plan = {
        "seed": 241,
        "smoke": False,
        "rounds": study.ROUNDS,
        "pin": study.KARTSIM_COMMIT,
        "parent": study.PARENT,
        "gate": study.GATE,
        "tracks": hashes.copy(),
        "panel": list(study.PANEL),
        "profiles": {str(k): profiles[str(k)] for k in (0, 354)},
        "arms": {a: list(ks) for a, ks in study.ARMS.items()},
        "held": list(study.HELD),
        "observer": study.file_sha256(study.ROOT / "src/kartsim_gym/_js/kartsim-gym-kart-check.ts"),
    }
    pair = {"arms": {"practice": {"workers": {"0": 16}}, "mixed": {"workers": {"0": 8, "354": 8}}}}
    assert study.validate_registration(plan, pair, hashes, profiles) == 241
    if field == "fleet":
        pair["arms"]["mixed"]["workers"] = {"0": 8, "83": 8}
    else:
        plan[field] = {
            "smoke": True,
            "rounds": 1,
            "held": [354, 1398],
            "profiles": {"0": "0", "354": "83"},
            "tracks": {},
            "panel": list(reversed(study.PANEL)),
        }[field]
    with pytest.raises(ValueError):
        study.validate_registration(plan, pair, hashes, profiles)


def test_normalization_changes_only_the_entry_comment(study):
    from kart_diversity import worker_hash

    a = worker_hash(b"// a.ts\nconst k = 0;\n", "a.ts")
    assert worker_hash(b"// b.ts\nconst k = 0;\n", "b.ts") == a
    assert worker_hash(b"// b.ts\nconst k = 1;\n", "b.ts") != a
    with pytest.raises(ValueError, match="unique"):
        worker_hash(b"// a.ts\n// a.ts\n", "a.ts")


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("track", "another"),
        ("seconds", 1.5),
        ("repeat", 1),
        ("outcome", "stuck"),
        ("actions", [1, 96]),
        ("actions", [1, True]),
        ("actions", [1]),
        ("kart", 1398),
    ],
)
def test_finish_metadata(study, tmp_path, key, bad):
    from dataclasses import asdict

    config = study.EnvConfig(kart=83)
    payload = {
        "format": "kartsim-gym-actions-v1",
        "track": "road",
        "config": asdict(config),
        "repeat": config.repeat,
        "outcome": "finished",
        "seconds": 1.0,
        "actions": [0, 95],
    }
    path = tmp_path / "83-mixed-road.json"
    row = {
        "track": "road",
        "arm": "mixed",
        "kart": 83,
        "seconds": 1.0,
        "steps": 2,
        "tape_sha256": study.freeze(path, payload),
    }
    study.verify_finish(tmp_path, row)
    if key == "kart":
        payload["config"][key] = bad
    else:
        payload[key] = bad
    import json

    path.write_text(json.dumps(payload))
    row["tape_sha256"] = study.file_sha256(path)
    with pytest.raises(ValueError, match="wrong tape"):
        study.verify_finish(tmp_path, row)


@pytest.mark.parametrize("fault", [None, "actor", "counter", "worker", "seed", "missing"])
def test_aggregate_contract(study, tmp_path, grid, fault):
    import json

    profiles = {str(k): str(k) for k in (*study.ARMS["mixed"], *study.HELD)}
    hashes = {t: str(i) for i, t in enumerate(study.TRACKS)}
    tracks = {t: str(i) for i, t in enumerate(study.PANEL)}
    for row in grid:
        row.update(outcome="stuck", steps=2, rescues=0)
    for seed in study.SEEDS:
        folder = tmp_path / f"seed-{seed}"
        logs = folder / "workspace/webclone/KartSim-src/client/counts.jsonl"
        logs.parent.mkdir(parents=True)
        training = {
            "seed": seed,
            "smoke": False,
            "rounds": study.ROUNDS,
            "pin": study.KARTSIM_COMMIT,
            "parent": study.PARENT,
            "gate": study.GATE,
            "tracks": hashes,
            "panel": list(study.PANEL),
            "profiles": {str(k): profiles[str(k)] for k in study.ARMS["mixed"]},
            "arms": {a: list(ks) for a, ks in study.ARMS.items()},
            "held": list(study.HELD),
            "observer": study.file_sha256(
                study.ROOT / "src/kartsim_gym/_js/kartsim-gym-kart-check.ts"
            ),
            "normalized_worker": "fixed",
            "stock": "stock",
        }
        arms = {
            a: {
                "workers": {str(k): ks.count(k) * 8 for k in set(ks)},
                "files": {"actor.pt": f"{seed}-{a}"},
            }
            for a, ks in study.ARMS.items()
        }
        records = [
            {"kart": r["kart"], "start": 0, "end": 0, "events": [], "steps": 2, "ticks": 4}
            for r in grid
        ]
        if seed == study.SEEDS[-1]:
            if fault == "actor":
                arms["mixed"]["files"]["actor.pt"] = f"{study.SEEDS[0]}-mixed"
            if fault == "counter":
                records[-1].update(end=1, events=[1])
            if fault == "worker":
                training["normalized_worker"] = "different"
            if fault == "seed":
                training["seed"] = study.SEEDS[0]
            if fault == "missing":
                records.pop()
        logs.write_text("".join(json.dumps(r) + "\n" for r in records))
        digest = study.freeze(
            folder / "plan.json",
            {
                "training": training,
                "pair": {"arms": arms},
                "profiles": profiles,
                "tracks": tracks,
                "eval_seed": 999,
                "gate": study.GATE,
            },
        )
        study.freeze(
            folder / "summary.json",
            {"seed": seed, "plan_sha256": digest, "rows": grid, **study.summarize(grid)},
        )
    out = tmp_path / "result"
    if fault is None:
        study.combine(tmp_path, out, tracks, profiles, hashes)
        data = json.loads((out / "summary.json").read_bytes())
        assert not data["pass"] and len(data["pairs"]) == 3
    else:
        with pytest.raises(ValueError):
            study.combine(tmp_path, out, tracks, profiles, hashes)
        assert not (out / "summary.json").exists()


def test_baseline_is_separate(study, grid, tmp_path):
    rows = [{**row, "arm": "baseline"} for row in grid if row["arm"] == "practice"]
    result = study.baseline_counts(rows)
    assert set(result) == {"baseline"}
    assert result["baseline"][83] == {"standard": 15, "strict": 14, "rescues": 1}
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows)
    with pytest.raises(ValueError, match="baseline"):
        study.run(tmp_path, tmp_path, baseline=True, aggregate=True)
    with pytest.raises(ValueError, match="incomplete baseline"):
        study.baseline_counts(rows[:-1])
    rows[0]["rescues"] = None
    with pytest.raises(ValueError, match="unverified baseline"):
        study.baseline_counts(rows)


def test_equal_counts_can_hide_replaced_roads(study, grid):
    before = [{**r, "arm": "baseline"} for r in grid if r["arm"] == "practice"]
    for r in grid:
        if r["arm"] == "mixed" and r["kart"] == 83 and r["track"] == study.PANEL[1]:
            r["rescues"] = 1
    gate = study.summarize(grid)
    changes = study.parent_changes(before, grid)
    assert changes[83]["mixed"]["lost"] == [study.PANEL[1]]
    assert changes[83]["mixed"]["gained"] == [study.PANEL[0]]
    assert len(changes[83]["mixed"]["retained"]) == 13
    assert study.summarize(grid) == gate and not gate["pass"]
    with pytest.raises(ValueError, match="baseline"):
        study.parent_changes(before[:-1], grid)
