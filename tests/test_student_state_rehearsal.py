"""Test isolated student-state draws and both reference comparisons."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import student_state_rehearsal

    return student_state_rehearsal


def test_each_road_keeps_32_and_uses_eight_own_visits(study):
    bank = {t: (range(100), None) for t in study.SOURCES}
    own = {t: (range(10 + i), None) for i, t in enumerate(study.SOURCES)}
    expected = study.digest(study.indices(bank, own, 281)[0])
    ordinary, visited = study.paired_indices(bank, own, 281, expected)
    assert ordinary.shape == visited.shape == (256, 240)
    offset = 600
    for i, t in enumerate(study.SOURCES):
        start = i * 40
        new = visited[:, start : start + 8]
        assert new.min() >= offset and new.max() < offset + len(own[t][0])
        keep = slice(start + 8, start + 40)
        assert study.torch.equal(visited[:, keep], ordinary[:, keep])
        offset += len(own[t][0])
    assert (ordinary != visited).sum().item() == 12288
    with pytest.raises(ValueError, match="ordinary"):
        study.paired_indices(bank, own, 281, "wrong")
    with pytest.raises(ValueError, match="roads"):
        study.paired_indices(bank, dict(reversed(list(own.items()))), 281, expected)


def test_reference_comparisons_are_not_interchangeable(study):
    source = dict.fromkeys(study.SOURCES)
    tracks = {f"dev{i}": str(i) for i in range(10)}
    groups = {t: {"proxy": t, "fold": i // 2 + 1} for i, t in enumerate(tracks)}
    rows, prior = [], []
    for seed, arm, t in product(study.SEEDS, ("ordinary", "visited", "w256"), [*source, *tracks]):
        success = t in source or int(tracks[t]) < {"ordinary": 1, "visited": 2, "w256": 3}[arm]
        rescue = int(arm == "visited" and seed == 282 and t == study.SOURCES[0])
        (prior if arm == "w256" else rows).append(
            {
                "model": f"{arm}-{seed}",
                "track": t,
                "rescues": rescue,
                "outcome": "finished" if success else "noProgress",
                "tape_sha256": "verified" if success else None,
            }
        )
    result = study.results(rows, prior, source, tracks, groups)
    assert result["passed_seeds"] == [281, 283]
    assert not result["pass"] and not result["vs_parent"]["visited"]["passed_seeds"]
    with pytest.raises(ValueError, match="missing"):
        study.results(rows[:-1], prior, source, tracks, groups)


def test_matched_controls_reject_drift(study):
    rows = [
        {
            "model": f"ordinary-{s}",
            "track": t,
            "outcome": "finished",
            "seconds": 100,
            "steps": 3125,
            "rescues": 0,
        }
        for s, t in product(study.SEEDS, study.SOURCES)
    ]
    old = [{**r, "cut": None, "arm": "ordinary", "decisions": r["steps"]} for r in rows]
    study.check_controls(rows, old)
    with pytest.raises(ValueError, match="incomplete"):
        study.check_controls(rows[:-1], old)
    rows[-1]["rescues"] = 1
    with pytest.raises(ValueError, match="outcome"):
        study.check_controls(rows, old)


def test_collected_visits_if_present(study):
    if not (study.COLLECTION / "summary.json").exists():
        pytest.skip("requires R55 student trajectories")
    bank, own, batches, _, _, _, _, _, _, _ = study.prepare()
    report = study.read(study.COLLECTION / "summary.json", study.LABELS)
    for r in report["rows"]:
        x, y = own[r["seed"]][r["track"]]
        assert x.shape == (r["labels"], 82) and y.shape == (r["labels"], 13)
    sizes = [sum(len(x) for x, _ in own[s].values()) for s in study.SEEDS]
    assert sizes == [27660, 29058, 30119]
    total = sum(len(x) for x, _ in bank.values())
    for seed, size in zip(study.SEEDS, sizes, strict=True):
        a, b = batches[seed]
        assert a.max() < total and b.max() < total + size
        assert (b >= total).sum().item() == 256 * 6 * 8


def test_recorded_models_and_panel(study):
    from adapt_transfer import verify_rows

    root = study.RUNS / "student-state-rehearsal-r55"
    if not (root / "summary.json").exists():
        pytest.skip("requires completed R55 paired evaluation")
    result = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", result["plan_sha256"])
    exports = study.read(root / "exports.json", result["exports_sha256"])
    assert (plan["labels"], plan["ordinary"], plan["pin"]) == (
        study.LABELS,
        study.ORDINARY,
        study.KARTSIM_COMMIT,
    )
    assert result["cpu_s"] < plan["cpu_limit"]
    _, _, batches, sources, tracks, groups, parents, prior, reference, original = study.prepare()
    for seed in study.SEEDS:
        assert [study.digest(x) for x in batches[seed]] == plan["draws"][str(seed)]
        parent = study.load(study.ROOT / f"w256-{seed}.pt", parents[f"w256-{seed}"])
        for arm in study.ARMS:
            name = f"{arm}-{seed}"
            net = study.load(root / f"{name}.pt", exports[name])
            expected = (
                study.load(study.CONTROL / f"{name}.pt", reference[name])
                if arm == "ordinary"
                else parent
            )
            assert all(
                study.torch.equal(t, expected.state_dict()[k])
                for k, t in net.state_dict().items()
                if arm == "ordinary" or not k.startswith("actor.")
            )
    rows = result["rows"]
    assert len(rows) == 96
    logs = (
        study.checked(root / study.transfer.LOG, result["counters_sha256"])
        .read_bytes()
        .splitlines()
    )
    verify_rows(root, rows, logs, study.NAMES, {**sources, **tracks}, {})
    study.check_controls(rows, original)
    reconstructed = study.results(rows, prior, sources, tracks, groups)
    assert json.loads(json.dumps(reconstructed)) == {k: result[k] for k in reconstructed}

    # Derive all three contrasts from terminal records, independently of decision().
    strict = {}
    for row in prior + rows:
        if row["outcome"] == "finished" and row["rescues"] == 0:
            strict.setdefault(row["model"], set()).add(row["track"])
    for control, candidate, report in (
        ("ordinary", "visited", result),
        ("w256", "ordinary", result["vs_parent"]["ordinary"]),
        ("w256", "visited", result["vs_parent"]["visited"]),
    ):
        passed = []
        for seed in study.SEEDS:
            a = strict.get(f"{control}-{seed}", set())
            b = strict.get(f"{candidate}-{seed}", set())
            for key, panel in (("source", sources), ("development", tracks)):
                cell = report["pairs"][str(seed)][key]
                assert set(cell["gain"]) == (b - a) & panel.keys()
                assert set(cell["loss"]) == (a - b) & panel.keys()
            if not (a - b) & sources.keys() and len(b & tracks.keys()) > len(a & tracks.keys()):
                passed.append(seed)
        assert report["passed_seeds"] == passed
        assert report["pass"] == (len(passed) == len(study.SEEDS))
