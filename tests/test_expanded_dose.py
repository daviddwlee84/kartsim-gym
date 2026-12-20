"""Verify paired real draws and keep added sources outside the transfer gate."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import expanded_dose

    return expanded_dose


def test_original_prefix_and_both_appendices(study):
    torch = study.torch
    original = torch.arange(240).repeat(1024, 1)
    sizes = [40] * 6
    added = [7, 11, 13, 17]
    r50 = study.expanded_draws(original, 240, added, 281)
    hashes = [study.digest(t) for t in (original, r50)]
    fixed, diverse = study.paired_draws(original, sizes, added, 281, hashes)
    for batch in (fixed, diverse):
        assert batch.shape == (1024, 300)
        assert torch.equal(batch[:, :240], original)
    assert torch.equal(diverse[:, 240:], r50[:, -60:])
    for batch, lengths, width, start in ((fixed, sizes, 10, 0), (diverse, added, 15, 240)):
        for block, n in zip(batch[:, 240:].split(width, dim=1), lengths, strict=True):
            assert block.min() >= start and block.max() < start + n
            start += n
    with pytest.raises(ValueError, match="R50"):
        study.paired_draws(original, sizes, added, 281, [hashes[0], "changed"])
    with pytest.raises(ValueError, match="road order"):
        study.paired_draws(original, [39, 41, 40, 40, 40, 40], added, 281, hashes)


def test_added_gains_do_not_offset_lost_sources(study):
    sources = dict.fromkeys(study.SOURCES)
    added = dict.fromkeys(["new1", "new2", "new3", "new4"])
    tracks = {f"dev{i}": str(i) for i in range(10)}
    groups = {k: {"proxy": k, "fold": i // 2 + 1} for i, k in enumerate(tracks)}
    rows = []
    for model, t in product(study.NAMES, [*sources, *tracks, *added]):
        diverse = model.startswith("diverse-")
        win = t in sources or (diverse and t in added)
        if t == "dev0" and diverse and model != "diverse-283":
            win = True
        if model == "diverse-282" and t == study.SOURCES[0]:
            win = False
        rows.append(
            {
                "model": model,
                "track": t,
                "outcome": "finished" if win else "noProgress",
                "rescues": 0,
                "tape_sha256": "verified" if win else None,
            }
        )
    result = study.results(rows, sources, tracks, groups, added)
    assert result["passed_seeds"] == [281] and not result["pass"]
    assert result["pairs"][282]["source"]["loss"] == [study.SOURCES[0]]
    assert result["pairs"][283]["development"]["gain"] == []
    assert result["added_scores"]["diverse-283"]["standard"] == 4
    with pytest.raises(ValueError, match="missing"):
        study.results(rows[:-1], sources, tracks, groups, added)


def test_training_inventory_if_present(study):
    if not (study.RUNS / "expanded-student-r50/summary.json").exists():
        pytest.skip("needs local R50 panel")
    x, y, draws, old = study.prepare()
    assert old["normalization_rows"] == 30332 and len(x) == len(y) == 30332 + 19871
    for seed, (a, b) in draws.items():
        assert study.digest(a[:, :240].contiguous()) == old["draws"][str(seed)][0]
        assert study.torch.equal(a[:, :240], b[:, :240])
        assert a[:, 240:].max() < 30332 <= b[:, 240:].min()


def test_local_dose_if_present(study):
    from adapt_transfer import verify_rows

    root = study.RUNS / "expanded-dose-r51"
    if not (root / "summary.json").exists():
        pytest.skip("needs local R51 panel")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]))
    exports = json.loads(study.checked(root / "exports.json", result["exports_sha256"]))
    _, _, draws, old = study.prepare()
    assert (plan["reference"], plan["original"], plan["append"]) == (study.REFERENCE, 240, 60)
    assert plan["pin"] == study.KARTSIM_COMMIT and result["cpu_s"] < plan["cpu_limit"]
    for seed, pair in draws.items():
        base = f"w256-{seed}"
        control = study.load(study.transfer.R28 / f"{base}.pt", old["controls"][base])
        for i, arm in enumerate(study.ARMS):
            name = f"{arm}-{seed}"
            assert study.digest(pair[i]) == plan["draws"][str(seed)][i] == exports[name]["draws"]
            study.check_pair(control, study.load(root / f"{name}.pt", exports[name]["sha256"]))
    logs = study.checked(root / study.transfer.LOG, result["counters_sha256"]).splitlines()
    sources, tracks, groups, added = (old[k] for k in ("sources", "development", "groups", "added"))
    assert len(result["rows"]) == 120
    verify_rows(root, result["rows"], logs, study.NAMES, {**sources, **tracks, **added}, {})
    scores = study.results(result["rows"], sources, tracks, groups, added)
    assert json.loads(json.dumps(scores)) == {k: result[k] for k in scores}

    # Independently reconstruct the gate from terminal outcomes, not stored scores.
    passed = []
    for seed in study.SEEDS:
        strict = []
        for arm in study.ARMS:
            name = f"{arm}-{seed}"
            records = [r for r in result["rows"] if r["model"] == name]
            assert len(records) == 20
            finishes = {
                r["track"] for r in records if r["outcome"] == "finished" and not r["rescues"]
            }
            strict.append(finishes)
            assert finishes & set(added) == set(result["added_scores"][name]["strict"])
        a, b = strict
        for key, roads in (("source", sources), ("development", tracks)):
            cell = result["pairs"][str(seed)][key]
            assert set(cell["loss"]) == (a - b) & set(roads)
            assert set(cell["gain"]) == (b - a) & set(roads)
        if not (a - b) & set(sources) and len(b & set(tracks)) > len(a & set(tracks)):
            passed.append(seed)
    assert result["passed_seeds"] == passed
    assert result["pass"] == (len(passed) == len(study.SEEDS))
