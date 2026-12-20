"""Verify fixed draws, frozen normalization and separate source/transfer scores."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import expanded_student

    return expanded_student


def test_balanced_replacement_keeps_original_samples(study):
    torch = study.torch
    original = torch.arange(240).repeat(1024, 1)
    sizes = [4, 7, 9, 15]
    revised = study.expanded_draws(original, 240, sizes, 281)
    assert torch.equal(revised, study.expanded_draws(original, 240, sizes, 281))
    assert torch.equal(
        revised[:, :180].reshape(1024, 6, 30), original.reshape(1024, 6, 40)[:, :, :30]
    )
    assert revised.shape == original.shape
    start = 240
    for j, n in enumerate(sizes):
        draw = revised[:, 180 + 15 * j : 195 + 15 * j]
        assert draw.min() >= start and draw.max() < start + n
        start += n
    for bad in ([], [4, 7, 9], [4, 7, 9, 0]):
        with pytest.raises(ValueError, match="draw"):
            study.expanded_draws(original, 240, bad, 281)


def test_new_rows_do_not_change_normalization(study, tmp_path):
    torch = study.torch
    x = torch.randn(14, 82)
    y = torch.randn(14, 13)
    idx = torch.arange(10).reshape(2, 5)
    paths = [tmp_path / "base.pt", tmp_path / "same.pt"]
    study.fit(x[:10], y[:10], idx, 281, 16, paths[0])
    study.fit(x, y, idx, 281, 16, paths[1], normalization=x[:10])
    a, b = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_added_wins_are_not_transfer_wins(study):
    source = dict.fromkeys(study.SOURCES)
    tracks = {f"dev{i}": str(i) for i in range(10)}
    groups = {t: {"fold": i // 2 + 1, "proxy": t} for i, t in enumerate(tracks)}
    added = {"extra": None}

    def row(name, t, win):
        return {
            "model": name,
            "track": t,
            "rescues": 0,
            "outcome": "finished" if win else "fell",
            "tape_sha256": "tape" if win else None,
        }

    original = [row(f"w256-{s}", t, False) for s, t in product(study.SEEDS, [*source, *tracks])]
    new = [
        row(name, t, t in added) for name, t in product(study.STUDENTS, [*source, *tracks, *added])
    ]
    new.extend(row(name, "extra", False) for name in study.CONTROLS)
    result = study.results(original, new, source, tracks, groups, added)
    assert not result["passed_seeds"] and result["added_scores"]["expanded-281"]["strict"] == [
        "extra"
    ]
    with pytest.raises(ValueError, match="paired panel"):
        study.results(original, new, source, tracks, groups, {"dev0": None})


def test_extra_bank_if_present(study):
    root = study.RUNS / "expanded-teachers-r50"
    if not (root / "summary.json").exists():
        pytest.skip("requires the private teacher bank")
    _, panel = study.transfer.archive(study.transfer.R29, study.transfer.ARCHIVE)
    bank, tracks, selected = study.additions(root, panel["tracks"])
    assert len(bank) == len(tracks) == len(selected) == 4
    assert sum(len(x) for x, _ in bank.values()) == 19871
    assert not set(tracks) & set(panel["tracks"])


def test_recorded_panel_if_present(study):
    root = study.RUNS / "expanded-student-r50"
    if not (root / "summary.json").exists():
        pytest.skip("requires the private R50 student archive")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]))
    assert plan["bank"] == study.BANK and result["cpu_s"] < plan["cpu_limit"]
    bank, sources, tracks, groups, _, parents, indices, prior = study.registration()
    extra, added, selected = study.additions(study.RUNS / "expanded-teachers-r50", tracks)
    assert (plan["added"], plan["selected"], plan["controls"]) == (added, selected, parents)
    size = sum(len(x) for x, _ in bank.values())
    assert plan["normalization_rows"] == size
    exports = json.loads(study.checked(root / "exports.json", result["exports_sha256"]))
    for s in study.SEEDS:
        revised = study.expanded_draws(indices[s], size, [len(x) for x, _ in extra.values()], s)
        expected = [study.digest(indices[s]), study.digest(revised)]
        assert plan["draws"][str(s)] == expected
        models = []
        for label, sha in zip(("six", "expanded"), expected, strict=True):
            name = f"{label}-{s}"
            assert exports[name]["draws"] == sha
            models.append(study.load(root / f"{name}.pt", exports[name]["sha256"]))
        study.check_pair(*models)
        old = study.load(study.transfer.R28 / f"w256-{s}.pt", parents[f"w256-{s}"])
        assert all(
            study.torch.equal(t, old.state_dict()[k]) for k, t in models[0].state_dict().items()
        )
    study.checked(root / study.transfer.LOG, result["counters_sha256"])
    study.verify_panel(root, result["rows"], {**sources, **tracks}, added)
    assert len(result["rows"]) == 72 and len(prior) == 48
    scores = study.results(prior, result["rows"], sources, tracks, groups, added)
    assert json.loads(json.dumps(scores)) == {k: result[k] for k in scores}
