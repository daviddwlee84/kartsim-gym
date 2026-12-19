"""Offline checks for the fixed R15 rescue ledger."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rescue_free

    return rescue_free


@pytest.fixture
def rows():
    # Synthetic zeroes exercise both reporting branches; not study results.
    return [
        {"training_seed": seed, "draw": draw, "rescues": n}
        for seed, draw, n in (
            (153, None, 0),
            (151, 7110, 0),
            (152, 7110, 2),
            (152, 7112, 2),
            (152, 7113, 1),
            (153, 7110, 2),
            (153, 7114, 1),
            (153, 7116, 1),
        )
    ]


PRIOR = {7110: 2, 7112: 2, 7113: 1}


def test_keep_original_denominators_and_unknowns(probe, rows):
    groups = probe.summarize(rows, PRIOR)
    assert groups["greedy"] == {
        "starts": 24,
        "finished": 1,
        "assisted": 0,
        "rescue_free": 1,
        "rescues": 0,
        "unresolved_rescue_counts": 23,
    }
    assert groups["stochastic"] == {
        "starts": 192,
        "finished": 7,
        "assisted": 6,
        "rescue_free": 1,
        "rescues": 9,
        "unresolved_rescue_counts": 185,
    }


def test_reject_missing_duplicate_or_mislabeled_finish(probe, rows):
    for invalid in (rows[:-1], [*rows, rows[0]], [*rows[:-1], rows[1]]):
        with pytest.raises(ValueError, match="incomplete"):
            probe.summarize(invalid, PRIOR)
    rows[-1]["training_seed"] = 151
    with pytest.raises(ValueError, match="incomplete"):
        probe.summarize(rows, PRIOR)


def test_compare_prior_per_draw_not_total(probe, rows):
    with pytest.raises(ValueError, match="reset-cause"):
        probe.summarize(rows, {7110: 1, 7112: 2, 7113: 2})


@pytest.mark.parametrize("count", [None, -1, False, 1.25])
def test_missing_or_invalid_counts_are_not_clean(probe, rows, count):
    rows[0]["rescues"] = count
    with pytest.raises(ValueError, match="invalid rescue"):
        probe.summarize(rows, PRIOR)


def test_full_greedy_product_only(probe):
    grid = [
        {"model": model, "track": track}
        for model, track in product(("parent", "candidate"), probe.TRACKS)
    ]
    assert probe.greedy_grid([*grid, {"track": "outside"}]) == grid
    with pytest.raises(ValueError, match="greedy panel"):
        probe.greedy_grid([*grid[:-1], grid[0]])


def test_digest_mismatch_before_deserialization(probe, tmp_path):
    path = tmp_path / "actor.pt"
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="archive mismatch"):
        probe.verified(path, "0" * 64)


def test_exact_actions_even_when_digest_matches(probe, tmp_path):
    pytest.importorskip("torch")  # The shared control imports scale_score for the tape reader.
    row = {"track": probe.TRACK, "model": "candidate", "outcome": "finished", "decisions": 1}
    path = tmp_path / f"{probe.TRACK}-candidate.json"
    path.write_text('{"actions": [3]}')
    reference = {**row, "verified_actions_sha256": probe.file_sha256(path)}
    probe.check_control(row, [(), (3,)], reference, tmp_path)
    with pytest.raises(ValueError, match="archived actions"):
        probe.check_control(row, [(), (4,)], reference, tmp_path)


@pytest.mark.parametrize("key", ["outcome", "seconds", "progress_m", "decisions"])
def test_exact_terminal_control(probe, tmp_path, key):
    row = {"outcome": "finished", "seconds": 1.0, "progress_m": 2.0, "decisions": 1}
    with pytest.raises(ValueError, match="terminal control"):
        probe.check_control(row, [(), ()], {**row, key: None}, tmp_path)
