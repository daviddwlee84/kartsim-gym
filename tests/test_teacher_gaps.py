"""Require the entire frozen gap grid; do not admit a rescued finish."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import teacher_gaps

    return teacher_gaps


def test_source_selection(study):
    from verified_teachers import TEACHERS

    rows = []
    for name, t in product(TEACHERS, study.BASE):
        r = {"track": t, "model": name, "status": "evaluated", "rescues": 0, "outcome": "stuck"}
        if t not in study.GAPS:
            r.update(outcome="finished", tape_sha256="tape", demo_sha256="demo")
        rows.append(r)
    previous = {"rows": rows, "eligible": study.inventory(rows)}
    assert study.missing_sources(previous) == study.GAPS
    previous["eligible"][study.GAPS[0]].append(TEACHERS[0])
    with pytest.raises(ValueError, match="changed source"):
        study.missing_sources(previous)


def test_alternate_grid(study):
    names = tuple(f"{arm}-{seed}" for arm, seed in product(study.SOURCES, study.SEEDS))
    rows = [
        {"track": t, "model": name, "status": "evaluated", "rescues": 0, "outcome": "stuck"}
        for name, t in product(names, study.GAPS)
    ]
    rows[0].update(outcome="finished", tape_sha256="tape", demo_sha256="demo")
    assert study.inventory(rows, names, study.GAPS)[study.GAPS[0]] == [names[0]]
    with pytest.raises(ValueError, match="grid"):
        study.inventory(rows[:-1], names, study.GAPS)
    rows[0]["rescues"] = 1
    with pytest.raises(ValueError, match="membership"):
        study.inventory(rows, names, study.GAPS)
