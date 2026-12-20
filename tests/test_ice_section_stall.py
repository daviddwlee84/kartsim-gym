"""Check section-specific onset without resetting progress, time or assistance."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ice_section_stall

    return ice_section_stall


def history():
    return [
        {
            "step": i,
            "ms": 32 * i,
            "progress_m": float(distance),
            "lap": 1,
            "section": 1 if i < 34 else 3,
            "xyz": [0.0, 0.0, 0.0],
            "heading_deg": 0.0,
            "rescues": 0,
        }
        for i, distance in enumerate([0, *([44] * 33), *([192] * 33)])
    ]


def test_previous_record_and_rescue_survive_section_entry(study):
    samples = history()
    walls = np.zeros((1, 3, 2))
    assert study.ice.trace.first_stall(samples)["step"] == 1
    assert study.describe(samples[:-1], walls)["stall"] is None
    later = study.describe(samples, walls)
    assert (
        later["earlier"] and later["stall"]["step"] == 34 and later["stall"]["confirmed_step"] == 66
    )
    for point in samples[33:]:
        point["rescues"] = 1
    assert study.describe(samples, walls)["stall"]["rescues_through"] == 1
    samples[33]["progress_m"] = 193
    assert study.describe(samples, walls)["stall"] is None


def test_only_onset_must_be_in_section(study):
    samples = history()
    for point in samples[35:]:
        point["section"] = 4
    assert study.describe(samples, np.zeros((1, 3, 2)))["stall"]["step"] == 34
    samples[34]["lap"] = 2
    assert study.describe(samples, np.zeros((1, 3, 2)))["stall"] is None


def test_needs_an_earlier_driver_in_the_actual_group(study):
    drivers = {name: study.describe(history(), np.zeros((1, 3, 2))) for name in study.ice.NAMES}
    for row in drivers.values():
        row["earlier"] = False
    assert not study.compare(drivers)["pass"]
    early = drivers[study.ice.NAMES[0]]
    early["earlier"] = True
    assert len(study.compare(drivers)["matched"]) == 18
    early["stall"]["rescues_through"] = 1
    result = study.compare(drivers)
    assert result["compatible"] == 9 and not result["pass"]


def test_local_archive(study):
    root = study.RUNS / "ice-section-stall-r72"
    if not (root / "summary.json").is_file():
        pytest.skip("requires complete R72 audit")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert (
        plan["r71"] == study.REPORT
        and plan["onset_section"] == [1, 3]
        and report["cpu_s"] < plan["cpu_limit"]
    )
    histories, walls, _ = study.inputs()
    usable = {}
    for name, samples in histories.items():
        row = report["drivers"][name]
        assert row == study.describe(samples, walls)
        onset = None
        for i, p in enumerate(samples):
            if (
                (p["lap"], p["section"]) != (1, 3)
                or p["progress_m"] < 20
                or any(a["progress_m"] >= p["progress_m"] for a in samples[:i])
            ):
                continue
            j = next(
                (k for k in range(i + 1, len(samples)) if samples[k]["ms"] - p["ms"] >= 1024), None
            )
            if (
                j is not None
                and max(a["progress_m"] for a in samples[i + 1 : j + 1]) <= p["progress_m"] + 2
            ):
                onset = i
                break
        stall = row["stall"]
        assert (stall["step"] if stall else None) == onset
        if stall and not stall["rescues_through"]:
            usable[name] = stall
    expected = []
    for names in combinations(usable, 6):
        if Counter(n.split("-")[0] for n in names) != Counter(
            dict.fromkeys(study.ice.clusters.shift.FAMILIES, 2)
        ):
            continue
        if all(
            study.ice.trace.compatible(usable[a], usable[b]) for a, b in combinations(names, 2)
        ) and any(report["drivers"][n]["earlier"] for n in names):
            expected.append(sorted(names))
    assert sorted(expected) == sorted(sorted(m["drivers"]) for m in report["matched"])
    assert bool(expected) == report["pass"]
