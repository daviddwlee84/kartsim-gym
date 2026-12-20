"""R34 streak boundaries, paired gate and local timing archive checks."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import transfer_following

    return transfer_following


def window(slot=0, start=1, length=16):
    samples = []
    for step in range(97):
        route = [step, step + (5 if step % 2 else 20)]
        samples.append(
            {
                "route_m": route[::-1] if slot else route,
                "distance": 22 if start <= step < start + length else 22.01,
            }
        )
    return {
        "samples": samples,
        "result": {"contacts": 0, "clean_pass": False, "first_interruption": None},
    }


@pytest.mark.parametrize("slot", [0, 1])
def test_inclusive_bounds_slot_and_cut(study, slot):
    assert study.score(window(slot, start=81), slot)["following"]
    assert not study.score(window(slot, start=0), slot)["following"]
    assert not study.score(window(slot), 1 - slot)["following"]


@pytest.mark.parametrize("gap,distance", [(4.99, 22), (20.01, 22), (10, 22.01)])
def test_disjoint_runs_do_not_add(study, gap, distance):
    arm = window(length=31)
    arm["samples"][16].update(route_m=[0, gap], distance=distance)
    assert not study.score(arm, 0)["streak"]


@pytest.mark.parametrize(
    "change",
    [
        {"contacts": 2},
        {"first_interruption": {"step": 96, "flags": ["rival_rescue"]}},
        {"first_interruption": {"step": 96, "flags": ["ego_progress", "rival_progress"]}},
    ],
)
def test_late_veto_does_not_remove_streak(study, change):
    arm = window()
    arm["result"].update(change)
    score = study.score(arm, 0)
    assert score["streak"] and not score["following"] and not score["clear"]


def test_pair_partition_and_contact_ticks_on_nontriggers(study):
    hit = study.score(window(length=96), 0)
    miss = study.score(window(length=0), 0)
    parent = {"rival": "fixture", "slot": 0, "pairs": 4, "pass": False}
    rows = [
        {"visible": hit, "masked": hit},
        {"visible": miss, "masked": hit},
        {"visible": hit, "masked": miss},
        {"visible": miss, "masked": miss},
    ]
    tied = study.cell_result(rows, parent)
    assert not tied["pass"]
    assert tied["following"] == {
        "visible": 2,
        "masked": 2,
        "both": 1,
        "visible_only": 1,
        "masked_only": 1,
        "neither": 1,
    }
    rows[1]["visible"] = hit
    assert study.cell_result(rows, parent)["pass"]
    rows[-1]["visible"] = {**miss, "contacts": 2, "clear": False}
    rows[-1]["masked"] = {**miss, "contacts": 1, "clear": False}
    assert not study.cell_result(rows, parent)["pass"]
    with pytest.raises(ValueError, match="clean-pass gate"):
        study.cell_result(rows, {**parent, "pass": True})


def test_changed_timing_stops_before_scoring(study, monkeypatch):
    spec = study.registration()
    contract = study.r33.registration()
    saved = {"plan_sha256": "plan", "replay_sha256": "samples", "pass": False}
    files = {study.REFERENCE: saved, "plan": {**contract, "r22": {}}, "samples": {}}
    monkeypatch.setattr(study, "read", lambda path, digest: files[digest])
    monkeypatch.setattr(study.r33, "archive", lambda _: ({}, {}, {}, {}))
    monkeypatch.setattr(study.r33, "analyze", lambda *_: {"pass": True})
    with pytest.raises(ValueError, match="R33 timing"):
        study.recount(spec)


def test_local_recount(study):
    r33 = study.r33
    roots = (r33.r31.R22, r33.r31.OUT, r33.r32.OUT, r33.OUT)
    if not all((root / "summary.json").is_file() for root in roots):
        pytest.skip("requires local R22 and R31-R33 archives")
    spec = study.registration()
    result = study.recount(spec)
    assert result["overall"]["pairs"] == 180
    assert not result["pass"] and not result["clean_pass"]
    assert sum(cell["pass"] for cell in result["cells"]) == 2
    assert not any(cell["clean_pass"] for cell in result["cells"])
    lines = study.PROTOCOL.read_text().splitlines()
    if (study.OUT / "summary.json").is_file():
        saved = json.loads((study.OUT / "summary.json").read_bytes())
        assert 0 < saved["cpu_s"] <= spec["budget_cpu_s"]
        assert study.read(study.OUT / "plan.json", saved["plan_sha256"]) == spec
        assert result == {key: saved[key] for key in result}
    for group in [*result["cells"], result["overall"]]:
        hits = group["following"]
        partition = [hits[k] for k in ("both", "visible_only", "masked_only", "neither")]
        assert sum(partition) == group["pairs"]
        for mode in study.MODES:
            assert hits[mode] <= min(group["clear"][mode], group["streak"][mode])
        label = f"{group['rival']} {group['slot']}" if "rival" in group else "Total"
        gates = group if "rival" in group else result
        fields = {
            key: f"{group[key]['visible']} / {group[key]['masked']}"
            for key in ("following", "contacts", "streak", "interrupted", "clear", "clean")
        }
        first = [fields["following"], *map(str, partition), fields["contacts"]]
        second = [fields[k] for k in ("streak", "interrupted", "clear", "clean")]
        for values, key in [(first, "pass"), (second, "clean_pass")]:
            gate = "Pass" if gates[key] else "Fail"
            row = [label, str(group["pairs"]), *values, gate]
            assert "| " + " | ".join(row) + " |" in lines
