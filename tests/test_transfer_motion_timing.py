"""R33 decision boundaries, all-or-nothing checks and offline replay fixture."""

import json
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import transfer_motion_timing

    return transfer_motion_timing


def window():
    samples = [
        {
            "id": 40 + step,
            "ms": 32 * (40 + step),
            "contacts": 3,
            "route_m": [step, step + 2],
            "rescues": [0, 0],
            "distance": 8.01 if step else 8,
        }
        for step in range(97)
    ]
    arm = {
        "contacts": 0,
        "close": False,
        "lead": False,
        "end_gap": 2,
        "first_interruption": None,
        "flag_counts": {},
    }
    return samples, arm


def test_cut_is_baseline_and_last_decision_can_tie(study):
    samples, arm = window()
    missing = study.events(samples, 40, 1, arm)
    assert missing == {"contact": None, "crossing": None, "low": None}
    assert study.order(missing) == "none"
    samples[-1].update(contacts=5, distance=8, route_m=[95, 97])
    flags = ["ego_progress", "rival_progress"]
    arm.update(
        contacts=2,
        close=True,
        first_interruption={"step": 96, "flags": flags, "ego_m": 0, "rival_m": 0},
        flag_counts=dict.fromkeys(flags, 1),
    )
    first = study.events(samples, 40, 1, arm)
    assert first == {"contact": 96, "crossing": 96, "low": 96}
    assert study.order(first) == "contact=crossing=low"


def test_threshold_uses_original_float32_comparison(study):
    samples, arm = window()
    samples[1]["route_m"][0] = 0.3199999928474426  # float32(0.32) in JSON
    assert study.events(samples, 40, 1, arm)["low"] is None


def test_rescue_does_not_date_low_progress_or_end_window(study):
    samples, arm = window()
    for step, sample in enumerate(samples[1:], 1):
        sample.update(rescues=[1, 0], contacts=4 if step < 10 else 5)
    samples[2]["route_m"] = [1, 4]
    samples[2]["distance"] = 7  # Gap is too large.
    samples[3]["distance"] = samples[5]["distance"] = 8
    arm.update(
        contacts=2,
        close=True,
        first_interruption={"step": 1, "flags": ["rival_rescue"], "ego_m": 1, "rival_m": 1},
        flag_counts={"rival_rescue": 1, "rival_progress": 1},
    )
    first = study.events(samples, 40, 1, arm)
    assert first == {"contact": 1, "low": 2, "crossing": 3}
    assert study.order(first) == "contact<low<crossing"


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (1, 2, "before"),
        (2, 2, "same"),
        (3, 2, "after"),
        (1, None, "first_only"),
        (None, 2, "second_only"),
        (None, None, "neither"),
    ],
)
def test_pairwise_relations(study, a, b, expected):
    assert study.relation(a, b) == expected


@pytest.mark.parametrize("change", ["short", "clock", "decrease", "jump", "geometry", "total"])
def test_invalid_trace_is_not_missing(study, change):
    samples, arm = window()
    if change == "short":
        samples.pop()
    elif change == "clock":
        samples[8]["ms"] += 16
    elif change == "decrease":
        samples[1]["contacts"] -= 1
    elif change == "jump":
        samples[1]["contacts"] += 3
    elif change == "geometry":
        samples[-1]["distance"] = float("nan")
    else:
        arm["contacts"] = 1
    with pytest.raises(ValueError):
        study.events(samples, 40, 1, arm)


@pytest.mark.parametrize("change", ["control", "seed", "score", "flag", "trace"])
def test_last_mismatch_blocks_all_ordering(study, change, monkeypatch):
    samples, arm = window()
    key = {"slot": 1, "prefix_sha256": "key"}
    panels = {"rival": ([], [{**key, "cut": 40}])}
    rows = [{**key, "seed": seed, "visible": arm, "masked": arm} for seed in (161, 162)]
    ledger = {"rival": {"controls": [key], "rows": rows}}
    actual = []
    for row in rows:
        arms = {m: {"result": deepcopy(row[m]), "samples": deepcopy(samples)} for m in study.MODES}
        actual.append({**row, "cut": 40, **arms})
    replay = {"rival": {"controls": [key], "rows": actual}}
    last = actual[-1]["masked"]
    if change == "control":
        replay["rival"]["controls"].clear()
    elif change == "seed":
        actual[-1]["seed"] = 163
    elif change == "score":
        last["result"]["contacts"] = 2
    elif change == "flag":
        last["result"]["first_interruption"] = {"step": 1, "flags": ["ego_progress"]}
    else:
        last["samples"].pop()
    monkeypatch.setattr(study, "summarize", lambda _: pytest.fail("premature ordering"))
    with pytest.raises(ValueError):
        study.analyze(replay, ledger, panels, {"cells": [], "pass": False})


def test_changed_r32_cell_stops_before_replay(study, monkeypatch):
    spec = study.registration()
    contract = study.r32.registration()
    saved = {"plan_sha256": "plan", "pass": False, "cells": [{"pairs": 14}]}
    files = {spec["r32_sha256"]: saved, "plan": contract}
    monkeypatch.setattr(study, "read", lambda path, digest: files[digest])
    monkeypatch.setattr(study.r32, "recount", lambda _: {"pass": False, "cells": [{"pairs": 15}]})
    with pytest.raises(ValueError, match="R32 recount"):
        study.archive(spec)


def test_local_archive_and_registered_counts(study):
    roots = (study.r31.R22, study.r31.OUT, study.r32.OUT, study.OUT)
    if not all((p / "summary.json").is_file() for p in roots):
        pytest.skip("requires local R22 and R31-R33 archives")
    spec = study.registration()
    plan, panels, ledger, original = study.archive(spec)
    saved = json.loads((study.OUT / "summary.json").read_bytes())
    frozen = study.read(study.OUT / "plan.json", saved["plan_sha256"])
    assert frozen == {**spec, "r22": plan}
    assert 0 < saved["children_cpu_s"] <= saved["cpu_s"] <= spec["budget_cpu_s"]
    replay = study.read(study.OUT / "replay.json", saved["replay_sha256"])
    assert sum(len(p["controls"]) for p in replay.values()) == 60
    result = study.analyze(replay, ledger, panels, original)
    assert result == {k: saved[k] for k in result}
    assert not result["pass"] and not any(c["pass"] for c in result["cells"])
    assert result["overall"]["pairs"] == 180
    lines = study.PROTOCOL.read_text().splitlines()
    relations = ("before", "same", "after", "first_only", "second_only", "neither")
    labels = {
        "contact_vs_low": "C vs L",
        "crossing_vs_low": "X vs L",
        "contact_vs_crossing": "C vs X",
    }
    table = []
    for group, parent in zip(
        [*result["cells"], result["overall"]],
        [*original["cells"], original["overall"]],
        strict=True,
    ):
        assert group["pairs"] == parent["pairs"]
        label = f"{group['rival']} {group['slot']}" if "rival" in group else "Total"
        for comparison, title in labels.items():
            fields = [label, title, str(group["pairs"])]
            for relation in relations:
                fields.append(
                    " / ".join(
                        str(group[m]["all"][comparison].get(relation, 0)) for m in study.MODES
                    )
                )
            table.append("| " + " | ".join(fields) + " |")
        for mode in study.MODES:
            assert group[mode]["all"]["n"] == group["pairs"]
            assert group[mode]["held_lead"]["n"] == parent[mode]["held_lead"]["n"]
            moving = parent[mode]["all"]["driver"]["uninterrupted"]
            assert group[mode]["interrupted"]["n"] == group["pairs"] - moving
            for subset in group[mode].values():
                for key, counts in subset.items():
                    if key != "n":
                        assert sum(counts.values()) == subset["n"]
    visible, masked = (result["overall"][m]["all"]["orders"] for m in study.MODES)
    for order in visible.keys() | masked.keys():
        label = order.replace("contact", "C").replace("crossing", "X").replace("low", "L")
        label = label.replace("none", "None").replace("<", " then ")
        table.append(f"| {label} | {visible.get(order, 0)} | {masked.get(order, 0)} |")
    missing = [line for line in table if line not in lines]
    assert not missing, "\n".join(missing)
