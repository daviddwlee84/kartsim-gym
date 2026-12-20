"""Contract tests for the all-or-nothing R22 transfer replay."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import transfer_lead

    return transfer_lead


def score(interrupted=False):
    return {
        "steps": 96,
        "status": "interrupted" if interrupted else "scored",
        "clean_pass": False,
        "contacts": 0,
    }


@pytest.fixture
def grid(study):
    panels, ledger, reports = {}, {}, {}
    for name in study.RIVALS:
        cases = [{"slot": s, "prefix_sha256": f"{name}-{s}", "cut": 20} for s in study.SLOTS]
        rows = [
            {
                "slot": c["slot"],
                "prefix_sha256": c["prefix_sha256"],
                "seed": seed,
                "visible": score(True),
                "masked": score(),
            }
            for c in cases
            for seed in study.SEEDS
        ]
        data = {"controls": [{**c, **score()} for c in cases], "rows": rows}
        panels[name] = ([*cases, {"slot": 0, "cut": None}], cases, data)
        reports[name] = study.summarize(cases, rows)
        ledger[name] = deepcopy(data)
        for r in ledger[name]["rows"]:
            r["visible"].update(close=False, lead=True, first_interruption={"step": 1})
            r["masked"].update(close=True, lead=False, first_interruption=None)
    return {"pass": False, "reports": json.loads(json.dumps(reports))}, panels, ledger


def test_interrupted_lead_is_not_a_clean_pass(study, grid):
    result = study.analyze(*grid)
    assert not result["pass"]
    assert len(result["cells"]) == 6
    for cell in result["cells"]:
        assert cell["pairs"] == cell["held_lead"]["visible_only"] == 3
        assert cell["held_lead"]["interrupted_hits"]["visible"] == 3
        assert cell["crossing"]["masked_only"] == 3
        assert cell["clean_pass"]["neither"] == 3
        assert not cell["pass"]
    assert result["overall"]["no_setup"] == 3
    assert result["overall"]["pairs"] == 18


@pytest.mark.parametrize("change", ["control", "seed", "visible", "masked", "missing"])
def test_last_mismatch_blocks_all_geometry(study, grid, monkeypatch, change):
    last = grid[2][study.RIVALS[-1]]
    if change == "control":
        last["controls"][-1]["contacts"] += 1
    elif change == "missing":
        last["rows"].pop()
    elif change == "seed":
        last["rows"][-1]["seed"] += 1
    else:
        last["rows"][-1][change]["contacts"] += 1
    monkeypatch.setattr(study, "compare", lambda *_: pytest.fail("partial result"))
    with pytest.raises(ValueError):
        study.analyze(*grid)


def test_missing_geometry_is_not_inferred_from_clean_miss(study, grid):
    grid[2][study.RIVALS[0]]["rows"][0]["masked"]["lead"] = None
    with pytest.raises(ValueError, match="geometry"):
        study.analyze(*grid)


def test_rehash_restored_packets_before_branching(study, monkeypatch):
    prefix = SimpleNamespace(packets=(b"different",), slot=0)
    monkeypatch.setattr(study, "restore", lambda *_: (prefix, score()))
    case = {"slot": 0, "prefix_sha256": "original"}
    data = {"controls": [{**case, **score()}]}
    with pytest.raises(ValueError, match="prefix"):
        study.reconstruct(None, {}, None, None, [case], data)


def test_local_replay_if_present(study):
    spec = study.registration()
    summary = study.OUT / "summary.json"
    if not summary.is_file() or not (study.R22 / "summary.json").is_file():
        pytest.skip("requires local R22 and R31 archives")
    source, plan, panels = study.inputs(spec)
    saved = json.loads(summary.read_bytes())
    frozen = study.read(study.OUT / "plan.json", saved["plan_sha256"])
    assert frozen == {**spec, "r22_plan_sha256": source["plan_sha256"], "r22": plan}
    ledger = study.read(study.OUT / "replay.json", saved["replay_sha256"])
    result = study.analyze(source, panels, ledger)
    assert result == {k: saved[k] for k in result}
    assert 0 < saved["children_cpu_s"] <= saved["cpu_s"] <= spec["budget_cpu_s"]
    assert sum(len(r["controls"]) for r in ledger.values()) == spec["setups"]
    assert result["overall"]["pairs"] == spec["pairs"]
    # The note doubles as a replay contract and a regression fixture. A repeat
    # run has a different CPU time and summary digest, but identical cell counts.
    metrics = ("crossing", "held_lead", "interrupted", "contact_ticks", "clean_pass")
    lines = study.PROTOCOL.read_text().splitlines()
    for cell in [*result["cells"], result["overall"]]:
        fields = [cell.get("rival", "Total"), str(cell.get("slot", chr(0x2013)))]
        fields.extend(str(cell[key]) for key in ("starts", "pairs"))
        fields.extend(f"{cell[key]['visible']} / {cell[key]['masked']}" for key in metrics)
        assert "| " + " | ".join(fields) + " |" in lines
