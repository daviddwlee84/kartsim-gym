"""Require fixed target gradients and per-seed strict coverage gains."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import auxiliary_weight

    return auxiliary_weight


def test_only_auxiliary_logit_gradients_are_scaled(study):
    torch = study.torch
    generator = torch.Generator().manual_seed(281)
    logits = torch.randn(240, 13, generator=generator, dtype=torch.float64, requires_grad=True)
    labels = torch.randn(240, 13, generator=generator, dtype=torch.float64)
    mixed, quarter = [
        torch.autograd.grad(study.weighted_loss(logits, labels, arm), logits)[0]
        for arm in study.ARMS
    ]
    assert study.PER_ROAD == 40 and study.BATCH == 240
    assert torch.count_nonzero(mixed[:200]) and torch.count_nonzero(mixed[200:])
    torch.testing.assert_close(quarter[:200], mixed[:200] / 4, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(quarter[200:], mixed[200:], rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="unknown"):
        study.weighted_loss(logits, labels, "target40")


def test_require_new_target_and_no_losses_in_every_pair(study):
    pairs = {s: {"target_gain": True, "lost": []} for s in study.SEEDS}
    assert study.decision(pairs) == {"passed_seeds": list(study.SEEDS), "pass": True}
    pairs[281]["lost"] = ["forest_R05"]
    pairs[282]["target_gain"] = False
    assert study.decision(pairs) == {"passed_seeds": [283], "pass": False}
    del pairs[281]
    with pytest.raises(ValueError, match="seed grid"):
        study.decision(pairs)


def test_quarter_scores_are_separate_from_original_experiment(study):
    from matched_target_dose import summarize

    rows = []
    for seed in study.SEEDS:
        for arm in study.ARMS:
            for track in study.SOURCES:
                row = {"model": f"{arm}-{seed}", "track": track, "rescues": 0, "outcome": "stuck"}
                if track != study.TARGET or arm == "quarter":
                    row.update(outcome="finished", tape_sha256="ok")
                if seed == 282 and track == study.TARGET and arm == "quarter":
                    row["rescues"] = 1
                rows.append(row)
    scored = summarize(rows, study.ARMS)
    assert study.decision(scored["pairs"]) == {"pass": False, "passed_seeds": [281, 283]}
    assert scored["scores"]["quarter-282"]["standard"] == 6
    with pytest.raises(ValueError, match="race"):
        summarize(rows)


def test_archived_comparison_if_present(study):
    import json

    from matched_target_dose import summarize
    from pace_grid import checked
    from recovery_rescues import check_counter

    out = study.RUNS / "auxiliary-weight-r31"
    if not (out / "summary.json").is_file():
        pytest.skip("requires the private R31 comparison")
    root = study.RUNS / "source-width-r28"
    previous = json.loads(checked(root / "summary.json", study.REFERENCE))
    report = json.loads((out / "summary.json").read_bytes())
    plan = json.loads(checked(out / "plan.json", report["plan_sha256"]))
    exports = json.loads(checked(out / "exports.json", report["exports_sha256"]))
    assert plan["report"] == study.REFERENCE and plan["auxiliary_multiplier"] == 0.25
    assert plan["target_weight"] == 40 / 240 and plan["target_per_update"] == 40
    assert plan["updates"] == 1024 and plan["seeds"] == [281, 282, 283]
    expected = [f"{arm}-{s}" for s in study.SEEDS for arm in study.ARMS]
    assert set(exports) == set(expected) and len(set(exports.values())) == 6
    for name in expected:
        source = out
        if name.startswith("w256-"):
            source = root
            assert exports[name] == previous["models"][name]["sha256"]
            assert report["fits"][name] == previous["models"][name]["fit"][study.TARGET]
        checked(source / f"{name}.pt", exports[name])
    logs = (out / "workspace/webclone/KartSim-src/client/counts.jsonl").read_text().splitlines()
    rows = report["rows"]
    assert len(logs) == len(rows) == 36
    assert [(r["model"], r["track"]) for r in rows] == [
        (n, t) for n in expected for t in study.SOURCES
    ]
    for row, line in zip(rows, logs, strict=True):
        assert len(check_counter(json.loads(line), 0, row["steps"])) == row["rescues"]
        if row["model"].startswith("w256-"):
            assert row in previous["rows"]
        if row["outcome"] == "finished":
            path = out / "{model}-{track}.json".format(**row)
            tape = json.loads(checked(path, row["tape_sha256"]))
            assert tape["track"] == row["track"] and tape["outcome"] == "finished"
            assert len(tape["actions"]) == row["steps"] and tape["seconds"] == row["seconds"]
    scores = summarize(rows, study.ARMS)
    assert json.loads(json.dumps(scores)) == {k: report[k] for k in scores}
    assert study.decision(scores["pairs"]) == {k: report[k] for k in ("pass", "passed_seeds")}
