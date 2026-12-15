"""A seconds-long train / evaluate / bench writes a complete manifest. Needs a workspace."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kartsim_gym import KARTSIM_COMMIT, manifest
from kartsim_gym.assets import sha256_file

pytestmark = pytest.mark.kartsim
TRACK = "village_R01"


def _check_common(record: dict, workspace) -> None:
    assert manifest.validate(record) == [], manifest.validate(record)
    assert record["kartsim"]["pinned_commit"] == KARTSIM_COMMIT
    assert record["kartsim"]["checkout_commit"] == workspace.upstream.commit
    assert record["track"]["track_1s_sha256"] == sha256_file(workspace.track_file(TRACK))
    assert record["assets"]["packs"], "no resource pack hashes"
    assert record["host"]["node"].startswith("v")
    assert str(Path.home()) not in json.dumps(record)


def test_train_ppo_and_evaluate_write_manifests(workspace, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from kartsim_gym.cli.commands import Evaluate, TrainPpo

    out = tmp_path / "ppo"
    args = TrainPpo(
        track=TRACK,
        out=out,
        minutes=0.1,
        chain="base",
        num_workers=1,
        envs_per_worker=4,
        rollout=16,
        minibatch=64,
        eval_every=1,
        threads=1,
    )
    assert args.run() == 0
    record = manifest.load(out / "manifest.json")
    _check_common(record, workspace)
    assert record["kind"] == "train-ppo"
    train_env, eval_env = record["envs"]
    assert (train_env["label"], train_env["mode"], eval_env["mode"]) == ("base", "train", "eval")
    assert train_env["engines"] == ["js"] and train_env["action_repeat"] == 2
    assert train_env["header"]["obs_dim"] == 82 and train_env["header"]["n_actions"] == 96
    assert train_env["header"]["lap_length_m"] > 0
    (proc,) = train_env["processes"]
    assert proc["argv"][0] == f"{TRACK}-track.1s" and proc["seed"] == 100_000
    summary = json.loads((out / "summary.json").read_text())
    totals = summary["totals"]
    assert totals == record["totals"]
    assert totals["decisions"] >= summary["decisions"] > 0  # warm-up steps count as simulated
    assert totals["physics_ticks"] == 2 * totals["decisions"]
    assert totals["simulated_s"] == pytest.approx(totals["physics_ticks"] * 0.016, abs=1e-3)

    report = tmp_path / "ppo" / "eval.json"
    assert Evaluate(checkpoint=str(out / "last.pt"), sampled=0, out=report).run() == 0
    evaluated = manifest.load(out / "eval.manifest.json")
    _check_common(evaluated, workspace)
    assert evaluated["kind"] == "evaluate"
    assert evaluated["checkpoint"]["sha256"] == sha256_file(out / "last.pt")
    assert evaluated["checkpoint"]["trained_under"]["kind"] == "train-ppo"
    assert evaluated["totals"]["races"] == 1 and evaluated["totals"]["decisions"] > 0
    assert json.loads(report.read_text())["manifest"].endswith("eval.manifest.json")


def test_bench_writes_manifest(workspace, tmp_path: Path) -> None:
    from kartsim_gym.cli.commands import Bench

    path = tmp_path / "bench" / "manifest.json"
    assert (
        Bench(track=TRACK, workers=(1,), envs_per_worker=4, seconds=1.0, manifest=path).run() == 0
    )
    record = manifest.load(path)
    _check_common(record, workspace)
    (row,) = record["results"]
    assert row["decisions_per_s"] > 0 and row["physics_ticks_per_s"] == pytest.approx(
        2 * row["decisions_per_s"], rel=1e-3
    )
    assert row["simulated_s"] > 0 and row["wall_clock_s"] >= 1.0
    assert record["envs"][0]["label"] == "workers=1"
