"""Fingering export wiring that needs neither KartSim nor torch."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tyro

from kartsim_gym import fingering
from kartsim_gym._upstream import Upstream
from kartsim_gym.cli import Command
from kartsim_gym.cli.commands import CheckFingering, ExportFingering
from kartsim_gym.config import EnvConfig


def _checkpoint() -> dict:
    policy = {"obs_mean": np.zeros(82), "obs_var": np.ones(82), "obs_count": np.ones(())}
    for i, (rows, cols) in zip((0, 2, 4), ((256, 82), (256, 256), (13, 256)), strict=True):
        policy[f"actor.{i}.weight"] = np.zeros((rows, cols))
        policy[f"actor.{i}.bias"] = np.zeros(rows)
        policy[f"critic.{i}.weight"] = np.zeros((1, 1))
    return {
        "policy": policy,
        "optim": {"state": {}},
        "state": {"best": 103.0},
        "args": {"track": "village_R01", "hidden": 256},
        "heads": [4, 3, 2, 2, 2],
        "kartsim_gym": {"track": "village_R01", "race_s": 102.64},
    }


def test_upstream_checkpoint_keeps_only_the_actor_and_spells_out_repeat() -> None:
    slim = fingering.upstream_checkpoint(_checkpoint())
    assert sorted(slim["policy"]) == sorted(
        ["obs_mean", "obs_var"] + [f"actor.{i}.{p}" for i in (0, 2, 4) for p in ("weight", "bias")]
    )
    assert slim["args"] == {"repeat": 2, "kart": 0, "map": "village_R01"}
    assert slim["heads"] == [4, 3, 2, 2, 2]
    assert slim["state"] == {"best": 102.64}  # our race_s wins over state.best
    assert "optim" not in slim


def test_upstream_checkpoint_passes_kartsim_args_through() -> None:
    ckpt = _checkpoint() | {"args": {"map": "forest_R02", "repeat": 1, "kart": 1587}}
    del ckpt["kartsim_gym"]
    slim = fingering.upstream_checkpoint(ckpt)
    assert slim["args"] == {"repeat": 1, "kart": 1587, "map": "forest_R02"}
    assert slim["state"]["best"] == 103.0


def test_upstream_checkpoint_rejects_other_formats() -> None:
    with pytest.raises(fingering.FingeringError, match="SB3"):
        fingering.upstream_checkpoint({"data": {}})
    broken = _checkpoint()
    del broken["policy"]["actor.4.bias"]
    with pytest.raises(fingering.FingeringError, match=r"actor\.4\.bias"):
        fingering.upstream_checkpoint(broken)


def test_driver_fields_match_the_timed_race() -> None:
    fields = fingering.driver_fields()
    assert fields == {
        "kart": 0,
        "kartName": fingering.PRACTICE_KART_NAME,
        "finishDriftGuard": False,
        "finishAware": True,
        "equalBranches": False,
        "mode": "个人",
        "speedVersion": "国服",
        "speedTier": "标准",
        "speed": 7,
        "booster": 0,
    }
    assert fingering.driver_fields(kart=1587)["kartName"] == "车型 1587"
    with pytest.raises(fingering.FingeringError):
        fingering.driver_fields(config=EnvConfig(race_booster=1))


def test_race_probe_argv_mirrors_race_probe_py() -> None:
    argv = fingering.race_probe_argv(
        Path("rp.mjs"), Path("t.1s"), Path("d.json"), Path("r.json"), Path("k.json"), track="x"
    )
    # race_probe.py: track driver out seconds collisions slipstream catchup racers faithful id walls trajectory
    expected = ["node", "rp.mjs", "t.1s", "d.json", "r.json", "300.0", "0", "0", "0", "1", "1"]
    assert argv == [*expected, "x", "", "k.json"]
    with pytest.raises(ValueError):
        fingering.race_probe_argv(
            Path("a"), Path("b"), Path("c"), Path("d"), Path("e"), track="x", seconds=301
        )


def test_expected_ms_and_same_ticks() -> None:
    timed = {"race": {"raceMs": 32}, "timing": {"tickMs": 16}, "ticks": [{"edges": []}] * 5}
    core = {"race": {}, "timing": {"tickMs": 16}, "ticks": [{"edges": []}] * 5}
    assert fingering.expected_ms(timed) == 32
    assert fingering.expected_ms(core) == 64
    assert fingering.same_ticks(timed, core)
    assert not fingering.same_ticks(timed, {"ticks": [{"edges": [{"action": 2, "down": True}]}]})


def _fake_upstream(tmp_path: Path) -> Upstream:
    """A stand-in for KartSim's rl/fingering.py: same entry points, nothing of its content."""
    rl = tmp_path / "kart-train" / "webclone" / "rl"
    rl.mkdir(parents=True)
    (rl / "fingering.py").write_text(
        "import json, sys\n"
        "def describe(data, size=None):\n"
        "    return {'standard': data.get('format') == 'ok', 'size': size}\n"
        "if __name__ == '__main__':\n"
        "    data = json.load(open(sys.argv[2]))\n"
        "    print(sys.argv[1], 'standard' if data.get('format') == 'ok' else 'not')\n"
        "    sys.exit(0 if data.get('format') == 'ok' else 1)\n",
        "utf-8",
    )
    return Upstream(tmp_path, None)


def test_check_runs_upstream_check_without_bytecode(tmp_path: Path) -> None:
    upstream = _fake_upstream(tmp_path / "ks")
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps({"format": "ok"}), "utf-8")
    bad.write_text(json.dumps({"format": "no"}), "utf-8")
    assert fingering.check_argv(upstream, good)[:3] == [sys.executable, "-B", "-X"]
    code, text, report = fingering.check(good, upstream)
    assert (code, text, report["standard"]) == (0, "check standard", True)
    code, text, report = fingering.check(bad, upstream)
    assert (code, report["standard"]) == (1, False)
    assert not list(upstream.rl.glob("__pycache__"))


def test_cli_parses_fingering_commands() -> None:
    export = tyro.cli(Command, args=["export-fingering", "--out", "f.json", "--no-check"])  # type: ignore[call-overload]
    assert isinstance(export, ExportFingering)
    assert (export.out, export.check, export.seconds) == (Path("f.json"), False, 300.0)
    assert export.checkpoint.startswith("hf://")
    check = tyro.cli(Command, args=["check-fingering", "f.json", "--replay"])  # type: ignore[call-overload]
    assert isinstance(check, CheckFingering)
    assert (check.path, check.replay) == (Path("f.json"), True)


@pytest.mark.kartsim
def test_player_video_matches_upstream(workspace):
    import os
    from collections import Counter

    from kartsim_gym import render

    source = os.environ.get("KARTSIM_GYM_TEST_FINGERING")
    if not source:
        pytest.skip("set KARTSIM_GYM_TEST_FINGERING to a local completed standard file")
    path = Path(source)
    reference = fingering.replay(path, workspace)
    track = render.json_track(path, player=True)
    player = render.load_race(workspace, path, track, techniques=True)
    assert reference["reproduced"] and player.end_ms == reference["time_ms"]
    assert len(player.held_keys) == 1 + player.end_ms // player.decision_ms
    print(
        player.decision_ms,
        reference,
        Counter(e.kind for e in player.events),
        [
            (e.kind, e.confirmed_ms, e.evidence)
            for e in player.events
            if e.kind in {"cut", "drag", "single"}
        ],
    )
