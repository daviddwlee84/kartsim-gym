"""`kartsim-gym search` against the real env server, with a tiny budget. Needs a workspace.

The start sequence holds forward and never finishes, so candidates race only until the
kart stalls: the test stays short and still exercises waves, abandonment and replay.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions as action_ids
from kartsim_gym import search
from kartsim_gym.backend import KRL1Process
from kartsim_gym.cli.commands import Search
from kartsim_gym.config import EnvConfig
from kartsim_gym.evaluate import EVAL_SEED, race, replay, save_actions

pytestmark = pytest.mark.kartsim
TRACK = "village_R01"


@pytest.fixture(scope="module")
def forward_actions(tmp_path_factory: pytest.TempPathFactory, workspace) -> Path:
    def forward(obs: np.ndarray) -> np.ndarray:
        return np.full(len(obs), action_ids.FORWARD, np.int64)

    result = race(forward, workspace, TRACK)
    path = tmp_path_factory.mktemp("search") / "forward.json"
    return save_actions(result, path, track=TRACK, config=EnvConfig())


def test_wave_slots_match_the_one_race_timed_race(workspace, forward_actions) -> None:
    payload = json.loads(forward_actions.read_text("utf-8"))
    reference = replay(forward_actions, workspace)
    proc = KRL1Process(workspace, TRACK, 3, EVAL_SEED, EnvConfig(), mode="eval")
    try:
        ev = search.SimEvaluator([proc], limit=EnvConfig().eval_steps())
        first = search.baseline(ev, np.asarray(payload["actions"], np.uint8))
        again = search.baseline(ev, np.asarray(payload["actions"], np.uint8))
    finally:
        proc.close()
    assert first.outcome == again.outcome == reference.outcome
    assert first.decisions == again.decisions == reference.decisions
    assert first.progress == again.progress == pytest.approx(reference.progress)
    assert np.array_equal(first.hashes, again.hashes)


def test_search_cli_tiny_budget_replays(workspace, forward_actions, tmp_path) -> None:
    def run(out: Path) -> dict:
        code = Search(
            actions=forward_actions,
            budget_evals=8,
            budget_seconds=120,
            workers=1,
            envs_per_worker=4,
            seed=3,
            out=out,
            fingering=False,
        ).run()
        assert code == 0
        return json.loads((out / "summary.json").read_text("utf-8"))

    a, b = run(tmp_path / "a"), run(tmp_path / "b")
    assert a["tail"] == "open" and a["evals"] == 8
    assert a["replay"]["reproduced"] and a["replay"]["engine"] == "js"
    for name in ("actions.json", "progress.csv", "manifest.json", "initial-actions.json"):
        assert (tmp_path / "a" / name).is_file()
    manifest = json.loads((tmp_path / "a" / "manifest.json").read_text("utf-8"))
    assert manifest["kind"] == "search" and manifest["totals"]["evals"] == 8
    same = ("best_outcome", "evals", "accepted", "decisions", "outcomes")
    assert {k: a[k] for k in same} == {k: b[k] for k in same}
    best_a = json.loads((tmp_path / "a" / "actions.json").read_text("utf-8"))["actions"]
    best_b = json.loads((tmp_path / "b" / "actions.json").read_text("utf-8"))["actions"]
    assert best_a == best_b


def test_action_file_exports_as_standard_fingering(workspace, forward_actions, tmp_path) -> None:
    from kartsim_gym import fingering

    exported = fingering.export_actions(forward_actions, tmp_path / "f.json", workspace, seconds=4)
    summary = exported.summary()
    assert summary["track"] == TRACK and summary["ticks"] == 250  # 4 s of 16 ms ticks
    code, text, _ = fingering.check(tmp_path / "f.json", workspace.upstream)
    assert code == 0, text
