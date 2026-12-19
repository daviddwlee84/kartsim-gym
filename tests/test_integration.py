"""End-to-end against the real simulator. Skipped unless a workspace is prepared."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from kartsim_gym import actions, backend, config
from kartsim_gym.evaluate import race, replay, save_actions

pytestmark = pytest.mark.kartsim
TRACK = "village_R01"


def test_check_env(workspace) -> None:
    from gymnasium.utils.env_checker import check_env

    from kartsim_gym import KartSimEnv

    env = KartSimEnv(TRACK, workspace=workspace)
    check_env(env, skip_render_check=True)
    env.close()


def test_same_seed_same_episode(workspace) -> None:
    rng = np.random.default_rng(1)
    acts = actions.encode(np.stack([rng.integers(0, h, (200, 4)) for h in actions.HEADS], -1))
    runs = []
    for _ in range(2):
        with backend.KRL1Process(workspace, TRACK, 4, 3, config.EnvConfig()) as proc:
            out = [proc.reset().tobytes()]
            out += [proc.step(a).obs.tobytes() for a in acts]
        runs.append(b"".join(out))
    assert runs[0] == runs[1]


def test_open_loop_replay_reproduces(workspace, tmp_path) -> None:
    forward = lambda obs: np.array([[0, 1, 0, 0, 0]])  # noqa: E731
    result = race(forward, workspace, TRACK)
    path = save_actions(result, tmp_path / "a.json", track=TRACK, config=config.EnvConfig())
    again = replay(path, workspace)
    assert (again.outcome, again.progress) == (result.outcome, result.progress)


@pytest.mark.parametrize("reverse", [False, True])
def test_parity_with_upstream_worker(workspace, reverse) -> None:
    """Our argv and protocol handling give byte-identical results to KartSim's own train.Worker."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(workspace.upstream.rl))
    os.environ["PATH"] = workspace.env()["PATH"]
    import train  # KartSim's trainer

    train.CLIENT = workspace.client
    n, steps = 4, 400
    rng = np.random.default_rng(0)
    acts = actions.encode(np.stack([rng.integers(0, h, (steps, n)) for h in actions.HEADS], -1))
    cfg = config.preset("pace", reverse_start=reverse)
    ref = train.Worker(
        f"{TRACK}-track.1s",
        n,
        7,
        "train",
        2,
        1000,
        0.15,
        2,
        0.0,
        True,
        0.4,
        -1,
        kart=0,
        finish_aware=True,
        finish_drift_guard=False,
        wall_speed_penalty=0.3,
        weak_start=0.6,
        reverse_start=reverse,
    )
    ours = backend.KRL1Process(workspace, TRACK, n, 7, cfg)
    try:
        assert ours.argv == ref.proc.args[2:]
        ref.send(b"R")
        assert ref.read(n * 82).tobytes() == ours.reset().tobytes()
        for a in acts:
            ref.send(b"S" + a.tobytes())
            expected = ref.read(n * (2 * 82 + 6)).tobytes()
            block = ours.step(a)
            tail = np.stack(
                [
                    block.reward,
                    block.done,
                    block.outcome,
                    block.progress,
                    block.steps,
                    block.race_ms,
                ],
                1,
            ).astype(np.float32)
            got = np.concatenate(
                [block.obs.ravel(), block.final_obs.ravel(), tail.ravel()]
            ).tobytes()
            assert got == expected
    finally:
        ref.close()
        ours.close()


def test_render_short_clip(workspace, tmp_path) -> None:
    """A forward-only race, recorded as a ghost and drawn on the real road map."""
    pytest.importorskip("matplotlib")
    from kartsim_gym import render

    forward = lambda obs: np.array([[0, 1, 0, 0, 0]])  # noqa: E731
    trajectory = render.race_trajectory(forward, workspace, TRACK, label="forward")
    annotated = render.race_trajectory(forward, workspace, TRACK, label="forward", techniques=True)
    for field in ("actions", "t_ms", "xy", "heading", "status"):
        np.testing.assert_array_equal(getattr(trajectory, field), getattr(annotated, field))
    assert (trajectory.outcome, trajectory.end_ms) == (annotated.outcome, annotated.end_ms)
    assert not trajectory.events
    assert len(trajectory.actions) > 0 and trajectory.t_ms[-1] > 2000
    road = render.track_map(workspace, TRACK)
    assert road.floor.shape[0] > 100 and road.laps == 2
    x0, x1, y0, y1 = road.bounds()
    assert np.all((trajectory.xy >= [x0 - 50, y0 - 50]) & (trajectory.xy <= [x1 + 50, y1 + 50]))
    info = render.render(trajectory, road, tmp_path / "clip.mp4", height=240, duration_s=2)
    # 2 s from 1 s before START: 41 frames at 20 fps, 25 for the GIF fallback (12 fps) without ffmpeg.
    assert info.bytes > 0 and info.frames == round(2 * info.fps) + 1
