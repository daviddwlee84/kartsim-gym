"""Camera observations must stay aligned with the official JS race."""

import numpy as np
import pytest

from kartsim_gym import runtime
from kartsim_gym.camera_rgb import CameraRGBEnv
from kartsim_gym.env import KartSimEnv


@pytest.mark.parametrize("width, height", [(15, 54), (321, 54), (96, 15), (96, 181)])
def test_invalid_dimensions_before_workspace(monkeypatch, width, height) -> None:
    def unexpected_setup(*args, **kwargs):
        pytest.fail("invalid dimensions must not trigger workspace setup")

    monkeypatch.setattr(runtime, "workspace", unexpected_setup)
    with pytest.raises(ValueError):
        CameraRGBEnv(width=width, height=height, auto_setup=False)


def _check_info(env, info, episode: int, decision: int) -> None:
    # Only race metrics and frame identifiers, never pose, rays or the state vector.
    assert info.keys() <= {
        "sim_time_ms",
        "decision_id",
        "progress",
        "race_time",
        "episode_steps",
        "outcome",
        "finished",
        "episode_return",
    }
    assert env.episode_id == episode
    assert isinstance(info["decision_id"], int) and info["decision_id"] == decision
    assert info["sim_time_ms"] == decision * 32


def _check_frame(env, frame) -> None:
    assert frame.dtype == np.uint8
    assert env.observation_space.contains(frame)
    rendered = env.render()
    np.testing.assert_array_equal(rendered, frame)
    assert not np.shares_memory(rendered, frame)
    assert not np.shares_memory(rendered, env.render())


@pytest.mark.kartsim
def test_camera_tracks_js_race_and_resets(workspace) -> None:
    with (
        CameraRGBEnv(workspace=workspace) as camera,
        KartSimEnv(mode="eval", engine="js", workspace=workspace) as reference,
    ):
        assert camera.action_space == reference.action_space
        assert camera.observation_space.shape == (54, 96, 3)
        with pytest.raises(RuntimeError):
            camera.step([0, 1, 0, 0, 0])

        reference.reset(seed=7)
        first, info = camera.reset(seed=7)
        episode = camera.episode_id
        _check_info(camera, info, episode, 0)
        _check_frame(camera, first)
        initial = first.copy()
        previous = first
        changed = False
        for decision, steer in enumerate([0] * 32 + [1] * 8 + [2] * 8, start=1):
            action = [steer, 1, 0, 0, 0]
            _, reward, terminated, truncated, metrics = reference.step(action)
            frame, actual, term, trunc, info = camera.step(action)
            assert actual == pytest.approx(reward)
            assert (term, trunc) == (terminated, truncated)
            assert info["progress"] == pytest.approx(metrics["progress"])
            _check_info(camera, info, episode, decision)
            _check_frame(camera, frame)
            assert not np.shares_memory(previous, frame)
            changed |= not np.array_equal(frame, initial)
            previous = frame
        assert changed
        np.testing.assert_array_equal(first, initial)

        again, info = camera.reset(seed=7)
        _check_info(camera, info, episode + 1, 0)
        np.testing.assert_array_equal(again, initial)
        assert not np.shares_memory(first, again)


@pytest.mark.kartsim
def test_terminal_frame_until_explicit_reset(workspace) -> None:
    # Bound the camera workload without assuming a particular stall timeout.
    with KartSimEnv(mode="eval", engine="js", action_mode="discrete", workspace=workspace) as ref:
        ref.reset(seed=7)
        for _ in range(350):
            _, reward, terminated, truncated, metrics = ref.step(0)
            if terminated or truncated:
                end = metrics["episode_steps"]
                break
        else:
            pytest.skip("neutral JS race exceeds the 350-decision camera test budget")

    with CameraRGBEnv(width=16, height=16, action_mode="discrete", workspace=workspace) as env:
        first, info = env.reset(seed=7)
        assert first.shape == (16, 16, 3)
        episode = env.episode_id
        for _ in range(end - 1):
            _, _, term, trunc, _ = env.step(0)
            assert not term and not trunc
        final, actual, term, trunc, info = env.step(0)
        assert (term, trunc) == (terminated, truncated)
        assert actual == pytest.approx(reward)
        assert info["progress"] == pytest.approx(metrics["progress"])
        _check_info(env, info, episode, end)
        _check_frame(env, final)
        saved = final.copy()
        with pytest.raises(RuntimeError):
            env.step(0)
        np.testing.assert_array_equal(env.render(), saved)
        next_frame, info = env.reset()
        _check_info(env, info, episode + 1, 0)
        assert not np.shares_memory(final, next_frame)
        np.testing.assert_array_equal(final, saved)


@pytest.mark.kartsim
def test_camera_gym_contract(workspace) -> None:
    from gymnasium.utils.env_checker import check_env

    with CameraRGBEnv(width=32, height=18, workspace=workspace) as env:
        check_env(env, skip_render_check=True)


def test_observation_mode_typo() -> None:
    from kartsim_gym import make_eval_env

    with pytest.raises(ValueError, match="observation_mode"):
        make_eval_env(observation_mode="camera")


@pytest.mark.kartsim
def test_three_eval_modes(workspace) -> None:
    from kartsim_gym import make_eval_env

    transitions = []
    for mode, shape in [("state", (82,)), ("sensor_rgb", (96, 96, 3)), ("camera_rgb", (54, 96, 3))]:
        with make_eval_env(observation_mode=mode, auto_setup=False) as env:
            obs, _ = env.reset(seed=999)
            assert obs.shape == shape
            sequence = []
            for a in [[0, 1, 0, 0, 0]] * 8 + [[2, 1, 1, 0, 0]] * 8:
                obs, reward, term, trunc, info = env.step(a)
                assert obs.shape == shape
                sequence.append((reward, term, trunc, info["progress"]))
            transitions.append(sequence)
    assert transitions[0] == transitions[1] == transitions[2]
