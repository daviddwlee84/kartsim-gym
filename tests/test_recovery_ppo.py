"""Check the paired recovery pilot without a simulator or checkpoints."""

from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kartsim_gym.config import preset


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery_ppo

    return recovery_ppo


def differences(a, b):
    return {key for key, value in asdict(a).items() if value != getattr(b, key)}


def test_matched_design(pilot, tmp_path):
    init = tmp_path / "init.pt"
    arms = pilot.arms(init, tmp_path)
    assert set(arms) == {"standard", "standing", "shaped"}
    standard = arms["standard"]
    assert standard.chain == "polish" and standard.init == init
    assert standard.config_overrides == {}
    for name, args in arms.items():
        assert args.out == tmp_path / name
        assert replace(args, out=standard.out, config_overrides={}) == standard
        assert args.num_workers == args.threads == 1 and args.engine == "native"
        assert args.rounds == args.eval_every == 16 and args.target_seconds is None
        assert args.envs_per_worker * args.rollout * args.rounds == pilot.DECISIONS == 65536
    base, practice, shaped = (
        preset(args.chain, **args.config_overrides)
        for args in (standard, arms["standing"], arms["shaped"])
    )
    assert differences(base, practice) == {
        "flying_start",
        "weak_start",
        "official",
        "episode_steps",
    }
    assert not practice.flying_start and practice.official == 0 and practice.weak_start > 0
    assert differences(practice, shaped) == {"wall_penalty", "wall_speed_penalty"}
    assert shaped.wall_penalty == 2 * practice.wall_penalty
    assert shaped.wall_speed_penalty == 2 * practice.wall_speed_penalty
    assert base.argv("track", 1, 999, "eval", 2) == shaped.argv("track", 1, 999, "eval", 2)


def test_no_overwrite(pilot, tmp_path):
    with pytest.raises(FileExistsError):
        pilot.study(out=tmp_path)


def test_standing_excludes_autoresets_and_counts_terminal_contact(pilot, monkeypatch):
    blank = np.zeros((3, 82), dtype=np.float32)
    final = blank.copy()
    final[0, pilot.WALL] = 1
    blocks = iter(
        SimpleNamespace(
            obs=blank, final_obs=final, progress=np.array(progress), done=np.array(done)
        )
        for progress, done in [([99, 100, 0], [1, 0, 0]), ([120, 200, 100], [0, 0, 2])]
    )
    proc = SimpleNamespace(reset=lambda: blank, step=lambda _: next(blocks))
    monkeypatch.setattr(pilot, "STARTS", 3)
    monkeypatch.setattr(pilot, "KRL1Process", lambda *args, **kwargs: nullcontext(proc))
    result = pilot.standing(None, lambda obs: np.zeros((len(obs), 5), dtype=int))
    assert result["clear"] == 2 and result["hit_100_ms"] == [None, 32, 64]
    assert result["wall_before_or_at_clear"] == 1


def test_verified_handoff_uses_relative_progress_and_time(pilot):
    obs = np.zeros(82, dtype=np.float32)
    action = np.zeros(5, dtype=int)
    prefix = [(action, obs, 220, False)]

    def run():
        steps = iter(
            [
                (obs, 0, False, False, {"progress": 220}),
                (obs, 0, False, False, {"progress": 300}),
                (
                    obs,
                    0,
                    True,
                    False,
                    {"progress": 320, "outcome": "noProgress", "finished": False},
                ),
            ]
        )
        env = SimpleNamespace(reset=lambda seed: (obs, {}), step=lambda _: next(steps))
        return pilot.drive(env, lambda _: action[None], "left", prefix)

    result = run()
    assert result["hit_100_ms"] == 64 and result["seconds"] is None
    prefix[0] = (action, obs + 1, 220, False)
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        run()
