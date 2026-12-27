"""Exercise two actual PPO rollout loops without a game, model or optimizer update."""

import json
import linecache
import sys
import warnings
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kartsim_gym import protocol, vector_env

pytestmark = pytest.mark.filterwarnings("error")


class MetricProbe:
    """Intercept only the training loop's empty CSV and tracker metric lists."""

    def __init__(self, train):
        self.code = train.__code__
        self.calls = []

    def __getattr__(self, name):
        return getattr(np, name)

    def mean(self, values, *args, **kwargs):
        caller = sys._getframe(1)
        if caller.f_code is not self.code or not isinstance(values, list) or values:
            return np.mean(values, *args, **kwargs)
        line = linecache.getline(self.code.co_filename, caller.f_lineno).strip()
        name = next(k for k in ("entropies", "kls", "v_losses") if caller.f_locals[k] is values)
        assert f"np.mean({name})" in line
        sink = "csv" if line.startswith('f"') else "tracker"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error")
            warnings.filterwarnings("always", r"^Mean of empty slice\.?$", RuntimeWarning)
            warnings.filterwarnings(
                "always", r"^invalid value encountered in (scalar )?(true_)?divide$", RuntimeWarning
            )
            result = np.mean(values, *args, **kwargs)
        messages = [str(w.message) for w in caught]
        assert np.isnan(result) and sum(m.startswith("Mean of empty slice") for m in messages) == 1
        assert sum(m.startswith("invalid value") for m in messages) <= 1
        self.calls.append((sink, name, caller.f_lineno, messages))
        return result


def observation(flags, value=2):
    obs = np.zeros((2, 82), np.float32)
    obs[:, 0] = value
    obs[:, 26] = flags
    return obs


def counts(snapshot):
    return {k: [v.ended, v.truncated, v.unfinished, v.steps] for k, v in snapshot.items()}


@pytest.fixture
def drive(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo

    script = json.loads(Path(__file__).with_name("hook_inputs.json").read_text())
    expected = json.loads(Path(__file__).with_name("hook_expected.json").read_text())
    original_targets = ppo._rollout_targets
    observer = ppo.StartStats
    rng = np.random.get_state()
    threads = torch.get_num_threads()

    def run(mode, *, multi=False, seeded=False):
        log = {
            k: [] for k in ("warm", "actions", "eval", "adv", "ret", "labels", "stats", "closed")
        }
        sentinel = {"prior": ppo.Counts(3, 1, 0, 7)}
        stages = [sentinel] if seeded else []
        stage_resets = [script["reset"], [0, 1]] if multi else [script["reset"]]
        resets = iter([script["warm_reset"], *stage_resets])
        metrics = MetricProbe(ppo._train)
        first = expected["stats"][0]
        second = {"official": [1, 0, 1, 4], "practice": [2, 1, 1, 4], "unknown": [0] * 4}
        labels = expected["labels"]
        fail_at = 6 if multi else 5
        prefix = int(seeded)
        rows = iter(script["rows"])
        observed = []

        class Process:
            engine, laps, lap_length = "fake", 1, 100.0

            def __init__(self, ws, track, size, *args, **kwargs):
                assert size == 2
                self.track = track
                self.steps = np.zeros(2, np.int32)

            def reset(self):
                self.steps.fill(0)
                if self.track == "eval":
                    self.phase = "eval"
                    return observation([1, 1])
                self.phase = "warm" if not log["warm"] else "actions"
                return observation(next(resets))

            def step_async(self, actions):
                log[self.phase].append(actions.tolist())

            def step_wait(self):
                if self.phase == "actions":
                    row = next(rows)
                elif self.phase == "warm":
                    row = [0, 0, 0, 1]
                else:
                    row = [1, 1, 0, 0]
                done = np.array(row[:2], np.int8)
                self.steps += 1
                steps = self.steps.copy()
                self.steps[done != 0] = 0
                return protocol.StepBlock(
                    obs=observation(row[2:]),
                    final_obs=observation([0, 0], 6),
                    reward=np.ones(2, np.float32),
                    done=done,
                    outcome=np.array([0, 1, 5], np.int8)[done],
                    progress=np.zeros(2, np.float32),
                    steps=steps,
                    race_ms=(steps * 32).astype(np.float32),
                )

            def close(self):
                log["closed"].append(self.track)

        class Fixed:
            actor = (SimpleNamespace(weight=np.zeros(1)),)

            def parameters(self):
                return ()

            def state_dict(self):
                return {}

            def update_norm(self, obs):
                pass

            def value(self, obs):
                return obs[:, 0]

            def act(self, obs):
                actions = torch.zeros((2, 5), dtype=torch.long)
                actions[:, 0] = (torch.arange(2) + len(log["actions"])) % 3
                return actions, torch.zeros(2), self.value(obs)

            def as_policy(self, deterministic):
                return lambda obs: np.zeros((2, 5), np.int64)

        class Audit(observer):
            def __init__(self, slots, raw_reset):
                assert mode != "off" and len(stages) == prefix + len(observed)
                np.testing.assert_array_equal(raw_reset[:, 26], stage_resets[len(observed)])
                if observed:
                    assert counts(stages[prefix]) == first
                super().__init__(slots, raw_reset)
                observed.append(self)

            def step(self, terminated, truncated, raw_next):
                n = len(log["labels"])
                assert len(log["actions"]) == n + 1
                np.testing.assert_array_equal(raw_next[:, 26], script["rows"][n][2:])
                assert self is observed[-1]
                assert len(stages) == prefix + len(observed) - 1
                if mode == "fail" and n + 1 == fail_at:
                    raise RuntimeError("observer failure")
                super().step(terminated, truncated, raw_next)
                log["labels"].append("".join(k[0].upper() for k in self._labels))
                local_step = n % 4 + 1 if multi else n + 1
                assert sum(c.steps for c in self.snapshot().values()) == 2 * local_step

        def capture(*args):
            adv, ret = original_targets(*args)
            for name, tensor in (("adv", adv), ("ret", ret)):
                assert tensor.dtype == torch.float32 and not tensor.requires_grad
                log[name].append(tensor.tolist())
            if observed:
                log["stats"].append(counts(observed[-1].snapshot()))
            return adv, ret

        def evaluate(policy, ws, *args, **kwargs):
            fake = vector_env.KartSimVectorEnv(
                "eval", num_workers=1, envs_per_worker=2, workspace=ws
            )
            with closing(fake) as env:
                env.step(policy(env.reset()[0]))
            return ppo.Race("stuck", None, 0.0, 1)

        def transform(reward, term, trunc, info, following):
            following[:, 26] = -1  # Probe ordering; the fixed critic reads only column 0.
            return reward

        def noop(*args, **kwargs):
            return {}

        manifest = SimpleNamespace(
            FILENAME="unused",
            Throughput=ppo.run_manifest.Throughput,
            collect=lambda *a, **kw: {"envs": [], "command": {"args": {}}},
            collect_track=noop,
            write=noop,
            describe_vector_env=noop,
            eval_env_record=noop,
            provenance=noop,
            file_sha256=noop,
        )
        args = ppo.Args(
            track="learn",
            out=tmp_path / mode,
            init=Path("fake"),
            chain="race" if multi else "base",
            threads=1,
            num_workers=1,
            envs_per_worker=2,
            rollout=4,
            rounds=2,
            epochs=0,
            eval_every=1,
            gamma=script["gamma"],
            lam=script["lam"],
        )
        with monkeypatch.context() as m:
            m.setattr(ppo, "np", metrics)
            m.setattr(vector_env, "KRL1Process", Process)
            m.setattr(ppo, "runtime", SimpleNamespace(workspace=lambda *a: object()))
            m.setattr(ppo, "run_manifest", manifest)
            m.setattr(ppo, "load", lambda path: (Fixed(), {"state": script}))
            m.setattr(ppo, "Policy", None)
            m.setattr(ppo, "race", evaluate)
            m.setattr(ppo, "StartStats", Audit)
            m.setattr(ppo, "_rollout_targets", capture)
            m.setattr(
                torch.optim,
                "Adam",
                lambda *a, **k: SimpleNamespace(param_groups=[{}], state_dict=noop),
            )
            m.setattr(torch, "save", lambda payload, path: path.touch())
            options = {} if mode == "off" else {"start_stats": stages}
            try:
                result = ppo.train(
                    args, transfer_controls=True, reward_transform=transform, **options
                )
            except RuntimeError as exc:
                assert mode == "fail" and str(exc) == "observer failure"
                assert log["closed"] == (["eval", "learn", "learn"] if multi else ["eval", "learn"])
                assert log["actions"] == expected["actions"][:fail_at]
                assert log["labels"] == labels[: fail_at - 1]
                assert counts(observed[0].snapshot()) == first
                assert [counts(s) for s in stages[prefix:]] == ([first] if multi else [])
                if multi:
                    assert counts(observed[1].snapshot()) == {
                        "official": [0, 0, 1, 1],
                        "practice": [1, 1, 0, 1],
                        "unknown": [0] * 4,
                    }
                failure = (
                    {"sent": 6, "committed": 5, "completed_stages": 1, "evaluations": 1}
                    if multi
                    else expected["failure"]
                )
                assert failure == {
                    "sent": len(log["actions"]),
                    "committed": len(log["labels"]),
                    "completed_stages": len(stages) - prefix,
                    "evaluations": len(log["eval"]),
                }
            else:
                assert mode != "fail"
                assert result["decisions"] == 16 and result["totals"]["eval_races"] == 2
                assert "start_stats" not in result and len(log["eval"]) == 2
                assert log["closed"] == (
                    ["eval", "learn"] * 2 if multi else ["eval", "eval", "learn"]
                )
                for key in ("actions", "adv", "ret"):
                    assert log[key] == expected[key]
                snapshots = [first, second] if multi else expected["stats"]
                assert log["labels"] == (labels if mode == "on" else [])
                assert log["stats"] == (snapshots if mode == "on" else [])
                completed = snapshots if multi else snapshots[-1:]
                assert [counts(s) for s in stages[prefix:]] == (completed if mode == "on" else [])
        if seeded:
            assert stages[0] is sentinel and sentinel == {"prior": ppo.Counts(3, 1, 0, 7)}
        sites = [
            (sink, key) for sink in ("csv", "tracker") for key in ("entropies", "kls", "v_losses")
        ]
        assert [call[:2] for call in metrics.calls] == sites * (1 if mode == "fail" else 2)
        assert len({call[2] for call in metrics.calls}) == 6
        log["metrics"] = metrics.calls
        log["appended"] = [counts(s) for s in stages[prefix:]]
        assert len(log["warm"]) == 150
        print(mode, json.dumps(log, sort_keys=True))
        return log

    try:
        with torch.random.fork_rng(devices=[]):
            yield run
    finally:
        torch.set_num_threads(threads)
        np.random.set_state(rng)


def test_stats_on_off(drive):
    off, on = drive("off"), drive("on")
    for key in ("warm", "actions", "eval", "adv", "ret"):
        assert off[key] == on[key]


def test_stats_failure_stops(drive):
    drive("fail")


@pytest.mark.parametrize("seeded", [False, True])
def test_two_stages(drive, seeded):
    off = drive("off", multi=True)
    on = drive("on", multi=True, seeded=seeded)
    for key in ("warm", "actions", "eval", "adv", "ret"):
        assert off[key] == on[key]


def test_second_stage_failure(drive):
    drive("fail", multi=True, seeded=True)


def test_empty_mean_outside_trainer_is_an_error():
    probe = MetricProbe(test_stats_on_off)
    with pytest.raises(RuntimeWarning, match="Mean of empty slice"):
        probe.mean([])
