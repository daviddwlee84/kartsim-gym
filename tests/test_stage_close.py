"""Zero-update, two-stage coverage of diagnostic lifetimes and stage cleanup."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kartsim_gym import protocol, vector_env
from test_new_diag import bits, obs, ppo, sd, torch
from test_start_hook import MetricProbe, counts

data = json.loads(Path(__file__).with_name("stage_input.json").read_text())
exp = json.loads(Path(__file__).with_name("stage_expected.json").read_text())


def drive(m, out, *, limit=4, keep=False, fault=None):
    warm, sent, resets, closed, workers = [], [], [], [], []
    built, labels, visits, results, snapshots = [], [], [], [], []
    error = RuntimeError(fault)
    targets = ppo._rollout_targets
    probe = MetricProbe(ppo._train)

    class Env(vector_env.KartSimVectorEnv):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.number = len(closed) + 1

        def close(self, **kw):
            closed.append(self.number)
            super().close(**kw)
            if self.number == 2:
                if fault == "double":
                    raise OSError("close failed")
                if fault == "close":
                    raise error

    class Process:
        engine, laps, lap_length = "fake", 1, 100.0

        def __init__(self, ws, track, size, *args, **kw):
            assert track == "learn" and size == 2
            self.steps = np.zeros(2, np.int32)

        def reset(self):
            self.steps.fill(0)
            self.warming = not resets
            resets.append(data["resets"][len(resets)])
            if len(resets) == 3 and fault == "reset":
                raise error
            return obs(resets[-1])

        def step_async(self, a):
            (warm if self.warming else sent).append(a.tolist())

        def step_wait(self):
            row = [".", "."] if self.warming else data["rows"][len(sent) - 1]
            cut = np.array([s != "." for s in row])
            self.steps += 1
            steps = self.steps.copy()
            self.steps[cut] = 0
            final = obs("UU")
            final[:, 0] = [float(s.split(":")[1]) if s != "." else 0 for s in row]
            return protocol.StepBlock(
                obs=obs([s[-1] if s != "." else "U" for s in row]),
                final_obs=final,
                reward=np.full(2, data["reward"], np.float32),
                done=cut.astype(np.int8) * 2,
                outcome=cut.astype(np.int8) * 5,
                progress=np.zeros(2, np.float32),
                steps=steps,
                race_ms=(steps * 32).astype(np.float32),
            )

        def close(self):
            workers.append(len(closed))

    class Fixed:
        actor = (NS(weight=np.zeros(1)),)

        def parameters(self):
            return ()

        def state_dict(self):
            return {}

        def value(self, x):
            return x[:, 0]

        def act(self, x):
            a = torch.zeros((2, 5), dtype=torch.long)
            a[:, 0] = (torch.arange(2) + len(sent)) % 3
            return a, torch.zeros(2), self.value(x)

        def update_norm(self, x):
            if fault == "after_target" and len(results) == 3:
                raise error

        def as_policy(self, deterministic):
            return None

    class Starts(ppo.StartStats):
        def __init__(self, n, raw):
            expected = data["resets"][len(labels) + 1]
            np.testing.assert_array_equal(raw, obs(expected))
            labels.append(expected)
            super().__init__(n, raw)

        def step(self, terminated, truncated, raw):
            visits.append(len(sent))
            row = data["rows"][len(sent) - 1]
            np.testing.assert_array_equal(raw, obs([s[-1] if s != "." else "U" for s in row]))
            super().step(terminated, truncated, raw)

    class Sink(sd.Diagnostics):
        def publish(self, item):
            if item.round == 3 and fault == "publish":
                raise error
            super().publish(item)
            if item.round == 3 and fault == "after_append":
                raise error

    sink = Sink(round_limit=limit if limit is not None else 4)

    class Diagnostic(sd.Sparse):
        def __init__(self, sink, number):
            built.append(number)
            if number == 3 and fault == "construct":
                raise error
            super().__init__(sink, number)

        def capture(self, scaled):
            if self.round_number == 3 and fault in ("capture", "double"):
                raise error
            super().capture(scaled)

        def finish(self, *a):
            if self.round_number == 3 and fault == "finish":
                raise error
            assert [list(x) for x in sd.record.iter_unpack(self.events)] == exp["events"][
                self.round_number - 1
            ]
            super().finish(*a)

    def transform(reward, term, cut, info, following):
        if keep or (limit is not None and sink.overflow_at is None):
            assert visits[-1] == len(sent)
        following[:, 26] = -1
        return reward

    def capture(*a, **kw):
        adv, ret = targets(*a, **kw)
        assert (
            bits(adv)
            == bits(ret)
            == bits(torch.tensor(exp["old"][len(results)], dtype=torch.float32))
        )
        results.append((bits(adv), bits(ret)))
        return adv, ret

    def noop(*a, **kw):
        return {}

    m.setattr(ppo, "np", probe)
    m.setattr(ppo, "KartSimVectorEnv", Env)
    m.setattr(vector_env, "KRL1Process", Process)
    m.setattr(
        ppo,
        "run_manifest",
        NS(
            FILENAME="unused",
            Throughput=ppo.run_manifest.Throughput,
            collect=lambda *a, **k: {"envs": [], "command": {"args": {}}},
            collect_track=noop,
            write=noop,
            describe_vector_env=noop,
            eval_env_record=noop,
            provenance=noop,
            file_sha256=noop,
        ),
    )
    m.setattr(ppo, "runtime", NS(workspace=lambda tracks: object()))
    m.setattr(ppo, "load", lambda path: (Fixed(), {"state": data}))
    m.setattr(ppo, "Policy", None)
    m.setattr(ppo, "StartStats", Starts)
    m.setattr(ppo, "Sparse", Diagnostic)
    m.setattr(ppo, "_rollout_targets", capture)
    m.setattr(ppo, "race", lambda *a, **kw: ppo.Race("stuck", None, 0.0, 1))
    m.setattr(torch.optim, "Adam", lambda *a, **k: NS(param_groups=[{}], state_dict=noop))
    m.setattr(torch, "save", lambda payload, path: path.touch())
    args = ppo.Args(
        track="learn",
        out=out,
        init=Path("fake"),
        chain="race",
        seed=data["seed"],
        threads=1,
        num_workers=1,
        envs_per_worker=2,
        rollout=data["rollout"],
        rounds=data["rounds"],
        epochs=0,
        eval_every=1,
        gamma=data["gamma"],
        lam=data["lam"],
    )
    tracker = NS(log_params=noop, log_metrics=noop, log_artifact=noop)
    options = {"sparse_stats": sink} if limit is not None else {}
    if keep:
        options["start_stats"] = snapshots
    try:
        summary = ppo._train(args, tracker, transform, transfer_controls=True, **options)
    except RuntimeError as exc:
        assert fault and exc is error
        if fault == "double":
            assert "OSError" in exc.__notes__[0]
    else:
        assert fault is None and summary["rounds"] == 4 and len(probe.calls) == 24
    assert resets == data["resets"] and len(warm) == 150
    assert closed == workers == [1, 2]
    assert sent == exp["actions"][: exp["failure_sent"].get(fault, 8)]
    completed = 4 if not fault or fault == "close" else (3 if fault == "after_target" else 2)
    assert len(results) == completed
    assert [counts(x) for x in snapshots] == (exp["stats"][: 1 if fault else 2] if keep else [])
    if limit is not None and completed > limit:
        assert sink.records == [] and sink.overflow_at == limit + 1
    else:
        assert sink.overflow_at is None
        assert sink.records == [
            sd.Targets(
                i + 1, 4, len(exp["events"][i]), "changed" if i else "no_events", *exp["five"][i]
            )
            for i in range(completed if limit is not None else 0)
        ]
    if not fault:
        last = min(4, limit + 1) if limit is not None else 0
        assert built == list(range(1, last + 1))
        monitored = 8 if keep else 2 * last
        assert visits == list(range(1, monitored + 1))
        assert len(labels) == (monitored + 3) // 4
    print(
        "fault",
        fault,
        "limit",
        limit,
        "keep",
        keep,
        "closed",
        closed,
        "warm",
        len(warm),
        "sent",
        sent,
        "labels",
        labels,
        "visits",
        visits,
        "built",
        built,
        "records",
        sink.records,
        "overflow",
        sink.overflow_at,
        "snapshots",
        [counts(x) for x in snapshots],
        "adv_ret_bytes",
        [(a.hex(), b.hex()) for a, b in results],
    )
    return warm, sent, results


def test_two_stage_equivalence(monkeypatch, tmp_path):
    with monkeypatch.context() as m:
        baseline = drive(m, tmp_path / "off", limit=None)
    for limit, keep in [(4, True), (1, False), (1, True), (0, False)]:
        with monkeypatch.context() as m:
            assert drive(m, tmp_path / f"{limit}-{keep}", limit=limit, keep=keep) == baseline


@pytest.mark.parametrize("fault", exp["failure_sent"])
def test_cleanup(monkeypatch, tmp_path, fault):
    drive(monkeypatch, tmp_path, keep=True, fault=fault)


def test_failed_overflow_publish(monkeypatch, tmp_path):
    drive(monkeypatch, tmp_path, limit=2, keep=True, fault="after_append")
