import json
import math
from collections import Counter
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kartsim_gym import protocol, vector_env
from test_start_hook import MetricProbe

torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)
ppo = import_module("kartsim_gym.baselines.ppo")
sd = import_module("kartsim_gym.baselines.sparse_diag")

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "tests/diag_input.json").read_text())
exp = json.loads((root / "tests/diag_expected.json").read_text())


def obs(chars):
    a = np.zeros((2, protocol.OBS_DIM), np.float32)
    a[:, 26] = [{"O": 1, "P": 0, "U": -1}[s] for s in chars]
    return a


def bits(x):
    assert x.dtype == torch.float32 and x.device.type == "cpu"
    return x.numpy().tobytes()


def run(mode, m, tmp_path):
    enabled = mode == "on"
    actions = []
    calls = Counter()
    trace = []
    sink = sd.Diagnostics()
    rows = iter(data["rows"])
    targets = ppo._rollout_targets
    reward = ppo._rollout_reward
    algorithm = sd.sparse
    labels = list(data["initial"])
    refs = []
    keys = []
    checked = []
    closed = []

    class Process:
        engine, laps, lap_length = "fake", 1, 100.0

        def __init__(self, ws, track, size, *args, **kw):
            assert size == 2 and track == "learn"
            self.steps = np.zeros(2, np.int32)

        def reset(self):
            return obs(data["initial"])

        def step_async(self, a):
            actions.append(a.tolist())

        def step_wait(self):
            row = next(rows)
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
            closed.append(self)

    class Fixed:
        actor = (NS(weight=np.zeros(1)),)

        def parameters(self):
            return ()

        def state_dict(self):
            return {}

        def update_norm(self, x):
            calls["update_norm"] += 1

        def value(self, x):
            calls["value"] += 1
            trace.append(x[:, 0].tolist())
            return x[:, 0]

        def act(self, x):
            calls["act"] += 1
            a = torch.zeros(2, 5, dtype=torch.long)
            a[:, 0] = (torch.arange(2) + len(actions)) % 3
            return a, torch.zeros(2), self.value(x)

        def as_policy(self, *args):
            calls["as_policy"] += 1
            return None

    def scale(policy, a, state, acc, r, term, cut, info, **kw):
        j = len(refs)
        assert bool(kw) == enabled and (r == 2).all()
        # Test-only dense counterfactual, from a fresh scaled row and independent old labels.
        row = torch.full((2,), float(exp["scaled"]))
        for i, s in enumerate(data["rows"][j]):
            if s != ".":
                if labels[i] != "O":
                    row[i] += float(s.split(":")[1]) * a.gamma
                labels[i] = s[-1]
        refs.append(row)
        result = reward(policy, a, state, acc, r, term, cut, info, **kw)
        assert state["ret_var"] == 4 and np.all(
            (r / (state["ret_var"] ** 0.5 + 1e-8)).astype(np.float32) == 1
        )
        return result

    def audit(a, rew, done, val, last, adv, ret, events):
        h = len(sink.records)
        packed = [list(rec) for rec in sd.record.iter_unpack(events)]
        assert packed == exp["events"][h]
        before = list(map(bits, (rew, done, val, last, adv, ret)))

        def inspect(t, g, d, live):
            checked.append((h, t, bits(g), bits(d), live.tolist()))

        result = algorithm(a, rew, done, val, last, adv, ret, events, inspect)
        assert before == list(map(bits, (rew, done, val, last, adv, ret)))
        print("events", h, packed, "five", result)
        return result

    def capture(policy, a, x, rew, done, val, **kw):
        h = len(keys)
        assert bool(kw) == enabled
        adv, ret = targets(policy, a, x, rew, done, val, **kw)
        assert bits(adv) == bits(ret) == bits(torch.tensor(exp["old"][h], dtype=torch.float32))
        keys.append((bits(adv), bits(ret)))
        if enabled:
            # Fresh test-only target calls; no Fixed or training counters involved.
            stub = NS(value=lambda z: z[:, 0])
            baseline, _ = targets(stub, a, x, rew, done, val)
            other, _ = targets(stub, a, x, torch.stack(refs[-a.rollout :]), done, val)
            diff = other - baseline
            assert bits(adv) == bits(baseline) and bits(other) == bits(
                torch.tensor(exp["alt"][h], dtype=torch.float32)
            )
            assert checked[-a.rollout :] == [
                (h, t, bits(other[t]), bits(diff[t]), exp["mask"][h][t])
                for t in reversed(range(a.rollout))
            ]
            d = diff.flatten().tolist()
            full = [
                math.fsum(d),
                math.fsum(map(abs, d)),
                math.fsum(y * y for y in d),
                sum(map(sum, exp["mask"][h])),
                sum(y != 0 for y in d),
            ]
            assert sink.records[h] == sd.Targets(h + 1, 6, len(exp["events"][h]), "changed", *full)
            assert full == exp["five"][h]
            print("full", h, other.tolist(), diff.tolist(), full)
        print(
            mode,
            h,
            "rew",
            rew.tolist(),
            "adv",
            adv.tolist(),
            "ret",
            ret.tolist(),
            "bytes",
            bits(adv).hex(),
            bits(ret).hex(),
        )
        return adv, ret

    def noop(*args, **kwargs):
        return {}

    probe = MetricProbe(ppo._train)
    m.setattr(ppo, "np", probe)
    m.setattr(ppo, "runtime", NS(workspace=lambda tracks: object()))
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
    m.setattr(vector_env, "KRL1Process", Process)
    m.setattr(ppo, "load", lambda path: (Fixed(), {"state": data}))
    m.setattr(ppo, "Policy", None)
    m.setattr(ppo, "race", lambda *a, **k: ppo.Race("stuck", None, 0.0, 1))
    m.setattr(ppo, "_rollout_reward", scale)
    m.setattr(ppo, "_rollout_targets", capture)
    m.setattr(sd, "sparse", audit)
    m.setattr(torch.optim, "Adam", lambda *a, **k: NS(param_groups=[{}], state_dict=noop))
    m.setattr(torch, "save", lambda payload, path: path.touch())
    args = ppo.Args(
        track="learn",
        out=tmp_path / mode,
        init=Path("fake"),
        chain="base",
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
    options = {"sparse_stats": sink} if enabled else {}
    result = ppo._train(args, tracker, **options)
    assert len(closed) == 1 and sink.overflow_at is None
    assert result["decisions"] == 12 and result["rounds"] == len(keys) == 2
    assert len(probe.calls) == 12 and dict(calls) == exp["calls"]
    assert len(sink.records) == (2 if enabled else 0) and len(checked) == (6 if enabled else 0)
    assert actions == exp["actions"]
    print(
        mode,
        "sent",
        actions,
        "calls",
        dict(calls),
        "values",
        trace,
        "empty_means",
        len(probe.calls),
    )
    return actions, calls, trace, keys


def test_new_diag(monkeypatch, tmp_path):
    assert Path(ppo.__file__).resolve() == root / "src/kartsim_gym/baselines/ppo.py"
    with monkeypatch.context() as m:
        off = run("off", m, tmp_path)
    with monkeypatch.context() as m:
        on = run("on", m, tmp_path)
    assert off == on
    print("PASS equal actions, calls, value inputs, raw adv and ret bytes")
