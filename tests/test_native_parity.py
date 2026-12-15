"""The C++ engine answers exactly like the JS reference: same config, seed and actions, same bytes.

Needs a workspace with the native engine built (``kartsim-gym setup --native``); skipped
otherwise, or failed when ``KARTSIM_GYM_REQUIRE_NATIVE=1`` (``just parity``, CI).
``KARTSIM_GYM_PARITY_CHECKPOINT`` (a best.pt or ``hf://...``) adds a timed race of that policy.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from kartsim_gym import actions, backend, build, config
from kartsim_gym._upstream import Upstream
from kartsim_gym.evaluate import race

TRACK = "village_R01"
STEPS = 1500
FIELDS = ("obs", "final_obs", "reward", "done", "outcome", "progress", "steps", "race_ms")
# (id, config, mode, races, seed): the reward presets and both modes, several races each.
CASES = [
    ("base-train", config.EnvConfig(), "train", 16, 1),
    ("pace-train", config.preset("pace"), "train", 8, 7),
    ("polish-train", config.preset("polish"), "train", 8, 11),
    ("eval", config.EnvConfig(), "eval", 4, 999),
]


@pytest.fixture(scope="module")
def native(workspace):
    if not workspace.native_binary.is_file():
        message = "native engine not built; run `kartsim-gym setup --native`"
        if os.environ.get("KARTSIM_GYM_REQUIRE_NATIVE") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return workspace


def _first_difference(step: int, name: str, js: np.ndarray, cpp: np.ndarray) -> str:
    """Where two arrays first differ, with both values bit for bit."""
    index = next(
        i
        for i, (a, b) in enumerate(zip(js.ravel(), cpp.ravel(), strict=True))
        if a.tobytes() != b.tobytes()
    )
    where = np.unravel_index(index, js.shape)
    a, b = js.ravel()[index], cpp.ravel()[index]
    return (
        f"step {step}: {name}{list(map(int, where))} js={a!r} ({a.tobytes().hex()}) "
        f"native={b!r} ({b.tobytes().hex()})"
    )


@pytest.mark.kartsim
@pytest.mark.parametrize(("case", "cfg", "mode", "n", "seed"), CASES, ids=[c[0] for c in CASES])
def test_native_matches_js(native, case, cfg, mode, n, seed) -> None:
    rng = np.random.default_rng(seed)
    acts = actions.encode(np.stack([rng.integers(0, h, (STEPS, n)) for h in actions.HEADS], -1))
    js = backend.KRL1Process(native, TRACK, n, seed, cfg, mode=mode, engine="js")
    cpp = backend.KRL1Process(native, TRACK, n, seed, cfg, mode=mode, engine="native")
    try:
        assert (js.engine, cpp.engine) == ("js", "native")
        assert js.header == cpp.header
        js_obs, cpp_obs = js.reset(), cpp.reset()
        assert js_obs.tobytes() == cpp_obs.tobytes(), _first_difference(
            -1, "reset", js_obs, cpp_obs
        )
        episodes = 0
        for step, a in enumerate(acts):
            js_block, cpp_block = js.step(a), cpp.step(a)
            for name in FIELDS:
                x, y = getattr(js_block, name), getattr(cpp_block, name)
                assert x.tobytes() == y.tobytes(), _first_difference(step, name, x, y)
            episodes += int(np.count_nonzero(js_block.done))
        assert js.telemetry() == cpp.telemetry()
        assert episodes > 0, "no race ended: the autoreset path was not compared"
    finally:
        js.close()
        cpp.close()


@pytest.mark.kartsim
def test_native_race_time_matches_js(native) -> None:
    spec = os.environ.get("KARTSIM_GYM_PARITY_CHECKPOINT")
    if not spec:
        pytest.skip("set KARTSIM_GYM_PARITY_CHECKPOINT to a best.pt (or hf://...) to race it")
    pytest.importorskip("torch")
    from kartsim_gym.cli.commands import _policies, _resolve_checkpoint

    policy, _ = _policies(_resolve_checkpoint(spec))
    js = race(policy, native, TRACK, engine="js")
    cpp = race(policy, native, TRACK, engine="native")
    assert cpp.engine == "native"
    assert (cpp.outcome, cpp.seconds, cpp.progress) == (js.outcome, js.seconds, js.progress), (
        f"js {js.outcome} {js.seconds} s, native {cpp.outcome} {cpp.seconds} s"
    )
    assert cpp.actions == js.actions
    assert cpp.telemetry == js.telemetry


def test_sync_native_copies_sources_but_not_build_outputs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(build, "_USER_NATIVE_DIR", None)
    native = tmp_path / "KartSim" / "kart-native"
    for name in ("src/server.cpp", "tools/dump-scene.ts", "build.sh", "build/kart-native-env"):
        (native / name).parent.mkdir(parents=True, exist_ok=True)
        (native / name).write_text(name)
    ws = build.Workspace(Upstream(tmp_path / "KartSim", None), tmp_path / "work")
    assert ws.sync_native() == tmp_path / "work" / "kart-native"
    assert (ws.native_dir / "src" / "server.cpp").read_text() == "src/server.cpp"
    assert (ws.native_dir / "build.sh").is_file()
    assert not ws.native_binary.exists()


def test_native_ksv_is_refused_not_downgraded(tmp_path) -> None:
    with pytest.raises(ValueError, match="JS engine only"):
        race(lambda obs: obs, None, TRACK, engine="native", ksv=tmp_path / "x.ksv")  # type: ignore[arg-type]
