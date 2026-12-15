"""Run manifests without KartSim: pure core, collectors on fake files, model card."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import KARTSIM_COMMIT, hub, manifest, protocol, vector_env
from kartsim_gym.config import EnvConfig, preset
from kartsim_gym.vector_env import KartSimVectorEnv


def test_throughput_totals() -> None:
    counted = manifest.Throughput()
    counted.add(env_steps=100, num_envs=8, repeat=2)
    counted.add(env_steps=50, num_envs=8, repeat=1)
    totals = counted.totals(wall_clock_s=2.0)
    assert totals["env_steps"] == 150
    assert totals["decisions"] == 1200
    assert totals["physics_ticks"] == 100 * 8 * 2 + 50 * 8
    assert totals["simulated_s"] == pytest.approx(2000 * 0.016)
    assert totals["decisions_per_s"] == 600
    assert totals["physics_ticks_per_s"] == 1000
    assert totals["x_real_time"] == pytest.approx(16.0)


def _process(seed: int, engine: str = "js") -> dict:
    argv = EnvConfig().argv("t-track.1s", 4, seed, "train", 2)
    return manifest.process_record(
        seed=seed, engine=engine, argv=argv, num_envs=4, obs_dim=82, n_actions=96, lap_length=1234.5
    )


def test_env_record() -> None:
    config = preset("pace")
    record = manifest.env_record(
        label="pace",
        track="t",
        config=config,
        mode="train",
        engine_requested="native",
        engine_fallback=True,
        workers=2,
        envs_per_worker=4,
        laps=2,
        processes=[_process(700, "native"), _process(701, "js")],
    )
    assert record["engines"] == ["js", "native"]
    assert record["tick_ms"] == 16 and record["action_repeat"] == 2 and record["decision_ms"] == 32
    assert record["num_envs"] == 8
    assert record["header"] == {"obs_dim": 82, "n_actions": 96, "lap_length_m": 1234.5}
    assert record["headers_agree"] is True
    assert record["config"]["wall_speed_penalty"] == 0.3
    assert record["processes"][0]["argv"][3] == "700"


class FakeProcess:
    def __init__(self, workspace, track, num_envs, seed, config, **_):
        self.num_envs, self.seed, self.engine, self.laps, self.lap_length = (
            num_envs,
            seed,
            "js",
            2,
            100.0,
        )
        self.argv = config.argv(f"{track}-track.1s", num_envs, seed, "train", 2)
        self.header = protocol.Header(num_envs, 82, 96, 100.0)

    def reset(self):
        return np.zeros((self.num_envs, protocol.OBS_DIM), np.float32)

    def close(self):
        pass


def test_describe_vector_env(monkeypatch) -> None:
    monkeypatch.setattr(vector_env, "KRL1Process", FakeProcess)
    env = KartSimVectorEnv("t", num_workers=2, envs_per_worker=3, config="base", workspace=object())  # type: ignore[arg-type]
    env.reset(seed=4)
    record = manifest.describe_vector_env(env, "base")
    assert [p["seed"] for p in record["processes"]] == [400, 401]
    assert record["processes"][1]["argv"] == EnvConfig(gauge_reward=100.0).argv(
        "t-track.1s", 3, 401, "train", 2
    )
    assert record["laps"] == 2 and record["header"]["obs_dim"] == 82
    env.close()


def test_command_keeps_program_name_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["/opt/venv/bin/kartsim-gym", "bench", "--seconds", "1"])
    assert manifest.collect_command()["argv"] == ["kartsim-gym", "bench", "--seconds", "1"]


def test_redact_home() -> None:
    value = {"a": "/home/me/x", "b": ["/home/me", 1, None], "c": Path("/home/me/y")}
    assert manifest.redact(value, "/home/me") == {"a": "~/x", "b": ["~", 1, None], "c": "~/y"}
    assert manifest.redact("/x", "/") == "/x"


def _fake_workspace(tmp_path: Path) -> tuple[Path, Path]:
    client, packs = tmp_path / "client", tmp_path / "p3553"
    client.mkdir()
    packs.mkdir()
    (client / "t-track.1s").write_bytes(b"track bytes")
    (client / "t-track.json").write_text('{"name": "T", "laps": 2}')
    (client / "env-server.mjs").write_text("// bundle")
    (packs / "track_t.rho").write_bytes(b"pack")
    (packs / "track_t.rho.part").write_bytes(b"partial download")
    return client, packs


def test_collect_assets_hashes_only(tmp_path: Path) -> None:
    client, packs = _fake_workspace(tmp_path)
    record = manifest.collect_assets(client, packs, "t")
    assert record["track_1s_sha256"] == hashlib.sha256(b"track bytes").hexdigest()
    assert record["kart_profiles_json_sha256"] is None  # missing files are recorded as None
    assert record["packs"] == {
        "track_t.rho": {"size": 4, "sha256": hashlib.sha256(b"pack").hexdigest()}
    }
    assert b"track bytes".hex() not in json.dumps(record)


def test_assemble_write_load_validate(tmp_path: Path) -> None:
    client, packs = _fake_workspace(tmp_path)
    record = manifest.assemble(
        "train-ppo",
        command=manifest.collect_command(EnvConfig()),
        package=manifest.collect_package(),
        kartsim=manifest.collect_kartsim(None),
        host=manifest.collect_host(),
        assets=manifest.collect_assets(client, packs, "t"),
        envs=[
            manifest.env_record(
                label="base",
                track="t",
                config=preset("base"),
                mode="train",
                engine_requested="js",
                engine_fallback=False,
                workers=1,
                envs_per_worker=4,
                laps=2,
                processes=[_process(100)],
            )
        ],
        seeds={"torch": 1},
        totals={"decisions": 10},
        extra={"checkpoint": {"path": Path.home() / "x.pt"}},
    )
    assert manifest.validate(record) == []
    path = manifest.write(tmp_path / "run" / "manifest.json", record)
    loaded = manifest.load(path)
    assert loaded["format"] == manifest.FORMAT
    assert loaded["kartsim"]["pinned_commit"] == KARTSIM_COMMIT
    assert loaded["checkpoint"]["path"] == "~/x.pt"
    assert loaded["host"]["python"] and loaded["host"]["cpu_count"]
    assert loaded["kartsim_gym"]["version"]
    prov = manifest.provenance(loaded)
    assert prov["action_repeat"] == 2 and prov["presets"] == ["base"]
    assert prov["obs_dim"] == 82 and prov["decisions"] == 10


def test_load_rejects_other_json(tmp_path: Path) -> None:
    (tmp_path / "x.json").write_text('{"format": "other"}')
    with pytest.raises(ValueError):
        manifest.load(tmp_path / "x.json")
    assert "missing kind" in manifest.validate({"format": manifest.FORMAT})


def test_package_commit_only_from_own_work_tree() -> None:
    package = manifest.collect_package()
    assert set(package) == {"version", "commit", "dirty"}
    if package["commit"] is not None:
        assert len(package["commit"]) == 40 and isinstance(package["dirty"], bool)


def test_model_card_shows_provenance() -> None:
    prov = {
        "kartsim_gym_version": "0.1.0",
        "kartsim_gym_commit": "abc123-dirty",
        "kartsim_pinned_commit": KARTSIM_COMMIT,
        "kartsim_checkout_commit": "f" * 40,
        "engines": ["js"],
        "decision_ms": 32.0,
        "action_repeat": 2,
        "workers": 8,
        "envs_per_worker": 32,
        "presets": ["base", "pace", "polish"],
        "obs_dim": 82,
        "n_actions": 96,
        "lap_length_m": 1500.0,
        "track_1s_sha256": "deadbeef",
        "decisions": 1_000_000,
        "simulated_s": 32000.0,
        "wall_clock_s": 600.0,
    }
    card = hub.model_card("u/m", "t", {"deterministic_s": 100.0}, provenance=prov)
    assert "`abc123-dirty`" in card and f"(pin `{KARTSIM_COMMIT}`)" in card
    assert "base -> pace -> polish" in card and "1,000,000 decisions" in card
    assert "`deadbeef`" in card and "manifest.json" in card
    plain = hub.model_card("u/m", "t", {})
    assert f"`{KARTSIM_COMMIT}`" in plain and "manifest.json" not in plain


def test_card_provenance_from_folder(tmp_path: Path) -> None:
    assert hub.card_provenance(tmp_path) is None
    record = manifest.assemble(
        "train-sb3", command={}, package={"version": "1"}, kartsim={}, host={}
    )
    manifest.write(tmp_path / "manifest.json", record)
    assert hub.card_provenance(tmp_path)["kind"] == "train-sb3"  # type: ignore[index]


def test_hub_push_dry_run_shows_provenance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from kartsim_gym.cli import main

    (tmp_path / "best.pt").write_bytes(b"x")
    record = manifest.assemble(
        "train-ppo", command={}, package={"version": "1"}, kartsim={"pinned_commit": "p"}, host={}
    )
    manifest.write(tmp_path / "manifest.json", record)
    assert main(["hub-push", str(tmp_path), "--dry-run"]) == 0
    captured = capsys.readouterr()
    assert "manifest.json" in captured.err
    assert json.loads(captured.out)["provenance"]["kartsim_pinned_commit"] == "p"
