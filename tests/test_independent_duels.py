"""Offline tests for the independent-rival grid and input checks."""

import json
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def duels(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import independent_duels

    return independent_duels


def test_common_finishers_and_clean_opportunities(duels):
    rows = []
    for seed, rival, slot, (reward, mode) in product(duels.SEEDS, duels.RIVALS, (0, 1), duels.ARMS):
        rows.append(
            {
                "seed": seed,
                "rival": rival,
                "slot": slot,
                "reward": reward,
                "mode": mode,
                "ms": {"driver": 10, "rival": 12},
                "winner": "driver",
                "contacts": 3,
                "draft_bursts": 1,
                "behavior": {
                    "joint": 60,
                    "behind": 30,
                    "following": 20,
                    "bouts": 1,
                    "pass": [
                        {"status": "scored", "success": True, "clean": False},
                        {"status": "scored", "success": True, "clean": True},
                        {"status": "scored", "success": False, "clean": True},
                        {"status": "short"},
                        {"status": "interrupted"},
                    ],
                    "retain": [],
                },
            }
        )
    rows[0]["ms"]["rival"] = None  # play calls this a driver win
    rows[7]["ms"]["driver"] = None
    rows[7]["winner"] = "rival"
    rows[9].update(winner="tie", ms={"driver": 10, "rival": 10})
    cells = duels.metrics(rows)
    assert cells["own-visible"]["wins"] == cells["own-visible"]["both_finished"] == 11
    assert cells["own-visible"]["rival_dnf"] == cells["contact-masked"]["driver_dnf"] == 1
    assert cells["own-masked"]["ties"] == cells["own-masked"]["win_headroom"] == 1
    assert not cells["own-masked"]["win_ceiling"]
    assert cells["contact-visible"]["win_ceiling"]
    for cell in cells.values():
        assert (cell["starts"], cell["contacts"], cell["common_contacts"]) == (12, 36, 30)
        assert cell["common"] == cell["draft_bursts"] == cell["bouts"] == 10
        assert (cell["following"], cell["behind"]) == (200, 300)
        assert cell["pass"] == {
            "short": 10,
            "interrupted": 10,
            "opportunities": 30,
            "success": 20,
            "clean_opportunities": 20,
            "clean_success": 10,
            "clean_rate": 0.5,
        }
        assert cell["retain"]["clean_rate"] is None
    for invalid in (rows[:-1], [*rows, rows[0]], [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError, match="grid"):
            duels.metrics(invalid)
    for row in rows:
        row["ms"]["rival"] = None
    for cell in duels.metrics(rows).values():
        assert not cell["win_ceiling"] and cell["win_rate"] is None
        assert cell["wins"] == cell["ties"] == cell["common"] == cell["pass"]["opportunities"] == 0


def dump(path, data):
    path.write_text(json.dumps(data))


@pytest.fixture
def panel(tmp_path, duels):
    ws = SimpleNamespace(
        upstream=SimpleNamespace(commit=duels.KARTSIM_COMMIT), track_file=tmp_path.joinpath
    )
    for track in duels.BASE:
        ws.track_file(track).write_text(track)
    sources = {"single": [duels.TRACK], "eight": list(duels.BASE)}
    plan = {
        "schema": "scratch-pair-v1",
        "pin": duels.KARTSIM_COMMIT,
        "seeds": {"single": 141, "eight": 142},
        "rounds": 128,
        "parent": None,
        "hashes": {t: duels.file_sha256(ws.track_file(t)) for t in duels.BASE},
        "sources": sources,
    }
    dump(tmp_path / "plan.json", plan)
    summary = {}
    for name, tracks in sources.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "last.pt").write_text(name)  # not deserializable; digest only
        duels.torch.save(duels.ppo.Policy().state_dict(), folder / "actor.pt")
        summary[name] = {
            "decisions": 5242880,
            "actor_sha256": duels.file_sha256(folder / "actor.pt"),
            "sha256": duels.file_sha256(folder / "last.pt"),
        }
        dump(
            folder / "summary.json",
            {
                "track": duels.TRACK,
                "rounds": 128,
                "decisions": 5242880,
                "decisions_by_track": dict.fromkeys(tracks, 5242880 // len(tracks)),
            },
        )
    dump(tmp_path / "summary.json", summary)
    return ws, duels.ppo.Policy()


@pytest.mark.parametrize("fault", ["parent", "hashes", "seeds", "split", "last", "actor", "clone"])
def test_reject_scratch_drift(duels, panel, tmp_path, fault):
    ws, base = panel
    if fault in ("parent", "hashes", "seeds"):
        path = tmp_path / "plan.json"
        plan = json.loads(path.read_text())
        dump(path, {**plan, fault: "changed"})
    elif fault == "split":
        path = tmp_path / "eight/summary.json"
        dump(path, {**json.loads(path.read_text()), "decisions_by_track": {duels.TRACK: 5242880}})
    elif fault == "clone":
        actor = tmp_path / "single/actor.pt"
        duels.torch.save(base.state_dict(), actor)
        path = tmp_path / "summary.json"
        summary = json.loads(path.read_text())
        summary["single"]["actor_sha256"] = duels.file_sha256(actor)
        dump(path, summary)
    else:
        (tmp_path / "single" / f"{fault}.pt").write_text("changed")
    with pytest.raises(ValueError):
        duels.scratch(tmp_path, ws, base, set())


def test_contradictory_manifest_and_invalid_state(duels, panel, tmp_path):
    ws, base = panel
    args = {"init": "parent.pt", "seed": 141}
    dump(tmp_path / "single/manifest.json", {"command": {"args": args}})
    with pytest.raises(ValueError, match="init"):
        duels.scratch(tmp_path, ws, base, set())
    state = base.state_dict()
    state["obs_var"][0] = -1
    with pytest.raises(ValueError, match="tensors"):
        duels.policy(state)


def test_adapter_provenance(duels, monkeypatch, tmp_path):
    base = duels.ppo.Policy()
    model = duels.PackPolicy(base, (7, 8))
    folder = tmp_path / "121-visible"
    folder.mkdir()
    shared = {
        "pin": duels.KARTSIM_COMMIT,
        "track": duels.TRACK,
        "rounds": 128,
        "rollout": 128,
        "contact_cost": 0.05,
        "relative": False,
    }
    plan = {
        **shared,
        "schema": "matched-duels-v1",
        "seeds": [121],
        "evaluation_seed": 999,
        "sources": {"parent": duels.PARENT, "trainer": duels.TRAINER},
    }
    dump(tmp_path / "plan.json", plan)
    settings = {
        **shared,
        "schema": "pack-ppo-v1",
        "seed": 121,
        "racers": 2,
        "blind": False,
        "epochs": 4,
        "parent_sha256": duels.PARENT,
        "opponents_sha256": [duels.TRAINER],
        "peer_shape": (7, 8),
    }
    path = folder / "last.pt"
    duels.torch.save({**settings, "model": model.state_dict()}, path)
    digest = duels.file_sha256(path)
    monkeypatch.setitem(duels.FINALS, (121, "contact"), digest)
    meta = {**settings, "last_sha256": digest, "active_decisions": 16384, "updates": 512}
    dump(folder / "summary.json", meta)
    loaded, _ = duels.adapter(tmp_path, 121, "contact", base)
    assert not loaded.blind and not loaded.training
    with pytest.raises(ValueError, match="frozen parent"):
        duels.adapter(tmp_path, 121, "contact", duels.ppo.Policy())
    for key, value in (("contact_cost", 0), ("parent_sha256", "other"), ("blind", True)):
        dump(folder / "summary.json", {**meta, key: value})
        with pytest.raises(ValueError, match=key):
            duels.adapter(tmp_path, 121, "contact", base)
    dump(folder / "summary.json", meta)
    path.write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        duels.adapter(tmp_path, 121, "contact", base)


def test_local_r12_inputs_if_available(duels):
    runs = Path(__file__).parents[1] / "runs"
    init = runs / "r2-state-a-send/init.pt"
    if not init.exists() or not all((runs / f"r12-contact-{b}/out").exists() for b in "ab"):
        pytest.skip("private R12 inputs not present")
    saved = duels.torch.load(
        duels.checked(init, duels.PARENT), weights_only=True, map_location="cpu"
    )
    base = duels.policy(saved["policy"])
    for seed, reward in product(duels.SEEDS, duels.COSTS):
        batch = "b" if seed == 122 else "a"
        root = runs / f"r12-contact-{batch}/out/seed-{seed}/{reward}"
        duels.adapter(root, seed, reward, base)


def test_mocked_grid(duels, monkeypatch, tmp_path, panel):
    ws, base = panel
    init = tmp_path / "init.pt"
    duels.torch.save({"policy": base.state_dict()}, init)
    monkeypatch.setattr(duels, "PARENT", duels.file_sha256(init))
    monkeypatch.setattr(duels.runtime, "workspace", lambda *a, **kw: ws)
    monkeypatch.setattr(duels.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(duels, "PackEnv", lambda **kw: nullcontext(kw))
    calls = []

    def fake_adapter(root, seed, reward, parent):
        batch = "b" if seed == 122 else "a"
        assert root == Path(f"runs/r12-contact-{batch}/out/seed-{seed}/{reward}")
        return (seed, reward), {"parent": duels.PARENT}

    def fake_play(race, model, opponent, slot, mode):
        assert race.env["slipstream"] and race.env["collisions"] and race.env["racers"] == 2
        assert race.slot == slot and not race.presence
        calls.append((model, opponent, slot, mode))
        return {
            "mode": mode,
            "slot": slot,
            "ms": {"driver": 10, "rival": 20},
            "winner": "driver",
            "contacts": 0,
            "draft_bursts": 0,
        }

    monkeypatch.setattr(duels, "adapter", fake_adapter)
    monkeypatch.setattr(duels, "play", fake_play)
    out = tmp_path / "out"
    duels.run(tmp_path, out, init)
    report = json.loads((out / "summary.json").read_text())
    assert len(report["rows"]) == len(set(calls)) == 48
    assert report["all"]["own-visible"]["starts"] == 12
    assert report["seeds"]["123"]["contact-visible"]["starts"] == 4
    assert report["rivals"]["eight"]["contact-masked"]["starts"] == 6
    with pytest.raises(FileExistsError):
        duels.run(tmp_path, out, init)


@pytest.mark.parametrize("slot", [0, 1])
def test_prefix_only_holds_focal_steering_until_release(duels, slot):
    import numpy as np
    from head_start import prefix_action

    obs = {"state": np.zeros((2, 82))}
    rival = np.ones((2, 5), int)

    def opponent(x):
        return rival

    def expert(x):
        return np.array([[2, 1, 0, 1, 1]])

    for i in (31, 32):
        commands = prefix_action(obs, expert, opponent, slot, 32, i)
        assert commands[slot].tolist() == ([0] * 5 if i == 31 else [2, 1, 0, 1, 1])
        assert (commands[1 - slot] == 1).all() and (rival == 1).all()
