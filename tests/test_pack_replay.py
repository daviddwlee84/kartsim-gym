"""Check synchronization, seat identity and local spectator prerequisites."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pack_replay
    import pack_watch

    return pack_replay, pack_watch


def test_all_input_masks_and_odd_retirement(study):
    replay, _ = study
    masks = [replay.mask(i) for i in range(96)]
    assert len(set(masks)) == 96 and max(masks) < 128
    assert replay.mask(1) == 4 and replay.mask(2) == 8
    assert replay.mask(3) == 1 and replay.mask(6) == 2
    assert replay.mask(72) == 12
    assert replay.changes([[1], [2], [0]], 0, 3, 5) == [[0, 4], [2, 8], [3, 0]]


@pytest.fixture
def race(study):
    replay, _ = study
    slots = range(8)
    finish = [32, 48, 48, 48, 48, 48, 48, 48]
    bursts = [1, 0, 0, 0, 0, 0, 0, 0]
    commands = [[1] * 8, [0] + [2] * 7]
    frames = []
    visual = []
    for tick in (0, 2, 3):
        active = [tick * 16 < ms for ms in finish]
        distance = [float(i + tick) for i in slots]
        counts = bursts if tick else [0] * 8
        frames.append(
            {
                "tick": tick,
                "active": active,
                "route": distance,
                "bursts": counts,
                "ms": finish,
                "contacts": int(tick > 0),
                "rescues": [0] * 8,
            }
        )
        visual.append({"tick": tick, "cars": [[distance[i], counts[i]] for i in slots]})
    source = {"frames": frames, "commands": commands}
    data = {
        "format": "kart-race",
        "version": 1,
        "metadata": {
            "track": {"id": replay.TRACK},
            "kart": {"id": 0},
            "laps": 2,
            "tickMs": 16,
            "ticks": 3,
            "rules": {"collisions": True, "catchup": False, "slipstream": {"enabled": True}},
        },
        "participants": [{"slot": i, "id": f"ai-{i + 1}"} for i in slots],
        "standings": [
            {"rank": i + 1, "slot": i, "outcome": "finished", "raceMs": finish[i]} for i in slots
        ],
        "statistics": {"contacts": 1, "slipstreamCounts": bursts.copy()},
        "inputs": {
            "keys": list(replay.KEYS),
            "slots": [{"changes": replay.changes(commands, i, finish[i] // 16, 3)} for i in slots],
        },
        "events": [{"type": "slipstream-burst", "slot": 0, "timeMs": 16}],
        "state": {"columns": ["distance", "draftCount"]},
        "frames": visual,
    }
    return source, data


def test_exact_odd_tick_finish_and_ties(study, race):
    replay, _ = study
    result = replay.validate(*race)
    assert result["ticks"] == 3 and result["decisions"] == 2
    assert result["order"] == list(range(8))


@pytest.mark.parametrize(
    "field",
    ["identity", "time", "retirement", "keys", "frame", "distance", "contact", "draft", "rescues"],
)
def test_reject_drift(study, race, field):
    replay, _ = study
    source, data = race
    if field == "identity":
        data["participants"][1]["id"] = "ai-1"
    elif field == "time":
        data["standings"][0]["raceMs"] = 48
    elif field == "retirement":
        source["frames"][1]["active"][0] = True
    elif field == "keys":
        data["inputs"]["slots"][2]["changes"] = []
    elif field == "frame":
        data["frames"][1]["tick"] = 1
    elif field == "distance":
        data["frames"][1]["cars"][0][0] += 0.1
    elif field == "contact":
        data["statistics"]["contacts"] = 0
    elif field == "draft":
        data["events"] = []
    else:
        source["frames"][-1]["rescues"][0] = 1
    with pytest.raises(ValueError):
        replay.validate(source, data)


def test_local_resources_require_pin_and_full_files(study, tmp_path, monkeypatch):
    _, watch = study
    checkout = tmp_path / "upstream"
    packs = checkout / "mirror/p3553"
    packs.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(watch, "head_commit", lambda _: "other")
    with pytest.raises(ValueError, match="pin"):
        watch.spectator_resources(None, work, checkout)
    monkeypatch.setattr(watch, "head_commit", lambda _: watch.KARTSIM_COMMIT)
    for name in ("aaa.pk", "DataPack1_00000.rho5", f"track_{watch.TRACK}.rho"):
        (packs / name).write_bytes(b"x" * 300)
    (packs / "aaa.pk").write_bytes(b"short")
    with pytest.raises(ValueError, match="missing"):
        watch.spectator_resources(None, work, checkout)
    (packs / "aaa.pk").write_bytes(b"x" * 300)
    assert watch.spectator_resources(None, work, checkout) == work
    assert (work / "webclone/site").resolve() == packs.parent.resolve()
    monkeypatch.delenv("KARTSIM_ROOT", raising=False)
    ws = SimpleNamespace(site=packs.parent, root=work)
    assert watch.spectator_resources(ws, work, None) == work


def test_reader_rejects_changed_artifact(study, tmp_path, race):
    replay, watch = study
    source, data = race
    plan = {
        "pin": watch.KARTSIM_COMMIT,
        "actor": watch.PARENT,
        "track": watch.TRACK,
        "track_sha256": "road",
        "seats": 8,
        "collisions": True,
        "slipstream": True,
        "catchup": False,
        "tick_ms": 16,
        "repeat": 2,
    }
    summary = replay.validate(source, data)
    for name, field, value in [
        ("plan", "plan_sha256", plan),
        ("shared", "source_sha256", source),
        ("race", "replay_sha256", data),
    ]:
        summary[field] = replay.freeze(tmp_path / f"{name}.json", value)
    replay.freeze(tmp_path / "summary.json", summary)
    assert watch.verified_recording(tmp_path, "road") == tmp_path / "race.json"
    with pytest.raises(ValueError, match="setup"):
        watch.verified_recording(tmp_path, "other")
    (tmp_path / "race.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        watch.verified_recording(tmp_path, "road")


def test_local_replay_if_present(study):
    replay, watch = study
    root = replay.DEFAULT
    if not (root / "summary.json").is_file():
        pytest.skip("requires a local eight-seat recording")
    ws = replay.prepared_workspace()
    path = watch.verified_recording(root, replay.file_sha256(ws.track_file(replay.TRACK)))
    summary = json.loads((root / "summary.json").read_bytes())
    assert replay.check_reader(ws, path) == summary["reader"]
    assert (
        summary["reader"]["seats"] == 8
        and summary["reader"]["duration"] == max(summary["finish_ms"]) / 1000
    )
    assert summary["contacts"] == 261 and sum(summary["bursts"]) == 67
    assert summary["rescues"] == [0] * 8
