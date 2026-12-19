"""Offline two-driver development probe. No opponent inputs or policy updates."""

from __future__ import annotations

import hashlib
import json
import tempfile
from itertools import product
from pathlib import Path

import tyro

from kartsim_gym import KARTSIM_COMMIT, fingering, runtime
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"


def winner(times):
    finished = {name: ms for name, ms in times.items() if ms is not None}
    if not finished:
        return "no_finish"
    if len(finished) == 2 and len(set(finished.values())) == 1:
        return "tie"
    return min(finished, key=finished.__getitem__)


def extract(data, order, contact, draft):
    meta = data["metadata"]
    rules = meta["rules"]
    if (
        [p["id"] for p in data["participants"]] != list(order)
        or rules["collisions"] != contact
        or rules["slipstream"]["enabled"] != draft
        or rules["catchup"]
        or meta["kart"]["id"] != 0
        or meta["track"]["id"] != TRACK
        or meta["laps"] != 2
        or sorted(row["slot"] for row in data["standings"]) != list(range(len(order)))
    ):
        raise ValueError("unexpected grid, finishers or rules")
    cars = {}
    for row in data["standings"]:
        slot = row["slot"]
        ms = row["raceMs"]
        if (row["outcome"] == "finished") != (ms is not None):
            raise ValueError("inconsistent finish time")
        events = [e for e in data["events"] if e["slot"] == slot]
        # Hash rounded xyz through the driver's finish, not the opponent's final tick.
        xyz = [
            frame["cars"][slot][:3]
            for frame in data["frames"]
            if ms is None or frame["tick"] * meta["tickMs"] <= ms
        ]
        cars[order[slot]] = {
            "slot": slot,
            "outcome": row["outcome"],
            "ms": ms,
            "position_sha256": hashlib.sha256(json.dumps(xyz).encode()).hexdigest(),
            "wall_events": sum(e.get("kind") == "wall" for e in events),
            "kart_events": sum(e.get("kind") == "kart" for e in events),
            "bursts": sum(e["type"] == "slipstream-burst" for e in events),
        }
    if any(
        (not contact and c["kart_events"]) or (not draft and c["bursts"]) for c in cars.values()
    ):
        raise ValueError("interaction observed despite disabled rule")
    return {
        "order": list(order),
        "contact": contact,
        "draft": draft,
        "cars": cars,
        "winner": winner({name: c["ms"] for name, c in cars.items()}),
    }


def run(expert: Path, generalist: Path, out: Path):
    """Compare trusted local PPO checkpoints on the practice kart, catchup disabled."""
    ws = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("checkout differs from pin")
    out.mkdir(parents=True, exist_ok=False)
    paths = {"expert": expert, "generalist": generalist}
    bundle = fingering.build_race_probe(ws)
    track = ws.track_file(TRACK)
    ws.run("node", str(bundle.with_name("race-probe-check.mjs")), str(track))
    report = {
        "upstream_probe_check": True,
        "schema": "race-duel-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "track_sha256": file_sha256(track),
        "checkpoints": {k: file_sha256(p) for k, p in paths.items()},
        "catchup": False,
    }
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for name, path in paths.items():
            driver = fingering.export_driver(
                path,
                root / f"{name}.json",
                ws.upstream,
                track=TRACK,
                track_name=TRACK,
                laps=2,
                source=name,
            )
            if driver.get("kart", 0) or driver.get("repeat") != 2:
                raise ValueError("expected practice kart, repeat 2")

        def probe(order, contact=False, draft=False):
            lineup = root / "lineup.json"
            participants = [{"id": n, "name": n, "driver": f"{n}.json"} for n in order]
            lineup.write_text(
                json.dumps({"format": "kart-lineup", "version": 1, "participants": participants})
            )
            dest = root / "race.json"
            ws.run(
                "node",
                str(bundle),
                str(track),
                str(lineup),
                str(dest),
                "300",
                str(int(contact)),
                str(int(draft)),
                "0",
                str(len(order)),
                "0",
                TRACK,
            )
            return extract(json.loads(dest.read_text()), order, contact, draft)

        report["solo"] = [probe([name]) for name in paths]
        trials = []
        for order in (list(paths), list(reversed(paths))):
            for contact, draft in product((False, True), repeat=2):
                result = probe(order, contact, draft)
                if result != probe(order, contact, draft):
                    raise RuntimeError("duel not reproducible")
                trials.append(result)
                print(order, contact, draft, result["winner"], flush=True)
        report["duels"] = trials
        report["repeats_verified"] = len(trials)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
