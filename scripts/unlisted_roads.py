"""Probe only the remaining unconfirmed development IDs. No policy access."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import tyro
from fold_screen import REGISTRATION
from novel_roads import freeze
from road_scout import isolated, prepare

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, runtime
from kartsim_gym.backend import BackendError, KRL1Process
from kartsim_gym.build import BuildError
from kartsim_gym.manifest import file_sha256


def remaining(ledger):
    exposed = {r["proxy"] for r in ledger if r["reason"] == "eligible"}
    return sorted(
        r["id"] for r in ledger if r["reason"] == "unconfirmed" and r["proxy"] not in exposed
    )


def probe(ws, track):
    try:
        meta = prepare(ws, track)
    except (BuildError, OSError, ValueError) as error:
        if f"RESULT error=the mirror has no track {track}" in str(error).splitlines():
            return {"status": "missing_entry"}
        info = ws.track_info(track) if ws.track_info_file(track).exists() else {}
        blockers = [str(reason).partition(":")[0] for reason in info.get("blockers", [])]
        return {
            "status": "blocked" if blockers else "unresolved",
            "blockers": blockers,
            "error": type(error).__name__,
        }
    try:
        with KRL1Process(
            ws, track, 1, evaluate.EVAL_SEED, EnvConfig(), mode="eval", engine="js"
        ) as proc:
            if proc.reset().shape != (1, 82):
                return {"status": "bad_shape"}
    except (BackendError, OSError):
        return {"status": "startup_failed"}
    return {"status": "started", **meta}


def run(registration: Path, packs: Path, out: Path):
    if file_sha256(registration) != REGISTRATION:
        raise ValueError("unregistered ledger")
    tracks = remaining(json.loads(registration.read_text())["ledger"])
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    if (
        source.upstream.commit != KARTSIM_COMMIT
        or len(set(tracks)) != len(tracks)
        or len(tracks) != 78
    ):
        raise ValueError("unexpected pin or pool")
    out.mkdir(parents=True, exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {"pin": KARTSIM_COMMIT, "registration": REGISTRATION, "tracks": tracks, "policy": None},
    )
    ws = isolated(source, packs, out)
    control = probe(ws, "village_R01")
    if control["status"] != "started":
        raise RuntimeError("positive control failed")
    rows = {t: probe(ws, t) for t in tracks}
    freeze(out / "summary.json", {"plan": plan, "control": control, "rows": rows})
    print(
        Counter(r["status"] for r in rows.values()),
        Counter(b for r in rows.values() for b in r.get("blockers", [])),
    )


if __name__ == "__main__":
    tyro.cli(run)
