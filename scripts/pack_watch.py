"""Open a verified eight-seat pack recording in the installed offline spectator."""

from __future__ import annotations

import json
import os
import runpy
import shutil
import tempfile
from contextlib import suppress
from http.server import ThreadingHTTPServer
from pathlib import Path

import tyro
from pack_replay import DEFAULT, PARENT, SEATS, TRACK, check_reader, validate
from pass_feasibility import prepared_workspace

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym._upstream import head_commit
from kartsim_gym.manifest import file_sha256


def spectator_resources(ws, work: Path, kartsim_root: Path | None):
    """Use an existing matching mirror only; never fetch or copy game data."""
    if kartsim_root is None and os.environ.get("KARTSIM_ROOT"):
        kartsim_root = Path(os.environ["KARTSIM_ROOT"])
    if kartsim_root is None:
        site = ws.site
    else:
        checkout = kartsim_root.expanduser().resolve()
        if head_commit(checkout) != KARTSIM_COMMIT:
            raise ValueError("spectator checkout does not match the simulator pin")
        site = checkout / "mirror"
    for name in ("aaa.pk", "DataPack1_00000.rho5", f"track_{TRACK}.rho"):
        pack = site / "p3553" / name
        if not pack.is_file() or pack.stat().st_size < 200:
            raise ValueError(
                "missing local 3D assets; pass --kartsim-root pointing to a pinned checkout with a full mirror"
            )
    if kartsim_root is None:
        return ws.root
    link = work / "webclone" / "site"
    link.parent.mkdir()
    link.symlink_to(site, target_is_directory=True)
    return work


def verified_recording(folder, track_hash):
    summary = json.loads((folder / "summary.json").read_bytes())
    for filename, field in [
        ("plan.json", "plan_sha256"),
        ("shared.json", "source_sha256"),
        ("race.json", "replay_sha256"),
    ]:
        path = folder / filename
        if not path.is_file() or path.is_symlink() or file_sha256(path) != summary[field]:
            raise ValueError(f"changed or missing replay file: {filename}")
    plan = json.loads((folder / "plan.json").read_bytes())
    expected = {
        "pin": KARTSIM_COMMIT,
        "actor": PARENT,
        "track": TRACK,
        "track_sha256": track_hash,
        "seats": SEATS,
        "collisions": True,
        "slipstream": True,
        "catchup": False,
        "tick_ms": 16,
        "repeat": 2,
    }
    if not track_hash or any(plan[k] != v for k, v in expected.items()):
        raise ValueError("different recording setup")
    race = folder / "race.json"
    result = validate(
        json.loads((folder / "shared.json").read_bytes()), json.loads(race.read_bytes())
    )
    if any(summary[k] != v for k, v in result.items()):
        raise ValueError("recording disagrees with the original race")
    return race


def run(folder: Path = DEFAULT, port: int = 8801, kartsim_root: Path | None = None):
    """Serve one trusted local pack-replay folder. Stop with Ctrl-C."""
    if not 1 <= port <= 65535:
        raise ValueError("invalid local port")
    ws = prepared_workspace()
    race = verified_recording(folder.resolve(), file_sha256(ws.track_file(TRACK)))
    check_reader(ws, race)
    viewer = ws.upstream.webclone / "race-viewer"
    node = shutil.which("node", path=ws.env()["PATH"])
    if not node:
        raise RuntimeError("missing prepared Node.js runtime")
    with tempfile.TemporaryDirectory(prefix="pack-watch-") as work:
        resources = spectator_resources(ws, Path(work), kartsim_root)
        bundle = Path(work) / "viewer.js"
        ws.run("node", str(viewer / "build.mjs"), str(ws.client), str(bundle))
        upstream = runpy.run_path(str(viewer / "serve.py"))
        handler = upstream["make_handler"](resources, bundle, race, node)
        with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
            print(f"Local spectator: http://127.0.0.1:{port}/ (Ctrl-C to stop)", flush=True)
            with suppress(KeyboardInterrupt):
                server.serve_forever()


if __name__ == "__main__":
    tyro.cli(run)
