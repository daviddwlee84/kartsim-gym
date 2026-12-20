"""Reproduce archived worker hashes and identify a single esbuild source comment."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

import tyro
from rescue_worker import build

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.manifest import file_sha256

ENTRY = "kartsim-gym-rescue-signal.ts"


def check_build(blob, expected, source_label):
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError("raw worker mismatch")
    marker = b"// " + source_label.encode() + b"\n"
    lines = blob.splitlines(keepends=True)
    if lines.count(marker) != 1:
        raise ValueError("expected exactly one entry comment")
    index = lines.index(marker)
    lines[index] = b"// " + ENTRY.encode() + b"\n"
    return {
        "raw": expected,
        "line": index + 1,
        "normalized": hashlib.sha256(b"".join(lines)).hexdigest(),
    }


def run(inputs: Path, out: Path):
    """Use a clean Linux builder; inputs are a digest and temp basename per seed."""
    import os

    spec = json.loads(inputs.read_bytes())
    compiler = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = file_sha256(compiler.client / "env-server.mjs")
    if compiler.upstream.commit != KARTSIM_COMMIT or spec["stock"] != stock:
        raise ValueError("different stock server or checkout")
    if set(spec["workers"]) != {"221", "222", "223"}:
        raise ValueError("wrong seed inventory")
    workers = {}
    # Build in fresh directories; never write to paths provided by the archive.
    for seed, info in sorted(spec["workers"].items()):
        if not re.fullmatch(r"incentive-[a-z0-9_]{8}", info["basename"]):
            raise ValueError("invalid recorded build directory")
        with tempfile.TemporaryDirectory(prefix="rebuild-") as tmp:
            ws = build(compiler, compiler, Path(tmp).resolve(), ())
            blob = (ws.client / "env-server.mjs").read_bytes()
            name = os.path.relpath(ws.client / ENTRY, compiler.client)
            original = (
                Path("/tmp") / info["basename"] / "workspace/webclone/KartSim-src/client" / ENTRY
            )
            label = os.path.relpath(original, compiler.client)
            marker = b"// " + name.encode() + b"\n"
            if blob.splitlines(keepends=True).count(marker) != 1:
                raise ValueError("unexpected local entry comment")
            rebuilt = blob.replace(marker, b"// " + label.encode() + b"\n", 1)
            workers[seed] = check_build(rebuilt, info["raw"], label)
    if len({(w["normalized"], w["line"]) for w in workers.values()}) != 1:
        raise ValueError("worker differences outside entry comment")
    result = {"pin": KARTSIM_COMMIT, "stock": stock, "workers": workers}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(result)


if __name__ == "__main__":
    tyro.cli(run)
