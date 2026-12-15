#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Run a notebook's cells, unchanged, on a fresh Google Colab runtime.

Uses the official Colab CLI (``uv tool install google-colab-cli``; sign in once
with ``colab usage``). Every code cell is sent with ``colab exec`` to the
runtime's IPython kernel, so ``!shell`` and ``%pip`` lines work as they do in
the browser. ``colab exec`` exits 0 even when the remote code raised, so each
cell ends with a marker print and a cell without its marker is a failure.

Results (one log per cell, ``summary.json``, files fetched with ``--fetch``)
go to ``--out``. stdout is one JSON summary; progress goes to stderr.

Examples:
    scripts/colab_notebook.py --dry-run
    scripts/colab_notebook.py --param MINUTES=3 --param FINETUNE_MINUTES=2 --param SB3_MINUTES=2
    scripts/colab_notebook.py --ref $(git rev-parse HEAD) --keep -s kartsim

Exit codes: 0 every cell passed, 1 a cell failed or the CLI errored, 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MARKER = "__KARTSIM_GYM_CELL_OK__"
PIP_SOURCE = "git+https://github.com/daviddwlee84/kartsim-gym"
# Cells that need a browser (file download dialogs) are skipped headless.
BROWSER_ONLY = ("files.download(",)


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def cells(notebook: Path) -> list[str]:
    nb = json.loads(notebook.read_text("utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def rewrite(source: str, params: dict[str, str], ref: str | None) -> str:
    """Apply ``NAME = value  # @param`` overrides and pin the pip install to ``ref``."""
    for name, value in params.items():
        source = re.sub(
            rf"^(\s*{re.escape(name)}\s*=\s*)[^#\n]+", rf"\g<1>{value} ", source, flags=re.M
        )
    if ref:
        source = source.replace(f'{PIP_SOURCE}"', f'{PIP_SOURCE}@{ref}"')
    return source


class Colab:
    def __init__(self, session: str, dry_run: bool, env: dict[str, str]):
        self.session, self.dry_run, self.env = session, dry_run, env

    def run(self, *args: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
        command = ["colab", *args]
        if self.dry_run:
            log("$ " + shlex.join(command))
            return subprocess.CompletedProcess(command, 0, "", "")
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=os.environ | self.env,
            check=False,
        )

    def usage(self) -> dict[str, float | None]:
        out = self.run("usage").stdout
        number = lambda pattern: (  # noqa: E731
            float(m.group(1)) if (m := re.search(pattern, out)) else None
        )
        return {
            "balance": number(r"balance:\s*([\d.]+)"),
            "rate_per_hr": number(r"rate:\s*([\d.]+)"),
        }

    def exec_cell(self, code: str, timeout: float) -> tuple[bool, str, float]:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
            handle.write(code)
        started = time.time()
        try:
            proc = self.run(
                "exec", "-s", self.session, "-f", handle.name, "--timeout", str(timeout)
            )
            output = (proc.stdout or "") + (proc.stderr or "")
        finally:
            os.unlink(handle.name)
        return (self.dry_run or MARKER in output), output, time.time() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "notebook", nargs="?", type=Path, default=Path("notebooks/colab/quickstart.ipynb")
    )
    parser.add_argument("-s", "--session", default="kartsim-gym-nb")
    parser.add_argument("--gpu", help="accelerator (default: CPU runtime, like free Colab)")
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override a `NAME = value  # @param` line (repeatable)",
    )
    parser.add_argument("--ref", help="pip-install kartsim-gym at this git ref instead of main")
    parser.add_argument(
        "--fetch",
        action="append",
        default=[],
        metavar="REMOTE",
        help="file to download afterwards, relative to /content, into OUT/files/ (repeatable)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("runs") / f"colab-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    parser.add_argument(
        "--cell-timeout", type=float, default=3600, help="seconds of silence per cell"
    )
    parser.add_argument("--keep", action="store_true", help="leave the session running")
    parser.add_argument(
        "--no-keyring",
        action="store_true",
        help="read ~/.config/colab-cli/token.json instead of the OS keyring",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the colab commands only")
    args = parser.parse_args(argv)

    params = dict(p.split("=", 1) for p in args.param)
    env = {"PYTHON_KEYRING_BACKEND": "keyring.backends.fail.Keyring"} if args.no_keyring else {}
    colab = Colab(args.session, args.dry_run, env)
    sources = [rewrite(c, params, args.ref) for c in cells(args.notebook)]
    args.out.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {
        "notebook": str(args.notebook),
        "session": args.session,
        "params": params,
        "ref": args.ref,
        "cells": [],
    }
    summary["usage_before"] = colab.usage()
    started = time.time()
    failed = False
    try:
        new = ["new", "-s", args.session] + (["--gpu", args.gpu] if args.gpu else [])
        proc = colab.run(*new)
        if proc.returncode != 0:
            log(proc.stdout + proc.stderr)
            summary["error"] = "colab new failed"
            failed = True
            return 1
        summary["session_new_s"] = round(time.time() - started, 1)
        for index, source in enumerate(sources, 1):
            record: dict[str, object] = {"cell": index, "first_line": source.splitlines()[0][:80]}
            if any(token in source for token in BROWSER_ONLY):
                record["status"] = "skipped (browser only)"
                summary["cells"].append(record)  # type: ignore[union-attr]
                continue
            log(f"--- cell {index}/{len(sources)}: {record['first_line']}")
            ok, output, seconds = colab.exec_cell(
                f"{source}\nprint({MARKER!r}, {index})\n", args.cell_timeout
            )
            (args.out / f"cell{index:02d}.txt").write_text(
                source + "\n\n# --- output ---\n" + output, "utf-8"
            )
            tail = "\n".join(output.rstrip().splitlines()[-6:])
            if tail:
                log(tail)
            record.update(status="ok" if ok else "FAILED", seconds=round(seconds, 1))
            summary["cells"].append(record)  # type: ignore[union-attr]
            if not ok:
                failed = True
                break
        for remote in args.fetch:
            target = args.out / "files" / remote  # keep the path: names can collide
            target.parent.mkdir(parents=True, exist_ok=True)
            proc = colab.run("download", "-s", args.session, f"/content/{remote}", str(target))
            log(f"fetched {remote}: {'ok' if proc.returncode == 0 else proc.stderr.strip()[-200:]}")
    finally:
        if not args.keep:
            colab.run("stop", "-s", args.session)
        summary["total_s"] = round(time.time() - started, 1)
        summary["usage_after"] = colab.usage()
        summary["passed"] = not failed
        (args.out / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), "utf-8"
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
