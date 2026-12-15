#!/usr/bin/env python3
"""Move the KartSim pin to a new commit and run the regression gates. Never commits.

    just update-upstream <sha> [--kartsim-root PATH] [--dry-run] [--json]
    uv run python scripts/update_upstream.py <sha> --dry-run

Steps:
  1. pin       rewrite KARTSIM_COMMIT in src/kartsim_gym/_upstream.py (no-op when equal)
  2. checkout  a KartSim checkout at <sha>: --kartsim-root / $KARTSIM_ROOT (must already be at
               <sha>; this script never moves your checkout), else a sparse, LFS-free clone
               into <home>/KartSim-<sha12>
  3. gates     setup (prepares <home>/work-<sha12>), doctor, KRL1 header, the upstream parity
               test, smoke, and a short bench; each runs in a fresh interpreter that imports
               the edited pin, with KARTSIM_GYM_STRICT_UPSTREAM=1

Prints a pass/fail table and what to do next (CHANGELOG, commit, the superproject gitlink).
The edited pin is left in place on failure so it can be inspected; `--revert-on-fail`
restores it.

Exit codes:
    0  every gate passed (or --dry-run)
    2  usage error (bad sha)
    4  a gate failed
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIN_FILE = ROOT / "src" / "kartsim_gym" / "_upstream.py"
PIN_LINE = re.compile(r'^KARTSIM_COMMIT = "([0-9a-f]{40})"$', re.MULTILINE)
SHA = re.compile(r"^[0-9a-f]{40}$")
PARITY_TEST = "tests/test_integration.py::test_parity_with_upstream_worker"

HEADER_CHECK = """
import json, sys
from kartsim_gym import runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.config import EnvConfig
ws = runtime.workspace((sys.argv[1],), auto_setup=False)
with KRL1Process(ws, sys.argv[1], 2, 1, EnvConfig()) as proc:
    proc.reset()
    h = proc.header
    print(json.dumps({"num_envs": h.num_envs, "obs_dim": h.obs_dim, "n_actions": h.n_actions,
                      "lap_length_m": round(h.lap_length, 3), "engine": proc.engine}))
"""


@dataclass
class Gate:
    name: str
    command: list[str]
    status: str = "pending"  # pending | pass | fail | skip | dry-run
    seconds: float = 0.0
    detail: str = ""
    data: dict = field(default_factory=dict)


def current_pin(text: str) -> str:
    match = PIN_LINE.search(text)
    if not match:
        raise SystemExit(f"error: no KARTSIM_COMMIT line in {PIN_FILE}")
    return match.group(1)


def rewrite_pin(text: str, sha: str) -> str:
    """``text`` of _upstream.py with KARTSIM_COMMIT set to ``sha`` (exactly one line changes)."""
    new, count = PIN_LINE.subn(f'KARTSIM_COMMIT = "{sha}"', text)
    if count != 1:
        raise ValueError(f"expected one KARTSIM_COMMIT line, found {count}")
    return new


def other_mentions(old: str) -> list[str]:
    """Files that still name the old pin by its short sha (docs, comments): review them by hand."""
    hits = []
    for folder in ("src", "README.md", "notebooks", "docs"):
        path = ROOT / folder
        files = [path] if path.is_file() else sorted(path.rglob("*")) if path.is_dir() else []
        for file in files:
            if (
                file == PIN_FILE
                or not file.is_file()
                or file.suffix not in (".py", ".md", ".ipynb")
            ):
                continue
            if old[:7] in file.read_text("utf-8", errors="replace"):
                hits.append(str(file.relative_to(ROOT)))
    return hits


def _git_head(path: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _home() -> Path:
    raw = os.environ.get("KARTSIM_GYM_HOME")
    return Path(raw).expanduser() if raw else Path.home() / ".cache" / "kartsim-gym"


def gates(sha: str, track: str, bench_seconds: float, workdir: Path) -> list[Gate]:
    cli = [sys.executable, "-m", "kartsim_gym.cli"]
    return [
        Gate("setup", [*cli, "setup", "--tracks", track]),
        Gate("doctor", [*cli, "doctor", "--track", track]),
        Gate("krl1-header", [sys.executable, "-c", HEADER_CHECK, track]),
        Gate(
            "parity",
            [
                sys.executable,
                "-m",
                "pytest",
                PARITY_TEST,
                "-rA",
                "-p",
                "no:cacheprovider",
            ],
        ),
        Gate("smoke", [*cli, "smoke", "--track", track]),
        Gate(
            "bench",
            [
                *cli,
                "bench",
                "--track",
                track,
                "--workers",
                "1",
                "--envs-per-worker",
                "8",
                "--seconds",
                str(bench_seconds),
                "--manifest",
                str(workdir / "bench-manifest.json"),
            ],
        ),
    ]


def _json_out(stdout: str) -> dict:
    start = stdout.find("{")
    return json.loads(stdout[start:]) if start >= 0 else {}


def judge(gate: Gate, code: int, stdout: str, sha: str) -> None:
    """Set ``gate.status`` / ``detail`` from the command's exit code and output."""
    ok, detail = code == 0, f"exit {code}"
    try:
        if gate.name == "doctor":
            report = _json_out(stdout)
            gate.data = {"kartsim": report.get("kartsim"), "problems": report.get("problems")}
            ok = ok and (report.get("kartsim") or {}).get("commit") == sha
            detail = "; ".join(report.get("problems") or []) or "checkout at the new pin"
        elif gate.name == "krl1-header":
            header = _json_out(stdout)
            gate.data = header
            ok = ok and header.get("obs_dim") == 82 and header.get("n_actions") == 96
            ok = ok and (header.get("lap_length_m") or 0) > 0
            detail = (
                f"obsDim={header.get('obs_dim')} nActions={header.get('n_actions')} "
                f"lapLength={header.get('lap_length_m')} m"
            )
        elif gate.name == "parity":
            # -rA lists every outcome: a skip (no torch, no workspace) must not count as a pass.
            ok = ok and f"PASSED {PARITY_TEST}" in stdout
            detail = (
                "byte-identical to KartSim's train.Worker"
                if ok
                else "not passed (failed or skipped)"
            )
        elif gate.name == "smoke":
            report = _json_out(stdout)
            gate.data = report
            ok = ok and report.get("check_env") == "ok"
            detail = f"random episode: {report.get('random_episode_steps')} steps, {report.get('outcome')}"
        elif gate.name == "bench":
            report = _json_out(stdout)
            rows = report.get("results") or [{}]
            gate.data = rows[0]
            ok = ok and rows[0].get("decisions_per_s", 0) > 0 and rows[0].get("engines") == ["js"]
            detail = (
                f"{rows[0].get('decisions_per_s')} decisions/s, "
                f"{rows[0].get('physics_ticks_per_s')} ticks/s, x{rows[0].get('x_real_time')} real time"
            )
        elif gate.name == "setup":
            report = _json_out(stdout)
            gate.data = {"workspace": report.get("workspace"), "commit": report.get("commit")}
            ok = ok and report.get("commit") == sha
            detail = f"workspace {report.get('workspace')}"
    except (ValueError, KeyError, IndexError) as error:
        ok, detail = False, f"unreadable output: {error}"
    gate.status, gate.detail = ("pass" if ok else "fail"), detail


def run_gate(gate: Gate, env: dict[str, str], sha: str) -> None:
    started = time.time()
    proc = subprocess.run(gate.command, cwd=ROOT, env=env, capture_output=True, text=True)
    gate.seconds = round(time.time() - started, 1)
    judge(gate, proc.returncode, proc.stdout, sha)
    if gate.status == "fail":
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-15:]
        gate.detail += "\n      " + "\n      ".join(tail)


def next_steps(sha: str, old: str, noop: bool) -> list[str]:
    if noop:
        return [f"No change: KARTSIM_COMMIT was already {sha[:12]}; nothing to commit."]
    return [
        "Review `git diff` (only src/kartsim_gym/_upstream.py should change) and the mentions above.",
        f"Add a CHANGELOG.md `Unreleased` entry: KartSim pin {old[:7]} -> {sha[:7]} "
        "(with any reward / observation change the upstream log mentions).",
        "Commit and open a PR on a branch of this repository (CI's simulator job re-runs the gates).",
        "Superproject (if KartSim is a submodule next to this package): after this commit is pushed, "
        f"check out {sha[:12]} in the KartSim submodule (GIT_LFS_SKIP_SMUDGE=1), run `just sub-preflight`, "
        'then move both gitlinks in ONE outer commit: `just sub-bump KartSim kartsim-gym --reason "KartSim pin '
        f'{old[:7]} -> {sha[:7]}" --commit`.',
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sha", help="full 40-character KartSim commit")
    parser.add_argument("--kartsim-root", type=Path, default=None, help="checkout already at <sha>")
    parser.add_argument("--track", default="village_R01")
    parser.add_argument("--bench-seconds", type=float, default=3.0)
    parser.add_argument("--dry-run", action="store_true", help="print the plan; change nothing")
    parser.add_argument(
        "--revert-on-fail", action="store_true", help="restore the old pin on failure"
    )
    parser.add_argument("--json", action="store_true", help="machine-readable report on stdout")
    args = parser.parse_args(argv)

    sha = args.sha.strip().lower()
    if not SHA.match(sha):
        print(f"error: {args.sha!r} is not a full 40-character commit sha", file=sys.stderr)
        return 2
    text = PIN_FILE.read_text("utf-8")
    old = current_pin(text)
    noop = old == sha

    env_root = os.environ.get("KARTSIM_ROOT")
    root = args.kartsim_root or (Path(env_root) if env_root else None)
    clone_to = None
    if root is None:
        root = _home() / f"KartSim-{sha[:12]}"
        clone_to = None if root.exists() else root
    root = root.expanduser().resolve()

    workdir = Path(tempfile.gettempdir()) / f"kartsim-update-{sha[:12]}"
    plan = gates(sha, args.track, args.bench_seconds, workdir)
    problems: list[str] = []
    head = None if clone_to else _git_head(root)
    if clone_to is None and head != sha:
        problems.append(
            f"{root} is at {head or 'no commit'}, not {sha[:12]}: check it out there first "
            "(this script never moves an existing checkout) or omit --kartsim-root / KARTSIM_ROOT"
        )

    report: dict = {
        "sha": sha,
        "old_pin": old,
        "noop": noop,
        "dry_run": args.dry_run,
        "kartsim_root": str(root),
        "clone": bool(clone_to),
        "mentions": other_mentions(old) if not noop else [],
        "problems": problems,
    }
    if args.dry_run:
        for gate in plan:
            gate.status = "dry-run"
        report["pin"] = (
            "unchanged (already pinned)" if noop else f"would rewrite {old[:12]} -> {sha[:12]}"
        )
    elif problems:
        for gate in plan:
            gate.status = "skip"
    else:
        if not noop:
            PIN_FILE.write_text(rewrite_pin(text, sha), "utf-8")
        report["pin"] = (
            "unchanged (already pinned)" if noop else f"rewrote {old[:12]} -> {sha[:12]}"
        )
        if clone_to is not None:
            print(f"cloning KartSim {sha[:12]} (sparse, no LFS) into {clone_to}", file=sys.stderr)
            from kartsim_gym import _upstream

            _upstream.clone(clone_to, commit=sha)
        env = {**os.environ, "KARTSIM_ROOT": str(root), "KARTSIM_GYM_STRICT_UPSTREAM": "1"}
        env.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        for gate in plan:
            if gate.name != "setup" and plan[0].status == "fail":
                gate.status, gate.detail = "skip", "setup failed"
                continue
            print(f"gate {gate.name} ...", file=sys.stderr, flush=True)
            run_gate(gate, env, sha)
    failed = bool(problems) or any(g.status == "fail" for g in plan)
    if failed and not args.dry_run and not noop and args.revert_on_fail:
        PIN_FILE.write_text(text, "utf-8")
        report["pin"] = f"reverted to {old[:12]}"
    report["gates"] = [asdict(g) for g in plan]
    report["result"] = "dry-run" if args.dry_run else ("FAIL" if failed else "PASS")
    report["next_steps"] = [] if failed or args.dry_run else next_steps(sha, old, noop)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human(report, plan)
    return 0 if args.dry_run or not failed else 4


def _display(command: list[str]) -> str:
    shown = ["python" if part == sys.executable else part for part in command]
    shown = ["<KRL1 header check>" if part == HEADER_CHECK else part for part in shown]
    return " ".join(part.replace(str(ROOT) + os.sep, "") for part in shown)


def _print_human(report: dict, plan: list[Gate]) -> None:
    print(
        f"KartSim pin: {report['old_pin'][:12]} -> {report['sha'][:12]}  ({report.get('pin', '-')})"
    )
    print(f"checkout:    {report['kartsim_root']}{'  (will clone)' if report['clone'] else ''}")
    for problem in report["problems"]:
        print(f"PROBLEM:     {problem}")
    print()
    for gate in plan:
        if gate.status == "dry-run":
            print(f"  [dry-run] {gate.name:12} {_display(gate.command)}")
        else:
            print(
                f"  [{gate.status.upper():4}] {gate.name:12} {gate.seconds:6.1f} s  {gate.detail}"
            )
    if report["mentions"]:
        print(
            f"\nstill mention {report['old_pin'][:7]} (review by hand): {', '.join(report['mentions'])}"
        )
    print(f"\nRESULT: {report['result']}")
    if (
        report["result"] == "FAIL"
        and not report["noop"]
        and "reverted" not in report.get("pin", "")
    ):
        print(
            "the new pin is still in place; undo with: git checkout -- src/kartsim_gym/_upstream.py"
        )
    for step in report["next_steps"]:
        print(f"  - {step}")


if __name__ == "__main__":
    raise SystemExit(main())
