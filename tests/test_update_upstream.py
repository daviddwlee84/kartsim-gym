"""scripts/update_upstream.py without touching the pin (dry run, refusals, pure helpers)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from kartsim_gym import KARTSIM_COMMIT

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "update_upstream.py"
PIN_FILE = SCRIPT.parent.parent / "src" / "kartsim_gym" / "_upstream.py"
NEW = "0123456789abcdef0123456789abcdef01234567"


def _module():
    spec = importlib.util.spec_from_file_location("update_upstream", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["update_upstream"] = module  # dataclasses resolve annotations through it
    spec.loader.exec_module(module)
    return module


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False
    )


def test_rewrite_pin_changes_one_line() -> None:
    module = _module()
    text = PIN_FILE.read_text("utf-8")
    assert module.current_pin(text) == KARTSIM_COMMIT
    new = module.rewrite_pin(text, NEW)
    assert module.current_pin(new) == NEW
    changed = [a for a, b in zip(text.splitlines(), new.splitlines(), strict=True) if a != b]
    assert changed == [f'KARTSIM_COMMIT = "{KARTSIM_COMMIT}"']
    with pytest.raises(ValueError):
        module.rewrite_pin("nothing here", NEW)


def test_judge_rejects_skipped_parity_and_bad_header() -> None:
    module = _module()
    gates = {g.name: g for g in module.gates(NEW, "t", 1.0, Path("/tmp"))}
    module.judge(gates["parity"], 0, f"SKIPPED [1] {module.PARITY_TEST}: no torch", NEW)
    assert gates["parity"].status == "fail"
    module.judge(
        gates["krl1-header"], 0, '{"obs_dim": 83, "n_actions": 96, "lap_length_m": 1}', NEW
    )
    assert gates["krl1-header"].status == "fail"
    module.judge(
        gates["krl1-header"], 0, '{"obs_dim": 82, "n_actions": 96, "lap_length_m": 1}', NEW
    )
    assert gates["krl1-header"].status == "pass"


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    before = PIN_FILE.read_bytes()
    result = _run(NEW, "--dry-run", "--json", "--kartsim-root", str(tmp_path))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["result"] == "dry-run" and report["old_pin"] == KARTSIM_COMMIT
    assert [g["name"] for g in report["gates"]] == [
        "setup",
        "doctor",
        "krl1-header",
        "parity",
        "smoke",
        "bench",
    ]
    assert {g["status"] for g in report["gates"]} == {"dry-run"}
    assert report["problems"]  # tmp_path is not a checkout at NEW
    assert PIN_FILE.read_bytes() == before


def test_refuses_a_checkout_at_another_commit(tmp_path: Path) -> None:
    before = PIN_FILE.read_bytes()
    result = _run(NEW, "--kartsim-root", str(tmp_path))
    assert result.returncode == 4
    assert "RESULT: FAIL" in result.stdout and "never moves an existing checkout" in result.stdout
    assert PIN_FILE.read_bytes() == before  # refused before the pin was touched


def test_bad_sha_is_a_usage_error() -> None:
    assert _run("abc123", "--dry-run").returncode == 2
