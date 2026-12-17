from __future__ import annotations

import json
from pathlib import Path

import pytest

from kartsim_gym.cli import main


def test_info_emits_parseable_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["info"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["kartsim_commit"]) == 40
    assert "home" in payload["settings"]


def test_hub_push_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "best.pt").write_bytes(b"x")
    assert main(["hub-push", str(tmp_path), "--dry-run"]) == 0
    assert "best.pt" in capsys.readouterr().err


def test_bad_usage_exits_2() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["no-such-command"])
    assert excinfo.value.code == 2


def test_player_source_validation(tmp_path: Path):
    path = tmp_path / "player.json"
    path.write_text("{}")
    assert (
        main(["render", "--fingering", str(path), "--techniques", "--technique-locale", "ko"]) == 4
    )
    assert main(["render", "--fingering", str(path), "--actions", "other.json"]) == 2
