"""Local-only tests. Never launch a real browser or sign in."""

import json
import sys
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def board(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import board_browser

    return board_browser


@pytest.fixture
def candidate(tmp_path, board, monkeypatch):
    raw = b"x" * 361_696
    monkeypatch.setattr(board, "DIGEST", sha256(raw).hexdigest())
    (tmp_path / board.NAME).write_bytes(raw)
    record = {
        "pin": board.KARTSIM_COMMIT,
        "track": "village_R01",
        "submitted": False,
        "results": {
            "stock-1398": {
                "sha256": board.DIGEST,
                "bytes": len(raw),
                "kart": 1398,
                "format_check": True,
                "reproduced": True,
                "ticks": 6333,
                "tick_ms": 16,
                "events": 4397,
                "consumed_events": 4397,
                "time_ms": 101312,
                "recorded_ms": 101312,
                "race_s": 101.328,
            }
        },
    }
    (tmp_path / "summary.json").write_text(json.dumps(record))
    return tmp_path


def test_dry_run_without_browser(board, candidate, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    board.run(candidate)
    assert "nothing sent" in capsys.readouterr().out
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    with pytest.raises(ValueError, match="interactive"):
        board.run(candidate, submit=True)


def test_tampering(board, candidate):
    receipt = candidate / "summary.json"
    data = json.loads(receipt.read_text())
    data["results"]["stock-1398"]["reproduced"] = False
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="receipt"):
        board.verified(candidate)
    (candidate / board.NAME).write_bytes(b"y" * 361_696)
    with pytest.raises(ValueError, match="reviewed"):
        board.verified(candidate)


@pytest.fixture
def ui(board, monkeypatch):
    page = Mock(url=board.SITE)
    chooser = Mock(page=page)
    page.expect_file_chooser.return_value = nullcontext(SimpleNamespace(value=chooser))
    chooser.is_multiple.return_value = False
    chooser.element.owner_frame.return_value = page.main_frame
    attributes = {"accept": ".json,application/json", "hidden": ""}
    chooser.element.get_attribute.side_effect = attributes.get
    monkeypatch.setattr("builtins.input", lambda _: f"SUBMIT {board.DIGEST[:12]}")
    return page, chooser


def test_cancel(board, ui, monkeypatch):
    page, chooser = ui
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    board.handoff(page, b"test")
    page.keyboard.press.assert_not_called()
    chooser.set_files.assert_not_called()


@pytest.mark.parametrize("failure", ["redirect", "frame", "other", "multiple", "accept"])
def test_fail_closed(board, ui, failure):
    page, chooser = ui
    if failure == "redirect":
        page.keyboard.press.side_effect = lambda _: setattr(page, "url", board.SITE[:-1] + ".test")
    elif failure == "frame":
        chooser.element.owner_frame.return_value = None
    elif failure == "other":
        chooser.page = Mock()
    elif failure == "multiple":
        chooser.is_multiple.return_value = True
    else:
        chooser.element.get_attribute.side_effect = None
    with pytest.raises(ValueError):
        board.handoff(page, b"test")
    chooser.set_files.assert_not_called()


def test_single_handoff(board, ui, candidate):
    page, chooser = ui
    raw = board.verified(candidate)
    (candidate / board.NAME).write_bytes(b"replaced")
    board.handoff(page, raw)
    page.keyboard.press.assert_called_once_with("F5")
    chooser.set_files.assert_called_once_with(
        {"name": board.NAME, "mimeType": "application/json", "buffer": raw}
    )


def test_local_candidate_if_present(board, capsys):
    folder = Path("runs/board-candidates")
    if not folder.is_dir():
        pytest.skip("no local candidate")
    board.run(folder)
    assert board.DIGEST in capsys.readouterr().out
