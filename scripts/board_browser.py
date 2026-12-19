"""Check a reviewed input locally. Optional one-shot hand-off to a visible browser."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import tyro

from kartsim_gym import KARTSIM_COMMIT

SITE = "https://kartweb.app/"
NAME = "stock-1398.json"
# One independently reviewed compact trajectory only. A report alone is not authentication.
DIGEST = "ebe78ce136fb4b2ee32d3bb299b5fc7477ddea2c331a4cde1b57fd682f1f0cdb"


def verified(folder: Path) -> bytes:
    """Match the exact reviewed bytes and the local board-candidate replay receipt."""
    path = folder / NAME
    receipt = folder / "summary.json"
    if any(p.is_symlink() or not p.is_file() for p in (path, receipt)):
        raise ValueError("expected regular stock-1398.json and summary.json files")
    with path.open("rb") as f:
        raw = f.read(361_696 + 1)
    if len(raw) != 361_696 or sha256(raw).hexdigest() != DIGEST:
        raise ValueError("not the reviewed stock-1398 candidate")
    with receipt.open("rb") as f:
        meta = json.loads(f.read(65537))
    entry = meta["results"]["stock-1398"]
    if not (
        meta["pin"] == KARTSIM_COMMIT
        and meta["track"] == "village_R01"
        and meta["submitted"] is False
        and entry["sha256"] == DIGEST
        and entry["bytes"] == len(raw)
        and entry["kart"] == 1398
        and entry["format_check"] is True
        and entry["reproduced"] is True
        and entry["ticks"] == 6333
        and entry["tick_ms"] == 16
        and entry["events"] == entry["consumed_events"] == 4397
        and entry["time_ms"] == entry["recorded_ms"] == 101312
        and entry["race_s"] == 101.328
    ):
        raise ValueError("local replay receipt mismatch")
    return raw


def check_site(page):
    url = urlsplit(page.url)
    if url.scheme != "https" or url.netloc != "kartweb.app":
        raise ValueError("unexpected browser origin; refusing to choose a file")


def handoff(page, raw):
    check_site(page)
    print("Sign in manually in the browser. Choose AI 榜 / village_R01 / stock 1398.")
    print("Stop BEFORE F5. Other players can download the uploaded file and replay.")
    print(f"Destination: {SITE}  File: {NAME}  SHA256: {DIGEST}")
    phrase = f"SUBMIT {DIGEST[:12]}"
    if input(f"Confirm the board and selections. Type {phrase} to publish once: ") != phrase:
        print("Cancelled. No file selected.")
        return
    check_site(page)
    with page.expect_file_chooser(timeout=5000) as event:
        page.keyboard.press("F5")
    chooser = event.value
    field = chooser.element
    if (
        chooser.page != page
        or field.owner_frame() != page.main_frame
        or chooser.is_multiple()
        or field.get_attribute("accept") != ".json,application/json"
        or field.get_attribute("hidden") is None
    ):
        raise ValueError("unexpected file chooser; refusing submission")
    check_site(page)
    chooser.set_files({"name": NAME, "mimeType": "application/json", "buffer": raw})
    print("File handed to the browser. No finish or rank verified. Do not retry automatically.")
    input("Keep the tab visible until the race and save finish. Press Enter to close: ")


def run(folder: Path = Path("runs/board-candidates"), submit: bool = False):
    """Dry run unless --submit and an interactive confirmation are both supplied."""
    raw = verified(folder)
    print(f"Local check: village_R01, kart 1398, {len(raw)} bytes, SHA256 {DIGEST}")
    if not submit:
        print("Dry run: browser not started; nothing sent.")
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("submission needs an interactive terminal")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        try:
            page = browser.new_context(accept_downloads=False).new_page()
            page.goto(SITE, wait_until="domcontentloaded")
            handoff(page, raw)
        finally:
            browser.close()


if __name__ == "__main__":
    try:
        tyro.cli(run)
    except (Exception, KeyboardInterrupt):
        # Avoid printing page details, user input or browser diagnostics to terminal logs.
        sys.exit(
            "Stopped. Check candidate, browser setup and board status manually before retrying."
        )
