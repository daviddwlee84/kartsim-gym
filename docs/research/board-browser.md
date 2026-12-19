# A one-file hand-off to the AI board

[Board rules and local preparation](ai-board.md) · [Models and runs](records.md) · [Research log](../index.md)

This optional helper is for **one reviewed input**, not for batch submissions.
It does not upload a model. Only use it if allowed by the site's current rules.
The author of the submission must be willing to make the original JSON and
resulting replay downloadable by other signed-in players.

## Local check

```bash
just board-browser --folder runs/board-candidates
```

The default checks the exact reviewed `stock-1398.json` bytes and the local
`summary.json` from `just board-candidate`, including the simulator pin, stock
kart, consumed events, replay time and duration. It neither opens a browser
nor contacts the leaderboard. The approved SHA256 is
`ebe78ce136fb4b2ee32d3bb299b5fc7477ddea2c331a4cde1b57fd682f1f0cdb`.
A new run, a re-encoded file or a practice-kart recording is not this
candidate. Do not edit the receipt to make a different input fit. The files
are local, not distributed with the source. A successful check does not tell
you whether the board already has this input.

## Interactive publication only

Playwright and its matching Chromium build are needed for interactive use.
To install the browser if missing, run `uv run --with playwright playwright install chromium`.
From an interactive terminal, **only when ready to publish**:

```bash
just board-submit --folder runs/board-candidates
```

1. Sign in yourself in the new visible browser at `https://kartweb.app/`.
   The script does not request a username or password, read a vault, reuse
   a personal browser profile or export browser state. Use a password manager
   manually if available; extensions may not be available in this fresh browser.
2. Navigate to single-player → AI 榜. Select `village_R01` and stock kart
   `1398`. Stop **before** F5. Verify the account, screen and selections yourself;
   the helper cannot verify game UI inside a canvas. If anything differs or a
   duplicate exists, cancel instead of confirming.
3. Read the destination and digest in the terminal. Only the exact confirmation
   phrase lets the helper send F5 and give the verified bytes to the page's
   single JSON chooser. Choosing the file can publish it immediately. There is
   no second confirmation from this tool.
4. Keep the browser visible until the race and save finish. Inspect the result
   in the game. Press Enter in the terminal to close the browser.

The helper only checks the origin and chooser against the expected UI. If F5
reloads the app, the chooser changes or the connection fails, stop and inspect
**My uploads** manually. Never infer that a failed hand-off means the site did
not receive the file. There is no retry, API submission, score submission or
rank verification. Offline validation and mock UI tests are not a live-site test.

<!-- related-lessons:begin -->
## Related lessons

- [12 · TAS and search](../learn/search.md)
<!-- related-lessons:end -->
