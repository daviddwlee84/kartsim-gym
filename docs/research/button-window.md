# Did the opening button changes cost the finish?

[Full swaps](button-swap.md) · [Source demonstrations](teacher-gaps.md) · [Imitation](../learn/imitation.md)

**The opening swaps alone did not cost the finish.** On `village_R03`, both
opening-only runs finished in the original 122.832 seconds. Swapping either
head only from decision 32 onward still produced `noProgress`.

## Fixed comparison

Use the same two frozen actors as R27: Sixteen 151 drives and Eight 141
supplies one live resource head. This is a training source for both, not a new
road. Fix the cut at decision 32 (1.024 s). Keep all other heads under the
original policy's live control. Use JS `6c631c8`, practice kart, official start,
seed 999. No training. Count changes against live proposals, not a frozen tape.

First reproduce the original, full booster and full exceed controls. Match all
archived fields including terminal progress, first change and counts. R27
saved a complete tape for the original finish but only summary fields for the
two failures. Check the shared command prefix and first head change for each
intervention. Keep no-ops and short runs separate. Check actual rescue counters
and replay every finish on stock JS. Strict means no rescue and verified replay.

| Button | Window (zero-based) | First change | Changes | Decisions | Outcome |
|---|---|---:|---:|---:|---|
| Original | None | — | 0 | 3,839 | 122.832 s |
| Booster | Full | 4 | 1,650 | 3,263 | noProgress |
| Exceed | Full | 0 | 2,111 | 3,425 | noProgress |
| Booster | [0, 32) | 4 | 14 | 3,839 | 122.832 s |
| Booster | [32, end) | 32 | 1,636 | 3,263 | noProgress |
| Exceed | [0, 32) | 0 | 31 | 3,839 | 122.832 s |
| Exceed | [32, end) | 32 | 2,080 | 3,425 | noProgress |

Every substitution was effective and every rescue count was zero. The four
window tests are not four independent roads. The late interval covers nearly
the whole race; this is not an equal-duration comparison or evidence against
all opening errors. It cannot identify one decisive press, show equality of
physical states, or explain the failures of the [distilled students](gap-student.md).

## Reproduce offline

Use the R27 input archives and original `runs/button-swap-r27`. The new run
saves all seven tapes privately, including failures. One worker used 24.46 CPU
seconds against a 90-second limit. Choose an unused output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_button_window.py tests/test_button_swap.py
just button-window --out runs/button-window-local
```

A retrospective check of the archived **commands** found that both early-only
suffixes matched the original and both late-only suffixes matched the full
substitution. This is separate from the predeclared comparison. With private
artifacts, use `just test --doctest-glob='button-window.md' docs/research/button-window.md`.

```pycon
>>> from pathlib import Path
>>> import hashlib, json
>>> root = Path("runs/button-window-r28")
>>> raw = (root / "summary.json").read_bytes()
>>> assert (
...     hashlib.sha256(raw).hexdigest()
...     == "0146de006c9482d67b4d7159b721b9b05bdff9c436c70316ad698c3d56a29713"
... )
>>> data = json.loads(raw)
>>> tapes = {}
>>> for row in data["rows"]:
...     label = row["model"], row["window"]
...     raw = (root / ("-".join(label) + ".json")).read_bytes()
...     assert hashlib.sha256(raw).hexdigest() == row["commands_sha256"]
...     tapes[label] = json.loads(raw)
...     assert len(tapes[label]) == row["steps"] and row["rescues"] == 0
>>> original = tapes["original", "full"]
>>> for head in ("booster", "exceed"):
...     full = tapes[head, "full"]
...     assert tapes[head, "early"] == full[:32] + original[32:]
...     assert tapes[head, "late"] == original[:32] + full[32:]

```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
