"""Prepare local, minimal input files. No authentication, upload or leaderboard calls."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import tyro

from kartsim_gym import KARTSIM_COMMIT, fingering, runtime
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"


def timeline(data):
    return [
        (t["tick"], t["timeMs"], [(e["action"], e["down"]) for e in t["edges"]])
        for t in data["ticks"]
    ]


def compact(data, rules, kart):
    """Only accept the known standard time-trial configuration, without upgrading inputs."""
    report = rules.describe(data)
    if not report["ranked"] or report["caveats"]:
        raise ValueError("need standard inputs without automatic taps, tuning or training walls")
    src = data["conversion"]["sourceConfiguration"]
    if (
        report["track"] != TRACK
        or report["kart"] != kart
        or report["laps"] != 2
        or src["speed"] != 7
        or not src["personalNitro"]
        or src["startSlot"] != 0
    ):
        raise ValueError("expected standard village_R01 solo race and matching kart")
    result = rules.core(data)
    if timeline(result) != timeline(data) or result["timing"]["tickMs"] != report["tickMs"]:
        raise ValueError("input timeline changed")
    return rules.encode(result)


def prepare(
    expert: Path,
    tas: Path,
    out: Path,
    stock_actions: Path | None = None,
):
    """Compact kart-0 fingerings for offline comparison; optionally export kart-1398 actions."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    ws = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("requires pinned checkout")
    rules = fingering.standard(ws.upstream)
    sources = [("offline-expert", expert, 0), ("offline-tas", tas, 0)]
    reports = {}
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        if stock_actions is not None:
            actions = json.loads(stock_actions.read_text())
            if (
                actions["track"] != TRACK
                or actions["config"]["kart"] != 1398
                or actions["outcome"] != "finished"
            ):
                raise ValueError("expected finished village_R01 actions from kart 1398")
            raw = tmp / "full.json"
            fingering.export_actions(stock_actions, raw, ws)
            sources.append(("stock-1398", raw, 1398))
        for label, source, kart in sources:
            original = json.loads(source.read_text(encoding="utf-8-sig"))
            candidate = tmp / f"{label}.json"
            candidate.write_bytes(compact(original, rules, kart))
            code, _, report = fingering.check(candidate, ws.upstream)
            if code != 0 or not report["ranked"] or report["caveats"]:
                raise ValueError(f"{label}: upstream check rejected file")
            race = fingering.replay(candidate, ws)
            if not race["reproduced"] or race["time_ms"] != fingering.expected_ms(original):
                raise ValueError(f"{label}: local replay mismatch")
            if kart == 1398 and race["race_s"] != actions["seconds"]:
                raise ValueError("stock input time differs from the source action run")
            reports[label] = {
                "kart": kart,
                "bytes": candidate.stat().st_size,
                "sha256": file_sha256(candidate),
                "format_check": True,
                "ticks": report["ticks"],
                "tick_ms": report["tickMs"],
                **race,
            }
        out.mkdir(parents=True)
        for label in reports:
            filename = f"{label}.json"
            (out / filename).write_bytes((tmp / filename).read_bytes())
    summary = {"pin": KARTSIM_COMMIT, "track": TRACK, "submitted": False, "results": reports}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    tyro.cli(prepare)
