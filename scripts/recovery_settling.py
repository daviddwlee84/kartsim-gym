"""R38: time sustained forward progress on verified donor and live action tapes."""

from __future__ import annotations

import json
import math
import time
from hashlib import sha256
from pathlib import Path
from statistics import median

import feedback_duration as duration
import recovery_time_cost as cost
import transfer_feedback as pilot
import tyro
from ground_loss import ROOT, RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

LIMIT, LAST_START = 365, 335
WINDOW, MIN_M = 16, 0.32
RELEASES = {"short": 408, "long": 416}


def measure(progress, release, counter):
    """Confirm at window end; a rescue in either tick precludes that decision."""
    events = pilot.check_counter(counter, 0, len(progress))
    if not 0 < release < len(progress) or not all(map(math.isfinite, progress)):
        raise ValueError("invalid progress or release")
    end = counter["ticks"]
    stop = events[0] if events else end
    streak = 0
    hit = None
    for i in range(release, len(progress)):
        ticks = min(2 * (i + 1), end)
        if ticks > stop:
            break
        streak = streak + 1 if progress[i] - progress[i - 1] >= MIN_M else 0
        if streak == WINDOW:
            stop = ticks
            hit = i + 1 - release
            break
    elapsed = max(0, stop - 2 * release) * 16
    return {
        "wait_ms": elapsed if hit else None,
        "decisions": hit,
        "observed_ms": elapsed,
        "censor": None if hit else ("rescue" if events else "terminal"),
        "events": events,
    }


def cases():
    # R37 validates the R36 registration, both sets of donors, interventions and scores.
    audited = cost.audit()
    root = RUNS / "feedback-duration-r36"
    summary = json.loads(checked(root / "summary.json", cost.REFERENCE))
    plan = json.loads(checked(root / "plan.json", summary["plan_sha256"]))
    prior = duration.prior_runs(plan["tracks"], plan["actors"])
    pairs = []
    for model, result in audited["models"].items():
        folder, digest, _ = prior[model]
        archives = [(folder, digest), (root / model, summary["models"][model]["report"])]
        sources = {}
        for key, (path, digest) in zip(RELEASES, archives, strict=True):
            rows = json.loads(checked(path / "summary.json", digest))["rows"]
            sources[key] = {r["track"]: (path, r) for r in rows}
        for row in result["rows"]:
            track = row["track"]
            pairs.append((model, row, {k: v[track] for k, v in sources.items()}))
    if len(pairs) != 24 or len({(m, r["track"]) for m, r, _ in pairs}) != 24:
        raise ValueError("expected 24 unique common changed cases")
    return plan, pairs


def replay(ws, out, source, arm):
    folder, row = source
    track, ref = row["track"], row[arm]
    tape = json.loads(checked(folder / f"{track}-{arm}.json", ref["tape_sha256"]))
    config = EnvConfig(**tape["config"])
    if config != EnvConfig() or (config.kart, config.repeat) != (0, 2) or tape["track"] != track:
        raise ValueError("wrong replay configuration")
    if cpu_seconds() >= LAST_START:
        raise TimeoutError("CPU guard: no partial replay panel")
    log = ws.client / "counts.jsonl"
    offset = log.stat().st_size if log.exists() else 0
    with KRL1Process(
        ws, track, 1, 999, config, mode="eval", engine="js", log_dir=out / "logs"
    ) as p:
        trace = pilot.drive(p, tape["actions"])
    with log.open("rb") as stream:
        stream.seek(offset)
        counter = json.load(stream)
    expected = evaluate.Race(
        ref["outcome"], ref["seconds"], ref["progress_m"], ref["steps"], actions=tape["actions"]
    )
    if trace.race != expected or counter != ref["counter"]:
        raise ValueError(f"{track} {arm}: replay or rescue mismatch")
    return trace, counter


def paired(ws, out, model, row, sources):
    donor = replay(ws, out, sources["short"], "donor")
    result = {"model": model, "track": row["track"], "finish_delta_s": row["delta_s"]}
    lives = []
    for key, release in RELEASES.items():
        live = replay(ws, out, sources[key], "live")
        lives.append(live)
        pilot.match(donor, live, 400)
        if sha256(live[0].observations[release]).hexdigest() != sources[key][1]["release_sha256"]:
            raise ValueError("live release mismatch")
        result[key] = {
            arm: {
                **measure(trace.progress, release, counter),
                "outcome": trace.race.outcome,
                "steps": trace.race.decisions,
                "strict_finish": trace.race.finished and not counter["events"],
            }
            for arm, (trace, counter) in (("donor", donor), ("live", live))
        }
    pilot.match(*lives, RELEASES["short"])
    return result


def contrast(a, b):
    deltas = [
        y["wait_ms"] - x["wait_ms"]
        for x, y in zip(a, b, strict=True)
        if x["wait_ms"] is not None and y["wait_ms"] is not None
    ]
    return {
        "paired": len(deltas),
        "earlier": sum(d < 0 for d in deltas),
        "tied": deltas.count(0),
        "later": sum(d > 0 for d in deltas),
        "median_ms": median(deltas) if deltas else None,
    }


def summarize(rows):
    stats = {}
    for key in RELEASES:
        arms = {arm: [r[key][arm] for r in rows] for arm in ("donor", "live")}
        for arm, values in arms.items():
            waits = [v["wait_ms"] for v in values if v["wait_ms"] is not None]
            stats[f"{key}_{arm}"] = {
                "hits": len(waits),
                "first_window": sum(v["decisions"] == WINDOW for v in values),
                "median_ms": median(waits) if waits else None,
                "terminal_censors": sum(v["censor"] == "terminal" for v in values),
                "rescue_censors": sum(v["censor"] == "rescue" for v in values),
                "rescued": sum(bool(v["events"]) for v in values),
                "strict_finishes": sum(v["strict_finish"] for v in values),
            }
        stats[f"{key}_live_minus_donor"] = contrast(arms["donor"], arms["live"])
    stats["long_minus_short_live"] = contrast(
        [r["short"]["live"] for r in rows], [r["long"]["live"] for r in rows]
    )
    return stats


def run(out: Path):
    started = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("recovery-settling"):
        raise ValueError("use a fresh runs/recovery-settling* directory")
    plan, pairs = cases()
    local = runtime.workspace(auto_setup=False, allow_node_download=False)
    roads = Workspace(local.upstream, RUNS / "fold-screen-a/workspace", local.node_bin)
    out.mkdir(exist_ok=False)
    ws = build(out, plan["tracks"], roads=roads)
    page = ROOT / "docs/research/recovery-settling.md"
    digest = freeze(
        out / "plan.json",
        {
            "protocol": page.read_text().partition("\n## Results")[0].rstrip(),
            "script": file_sha256(Path(__file__)),
            "pin": KARTSIM_COMMIT,
            "probe": file_sha256(ws.client / "env-server.mjs"),
            "reference": cost.REFERENCE,
            "actors": plan["actors"],
            "tracks": plan["tracks"],
            "cases": [(model, r["track"]) for model, r, _ in pairs],
            "releases": RELEASES,
            "min_m": MIN_M,
            "window": WINDOW,
            "cpu_limit": LIMIT,
            "last_start": LAST_START,
        },
    )
    print("frozen", digest, flush=True)
    rows = []
    for model, row, sources in pairs:
        rows.append(paired(ws, out, model, row, sources))
        print(len(rows), model, row["track"], cpu_seconds(), flush=True)
    stats = summarize(rows)
    steps = sum(
        r["short"]["donor"]["steps"] + sum(r[k]["live"]["steps"] for k in RELEASES) for r in rows
    )
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise TimeoutError("no score beyond replay budget")
    report = {
        "plan_sha256": digest,
        "rows": rows,
        "stats": stats,
        "steps": steps,
        "cpu_s": cpu,
        "wall_s": time.monotonic() - started,
    }
    print(freeze(out / "summary.json", report), steps, stats, cpu)


if __name__ == "__main__":
    tyro.cli(run)
