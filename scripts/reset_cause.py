"""Observe forced reset branches in the frozen ground-loss pilot, without intervention."""

from __future__ import annotations

import io
import shutil
from collections import Counter
from pathlib import Path

import tyro
from ground_loss import ARM, ROOT, RUNS, SEED, TICK_MS, check_control, replay
from novel_roads import freeze
from road_vote import cpu_seconds
from stall_trace import control

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

TRACK = "china_R09"
PILOT = RUNS / "ground-loss-d"
BUNDLE = "98703337ce3c081f2d4c6ad290b467c5cb36645c2a436e7632d809884b478561"
RECOUNT = "a77319cd3e500346f31ff31d6f656d4dc1f270050377608a67b145613f66336a"
WRITERS = {"reset_surface", "rail_return", "rail_geometry"}


def source(call, writes):
    caller = call.get("caller")
    if caller in ("low_height", "stall") and not writes:
        return {"cause": caller}
    if caller != "request":
        raise ValueError("unmatched reset caller or writes")
    # A single contact may write the same pending request on several substeps.
    if not writes or writes[0]["tick"] != call["tick"] or any(w != writes[0] for w in writes):
        return {"cause": "unknown_request"}
    writer = writes[0]
    detail = {"cause": writer["site"]}
    if writer["site"] == "rail_return":
        detail.update(mode=writer.get("mode"), has_route_check=writer.get("hasRouteCheck"))
    return detail


def ledger(hits, row):
    """Match executed branches, not inferred causes from wheel contact or race outcome."""
    events = []
    writes = []
    call = None
    last = 0
    for hit in hits:
        tick = hit["tick"]
        if not (
            0 < tick <= 2 * row["decisions"] and last <= tick and hit["decision"] == (tick + 1) // 2
        ):
            raise ValueError("invalid observer clock")
        last = tick
    if not hits or hits[-1]["decision"] != row["decisions"]:
        raise ValueError("missing terminal branch")
    for hit in hits[:-1]:
        if hit["site"] in WRITERS and call is None:
            writes.append(hit)
        elif hit["site"] == "section_reset" and call is None:
            call = hit
        elif hit["site"] == "rescue_increment" and call and hit["tick"] == call["tick"]:
            detail = source(call, writes)
            events.append({k: call[k] for k in ("tick", "decision", "caller")} | detail)
            call = None
            writes = []
        else:
            raise ValueError("unpaired branch observation")
    site = hits[-1]["site"]
    if (site, row["outcome"]) not in {
        ("finished", "finished"),
        ("engine_or_missing_ground", "fell"),
        ("rescue_limit", "fell"),
    }:
        raise ValueError("terminal branch mismatch")
    if site == "rescue_limit" and (len(events) != 3 or events[-1]["decision"] != row["decisions"]):
        raise ValueError("missing third rescue at terminal decision")
    if call or writes or len(events) != row["rescues"]:
        raise ValueError("incomplete reset ledger")
    for event, y in zip(events, row["reset_heights"], strict=True):
        event["pre_reset_y"] = y
    # Cross-check timestamps where the original probe saw a preceding loss of contact.
    ticks = {event["tick"] for event in events}
    if any(
        d["tick"] + d["duration_ms"] // TICK_MS not in ticks
        for d in row["departures"]
        if d["kind"] == "reset"
    ):
        raise ValueError("ground probe reset tick mismatch")
    return {"draw": row["draw"], "outcome": row["outcome"], "terminal": site, "events": events}


def run(out: Path):
    import torch
    from fall_warning import REFERENCES, load_grid
    from hard_draws import DRAWS, select
    from scale_score import audit, panel, read

    from kartsim_gym.baselines.ppo import Policy

    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("reset-cause"):
        raise ValueError("use a new runs/reset-cause* directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ref = RUNS / "r15-hard"
    ws, groups, roads, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    seed, weights, actors = audit(RUNS / "r15-scale-b/out/seed-152", hashes)
    tracks = [r["track"] for r in select(groups, roads)]
    grid = load_grid(ref, SEED, tracks)
    recount = RUNS / "ground-loss-recount/summary.json"
    plan = read(PILOT / "plan.json")
    if (
        KARTSIM_COMMIT != "6c631c8ca1c8ad5986823602b1b5da181052a9e4"
        or seed != SEED
        or SEED != 152
        or ARM != "sixteen"
        or tuple(range(7110, 7118)) != DRAWS
        or TRACK not in tracks
        or file_sha256(PILOT / "kartsim-gym-ground.mjs") != BUNDLE
        or file_sha256(recount) != RECOUNT
        or plan["helper"] != BUNDLE
        or plan["pin"] != KARTSIM_COMMIT
        or plan["reference"] != REFERENCES[seed]
        or plan["track"] != TRACK
        or plan["seed"] != seed
        or plan["draws"] != list(DRAWS)
        or plan["weights"] != weights[ARM]
        or read(ref / "plan.json")
        != {
            "pin": KARTSIM_COMMIT,
            "training_seed": seed,
            "weights": weights,
            "directions": tracks,
            "action_seeds": list(DRAWS),
        }
    ):
        raise ValueError("unexpected ground-loss registration or bundle")
    net = Policy()
    net.load_state_dict(torch.load(io.BytesIO(actors[ARM]), weights_only=True, map_location="cpu"))
    act = net.eval().as_policy(False)
    out.mkdir(exist_ok=False)
    bridge = out / "kartsim-gym-resets.ts"
    shutil.copyfile(ROOT / "src/kartsim_gym/_js" / bridge.name, bridge)
    freeze(
        out / "plan.json",
        {
            "pilot": plan,
            "recount": RECOUNT,
            "observer": file_sha256(bridge),
            "cpu_cap_s": 180,
            "gate": "exact JS replay and direct branch hits only; no physical fall attribution",
        },
    )
    rows = []
    decisions = 0
    for draw, expected in zip(DRAWS, read(recount)["rows"], strict=True):
        torch.manual_seed(draw)
        row, packets = control(ws, TRACK, f"{ARM}-{draw}", act)
        check_control(row, packets, grid[ARM, TRACK, draw], ref)
        measured, _, progress = replay(ws, bridge, row, packets)
        archived = read(PILOT / f"draw-{draw}.json")
        if {"draw": draw, **measured} != expected or progress != archived["progress"]:
            raise ValueError(f"ground-loss pilot drift on {draw}")
        hits = (out / "hits.json").rename(out / f"hits-{draw}.json")
        rows.append(ledger(read(hits), expected))
        decisions += row["decisions"]
        print(draw, rows[-1]["terminal"], cpu_seconds(), flush=True)
    causes = Counter(e["cause"] for row in rows for e in row["events"])
    if decisions != 68811 or causes.total() != 20 or cpu_seconds() >= 180:
        raise RuntimeError("pilot coverage or CPU gate failed")
    result = {"rows": rows, "decisions": decisions, "causes": causes, "cpu_seconds": cpu_seconds()}
    freeze(out / "summary.json", result)
    print(decisions, causes, "CPU s", result["cpu_seconds"])


if __name__ == "__main__":
    tyro.cli(run)
