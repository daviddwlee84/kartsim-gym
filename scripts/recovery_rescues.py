"""Observe automatic rescues while reproducing the archived R17 native traces in JS."""

from __future__ import annotations

import io
import json
import shutil
import time
from hashlib import sha256
from pathlib import Path

import recovery_report as report
import recovery_transfer as rt
import torch
import tyro
from direction_gap import SERVER
from ground_loss import ROOT, RUNS
from learned_delay import cpu_seconds
from novel_roads import freeze
from rescue_free import verified

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

# SHA-256 over each whole panel's JSON files in filename order, including tapes and slots.
PANELS = {
    "recovery-transfer": "a7476df1f9059d0ee46dd3fa584e36c6ff36b355bece849caaa71d5f82734b96",
    "r17-recovery-400": "cf2c22fdc8dca04d1dc7fa5e005d38d4501e79938b46de563f2770c6c8ec2500",
    "r17-recovery-800": "c924eb42fbacdf69f99b2240759f49437a5c6b72cea07aa83d5c320cc9a0610f",
}
STUDIES = {141: "r14-counterpart-a", 142: "r13-fresh-a", 143: "r14-paired-a"}
PROFILES = "5ee619b1102ee70d4a9e4ba1c8ff16ac6317d353a2154caa8eb91f32cf2198a6"
TRACKS = tuple(dict.fromkeys(t for t, _ in rt.PAIRS))
LIMIT = 340


def archive():
    panels = []
    for (name, digest), offset in zip(PANELS.items(), rt.OFFSETS, strict=True):
        folder = RUNS / name
        if (
            sha256(b"".join(f.read_bytes() for f in sorted(folder.glob("*.json")))).hexdigest()
            != digest
        ):
            raise ValueError(f"changed R17 archive: {name}")
        panels.append(report.check(folder, offset))
    if any(p[2:] != panels[0][2:] for p in panels[1:]):
        raise ValueError("donors or track bytes changed across offsets")
    tapes, hashes = panels[0][2:]
    donors = {(r["seed"], r["track"], r["kart"]): r["donor"] for r in panels[0][0]}
    changed = [
        {**r, "offset": offset}
        for offset, panel in zip(rt.OFFSETS, panels, strict=True)
        for r in panel[0]
        if r["status"] == "changed"
    ]
    return donors, tapes, changed, {t: hashes[t] for t in TRACKS}


def build(out, hashes, *, roads=None):
    source = runtime.workspace(
        TRACKS if roads is None else (), auto_setup=False, allow_node_download=False
    )
    roads = source if roads is None else roads
    if (
        source.upstream.commit != KARTSIM_COMMIT
        or file_sha256(source.client / "env-server.mjs") != SERVER
        or file_sha256(source.client / "kart-profiles.json") != PROFILES
        or roads.upstream.commit != KARTSIM_COMMIT
        or file_sha256(roads.client / "env-server.mjs") != SERVER
        or file_sha256(roads.client / "kart-profiles.json") != PROFILES
        or any(file_sha256(roads.track_file(t)) != h for t, h in hashes.items())
    ):
        raise ValueError("unexpected simulator, kart profiles or track bytes")
    ws = Workspace(source.upstream, out / "workspace", source.node_bin)
    ws.client.mkdir(parents=True)
    ws.site.symlink_to(source.site.resolve(strict=True))
    entry = ws.client / "kartsim-gym-lag-rescues.ts"
    shutil.copyfile(ROOT / "src/kartsim_gym/_js" / entry.name, entry)
    for name in (
        "kartenv.ts",
        "kartrl.ts",
        "env-server.ts",
        "kart-profiles.json",
        "practiceV1-param.xml",
    ):
        (ws.client / name).symlink_to((source.client / name).resolve(strict=True))
    for track in hashes:
        ws.track_file(track).symlink_to(roads.track_file(track).resolve(strict=True))
        ws.track_info_file(track).symlink_to(roads.track_info_file(track).resolve(strict=True))
    source.run("node", "esbuild-bench.mjs", str(entry), str(ws.client / "env-server.mjs"))
    return ws


class OfficialRaces(KartSimEnv):
    """Keep one warm JS worker per pair; every official reset must match R17 exactly."""

    started = False

    def reset(self, *, seed):
        if seed != rt.lag.dr.SEED:
            raise ValueError("wrong evaluation seed")
        result = super().reset(seed=None if self.started else seed)
        self.started = True
        return result


def check_replay(actual, expected, log, kart):
    if json.loads(json.dumps(actual)) != expected:
        raise ValueError("R17 trace, snapshots or outcome mismatch")
    return check_counter(log, kart, expected["steps"])


def check_counter(log, kart, expected_steps):
    """Validate an observed counter against the requested kart and actual race length."""
    steps, ticks, events = log["steps"], log["ticks"], log["events"]
    if (
        log["kart"] != kart
        or steps != expected_steps
        or ticks not in (2 * steps - 1, 2 * steps)
        or any(type(log[k]) is not int or log[k] < 0 for k in ("start", "end", "ticks", "steps"))
        or log["end"] - log["start"] != len(events)
        or any(type(i) is not int or not 0 <= i < ticks for i in events)
        or sorted(set(events)) != events
    ):
        raise ValueError("invalid kart or rescue counter trace")
    return events


def phases(events, donor_events, offset):
    before = [t for t in events if t < 2 * offset]
    if before != [t for t in donor_events if t < 2 * offset]:
        raise ValueError("different pre-override rescue history")
    after = sum(t >= 2 * (offset + rt.WIDTH) for t in events)
    return {"before": len(before), "during": len(events) - len(before) - after, "after": after}


def summarize(donors, changed, rows):
    expected = {(s, t, k, None, None) for s, t, k in donors}
    expected.update(
        (r["seed"], r["track"], r["kart"], r["offset"], r["side"])
        for r in changed
        if r["live"]["outcome"] == "finished"
    )
    keys = {(r["seed"], r["track"], r["kart"], r["offset"], r["side"]) for r in rows}
    if keys != expected or len(keys) != len(rows):
        raise ValueError("missing or duplicate replay")
    groups = {}
    for label, finished in (("finished", True), ("dnf", False)):
        subset = [r for r in rows if (r["donor_outcome"] == "finished") == finished]
        originals = [r for r in subset if r["offset"] is None]
        live = [r for r in subset if r["offset"] is not None]
        slots = sum((r["donor"]["outcome"] == "finished") == finished for r in changed)
        groups[label] = {
            "donors": len(originals),
            "donors_zero": sum(not r["events"] for r in originals),
            "donor_rescues": sum(len(r["events"]) for r in originals),
            "changed": slots,
            "live_dnf_not_measured": slots - len(live),
            "live_finishes": len(live),
            "live_zero": sum(not r["events"] for r in live),
            "live_rescues": sum(len(r["events"]) for r in live),
            "live_timely_zero": sum(r["timely"] and not r["events"] for r in live),
            "events_by_phase": {p: sum(r[p] for r in live) for p in ("before", "during", "after")},
        }
    return groups


def run(out: Path = Path("runs/recovery-rescues")):
    """Replay the complete frozen panel into a fresh private runs/recovery-rescues* folder."""
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("recovery-rescues"):
        raise ValueError("expected a new runs/recovery-rescues* folder")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    donors, tapes, changed, hashes = archive()
    policies = {}
    for seed, folder in STUDIES.items():
        data = verified(RUNS / folder / "out/study/eight/actor.pt", rt.ACTORS[seed])
        policies[seed] = rt.fresh_score.policy(io.BytesIO(data))
    out.mkdir(exist_ok=False)
    ws = build(out, hashes)
    plan = freeze(
        out / "plan.json",
        {
            "protocol": (ROOT / "docs/research/recovery-rescues.md").read_text(),
            "script": file_sha256(Path(__file__)),
            "pin": KARTSIM_COMMIT,
            "panels": PANELS,
            "actors": rt.ACTORS,
            "tracks": hashes,
            "pairs": rt.PAIRS,
            "profiles": PROFILES,
            "seed": rt.lag.dr.SEED,
            "engine": "js",
            "reference": "native",
            "server": SERVER,
            "probe": file_sha256(ws.client / "env-server.mjs"),
            "cpu_cap_s": LIMIT,
            "donors": len(donors),
            "changed": len(changed),
            "live": sum(r["live"]["outcome"] == "finished" for r in changed),
        },
    )
    log = ws.client / "counts.jsonl"
    rows = []
    for track, kart in rt.PAIRS:
        start, origin = time.monotonic(), cpu_seconds()
        with OfficialRaces(
            track,
            config=EnvConfig(kart=kart),
            mode="eval",
            workspace=ws,
            engine="js",
            auto_setup=False,
        ) as env:
            for seed, policy in policies.items():
                key = seed, track, kart
                donor = donors[key]
                tape = list(map(tuple, tapes[key][0]))
                cases = [
                    r
                    for r in changed
                    if (r["seed"], r["track"], r["kart"]) == key
                    and r["live"]["outcome"] == "finished"
                ]
                donor_events = []
                for case in [None, *cases]:
                    if cpu_seconds() + time.monotonic() - start >= LIMIT - 20:
                        raise TimeoutError("insufficient CPU headroom for next replay")
                    offset, side, prefix, reference = rt.OFFSET, None, [], donor
                    if case:
                        offset, side, reference = case["offset"], case["side"], case["live"]
                        forced, _ = rt.override(tape, side, offset)
                        prefix = forced[: offset + rt.WIDTH]
                    history, actual = rt.drive(
                        env, start, policy, prefix, offset, cpu_origin=origin
                    )
                    records = log.read_text().splitlines()
                    if len(records) != len(rows) + 1 or (not case and history != tape):
                        raise ValueError("missing observer record or different donor proposals")
                    record = json.loads(records[-1])
                    events = check_replay(actual, reference, record, kart)
                    if not case:
                        donor_events = events
                    result = {
                        **record,
                        "track": track,
                        "seed": seed,
                        "side": side,
                        "offset": offset if case else None,
                        "donor_outcome": donor["outcome"],
                        "outcome": actual["outcome"],
                        "finish_s": actual["finish_s"],
                        "trace": actual["trace"],
                        "timely": actual["outcome"] == "finished"
                        and actual["steps"] <= donor["steps"],
                    }
                    if case:
                        result.update(phases(events, donor_events, offset))
                    rows.append(result)
        print(track, kart, len(rows), round(cpu_seconds(), 2), flush=True)
    groups = summarize(donors, changed, rows)
    if cpu_seconds() >= LIMIT - 5:
        raise TimeoutError("CPU reserve reached")
    freeze(
        out / "summary.json",
        {"plan_sha256": plan, "rows": rows, "groups": groups, "cpu_s": cpu_seconds()},
    )
    print(groups)


if __name__ == "__main__":
    tyro.cli(run)
