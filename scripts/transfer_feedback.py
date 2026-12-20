"""R34: paired live and time-indexed continuations on the R29 development panel."""

from __future__ import annotations

import io
import json
import time
from hashlib import sha256
from pathlib import Path

import torch
import tyro
import width_transfer as r29
from donor_recovery import CUTOFF, drive
from ground_loss import ROOT, RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256

ARCHIVE = "85d8ff7583492c556b7cbc9d3efdb4fac35795482f3ba2156bb3916de7d1064e"
COUNTERS = "61706590f81af1d5366013c1c90eb662eecbeca9e3202924683f54558b365ce5"
MODEL = "w256-281"
OFFSET, RELEASE = 400, 408
LIMIT = 320


def inputs(model=MODEL):
    if model not in (MODEL, "w256-282", "w256-283"):
        raise ValueError("unregistered transfer actor")
    folder = RUNS / "width-transfer-r29-retry"
    report = json.loads(checked(folder / "summary.json", ARCHIVE))
    plan = json.loads(checked(folder / "plan.json", report["plan_sha256"]))
    screened = RUNS / "fold-screen-a"
    stock, groups, catalog, excluded = r29.panel(screened, RUNS / "fold-drive-a")
    ledger = json.loads(checked(RUNS / "fold-audit.json", r29.LEDGER))
    tracks = r29.select(groups, ledger["ledger"], excluded)
    table = {r["track"]: r["track_sha256"] for r in catalog}
    root = RUNS / "source-width-r28"
    models = r29.students(root, excluded, r29.sources()[2])
    if (
        plan["pin"] != KARTSIM_COMMIT
        or ledger["pin"] != KARTSIM_COMMIT
        or plan["ledger"] != r29.LEDGER
        or json.loads((screened / "plan.json").read_bytes())["registration"] != r29.LEDGER
        or plan["report"] != r29.REPORT
        or plan["models"] != models
        or next(iter(plan["models"])) != MODEL
        or plan["excluded"] != excluded
        or list(plan["tracks"]) != tracks
        or plan["tracks"] != {t: table[t] for t in tracks}
        or plan["groups"] != {t: groups[t] for t in tracks}
        or len(set(plan["tracks"].values())) != 10
        or plan["reset"] != evaluate.EVAL_SEED
        or evaluate.EVAL_SEED != 999
        or plan["kart"] != 0
        or (EnvConfig().kart, EnvConfig().repeat) != (0, 2)
        or r29.counts(report["rows"], models, tracks) != report["scores"]
    ):
        raise ValueError("R29 lineage or panel mismatch")
    logs = checked(folder / "workspace/webclone/KartSim-src/client/counts.jsonl", COUNTERS)
    references = {}
    for row, line in zip(report["rows"], logs.splitlines(), strict=True):
        if row["model"] != model:
            continue
        track = row["track"]
        counter = json.loads(line)
        if len(check_counter(counter, 0, row["steps"])) != row["rescues"]:
            raise ValueError("R29 counter mismatch")
        if row["outcome"] == "finished":
            checked(folder / f"{model}-{track}.json", row["tape_sha256"])
        references[track] = row, counter
    blob = checked(root / f"{model}.pt", models[model])
    net = Policy(hidden=256).eval()
    net.load_state_dict(torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True))
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("nonfinite actor")
    return stock, plan, references, net.as_policy(True)


def probe(out, tracks, stock):
    ws = build(out, tracks, roads=stock)
    # Also flush the real counter on a nonterminal final tape step, never take a filler step.
    entry = ws.client / "kartsim-gym-lag-rescues.ts"
    source = entry.read_text()
    if source.count("if (result[1]) {") != 1:
        raise ValueError("unexpected counter hook")
    entry.write_text(
        source.replace(
            "if (result[1]) {",
            "if (result[1] || this.steps === Number(process.env.R34_TAPE_END)) {",
        )
    )
    builder = runtime.workspace(auto_setup=False, allow_node_download=False)
    builder.run("node", "esbuild-bench.mjs", str(entry), str(ws.client / "env-server.mjs"))
    return ws


def held(commands, *, release=RELEASE):
    if type(release) is not int or release <= OFFSET:
        raise ValueError("invalid release boundary")
    if len(commands) <= release:
        return None
    tape = commands.copy()
    tape[OFFSET:release] = [tape[OFFSET - 1]] * (release - OFFSET)
    return tape


def match(a, b, count):
    left, first = a
    right, second = b
    left.check_prefix(right, count)
    if [i for i in first["events"] if i < 2 * count] != [
        i for i in second["events"] if i < 2 * count
    ]:
        raise ValueError("rescue history mismatch")


def compare(original, live, frozen, *, release=RELEASE):
    donor = original[0].race.actions
    tape = held(donor, release=release)
    if tape is None:
        raise ValueError("no release tail")
    match(original, live, OFFSET)
    match(original, frozen, OFFSET)
    a, b = live[0].race, frozen[0].race
    stop = min(release, a.decisions, b.decisions)
    match(live, frozen, stop)
    if (
        a.actions[:stop] != tape[:stop]
        or b.actions != tape[: b.decisions]
        or (b.outcome == CUTOFF and b.decisions != len(tape))
        or a.outcome == CUTOFF
    ):
        raise ValueError("wrong hold, tail or cutoff")
    changed = sum(a.actions[i] != donor[i] for i in range(OFFSET, stop))
    if min(a.decisions, b.decisions) <= release:
        if a != b or a.outcome == CUTOFF:
            raise ValueError("different pre-release terminals")
        return {"status": "short", "changed": changed}
    if not changed:
        for arm in (live, frozen):
            match(original, arm, len(donor))
            if original[0].race != arm[0].race:
                raise ValueError("no-op diverged")
    span = range(release, min(a.decisions, b.decisions))
    diff = [i for i in span if a.actions[i] != b.actions[i]]
    return {
        "status": "changed" if changed else "no_op",
        "changed": changed,
        "release_sha256": sha256(live[0].observations[release]).hexdigest(),
        "first_tail_difference": diff[0] if diff else None,
        "tail_differences": len(diff),
    }


def summarize(rows, tracks):
    if [r["track"] for r in rows] != list(tracks) or len(set(tracks)) != 10:
        raise ValueError("incomplete panel")
    result = {
        k: [] for k in ("short", "no_op", "changed", "live", "frozen", "eventual", "exhausted")
    }
    for r in rows:
        track = r["track"]
        result[r["status"]].append(track)
        if r["status"] != "changed":
            continue
        horizon = r["donor"]["steps"]
        for arm in ("live", "frozen"):
            race = r[arm]
            if race["outcome"] == CUTOFF:
                if arm != "frozen" or race["steps"] != horizon:
                    raise ValueError("unexpected exhaustion")
                result["exhausted"].append(track)
            if race["outcome"] == "finished" and not race["events"]:
                if race["steps"] <= horizon:
                    result[arm].append(track)
                if arm == "live":
                    result["eventual"].append(track)
    return result


def budget(limit=LIMIT):
    # os.times includes child CPU after wait(); leave room for a full single race and exit.
    if cpu_seconds() >= limit - 25:
        raise TimeoutError("CPU guard: no partial score")


@torch.inference_mode()
def run(out: Path):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("transfer-feedback"):
        raise ValueError("use a fresh runs/transfer-feedback* directory")
    page = ROOT / "docs/research/transfer-feedback.md"
    run_model(out, MODEL, page.read_text().partition("\n## Results")[0].rstrip(), LIMIT, started)


@torch.inference_mode()
def run_model(out, model, protocol, limit, started, *, release=RELEASE):
    stock, source, references, act = inputs(model)
    tracks = source["tracks"]
    out.mkdir(exist_ok=False)
    ws = probe(out, tracks, stock)
    plan = freeze(
        out / "plan.json",
        {
            "protocol": protocol,
            "script": file_sha256(Path(__file__)),
            "pin": KARTSIM_COMMIT,
            "stock": file_sha256(stock.client / "env-server.mjs"),
            "probe": file_sha256(ws.client / "env-server.mjs"),
            "archive": ARCHIVE,
            "counters": COUNTERS,
            "model": model,
            "actor": source["models"][model],
            "tracks": tracks,
            "reset": 999,
            "kart": 0,
            "hold": [OFFSET, release],
            "cpu_limit": limit,
        },
    )
    print("frozen", plan, flush=True)
    log = ws.client / "counts.jsonl"
    races = 0

    def trial(track, name, tape=(), policy=None):
        nonlocal races
        budget(limit)
        end = len(tape) if policy is None else 0
        with KRL1Process(
            ws,
            track,
            1,
            999,
            EnvConfig(),
            mode="eval",
            engine="js",
            extra_env={"R34_TAPE_END": str(end)},
            log_dir=out / "logs",
        ) as proc:
            trace = drive(proc, tape, policy)
        race = trace.race
        races += 1
        lines = log.read_bytes().splitlines()
        if len(lines) != races:
            raise ValueError("missing or duplicate counter")
        counter = json.loads(lines[-1])
        events = check_counter(counter, 0, race.decisions)
        if race.outcome == CUTOFF and counter["ticks"] != 2 * race.decisions:
            raise ValueError("incomplete tape step")
        path = evaluate.save_actions(
            race, out / f"{track}-{name}.json", track=track, config=EnvConfig()
        )
        if race.finished:
            budget(limit)
            with KRL1Process(
                stock, track, 1, 999, EnvConfig(), mode="eval", engine="js", log_dir=out / "logs"
            ) as proc:
                replay = drive(proc, json.loads(path.read_bytes())["actions"])
            trace.check_prefix(replay, race.decisions)
            if replay.race != race:
                raise ValueError("stock replay mismatch")
        return trace, {
            "outcome": race.outcome,
            "seconds": race.seconds,
            "steps": race.decisions,
            "progress_m": race.progress,
            "events": events,
            "counter": counter,
            "tape_sha256": file_sha256(path),
        }

    originals = {}
    for track in tracks:
        original = trial(track, "donor", policy=act)
        ref, counter = references[track]
        row = original[1]
        keys = ("outcome", "seconds", "steps", "tape_sha256")
        if row["counter"] != counter or any(row[k] != ref[k] for k in keys if k in ref):
            raise ValueError(f"{track}: R29 reproduction mismatch")
        originals[track] = original
    print("all donors matched", cpu_seconds(), flush=True)
    rows = []
    for track, original in originals.items():
        row = {"track": track, "donor": original[1], "status": "short"}
        tape = held(original[0].race.actions, release=release)
        if tape is not None:
            live = trial(track, "live", tape[:release], act)
            frozen = trial(track, "frozen", tape)
            row.update(
                compare(original, live, frozen, release=release), live=live[1], frozen=frozen[1]
            )
        rows.append(row)
        print(track, row["status"], cpu_seconds(), flush=True)
    scores = summarize(rows, tracks)
    budget(limit)
    digest = freeze(
        out / "summary.json",
        {
            "plan_sha256": plan,
            "rows": rows,
            "scores": scores,
            "cpu_s": cpu_seconds(),
            "wall_s": time.monotonic() - started,
        },
    )
    print(digest, scores)
    return digest


if __name__ == "__main__":
    tyro.cli(run)
