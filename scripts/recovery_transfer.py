"""Paired live and aligned-tape continuations under a frozen changing queue."""

from __future__ import annotations

import struct
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch
import tyro
from novel_roads import freeze
from scratch_recovery import ACTORS, PAIRS, fresh_score, lag, load

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, actions, runtime
from kartsim_gym.manifest import file_sha256

PROFILE = ((0, 2), (173, 5), (593, 1), (1231, 4))
SIDES = ("left", "right")
OFFSET, WIDTH, HORIZON = 240, 8, 375
RELEASE = OFFSET + WIDTH
OFFSETS = (240, 400, 800)


def pending_at_release(offset):
    if offset not in OFFSETS:
        raise ValueError("unregistered offset")
    return next(lag for i, lag in reversed(PROFILE) if i < offset + WIDTH)


BUDGET = 165
CUTOFF = "tape_exhausted"
PROTOCOL = Path("docs/research/recovery-transfer.md")


def guard(start, cpu_origin):
    # RUSAGE_CHILDREN excludes the open single-threaded server until close.
    if lag.ld.cpu_seconds() - cpu_origin + (time.monotonic() - start) >= BUDGET - 5:
        raise TimeoutError("CPU reserve reached")


def override(tape, side, offset=OFFSET):
    commands = list(tape)
    changed = 0
    for i in range(offset, offset + WIDTH):
        commands[i] = (actions.STEER.index(side), *tape[i][1:])
        changed += commands[i] != tape[i]
    return commands, changed


@torch.inference_mode()
def drive(env, start, policy=None, tape=(), offset=OFFSET, *, cpu_origin=None):
    """A live arm takes only a prefix; a fixed arm never calls a policy."""
    if cpu_origin is None:
        cpu_origin = lag.ld.cpu_seconds()
    release = offset + WIDTH
    line, check = lag.ad.Actuator(), lag.ld.QueueCheck()
    changes = dict(PROFILE)
    target = changes[0]
    obs, _ = env.reset(seed=lag.dr.SEED)
    digest = sha256(obs.tobytes())
    snapshots = {}
    outcome, seconds = CUTOFF, None
    origin = gain = None
    i = 0
    while i < len(tape) or policy is not None:
        if i % 128 == 0:
            guard(start, cpu_origin)
        command = tape[i] if i < len(tape) else tuple(map(int, policy(obs[None])[0]))
        target = changes.get(i, target)
        applied = line.apply(command, target)
        after, _, term, trunc, info = env.step(applied)
        check.verify(i, command, target, line, applied, obs, after)
        progress = info["progress"]
        digest.update(bytes((*command, *applied)))
        digest.update(struct.pack("<Id??", line.cursor, progress, term, trunc))
        digest.update(after.tobytes())
        obs = after
        i += 1
        if i in (offset, release) or (i < release and (term or trunc)):
            queue = list(check.queue)
            if queue != list(enumerate(line.history[line.cursor :], line.cursor)):
                raise RuntimeError("pending commands differ from reference FIFO")
            snapshots[i] = {"trace": digest.hexdigest(), "fifo": queue, "progress_m": progress}
        if i == release:
            origin, gain = progress, 0.0
        elif release < i <= release + HORIZON:
            gain = max(gain, progress - origin)
        if term or trunc:
            outcome = info["outcome"]
            if outcome == "finished":
                seconds = info["race_time"]
            break
    local = None
    if i > release and (gain >= 100 or i >= release + HORIZON or outcome != CUTOFF):
        local = gain >= 100
    return line.history, {
        "steps": i,
        "outcome": outcome,
        "finish_s": seconds,
        "progress_m": progress,
        "peak_gain_12s_m": gain,
        "local_100m": local,
        "snapshots": snapshots,
        "trace": digest.hexdigest(),
    }


def fork(trial, policy, tape, donor, side, offset=OFFSET):
    release = offset + WIDTH
    if len(tape) <= release:
        return {"status": "donor_early", "changed": None}
    forced, changed = override(tape, side, offset)
    _, live = trial(policy, forced[:release])
    _, fixed = trial(None, forced)
    if live["snapshots"].get(offset) != donor["snapshots"][offset]:
        raise RuntimeError("pre-override donor prefix mismatch")
    if live["snapshots"] != fixed["snapshots"]:
        raise RuntimeError("fork prefix or pending queue mismatch")
    if not changed and (live != donor or fixed != donor):
        raise RuntimeError("no-op failed to reproduce donor")
    if min(live["steps"], fixed["steps"]) <= release:
        if live != fixed:
            raise RuntimeError("different early termination")
        status = "early_terminal"
    else:
        if len(live["snapshots"][release]["fifo"]) != pending_at_release(offset) + 1:
            raise RuntimeError("unexpected pending proposals at release")
        status = "changed" if changed else "no_op"
    return {"status": status, "changed": changed, "live": live, "fixed": fixed}


def compare(rows):
    def timely(r, arm):
        return r[arm]["outcome"] == "finished" and r[arm]["steps"] <= r["donor"]["steps"]

    wins = Counter((timely(r, "live"), timely(r, "fixed")) for r in rows)
    result = {
        "pairs": len(rows),
        "live_only": wins[True, False],
        "fixed_only": wins[False, True],
        "both": wins[True, True],
        "neither": wins[False, False],
    }
    for arm in ("live", "fixed"):
        result[arm] = {
            "outcomes": dict(Counter(r[arm]["outcome"] for r in rows)),
            "local_100m": sum(r[arm]["local_100m"] is True for r in rows),
            "local_unknown": sum(r[arm]["local_100m"] is None for r in rows),
        }
    return result


def score(rows):
    expected = {(s, t, k, d) for s in ACTORS for t, k in PAIRS for d in SIDES}
    panel = {(r["seed"], r["track"], r["kart"], r["side"]): r for r in rows}
    if panel.keys() != expected or len(rows) != len(expected):
        raise ValueError("incomplete or duplicate panel")
    donors = []
    for seed in ACTORS:
        for track, kart in PAIRS:
            a, b = (panel[seed, track, kart, side]["donor"] for side in SIDES)
            if a != b:
                raise ValueError("different donors across sides")
            donors.append(a)
    changed = [r for r in rows if r["status"] == "changed"]
    primary = [r for r in changed if r["donor"]["outcome"] == "finished"]
    seeds = {s: compare([r for r in primary if r["seed"] == s]) for s in ACTORS}
    sides = {d: compare([r for r in primary if r["side"] == d]) for d in SIDES}
    passed = all(x["live_only"] > x["fixed_only"] for x in (*seeds.values(), *sides.values()))
    arms = [r[m] for r in rows for m in ("live", "fixed") if m in r]
    return {
        "gate": "pass" if passed else "fail",
        "donors": dict(Counter(d["outcome"] for d in donors)),
        "slots": dict(Counter(r["status"] for r in rows)),
        "primary": compare(primary),
        "by_seed": seeds,
        "by_side": sides,
        "donor_dnf_changed": compare([r for r in changed if r["donor"]["outcome"] != "finished"]),
        "starts": len(donors) + len(arms),
        "verified_steps": sum(r["steps"] for r in donors + arms),
    }


def run(
    original: Path,
    counterpart: Path,
    paired: Path,
    out: Path = Path("runs/recovery-transfer"),
    offset: int = OFFSET,
):
    """Audit the scratch studies and freeze the full design before any start."""
    cpu_origin = lag.ld.cpu_seconds()
    pending = pending_at_release(offset)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tracks = tuple(dict.fromkeys((*fresh_score.BASE, *(t for t, _ in PAIRS))))
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    hashes = {t: file_sha256(ws.track_file(t)) for t in tracks}
    if ws.upstream.commit != KARTSIM_COMMIT or not all(hashes.values()):
        raise ValueError("wrong simulator pin or missing track")
    training = {t: hashes[t] for t in fresh_score.BASE}
    studies = {"counterpart": counterpart, "original": original, "paired": paired}
    policies = dict(load(path, training, name) for name, path in studies.items())
    if policies.keys() != ACTORS.keys() or len(set(PAIRS)) != 6:
        raise ValueError("unexpected panel")
    out.mkdir(parents=True, exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "schema": "recovery-transfer-v1",
            "protocol": PROTOCOL.read_text(),
            "script_sha256": file_sha256(Path(__file__)),
            "pin": KARTSIM_COMMIT,
            "engine": "native",
            "eval_seed": lag.dr.SEED,
            "hashes": hashes,
            "actors": ACTORS,
            "pairs": PAIRS,
            "profile": PROFILE,
            "offset": offset,
            "pending": pending,
            "width": WIDTH,
            "sides": SIDES,
            "horizon": HORIZON,
            "cpu_limit_s": BUDGET,
        },
    )
    rows = []
    try:
        for seed, policy in policies.items():
            for track, kart in PAIRS:

                def trial(driver, prefix, track=track, kart=kart):
                    start = time.monotonic()
                    guard(start, cpu_origin)
                    with KartSimEnv(
                        track,
                        config=EnvConfig(kart=kart),
                        mode="eval",
                        workspace=ws,
                        engine="native",
                        engine_fallback=False,
                        auto_setup=False,
                    ) as env:
                        return drive(env, start, driver, prefix, offset, cpu_origin=cpu_origin)

                tape, donor = trial(policy, ())
                cell = {"seed": seed, "track": track, "kart": kart, "donor": donor}
                freeze(out / f"donor-{len(rows) // 2:02}.json", {**cell, "tape": tape})
                for side in SIDES:
                    row = {**cell, "side": side, **fork(trial, policy, tape, donor, side, offset)}
                    freeze(out / f"slot-{len(rows):02}.json", row)
                    rows.append(row)
            print(
                len(rows), "slots", round(lag.ld.cpu_seconds() - cpu_origin, 2), "CPU s", flush=True
            )
        report = score(rows)
    except TimeoutError:
        report = {"gate": "incomplete", "completed_slots": len(rows), "planned_slots": 36}
    report.update(cpu_s=lag.ld.cpu_seconds() - cpu_origin, plan_sha256=plan)
    freeze(out / "summary.json", report)
    print(report)


if __name__ == "__main__":
    tyro.cli(run)
