"""Diagnose post-milestone failures with a single matched steering release."""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import donor_recovery as donor
import numpy as np
import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate, observation, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

PLAN_SHA = "970bd095a77615f4cc11adf5e1c258d41dfaeaf7220c675462a25b11985845e8"
SUMMARY_SHA = "2e0f15d513590292e3a9e48204a81c0b4821f1a82aedc18189cd17c5a95b3748"
WALL = observation.index("wall_contact")
SPEED = observation.index("forward_speed")
SLOW_KMH = 20
PULSE = 8
LAG_M = 100


def diagnose(trace, clean, stop):
    """Index observations by decisions completed; progress has no reset entry."""
    origin = trace.progress[stop - 1]
    milestone = next(
        i
        for i, progress in enumerate(trace.progress[stop : stop + donor.HORIZON], stop + 1)
        if progress - origin >= donor.TARGET
    )
    events = {"first_wall": None, "first_lag": None, "trigger": None}
    for i in range(milestone + 1, len(trace.progress)):
        # obs on the terminal step is the next episode's reset, not a contact.
        obs = np.frombuffer(trace.observations[i], dtype=np.float32)
        wall = bool(obs[WALL])
        kmh = float(obs[SPEED]) * 216
        metres = trace.progress[i - 1]
        gap = clean.progress[i - 1] - metres if i <= len(clean.progress) else None
        point = {"cut": i, "progress_m": metres, "lag_m": gap, "forward_kmh": kmh, "wall": wall}
        if wall and events["first_wall"] is None:
            events["first_wall"] = point
        if wall and abs(kmh) < SLOW_KMH and events["trigger"] is None:
            events["trigger"] = point
        if gap is not None and gap >= LAG_M and events["first_lag"] is None:
            events["first_lag"] = point
    return {"milestone": milestone, **events}


@dataclass
class Release:
    policy: evaluate.Policy
    index: int
    cut: int | None
    changed: int = 0

    def __call__(self, obs):
        command = self.policy(obs)
        if self.cut is not None and self.cut <= self.index < self.cut + PULSE:
            command = command.copy()
            neutral = actions.STEER.index("none")
            self.changed += int(command[0, 0] != neutral)
            command[0, 0] = neutral
        self.index += 1
        return command


def verify(control, branch, release):
    matched = control.race.decisions if release.cut is None else release.cut
    control.check_prefix(branch, matched)
    if not release.changed and control.race != branch.race:
        raise RuntimeError("unchanged intervention diverged")
    return matched


def tally(rows):
    counts = {
        "pairs": len(rows),
        "no_trigger": 0,
        "trigger_no_change": 0,
        "effective": 0,
        "repeated_lag_dnfs": 0,
        "matched_lag_dnfs": 0,
        "rescued": 0,
        "lost": 0,
        "both_finished": 0,
        "both_dnf": 0,
        "slower_finishes": 0,
        "shorter_dnfs": 0,
    }
    for row in rows:
        base, branch = row["ppo"], row["release"]
        for result in (base, branch):
            if result["outcome"] == "finished" and not result.get("verified_actions_sha256"):
                raise RuntimeError("unverified finish")
        if row["trigger"] is None:
            counts["no_trigger"] += 1
        elif not row["changed"]:
            counts["trigger_no_change"] += 1
        else:
            counts["effective"] += 1
        before = base["outcome"] == "finished"
        after = branch["outcome"] == "finished"
        if not before and row["first_lag"] is not None:
            counts["repeated_lag_dnfs"] += 1
            counts["matched_lag_dnfs"] += int(row["changed"] > 0)
        if before and after:
            counts["both_finished"] += 1
            counts["slower_finishes"] += int(branch["seconds"] > base["seconds"])
        elif not before and not after:
            counts["both_dnf"] += 1
            counts["shorter_dnfs"] += int(branch["progress_m"] < base["progress_m"])
        else:
            counts["lost" if before else "rescued"] += 1
    return counts | {
        "diagnosis_gate": counts["matched_lag_dnfs"] >= 2,
        "benefit_gate": counts["rescued"] >= 1 and counts["lost"] == 0,
    }


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected input digest: {path}")
    return data


def run(
    actor: Path = Path("runs/r9-retry-91/out/study/slow/actor.pt"),
    source: Path = Path("runs/donor-recovery"),
    workspace: Path = Path("runs/first-visits-b/workspace"),
    out: Path = Path("runs/long-recovery"),
):
    started = time.monotonic()
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = json.loads(checked(source / "plan.json", PLAN_SHA))
    original = json.loads(checked(source / "summary.json", SUMMARY_SHA))
    local = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(local.upstream, workspace.resolve(), local.node_bin)
    if (
        not ws.is_ready(donor.TRACK)
        or file_sha256(ws.track_file(donor.TRACK)) != plan["track_sha256"]
        or not ws.upstream.commit == KARTSIM_COMMIT == plan["pin"]
        or plan["track"] != donor.TRACK
        or plan["seed"] != evaluate.EVAL_SEED
        or plan["actor_sha256"] != donor.ACTOR_SHA
        or EnvConfig().repeat != 2
    ):
        raise ValueError("donor workspace or protocol mismatch")
    net = ppo.Policy()
    weights = io.BytesIO(checked(actor, donor.ACTOR_SHA))
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("nonfinite actor")
    policy = net.eval().as_policy(True)
    protocol = {
        "donor_plan": plan,
        "donor_summary_sha256": SUMMARY_SHA,
        "budget": "one clean + all nine pairs + JS replays of all finishes; one CPU thread",
        "lag_m": LAG_M,
        "trigger": f"first nonterminal wall strictly after +100m with abs(forward_kmh) < {SLOW_KMH}",
        "intervention": f"clear steering only for the next {PULSE} PPO decisions, once",
        "diagnosis_gate": "at least two PPO DNFs with same-index clean lag >= threshold and a matched changed intervention",
        "benefit_gate": "at least one verified rescue and no lost finish",
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(protocol, indent=2))
    clean, reference = donor.trial(ws, out, "clean", policy=policy)
    if reference != original["clean"][0]:
        raise RuntimeError("clean reference mismatch")
    rows = []
    for prior in original["pairs"]:
        offset, side = prior["offset"], prior["side"]
        stop = offset + donor.WIDTH
        tape, changed = donor.intervene(clean.race.actions, offset, side)
        if not changed or changed != prior["changed"]:
            raise RuntimeError("steering disturbance mismatch")
        name = f"{offset}-{side}"
        control, base = donor.trial(ws, out, f"{name}-ppo", tape[:stop], policy)
        clean.check_prefix(control, offset)
        if base | control.score(stop) != prior["ppo"]:
            raise RuntimeError(f"{name}: donor control mismatch")
        events = diagnose(control, clean, stop)
        trigger = events["trigger"]
        release = Release(policy, stop, trigger["cut"] if trigger else None)
        branch, result = donor.trial(ws, out, f"{name}-release", tape[:stop], release)
        prefix = verify(control, branch, release)
        rows.append(
            {
                "offset": offset,
                "side": side,
                "disturbed": changed,
                **events,
                "matched_prefix": prefix,
                "changed": release.changed,
                "ppo": base,
                "release": result,
                "delta_progress_m": result["progress_m"] - base["progress_m"],
            }
        )
    drives = [reference] + [r[k] for r in rows for k in ("ppo", "release")]
    replays = [r for r in drives if r["outcome"] == "finished"]
    cost = {
        "drives": len(drives),
        "replays": len(replays),
        "decisions_including_replays": sum(r["decisions"] for r in drives + replays),
        "wall_s": round(time.monotonic() - started, 3),
    }
    counts = tally(rows)
    report = {"clean": reference, "rows": rows, "counts": counts, "cost": cost}
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(counts | cost)


if __name__ == "__main__":
    tyro.cli(run)
