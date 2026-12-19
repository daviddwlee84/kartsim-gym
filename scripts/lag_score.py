"""Score final lag-rollout actors and two frozen controls on the native development panel."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import lead_policy
import learned_delay as ld
import torch
import tyro
from anchor_disagreement import policy as load_policy
from learned_delay import ad, dr
from novel_roads import freeze
from road_diversity import BASE

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, runtime
from kartsim_gym.manifest import file_sha256

SEEDS = (131, 132)
ARMS = tuple(f"{seed}-{arm}" for seed in SEEDS for arm in ("clean", "delay"))
MODES = ("raw", "adaptive", *ARMS)
PROFILES = {**ld.PROFILES, **lead_policy.PROFILES}
BLOCKS = {"clean": ("clean",), "repeat": ("pulse", "step"), "additional": ("ramp", "return")}
ROUNDS = 64
PER_TRACK = ROUNDS * 8 * 128


def audit(study, hashes):
    plan = json.loads((study / "plan.json").read_text())
    report = json.loads((study / "summary.json").read_text())
    expected = {
        "schema": "lag-rollout-v1",
        "seeds": list(SEEDS),
        "pin": KARTSIM_COMMIT,
        "parent": ad.PARENT,
        "tracks": list(BASE),
        "rounds": ROUNDS,
        "hashes": {t: hashes[t] for t in BASE},
    }
    if plan != expected or set(report) != set(ARMS):
        raise ValueError("wrong lag plan or incomplete set of arms")
    for name in ARMS:
        folder = study / name
        row = report[name]
        training = json.loads((folder / "summary.json").read_text())
        if (
            row["decisions"] != PER_TRACK * len(BASE)
            or training["decisions_by_track"] != dict.fromkeys(BASE, PER_TRACK)
            or training.get("decisions", row["decisions"]) != row["decisions"]
            or training.get("rounds", ROUNDS) != ROUNDS
        ):
            raise ValueError(f"wrong training budget: {name}")
        rollout = row["rollout"]
        if rollout != training.get("delayed_training"):
            raise ValueError(f"inconsistent rollout report: {name}")
        if name.endswith("-delay"):
            if (
                not isinstance(rollout, dict)
                or rollout["seed"] != int(name.split("-")[0])
                or rollout["maximum"] != 5
                or rollout["period"] != 256
                or rollout["decisions"] != row["decisions"]
                or len(rollout["ages"]) != 6
                or sum(rollout["ages"]) != row["decisions"]
                or not rollout["changed"]
                or not rollout["switches"]
            ):
                raise ValueError(f"wrong lag exposure: {name}")
        elif rollout is not None:
            raise ValueError(f"unexpected lag exposure: {name}")
        for filename, key in (("actor.pt", "actor_sha256"), ("last.pt", "sha256")):
            path = folder / filename
            if not path.is_file() or file_sha256(path) != row[key]:
                raise ValueError(f"checkpoint mismatch: {path}")
    return plan, report


@torch.inference_mode()
def race(env, policy, profile, *, adaptive=False):
    """One full race. Only the evaluator sees the schedule and actuator."""
    observer = ad.AdaptiveEcho() if adaptive else None
    line, check = ad.Actuator(), ld.QueueCheck()
    changes = dict(profile)
    target = changes[0]
    digest = sha256()
    contact = None
    progress = peak = 0.0
    i = 0
    obs, _ = env.reset(seed=dr.SEED)
    while True:
        pending = observer.pending() if observer else []
        local = dr.forecast(obs, pending) if pending else obs
        command = tuple(map(int, policy(local[None])[0]))
        kmh = float(obs[ad.rf.SPEED]) * 216
        if contact is None and obs[ad.rf.WALL] and abs(kmh) < 20:
            contact = {"decision": i, "progress_m": progress, "forward_kmh": kmh}
            peak = progress
        target = changes.get(i, target)
        applied = line.apply(command, target)
        after, _, term, trunc, info = env.step(applied)
        check.verify(i, command, target, line, applied, obs, after)
        if observer:
            observer.observe(obs, command, after)
        digest.update(bytes((*command, *applied)))
        digest.update(after.tobytes())
        progress = info["progress"]
        if contact is not None and i - contact["decision"] < ad.rf.HORIZON:
            peak = max(peak, progress)
        obs = after
        i += 1
        if term or trunc:
            break
    if contact is not None:
        gain = peak - contact["progress_m"]
        contact.update(peak_gain_12s_m=gain, local_100m=gain >= 100, outcome=info["outcome"])
    return {
        "outcome": info["outcome"],
        "finish_s": info["race_time"] if info["outcome"] == "finished" else None,
        "progress_m": progress,
        "first_slow_contact": contact,
        "verified_steps": i,
        "holds": line.holds,
        "skips": line.skips,
        "trace_sha256": digest.hexdigest(),
    }


def counts(rows):
    contacts = [r["first_slow_contact"] for r in rows if r["first_slow_contact"] is not None]
    return {
        "races": len(rows),
        "finishes": sum(r["outcome"] == "finished" for r in rows),
        "dnfs": dict(Counter(r["outcome"] for r in rows if r["outcome"] != "finished")),
        "first_slow_contacts": len(contacts),
        "local_100m": sum(c["local_100m"] for c in contacts),
        "after_contact": dict(Counter(c["outcome"] for c in contacts)),
    }


def paired(panel, profiles, candidate, control):
    gains, losses, shared = [], [], []
    for t, k in ad.PAIRS:
        for p in profiles:
            a, b = panel[t, k, p, candidate], panel[t, k, p, control]
            won, ref = a["outcome"] == "finished", b["outcome"] == "finished"
            if won != ref:
                (gains if won else losses).append([t, k, p])
            elif won:
                shared.append([t, k, p, a["finish_s"] - b["finish_s"]])
    return {"gains": gains, "losses": losses, "shared_finish_delta_s": shared}


def score(rows):
    panel = {(r["track"], r["kart"], r["profile"], r["mode"]): r for r in rows}
    expected = {(t, k, p, m) for t, k in ad.PAIRS for p in PROFILES for m in MODES}
    if panel.keys() != expected or len(rows) != len(expected):
        raise ValueError("incomplete or duplicate panel")
    for t, k in ad.PAIRS:
        raw = panel[t, k, "clean", "raw"]
        adaptive = panel[t, k, "clean", "adaptive"]
        if raw["trace_sha256"] != adaptive["trace_sha256"]:
            raise RuntimeError("clean parent traces diverged")
    by_profile = {
        p: {m: counts([panel[t, k, p, m] for t, k in ad.PAIRS]) for m in MODES} for p in PROFILES
    }
    comparisons = {}
    passed = True
    for seed in SEEDS:
        candidate = f"{seed}-delay"
        comparisons[candidate] = {}
        for control in (f"{seed}-clean", "raw", "adaptive"):
            changes = {
                block: paired(panel, profiles, candidate, control)
                for block, profiles in BLOCKS.items()
            }
            comparisons[candidate][control] = changes
            passed &= not changes["clean"]["losses"] and all(
                len(changes[b]["gains"]) > len(changes[b]["losses"])
                for b in ("repeat", "additional")
            )
    return {"gate": "pass" if passed else "fail", "profiles": by_profile, "paired": comparisons}


def run(study: Path, out: Path, init: Path = Path("runs/r3-inputs/eight.pt")):
    """Validate all training inputs before running the full panel in a fresh directory."""
    torch.set_num_threads(1)
    tracks = tuple(dict.fromkeys((*BASE, *(t for t, _ in ad.PAIRS))))
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    hashes = {t: file_sha256(ws.track_file(t)) for t in tracks}
    if ws.upstream.commit != KARTSIM_COMMIT or not all(hashes.values()):
        raise ValueError("wrong simulator pin or missing track")
    training, report = audit(study, hashes)
    parent = load_policy(init, ad.PARENT, parent=True)
    policies = {"raw": parent, "adaptive": parent}
    for name in ARMS:
        policies[name] = load_policy(study / name / "actor.pt", report[name]["actor_sha256"])
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "schema": "lag-score-v1",
            "protocol_sha256": file_sha256(Path("docs/research/lag-rollout.md")),
            "training": training,
            "checkpoints": report,
            "engine": "native",
            "eval_seed": dr.SEED,
            "hashes": hashes,
            "pairs": ad.PAIRS,
            "profiles": PROFILES,
            "modes": MODES,
            "blocks": BLOCKS,
        },
    )
    rows = []
    for track, kart in ad.PAIRS:
        for key, profile in PROFILES.items():
            for mode, policy in policies.items():
                with KartSimEnv(
                    track,
                    config=EnvConfig(kart=kart),
                    mode="eval",
                    workspace=ws,
                    engine="native",
                    engine_fallback=False,
                    auto_setup=False,
                ) as env:
                    result = race(env, policy, profile, adaptive=mode == "adaptive")
                rows.append(dict(track=track, kart=kart, profile=key, mode=mode, **result))
                print(track, kart, key, mode, result["outcome"], flush=True)
    summary = score(rows)
    freeze(out / "summary.json", {**summary, "rows": rows, "cpu_s": ld.cpu_seconds()})
    print(summary["gate"])


if __name__ == "__main__":
    tyro.cli(run)
