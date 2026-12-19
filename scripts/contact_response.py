"""Does the frozen driver correct after slow wall contact with the delay still on?"""

from __future__ import annotations

import json
import time
from pathlib import Path

import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, actions, runtime
from kartsim_gym.manifest import file_sha256

if __package__:
    from . import adaptive_delay as ad
    from . import recovery_forks as rf
else:
    import adaptive_delay as ad
    import recovery_forks as rf

TRACKS = ("village_R01", "china_R07", "wkc_R04")
KARTS = (0, 1398, 83)
SEED = 20700
LAG = 2
PULSE = 32
PROFILE = ((0, LAG),)


def align(clean, progress):
    """Match a post-step state once; its *next* command starts the tape."""
    i = min(range(len(clean) - 1), key=lambda j: abs(clean[j].progress - progress))
    return i + 1, clean[i].progress - progress


def brief_replay(policy, tape):
    """Ignore the first PULSE observations, then restore the original policy."""
    if len(tape) < PULSE:
        raise ValueError("short tape")
    commands = iter(tape[:PULSE])

    def propose(batch):
        step = next(commands, None)
        return policy(batch) if step is None else [actions.decode(step.proposed)]

    return propose


def outcome(trace):
    last = trace[-1]
    return {
        "outcome": last.outcome or "tape_exhausted",
        "finish_s": last.race_s if last.outcome == "finished" else None,
        "decisions": len(trace),
        "progress_m": round(last.progress, 3),
    }


def contrast(live, branch, cut):
    """Verify the shared history, then compare only decisions both arms actually made."""
    prefix = ad.dr.prefix_hash(branch[:cut])
    if prefix != ad.dr.prefix_hash(live[:cut]) or branch[:cut] != live[:cut]:
        raise RuntimeError("prefix mismatch")
    n = min(len(live), len(branch)) - cut
    proposals, applied = [], []
    for i in range(n):
        a, b = live[cut + i], branch[cut + i]
        if a.proposed != b.proposed:
            proposals.append(i)
        if a.applied != b.applied:
            applied.append(i)
        elif not applied and a.post_obs != b.post_obs:
            raise RuntimeError("state diverged before the first changed input")
        for trace in (live, branch):
            if trace[cut + i].applied != trace[max(0, cut + i - LAG)].proposed:
                raise RuntimeError("broken delay queue")
    score = rf.score(branch, cut, live)
    first = applied[0] if applied else None
    return {
        **score,
        "prefix_sha256": prefix,
        "compared_n": n,
        "changed_proposals": len(proposals),
        "first_proposal_change": proposals[0] if proposals else None,
        "changed_applied": len(applied),
        "changed_applied_12s": sum(i < rf.HORIZON for i in applied),
        "first_applied_live_branch": (
            [live[cut + first].applied, branch[cut + first].applied] if applied else None
        ),
        "no_op": not applied and len(live) == len(branch),
        "local_100m": (
            None
            if not score["local_100m"] and not branch[-1].outcome and len(branch) - cut < rf.HORIZON
            else score["local_100m"]
        ),
    }


def without_wall(policy):
    """Hide one sensor after the fork, preserving velocity and action echoes."""

    def masked(batch):
        copied = batch.copy()
        copied[:, rf.WALL] = 0
        return policy(copied)

    return masked


def study(env, policy):
    live, report = ad.drive(env, policy, PROFILE, "baseline")
    cut = report["first_trigger"]
    row = {"cut": cut, "wall_steps": sum(s.wall for s in live), "live": outcome(live)}
    if cut is None:
        return row
    prefix = live[:cut]
    hit = prefix[-1]
    clean = rf.drive(env, SEED, policy, disturb=False)
    start, offset = align(clean, hit.progress)
    tape = clean[start:]
    # rf.drive queues tape.applied as proposals. This is valid ONLY for an undelayed donor.
    if any(s.proposed != s.applied for s in clean):
        raise RuntimeError("donor was delayed")
    row.update(
        prefix_sha256=ad.dr.prefix_hash(prefix),
        contact_m=round(hit.progress, 3),
        forward_kmh=round(hit.kmh, 3),
        pending=[s.proposed for s in prefix[-LAG:]],
        clean=outcome(clean),
        tape_start=start,
        tape_offset_m=round(offset, 3),
        live=rf.score(live, cut, live),
    )
    blind = rf.drive(env, SEED, None, prefix=prefix, tape=tape)
    row["tape"] = contrast(live, blind, cut)
    masked = rf.drive(env, SEED, without_wall(policy), prefix=prefix)
    row["masked"] = contrast(live, masked, cut)
    if len(tape) >= PULSE:
        pulse = rf.drive(env, SEED, brief_replay(policy, tape), prefix=prefix)
        if pulse[: cut + PULSE] != blind[: cut + PULSE]:
            raise RuntimeError("short and full tape disagree")
        row["pulse"] = contrast(live, pulse, cut)
    return row


def run(
    generalist: Path = Path("runs/r3-inputs/eight.pt"),
    out: Path = Path("runs/contact-response"),
):
    """Run the fixed development panel sequentially, without a guard or training."""
    if out.exists():
        raise FileExistsError(out)
    if file_sha256(generalist) != ad.PARENT or ad.dr.SEED != SEED:
        raise ValueError("expected the frozen eight-track parent and seed 20700")
    import torch

    from kartsim_gym.baselines import ppo

    started = time.monotonic()
    torch.set_num_threads(1)
    ws = runtime.workspace(TRACKS, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong simulator version")
    policy = ppo.load(generalist)[0].eval().as_policy(True)
    panel = [(track, kart) for track in TRACKS for kart in KARTS]
    protocol = {
        "schema": "contact-response-v2",
        "panel": panel,
        "seed": SEED,
        "lag": LAG,
        "pulse_n": PULSE,
        "contact": "first nonterminal wall_contact with abs(forward_kmh) < 20",
        "horizon": rf.HORIZON,
        "engine": "native",
        "checkpoint_sha256": ad.PARENT,
        "pin": KARTSIM_COMMIT,
        "track_hashes": {t: file_sha256(ws.track_file(t)) for t in TRACKS},
    }
    out.mkdir(parents=True)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    rows = []
    for track, kart in panel:
        with KartSimEnv(
            track,
            config=EnvConfig(kart=kart),
            mode="eval",
            workspace=ws,
            engine="native",
            engine_fallback=False,
            auto_setup=False,
        ) as env:
            row = study(env, policy)
        rows.append({"track": track, "kart": kart, **row})
        print(track, kart, row["cut"], row["live"]["outcome"], flush=True)
    result = {**protocol, "rows": rows, "wall_s": round(time.monotonic() - started, 2)}
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
