"""Reciprocal first-disagreement interventions on the exposed China R09 loss."""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import fresh_score
import numpy as np
import torch
import tyro
from novel_roads import freeze

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

TRACK = "china_R09"
WORKSPACE = Path("runs/fold-screen-a/workspace")
WIDTHS = (1, 8)
CPU_LIMIT = 145
# Pin the score roots, not just the hashes supplied beside each actor.
SCORES = {
    "r15": "05fb397fefd881e088727d503dd4826e018f860860770fd0f0b66fbb551fc683",
    "r17": "fa4950f14d851db81bc0469daf59a1d27880f2c3333dcbdf0dd29148465f1bc9",
}
ASSETS = {
    "env-server.mjs": fresh_score.SERVER,
    "china_R09-track.1s": "95a5624381202143af0a4f972578f654c26d281eee64d9d5d5adcd3178498fd8",
    "china_R09-track.json": "d7ed8f345c07e39566e6cbe4d93b900f91ddd5ad12824c9820020855ef0083cb",
    "kart-profiles.json": "5ee619b1102ee70d4a9e4ba1c8ff16ac6317d353a2154caa8eb91f32cf2198a6",
}


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"digest mismatch: {path}")
    return data


def load(arm):
    short = arm == "r15"
    model = "candidate" if short else "sixteen-long"
    score = Path(f"runs/{arm}-score/seed-153")
    study = Path("runs/r15-scale-a" if short else "runs/r17-exposure-a") / "out/seed-153"
    summary = json.loads(checked(score / "summary.json", SCORES[arm]))
    plan = json.loads(checked(score / "plan.json", summary["plan_sha256"]))
    rows = json.loads(checked(score / "rows.json", summary["rows_sha256"]))
    (row,) = [r for r in rows if r["track"] == TRACK and r["model"] == model]
    if (
        plan["training_seed"] != 153
        or plan["pin"] != KARTSIM_COMMIT
        or plan["server"] != fresh_score.SERVER
        or plan["seed"] != evaluate.EVAL_SEED
        or plan["engine"] != "js"
        or plan["kart"] != 0
        or plan["mirror"]
        or row["status"] != "evaluated"
    ):
        raise ValueError("score protocol mismatch")
    folder = study / "sixteen"
    checkpoint = plan["checkpoints"]["sixteen"] if short else plan["checkpoint"]
    manifest = plan["manifests"]["sixteen"] if short else plan["manifest"]
    checked(study / "plan.json", plan["study_plan"])
    checked(folder / "manifest.json", manifest)
    checked(folder / "last.pt", checkpoint["sha256"])
    actor = checked(folder / "actor.pt", checkpoint["actor_sha256"])
    if row["outcome"] == "finished":
        checked(score / f"{TRACK}-{model}.json", row["verified_actions_sha256"])
    return fresh_score.policy(io.BytesIO(actor)), {"checkpoint": checkpoint, "control": row}


def terminal(race):
    if race.engine != "js" or race.decisions != len(race.actions):
        raise ValueError("invalid race")
    return {
        "outcome": race.outcome,
        "seconds": race.seconds,
        "progress_m": race.progress,
        "decisions": race.decisions,
    }


def verify(race, ws, path, control=None):
    result = terminal(race)
    if control and any(control[k] != v for k, v in result.items()):
        raise ValueError("original terminal mismatch")
    evaluate.save_actions(race, path, track=TRACK, config=EnvConfig())
    digest = file_sha256(path)
    if race.finished:
        # Byte identity includes every original command as well as its replay config.
        if control and digest != control["verified_actions_sha256"]:
            raise ValueError("original commands mismatch")
        replay = evaluate.replay(path, ws)
        if replay.actions != race.actions or terminal(replay) != result:
            raise ValueError("replay mismatch")
    return {**result, "actions_sha256": digest, "replayed": race.finished}


def disagreement(left, right):
    a, obs_a = left
    b, obs_b = right
    for i, (x, y) in enumerate(zip(a.actions, b.actions, strict=False)):
        if obs_a[i] != obs_b[i]:
            raise ValueError("unmatched observation before disagreement")
        if x != y:
            return i
    raise ValueError("no disagreement before first terminal")


def cpu_seconds():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def drive(ws, policy, *, donor=None, index=0, width=0):
    observations = []
    start = time.monotonic()
    release = index + width

    def choose(obs):
        i = len(observations)
        # Child CPU is only accounted after exit. Reserve its elapsed time while live.
        if i % 128 == 0 and cpu_seconds() + time.monotonic() - start >= CPU_LIMIT - 10:
            raise TimeoutError("CPU reserve reached")
        observations.append(obs.tobytes())
        if index <= i < release:
            return np.array([donor[0].actions[i]])
        return policy(obs)

    race = evaluate.race(choose, ws, TRACK, engine="js")
    if donor is not None:
        original, history = donor
        if (
            race.decisions <= release
            or race.actions[:release] != original.actions[:release]
            or observations[: release + 1] != history[: release + 1]
        ):
            raise ValueError("donor prefix or release mismatch")
    return race, observations


def run(out: Path = Path("runs/exposure-drift")):
    """Require both historical seed-153 exports and the prepared local JS workspace."""
    start = time.monotonic()
    torch.set_num_threads(1)
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, WORKSPACE.resolve(), source.node_bin)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("checkout mismatch")
    for name, digest in ASSETS.items():
        checked(ws.client / name, digest)
    policies, inputs = {}, {}
    for arm in SCORES:
        policies[arm], inputs[arm] = load(arm)
    out.mkdir(parents=True, exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "schema": "exposure-drift-v1",
            "pin": KARTSIM_COMMIT,
            "assets": ASSETS,
            "track": TRACK,
            "engine": "js",
            "kart": 0,
            "training_seed": 153,
            "eval_seed": evaluate.EVAL_SEED,
            "scores": SCORES,
            "inputs": inputs,
            "cpu_limit_s": CPU_LIMIT,
            "widths": WIDTHS,
            "intervention": "First differing flat ID under identical history; swap both ways, then resume live recipient.",
            "gate": "Finish flip vs recipient control at width 1; width 8 is secondary only.",
        },
    )
    controls, results = {}, {}
    for arm, policy in policies.items():
        controls[arm] = drive(ws, policy)
        results[arm] = verify(controls[arm][0], ws, out / f"{arm}.json", inputs[arm]["control"])
    index = disagreement(controls["r15"], controls["r17"])
    fork = {"index": index, "obs_sha256": hashlib.sha256(controls["r15"][1][index]).hexdigest()}
    for arm, (race, _) in controls.items():
        command = race.actions[index]
        fork[arm] = {"command": command, "heads": actions.decode(command)}
    freeze(out / "fork.json", fork)
    for width in WIDTHS:
        for recipient, donor in (("r17", "r15"), ("r15", "r17")):
            name = f"{recipient}-with-{donor}-{width}"
            race, _ = drive(
                ws, policies[recipient], donor=controls[donor], index=index, width=width
            )
            row = verify(race, ws, out / f"{name}.json")
            row["finish_flip"] = race.finished != controls[recipient][0].finished
            results[name] = row
    report = {
        "plan_sha256": plan,
        "fork": fork,
        "results": results,
        "cpu_s": cpu_seconds(),
        "wall_s": time.monotonic() - start,
    }
    freeze(out / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    tyro.cli(run)
