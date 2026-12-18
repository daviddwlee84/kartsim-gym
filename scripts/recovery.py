"""Separate section starts, closed-loop corrections and externally triggered simulator rescue."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import tyro

from kartsim_gym import EnvConfig, KartSimEnv, actions, observation, render, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.evaluate import race
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OUTCOMES

WALL = observation.index("wall_contact")


def exchange(proc, command=None):
    if command is not None:
        print(command, file=proc.stdin, flush=True)
    for line in proc.stdout:
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    raise RuntimeError("recovery helper stopped before returning a result")


def official(proc, policy, mode: str):
    """Apply at most one treatment, 16 decisions after first wall contact."""
    state = exchange(proc, "start")
    first_wall = intervention = None
    choices = []
    while not state["done"]:
        if first_wall is None and state["obs"][WALL]:
            first_wall = state["steps"]
        command = int(actions.encode(policy(np.asarray([state["obs"]], dtype=np.float32)))[0])
        if first_wall is not None and state["steps"] == first_wall + 16:
            intervention = {k: state[k] for k in ("steps", "lap", "section", "progress", "rescues")}
            if mode == "neutral":
                command = 0
            elif mode == "rescue":
                command = "rescue"
        choices.append(command)
        state = exchange(proc, command)
    return {
        "outcome": OUTCOMES[state["outcome"]],
        "decisions": state["steps"],
        "progress_m": round(state["progress"], 3),
        "first_wall_step": first_wall,
        "trigger": intervention,
        "total_rescues": state["rescues"],
        "seconds": state["raceMs"] / 1000 if state["outcome"] == 1 else None,
    }, choices


def check_official(policy, ws, track):
    reference = race(policy, ws, track)
    helper = render._helper(ws, "kartsim-gym-recovery", dependency=ws.client / "env-server.mjs")
    command = ["node", helper.name, track, str(ws.track_info(track)["laps"])]
    runs = {}
    with subprocess.Popen(
        command,
        cwd=ws.client,
        env=ws.env(),
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        sections = exchange(proc)["sections"]
        if not sections or len(sections) != len(set(sections)):
            raise ValueError("expected distinct valid section starts")
        for mode in ("control", "neutral", "rescue"):
            result, choices = official(proc, policy, mode)
            if mode == "control":
                if (
                    choices != reference.actions
                    or result["outcome"] != reference.outcome
                    or result["seconds"] != reference.seconds
                    or abs(result["progress_m"] - reference.progress) > 0.01
                ):
                    raise RuntimeError("unmodified JS probe diverged from official race")
            elif result["trigger"] != runs["control"]["trigger"]:
                raise RuntimeError("pre-intervention states diverged")
            runs[mode] = result
            if result["trigger"] is None:
                break
    if proc.returncode:
        raise RuntimeError(f"JS probe exited {proc.returncode}")
    return sections, runs


def practice(ws, policy, track, section, seed, flying):
    config = EnvConfig(
        official=0,
        laps=1,
        start_section=section,
        flying_start=flying,
        episode_steps=EnvConfig().eval_steps(),
    )
    with KartSimEnv(track, engine="native", workspace=ws, config=config) as env:
        obs, _ = env.reset(seed=seed)
        clear = False
        while True:
            obs, _, terminated, truncated, info = env.step(policy(obs[None])[0])
            clear |= info["progress"] >= 100
            if terminated or truncated:
                return {
                    "section": section,
                    "seed": seed,
                    "flying": flying,
                    "clear": clear or info["finished"],
                    "outcome": info["outcome"],
                    "decisions": info["episode_steps"],
                    "progress_m": round(info["progress"], 3),
                }


def steering_trials(ws, policy, track):
    """Identical prefixes, eight forced steering decisions, then replay or resume feedback."""
    clean = race(policy, ws, track, engine="native")
    if not clean.finished:
        return {"skipped": "no finishing reference"}
    trials = []
    for percent in (10, 30, 50, 70, 90):
        start = len(clean.actions) * percent // 100
        stop = start + 8
        if stop >= len(clean.actions):
            continue
        for steer in (1, 2):
            script = clean.actions.copy()
            for i in range(start, stop):
                script[i] = int(actions.encode([steer, *actions.decode(script[i])[1:]]))
            changed = sum(a != b for a, b in zip(script, clean.actions, strict=True))
            row = {"percent": percent, "steer": actions.STEER[steer], "changed": changed}
            if changed:
                for mode in ("replay", "feedback"):
                    sequence = iter(script[:stop] if mode == "feedback" else script)

                    def drive(obs, stream=sequence, feedback=mode == "feedback"):
                        next_id = next(stream, None)
                        if next_id is not None:
                            return np.asarray([next_id])
                        return policy(obs) if feedback else np.asarray([actions.FORWARD])

                    result = race(drive, ws, track, engine="native")
                    if result.actions[:stop] != script[:stop]:
                        raise RuntimeError("trial ended before control could return")
                    row[mode] = {
                        "outcome": result.outcome,
                        "seconds": result.seconds,
                        "progress_m": result.progress,
                    }
            trials.append(row)
    return {"reference_s": clean.seconds, "trials": trials}


def probe(
    checkpoint: Path,
    out: Path,
    tracks: tuple[str, ...] = ("village_R01", "village_R01_rvs", "village_R12"),
    seed: int = 91,
    official_only: bool = False,
    perturb: bool = False,
) -> None:
    """Use prepared tracks only. Never treat a practice reset as an in-race action."""
    if not tracks or any(not name.replace("_", "").isalnum() for name in tracks):
        raise ValueError("provide track IDs")
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    model, _ = ppo.load(checkpoint)
    policy = model.as_policy(True)
    ws = runtime.workspace(tracks, auto_setup=False)
    report = {"checkpoint_sha256": file_sha256(checkpoint), "tracks": {}}
    out.parent.mkdir(exist_ok=True, parents=True)
    for track in tracks:
        sections, races = check_official(policy, ws, track)
        print(track, len(sections), races, flush=True)
        details = []
        if not official_only:
            for section in sections:
                for flying in (False, True):
                    details.append(practice(ws, policy, track, section, seed + section, flying))
        report["tracks"][track] = {"sections": sections, "official": races, "practice": details}
        if perturb:
            report["tracks"][track]["steering"] = steering_trials(ws, policy, track)
        out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(probe)
