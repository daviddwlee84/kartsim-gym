"""Check JS pose packets against the reference KRL1 stream before adding a renderer."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import tyro

from kartsim_gym import EnvConfig, actions, render, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.evaluate import EVAL_SEED


def receive(proc, command=None):
    if command is not None:
        print(command, file=proc.stdin, flush=True)
    for line in proc.stdout:
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    raise RuntimeError("missing pose packet")


def validate(state, obs, episode, step, previous, done):
    pose = state["pose"]
    if (pose["episode"], state["steps"], state["done"]) != (episode, step, done):
        raise ValueError("stale or misordered frame")
    if pose["tickMs"] != 16 or (
        previous is not None and pose["nowMs"] - previous not in ((16, 32) if done else (32,))
    ):
        raise ValueError("unexpected physics clock")
    axes = np.asarray([pose[k] for k in ("position", "forward", "right")], dtype=float)
    if axes.shape != (3, 3) or not np.isfinite(axes).all():
        raise ValueError("invalid camera pose")
    if not np.array_equal(np.asarray(state["obs"], dtype=np.float32), obs):
        raise ValueError(f"KRL1 mismatch at decision {step}")
    return pose["nowMs"]


def check(track: str = "village_R01", episodes: int = 2):
    """Run forward until termination; this checks alignment, not rendered RGB or performance."""
    if episodes < 1 or not track.replace("_", "").isalnum():
        raise ValueError("provide a track ID and positive episode count")
    ws = runtime.workspace((track,), auto_setup=False)
    js = render._helper(ws, "kartsim-gym-recovery", dependency=ws.client / "env-server.mjs")
    config = EnvConfig()
    cmd = ["node", js.name, track, str(ws.track_info(track)["laps"]), "--pose"]
    with (
        subprocess.Popen(
            cmd,
            cwd=ws.client,
            env=ws.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc,
        KRL1Process(ws, track, 1, EVAL_SEED, config, mode="eval", engine="js") as ref,
    ):
        receive(proc)  # valid practice section list
        forward = np.array([actions.FORWARD], dtype=np.uint8)
        for episode in range(1, episodes + 1):
            state = receive(proc, "start")
            clock = validate(state, ref.reset()[0], episode, 0, None, False)
            for step in range(1, config.eval_steps() + 1):
                block = ref.step(forward)
                state = receive(proc, actions.FORWARD)
                done = bool(block.done[0])
                obs = block.final_obs[0] if done else block.obs[0]
                clock = validate(state, obs, episode, step, clock, done)
                if done:
                    print(
                        json.dumps(
                            {
                                "track": track,
                                "episode": episode,
                                "matched_packets": step + 1,
                                "terminal": True,
                            }
                        )
                    )
                    break
            else:
                raise RuntimeError("missing terminal packet")
    if proc.returncode:
        raise RuntimeError(f"pose helper exited {proc.returncode}")


if __name__ == "__main__":
    tyro.cli(check)
