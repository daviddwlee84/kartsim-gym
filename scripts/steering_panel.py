"""Secondary steering robustness panel, independent of the primary DAgger evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import tyro

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.camera_rgb import CameraRGBEnv
from kartsim_gym.manifest import file_sha256

STARTS = (32, 64, 100, 160, 240)
WINDOW = 8
SEED = 999


@dataclass
class Race:
    outcome: str
    samples: list[tuple[int, float]]  # Post-step (simulated milliseconds, progress in metres).
    prefix: list[tuple[bytes, tuple[int, ...]]]
    forced: int
    changed: int

    def result(self):
        return {
            "outcome": self.outcome,
            "decisions": len(self.samples),
            "progress_m": self.samples[-1][1],
        }

    def recovery(self, start):
        # Decision zero uses the reset frame, which has no progress measurement.
        time, baseline = self.samples[start - 1]
        peak = max(p for t, p in self.samples[start - 1 :] if t <= time + 12_000)
        return {
            "start_progress_m": baseline,
            "peak_gain_12s_m": peak - baseline,
            "success": peak - baseline >= 100 or self.outcome == "finished",
        }


def _race(env, act, *, clean: Race | None = None, start=0, steer=0):
    frame, info = env.reset(seed=SEED)
    samples, prefix = [], []
    forced = changed = 0
    while True:
        i = len(samples)
        if (info["decision_id"], info["sim_time_ms"]) != (i, 32 * i):
            raise RuntimeError(f"misaligned camera at decision {i}")
        choice = act(frame).copy()
        if i <= (STARTS[-1] if clean is None else start):
            # Include the intervention frame and the proposal BEFORE overriding steering.
            signature = (sha256(frame.tobytes()).digest(), tuple(choice))
            if clean is None:
                prefix.append(signature)
            elif signature != clean.prefix[i] or (i and samples[-1] != clean.samples[i - 1]):
                raise RuntimeError(f"clean prefix mismatch at decision {i}")
        if clean is not None and start <= i < start + WINDOW:
            forced += 1
            changed += int(choice[0] != steer)
            choice[0] = steer
        frame, _, term, trunc, info = env.step(choice)
        samples.append((info["sim_time_ms"], float(info["progress"])))
        if term or trunc:
            if clean is not None and not forced:
                raise RuntimeError("clean prefix ended before intervention")
            return Race(info["outcome"], samples, prefix, forced, changed)


def evaluate(env, make_policy):
    """Rebuild the student's frame history for every official start. Keep all outcomes."""
    clean = _race(env, make_policy())
    trials = []
    for start in STARTS:
        for direction in ("left", "right"):
            row = {"start": start, "direction": direction}
            trials.append(row)
            if start + WINDOW > len(clean.samples):
                row.update(status="unreachable")
                continue
            race = _race(
                env, make_policy(), clean=clean, start=start, steer=actions.STEER.index(direction)
            )
            row.update(
                status="partial" if race.forced < WINDOW else "complete",
                prefix_matched=True,
                forced=race.forced,
                changed=race.changed,
                no_op=race.changed == 0,
                delta_progress_m=race.samples[-1][1] - clean.samples[-1][1],
                clean_recovery=clean.recovery(start),
                **race.result(),
                **race.recovery(start),
            )
    return {
        "seed": SEED,
        "protocol": "Zero-based starts; force steering only for 8 decisions. Skip windows extending past clean termination.",
        "changed": "Forced inputs differing from the live student proposal, not the clean action.",
        "delta_progress_m": "Trial minus clean terminal progress, even for different episode lengths.",
        "success": "Reach +100 m from pre-intervention progress within 12 simulated seconds (inclusive), or finish the race at any time.",
        "clean": clean.result(),
        "trials": trials,
    }


def panel(checkpoint: Path, out: Path, track: str = "village_R01"):
    """Run the secondary steering panel on a prepared local JS workspace.

    Args:
        checkpoint: Local 48x27 four-frame camera student checkpoint.
        out: New JSON report file. Existing paths are refused.
        track: Official-start track for all races.
    """
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing to overwrite {out}")
    if not checkpoint.is_file():
        raise FileNotFoundError("expected a local student checkpoint")

    import torch

    if __package__:
        from .distill import student_policy
    else:
        from distill import student_policy

    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (saved["mode"], saved["history"], saved["shape"]) != ("camera_rgb", 4, (27, 48, 3)):
        raise ValueError("expected a 48x27 four-frame camera student")
    digest = file_sha256(checkpoint)
    torch.set_num_threads(1)
    with CameraRGBEnv(track, width=48, height=27, auto_setup=False) as env:
        if env.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("unexpected simulator checkout")
        report = evaluate(env, lambda: student_policy(checkpoint))
    report.update(
        schema="camera-steering-panel-v1", track=track, pin=KARTSIM_COMMIT, checkpoint_sha256=digest
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    tyro.cli(panel)
