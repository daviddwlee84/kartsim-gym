"""Measure crossing and held lead independently on fresh training-rival approaches."""

from __future__ import annotations

import resource
from itertools import product
from pathlib import Path

import torch
import tyro
from calibrate_passes import exported
from challenge_train import BASE, HOLDS, SEEDS, TRAINER
from independent_duels import TRACK
from novel_roads import freeze
from pass_feasibility import SLOTS, child_cpu, prepared_workspace
from pass_forks import HOLD, HORIZON, RESET
from pass_interruptions import replay
from pass_positive_control import Solo
from peer_substitution import INPUTS, MODES, WEIGHTS, adapters, paired, summarize
from road_vote import cpu_seconds
from same_base_passes import DELAYS as R22_DELAYS
from same_base_passes import LAST, LIMIT, restore, scout

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

DELAYS = (-22, -20, -18, -14, -12, -10, -6, -2, 2, 6, 10, 12, 14, 18, 20, 22)
METRICS = {"crossing": "close", "held_lead": "lead", "clean": "clean_pass"}


def validate(histories):
    if set(DELAYS) & (set(HOLDS) | set(R22_DELAYS)):
        raise ValueError("reused same-base delay")
    if [(h["slot"], h["delay"]) for h in histories] != list(product(SLOTS, DELAYS)):
        raise ValueError("incomplete start grid")
    cases = [h for h in histories if h["cut"] is not None]
    if len({h["prefix_sha256"] for h in cases}) != len(cases) or any(
        not abs(h["delay"]) + HOLD - 1 <= h["cut"] <= LAST for h in cases
    ):
        raise ValueError("invalid or duplicated prefix")
    return cases


def comparisons(histories, rows):
    """Count each milestone on every pair, never conditioning on either branch."""
    setups = sum(h["cut"] is not None for h in histories)
    result = {
        "starts": len(histories),
        "no_setup": len(histories) - setups,
        "setups": setups,
        "pairs": len(rows),
    }
    for name, field in METRICS.items():
        visible = sum(r["visible"][field] for r in rows)
        masked = sum(r["masked"][field] for r in rows)
        both = sum(r["visible"][field] and r["masked"][field] for r in rows)
        result[name] = {
            "visible": visible,
            "masked": masked,
            "both": both,
            "visible_only": visible - both,
            "masked_only": masked - both,
            "neither": len(rows) - visible - masked + both,
            "interrupted_hits": {
                mode: sum(r[mode][field] and r[mode]["status"] == "interrupted" for r in rows)
                for mode in MODES
            },
        }
    return result


def results(histories, controls, rows):
    cases = validate(histories)
    if [(h["slot"], h["prefix_sha256"]) for h in cases] != [
        (c["slot"], c["prefix_sha256"]) for c in controls
    ]:
        raise ValueError("incomplete base controls")
    # Also validates the exact seed/prefix grid, full windows and original clean endpoint.
    clean = summarize(cases, rows)
    slots = {
        s: comparisons(
            [h for h in histories if h["slot"] == s], [r for r in rows if r["slot"] == s]
        )
        for s in SLOTS
    }
    return {
        "overall": comparisons(histories, rows),
        "by_slot": slots,
        "by_seed": {s: comparisons(histories, [r for r in rows if r["seed"] == s]) for s in SEEDS},
        "measured": all(group["pairs"] for group in slots.values()),
        "visible_advantage": {
            metric: all(
                g[metric]["visible_only"] > g[metric]["masked_only"] for g in slots.values()
            )
            for metric in ("crossing", "held_lead")
        },
        "original_clean": clean,
    }


@torch.inference_mode()
def run(out: Path = Path("runs/pass-milestones")):
    # The JS worker inherits the parent limit; leave room for setup and launchers.
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (110, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ws = prepared_workspace()
    base = exported(INPUTS / "focal.pt", BASE)
    rival = exported(INPUTS / "trainer.pt", TRAINER)
    out.mkdir(parents=True, exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "track_hash": file_sha256(ws.track_file(TRACK)),
            "engine": "js",
            "base": BASE,
            "rival": TRAINER,
            "adapters": WEIGHTS,
            "modes": MODES,
            "seed": RESET,
            "slots": SLOTS,
            "delays": DELAYS,
            "excluded": sorted(set(HOLDS) | set(R22_DELAYS)),
            "last": LAST,
            "hold": HOLD,
            "horizon": HORIZON,
            "budget": LIMIT,
            "selection": "First post-delay same-base closing setup only; retain all misses.",
            "crossing": "Any absolute gap <= 2 m and distance <= 8 m on steps 1-96.",
            "held_lead": "Gap >= 5 m on every step 81-96, regardless of crossing.",
            "gate": "Include interruptions. Each milestone requires more visible hits in both slots independently. Original clean gate: more clean passes and no more contact ticks in each slot.",
        },
    )
    controls, rows = [], []
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        obs, _ = env.reset(seed=RESET)
        if child_cpu() > 10:
            raise RuntimeError("setup exceeded CPU allowance")
        models = adapters(obs["peers"].shape[1:])
        histories = [scout(env, base, rival, s, d)[0] for s, d in product(SLOTS, DELAYS)]
        cases = validate(histories)
        panel = freeze(out / "panel.json", {"plan_sha256": plan, "histories": histories})
        for case in cases:
            prefix, natural = restore(env, case, base, rival)
            key = {"prefix_sha256": case["prefix_sha256"], "slot": case["slot"]}
            controls.append({**key, **replay(prefix, Solo(base), rival, "visible", natural)})
            for seed in SEEDS:
                # Require the instrumented replay to reproduce the unmodified paired scores.
                expected = paired(prefix, models[seed], rival)
                arms = {
                    mode: replay(prefix, models[seed], rival, mode, expected[mode])
                    for mode in MODES
                }
                rows.append({**key, "seed": seed, **arms})
    result = results(histories, controls, rows)
    cpu = cpu_seconds()
    if cpu > LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    freeze(
        out / "summary.json",
        {"panel_sha256": panel, "controls": controls, "rows": rows, **result, "cpu_s": cpu},
    )
    print(result["overall"], result["visible_advantage"], "CPU seconds", cpu)


if __name__ == "__main__":
    tyro.cli(run)
