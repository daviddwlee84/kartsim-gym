"""Replay validated duel prefixes and intervene only on the focal peer observation."""

from __future__ import annotations

import json
import resource
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from matched_duels import SEEDS
from pack_eval import load_adapter, play
from racecraft_probe import HOLD, HORIZON, RIVALS, ObservedRace, encounters, measure

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

MODES = ("visible", "presence", "masked")
TRACK = "village_R01"
RESET = 999
PANELS = ("first_setup", "first_scored")


def checked(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"SHA256 mismatch: {path.name}")
    return path


def solo(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    weights = saved["policy"]
    model = Policy(
        heads=list(saved.get("heads") or actions.HEADS), hidden=weights["actor.0.weight"].shape[0]
    )
    model.load_state_dict(weights, strict=True)
    return model.eval()


def inputs(duels, init, rivals, seeds=SEEDS, cost=0.0):
    plan = json.loads((duels / "plan.json").read_text())
    sources = plan["sources"]
    if (
        plan["schema"] != "matched-duels-v1"
        or plan["pin"] != KARTSIM_COMMIT
        or plan["track"] != TRACK
        or plan["evaluation_seed"] != RESET
        or tuple(plan["seeds"]) != seeds
        or plan.get("contact_cost", 0) != cost
    ):
        raise ValueError("unexpected duel plan")
    paths = {"parent": init, **{name: rivals / name for name in RIVALS}}
    for name, path in paths.items():
        checked(path, sources[name])
    adapters, references = {}, {}
    for seed in seeds:
        folder = duels / f"{seed}-visible"
        meta = json.loads((folder / "summary.json").read_text())
        if (
            meta.get("contact_cost", 0) != cost
            or meta["blind"]
            or meta["seed"] != seed
            or meta["pin"] != KARTSIM_COMMIT
            or meta["track"] != TRACK
            or meta["racers"] != 2
            or meta["parent_sha256"] != sources["parent"]
            or meta["opponents_sha256"] != [sources["trainer"]]
        ):
            raise ValueError("wrong visible adapter lineage")
        adapters[seed] = checked(folder / "last.pt", meta["last_sha256"])
        reference = duels / f"seed-{seed}.json"
        data = json.loads(reference.read_text())
        rows = [r for r in data["rows"] if r["arm"] == "visible"]
        grid = {(r["rival"], r["slot"]): r for r in rows}
        if (
            data["seed"] != seed
            or len(rows) != len(grid)
            or grid.keys() != set(product(RIVALS, (0, 1)))
        ):
            raise ValueError("incomplete or duplicate visible grid")
        references[seed] = grid
    return sources, adapters, references


def packet(obs, info):
    """Byte equality for both seats, including the clock, flags and counters."""
    return b"".join(
        v.tobytes() if isinstance(v, np.ndarray) else int(v).to_bytes(8, "little")
        for v in (*obs.values(), *info.values())
    )


class RecordedRace(ObservedRace):
    def __init__(self, env, slot):
        super().__init__(env, slot, False)
        self.commands = []
        self.packets = []

    def observe(self, obs, info):
        self.packets.append(packet(obs, info))
        return super().observe(obs, info)

    def step(self, commands):
        result = super().step(commands)
        self.commands.append(commands.copy())
        return result


def opportunities(frames):
    # The first setup is discoverable with no look-ahead. Keep the historical
    # first-scored selection separate: it conditions on visible motion, not wins.
    events = list(encounters(frames, -1))
    if not events:
        return {}
    starts = {"first_setup": events[0]["start"]}
    for event in events:
        if event["status"] == "scored":
            starts["first_scored"] = event["start"]
            break
    return starts


def score(frames, start, contacts):
    window = frames[start : start + HOLD + HORIZON]
    event = next(encounters(window, -1))
    if event["start"] != 0:
        raise RuntimeError("lost the matched setup")
    cost = contacts - window[HOLD - 1].contacts
    return {
        "status": event["status"],
        "clean_pass": bool(event.get("success") and cost == 0),
        "contacts": cost,
        "steps": len(window) - HOLD,
    }


def commands_for(obs, model, opponent, slot, mode):
    commands = opponent(obs["state"]).copy()
    ego = {k: v[slot : slot + 1] for k, v in obs.items()}
    if mode == "presence":
        ego["peers"] = np.zeros_like(ego["peers"])
    elif mode == "masked":
        ego["mask"] = np.zeros_like(ego["mask"])
    elif mode != "visible":
        raise ValueError(mode)
    commands[slot] = model.greedy(ego)[0]
    return commands


def branch(source, start, model, opponent, mode):
    # Frame t precedes action t. Act at the last setup frame so the next
    # 96 *post*-action frames are exactly the probe's 96 future observations.
    fork = start + HOLD - 1
    race = ObservedRace(source.env, source.slot, False)
    obs, info = race.reset(seed=RESET)
    if packet(obs, info) != source.packets[0]:
        raise RuntimeError("reset mismatch")
    for t in range(fork):
        obs, _, _, _, info = race.step(source.commands[t])
        if packet(obs, info) != source.packets[t + 1]:
            raise RuntimeError(f"prefix mismatch at {t + 1}")
    for t in range(fork, fork + HORIZON):
        if not obs["active"].all():
            break
        command = commands_for(obs, model, opponent, race.slot, mode)
        obs, _, _, _, info = race.step(command)
        if mode == "visible" and (
            not np.array_equal(command, source.commands[t])
            or packet(obs, info) != source.packets[t + 1]
        ):
            raise RuntimeError(f"visible continuation mismatch at {t + 1}")
    return score(race.frames, start, info["contacts"])


def totals(rows):
    result = {}
    for mode in MODES:
        outcomes = [r["arms"][mode] for r in rows]
        result[mode] = {
            "clean": sum(o["clean_pass"] for o in outcomes),
            "contacts": sum(o["contacts"] for o in outcomes),
            "interrupted": sum(o["status"] == "interrupted" for o in outcomes),
            "short": sum(o["status"] == "short" for o in outcomes),
        }
    result["n"] = len(rows)
    result["better"] = all(
        result["visible"]["clean"] > result[m]["clean"]
        and result["visible"]["contacts"] <= result[m]["contacts"]
        for m in MODES[1:]
    )
    return result


def summarize(rows, panel, training_seeds=SEEDS):
    selected = [r for r in rows if panel in r["panels"]]
    if len({(r["seed"], r["rival"], r["slot"]) for r in selected}) != len(selected):
        raise ValueError("duplicate exposure")
    overall = totals(selected)
    rivals = {name: totals([r for r in selected if r["rival"] == name]) for name in RIVALS}
    seeds = {s: totals([r for r in selected if r["seed"] == s]) for s in training_seeds}
    return {
        "all": overall,
        "rivals": rivals,
        "seeds": seeds,
        "gate": overall["better"] and sum(r["better"] for r in rivals.values()) >= 2,
    }


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(
    duels: Path = Path("runs/r8-duels-a/out/duels"),
    init: Path = Path("runs/r2-state-a-send/init.pt"),
    rivals: Path = Path("runs/r5-rivals"),
    out: Path = Path("runs/pass-forks"),
    contact_studies: tuple[Path, ...] = (),
):
    """Test all visible starts in one prepared development workspace, without training."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if contact_studies:
        from contact_duels import SEEDS as contact_seeds

        folders = {
            seed: path / "contact"
            for seed, path in zip(contact_seeds, contact_studies, strict=True)
        }
        sources, adapters, references = None, {}, {}
        for seed, path in folders.items():
            now, models, grid = inputs(path, init, rivals, (seed,), 0.05)
            if sources is not None and sources != now:
                raise ValueError("different source pools")
            sources = now
            adapters.update(models)
            references.update(grid)
    else:
        sources, adapters, references = inputs(duels, init, rivals)
        folders = dict.fromkeys(SEEDS, duels)
    training_seeds = tuple(folders)
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema": "pass-forks-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "reset": RESET,
        "sources": sources,
        "visible": {s: file_sha256(p) for s, p in adapters.items()},
        "references": {s: file_sha256(folders[s] / f"seed-{s}.json") for s in training_seeds},
        "slots": [0, 1],
        "arms": MODES,
        "panels": PANELS,
        "hold": HOLD,
        "horizon": HORIZON,
        "gate": "More clean passes and no more contact than both controls overall and on >=2 rivals",
    }
    save(out / "plan.json", plan)
    parent = solo(init)
    drivers = {name: solo(rivals / name).as_policy(True) for name in RIVALS}
    controls, rows, mismatches = [], [], []
    # Separate CPU ceilings for this process and its single JS worker (POSIX).
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    limit = 110 if soft == resource.RLIM_INFINITY else min(110, soft)
    resource.setrlimit(resource.RLIMIT_CPU, (limit, hard))
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True) as env:
        obs, _ = env.reset(seed=RESET)
        for seed, adapter in adapters.items():
            model = load_adapter(adapter, parent, sources["parent"], obs["peers"].shape[1:])
            if model.blind:
                raise ValueError("blind adapter")
            for (name, slot), old in references[seed].items():
                key = {"seed": seed, "rival": name, "slot": slot}
                source = RecordedRace(env, slot)
                result = play(source, model, drivers[name], slot, "visible")
                local = {
                    "arm": "visible",
                    "rival": name,
                    **result,
                    "behavior": measure(source.frames),
                }
                if local != old:
                    mismatches.append(key)
                    print("Reference mismatch; local panel only", key, flush=True)
                controls.append({"seed": seed, **local})
                starts = opportunities(source.frames)
                for start in sorted(set(starts.values())):
                    stem = f"{seed}-{name.removesuffix('.pt')}-{slot}-{start}"
                    prefix = source.commands[: start + HOLD - 1]
                    np.save(
                        out / f"{stem}.npy", actions.encode(np.asarray(prefix)), allow_pickle=False
                    )
                    arms = {m: branch(source, start, model, drivers[name], m) for m in MODES}
                    panels = [p for p, index in starts.items() if index == start]
                    rows.append({**key, "start": start, "panels": panels, "arms": arms})
            print("local controls", len(controls), "forks", len(rows), flush=True)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = time.process_time() + child.ru_utime + child.ru_stime
    summary = {p: summarize(rows, p, training_seeds) for p in PANELS}
    save(out / "controls.json", controls)
    save(out / "forks.json", rows)
    save(
        out / "metrics.json",
        {
            "cpu_seconds": cpu,
            ("contact_mismatches" if contact_studies else "r8_mismatches"): mismatches,
            **summary,
        },
    )
    for panel, stats in summary.items():
        print(panel, stats["all"], "gate", stats["gate"])
    print(f"Reference mismatches {len(mismatches)}/{len(controls)}; CPU seconds {cpu:.2f}")


if __name__ == "__main__":
    tyro.cli(run)
