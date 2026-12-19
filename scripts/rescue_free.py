"""Audit automatic rescues in every archived R15 hard-direction finish, offline."""

from __future__ import annotations

import hashlib
import io
import json
from itertools import product
from pathlib import Path

import tyro
from direction_gap import SERVER
from fold_drive import SCREEN
from ground_loss import ARM, RUNS, SEED, check_control, replay
from novel_roads import freeze
from reset_cause import BUNDLE, PILOT, TRACK
from road_vote import cpu_seconds
from stall_trace import control

from kartsim_gym import KARTSIM_COMMIT, evaluate, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

# Each greedy summary binds both rows.json and the plan with the actor digests.
GREEDY = {
    151: "2e2a2c576587dd83714dd63fe31381d8117d6048d5bcece6f0205fb13ce0e23b",
    152: "ba2494d41a0a232c82c6ff5f52d4cac58f1463414736bba7d107d5d3161b08e4",
    153: "05fb397fefd881e088727d503dd4826e018f860860770fd0f0b66fbb551fc683",
}
TRACED = "a1afde2f9090b26e322b408b2296b2b49ced8599162fd213daa527c2606e8683"
TRACKS = ("mine_R05", TRACK, "desert_R03", "ice_R02")
EXPECTED = {
    (153, None),
    (151, 7110),
    (152, 7110),
    (152, 7112),
    (152, 7113),
    (153, 7110),
    (153, 7114),
    (153, 7116),
}


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"archive mismatch: {path.name}")
    return data


def greedy_grid(rows):
    selected = [r for r in rows if r["track"] in TRACKS]
    keys = {(r["model"], r["track"]) for r in selected}
    if len(keys) != len(selected) or keys != set(product(("parent", "candidate"), TRACKS)):
        raise ValueError("incomplete greedy panel")
    return selected


def archive():
    from fall_warning import load_grid
    from hard_draws import DRAWS
    from scale_score import ARMS, read

    actors, finishes = {}, []
    for seed, digest in GREEDY.items():
        score = RUNS / f"r15-score/seed-{seed}"
        draws = RUNS / ("r15-hard" if seed == SEED else f"r15-hard-{seed}")
        summary = json.loads(verified(score / "summary.json", digest))
        plan = json.loads(verified(score / "plan.json", summary["plan_sha256"]))
        weights = plan["checkpoints"]
        if (
            plan["training_seed"] != seed
            or plan["arms"] != ARMS
            or plan["pin"] != KARTSIM_COMMIT
            or plan["server"] != SERVER
            or plan["seed"] != evaluate.EVAL_SEED
            or plan["engine"] != "js"
            or read(draws / "plan.json")
            != {
                "pin": KARTSIM_COMMIT,
                "training_seed": seed,
                "weights": weights,
                "directions": list(TRACKS),
                "action_seeds": list(DRAWS),
            }
        ):
            raise ValueError("unexpected R15 registration")
        batch = "b" if seed == SEED else "a"
        actor = RUNS / f"r15-scale-{batch}/out/seed-{seed}/{ARM}/actor.pt"
        actors[seed] = verified(actor, weights[ARM]["actor_sha256"])
        greedy = greedy_grid(json.loads(verified(score / "rows.json", summary["rows_sha256"])))
        stochastic = load_grid(draws, seed, TRACKS)
        for folder, rows in ((score, greedy), (draws, stochastic.values())):
            for row in rows:
                if row["status"] != "evaluated":
                    raise ValueError("unresolved original outcome")
                if row["outcome"] != "finished":
                    continue
                draw = row.get("draw")
                model = "candidate" if folder == score else f"{ARM}-{draw}"
                if row["track"] != TRACK or row["model"] != model:
                    raise ValueError("unexpected R15 finisher")
                finishes.append((seed, draw, folder, row))
    if len(finishes) != len(EXPECTED) or {(s, d) for s, d, _, _ in finishes} != EXPECTED:
        raise ValueError("missing or duplicate finish")
    return actors, finishes


def summarize(rows, prior):
    counts = {(r["training_seed"], r["draw"]): r["rescues"] for r in rows}
    if len(rows) != len(counts) or counts.keys() != EXPECTED:
        raise ValueError("incomplete replay ledger")
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("invalid rescue count")
    if {d: n for (s, d), n in counts.items() if s == SEED} != prior:
        raise ValueError("disagreement with reset-cause")
    groups = {}
    for mode, starts in (("greedy", 24), ("stochastic", 192)):
        values = [n for (_, d), n in counts.items() if (d is None) == (mode == "greedy")]
        groups[mode] = {
            "starts": starts,
            "finished": len(values),
            "rescue_free": values.count(0),
            "assisted": len(values) - values.count(0),
            "rescues": sum(values),
            "unresolved_rescue_counts": starts - len(values),
        }
    return groups


def run(out: Path):
    """Use a new runs/rescue-free* directory; no track selection or retries."""
    import torch
    from fall_warning import REFERENCES

    from kartsim_gym.baselines.ppo import Policy

    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rescue-free"):
        raise ValueError("expected new runs/rescue-free* directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    screen = RUNS / "fold-screen-a"
    ws = Workspace(source.upstream, screen / "workspace", source.node_bin)
    track_hash = json.loads(verified(screen / "screen.json", SCREEN))["hashes"][TRACK]
    helper = PILOT / "kartsim-gym-ground.mjs"
    if (
        source.upstream.commit != KARTSIM_COMMIT
        or evaluate.EVAL_SEED != 999
        or file_sha256(ws.client / "env-server.mjs") != SERVER
        or file_sha256(ws.track_file(TRACK)) != track_hash
        or file_sha256(helper) != BUNDLE
        or not (PILOT / "kart-profiles.json").samefile(ws.client / "kart-profiles.json")
    ):
        raise ValueError("unexpected simulator or probe")
    actors, finishes = archive()
    traced = json.loads(verified(RUNS / "reset-cause-b/summary.json", TRACED))
    prior = {r["draw"]: len(r["events"]) for r in traced["rows"] if r["outcome"] == "finished"}
    out.mkdir(exist_ok=False)
    registration = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "engine": "js",
            "seed": evaluate.EVAL_SEED,
            "server": SERVER,
            "helper": BUNDLE,
            "track": TRACK,
            "track_sha256": track_hash,
            "actor_sha256": {s: hashlib.sha256(a).hexdigest() for s, a in actors.items()},
            "greedy": GREEDY,
            "stochastic": REFERENCES,
            "prior": TRACED,
            "cpu_cap_s": 180,
            "gate": "all eight exact finishes, count counter changes and match prior draws",
        },
    )
    net = Policy()
    rows = []
    for seed, draw, folder, reference in finishes:
        net.load_state_dict(
            torch.load(io.BytesIO(actors[seed]), weights_only=True, map_location="cpu")
        )
        policy = net.eval().as_policy(deterministic=draw is None)
        if draw is not None:
            torch.manual_seed(draw)
        row, packets = control(ws, TRACK, reference["model"], policy)
        check_control(row, packets, reference, folder)
        if cpu_seconds() >= 150:
            raise RuntimeError("insufficient CPU headroom for independent replay")
        # The frozen probe observes car.rescues before and after each physics tick.
        measured, _, _ = replay(ws, helper, row, packets)
        result = {
            **row,
            "training_seed": seed,
            "draw": draw,
            "verified_actions_sha256": reference["verified_actions_sha256"],
            "rescues": measured["rescues"],
        }
        rows.append(result)
        print(seed, draw, result["rescues"], cpu_seconds(), flush=True)
    groups = summarize(rows, prior)
    if cpu_seconds() >= 180:
        raise RuntimeError("CPU budget exhausted")
    freeze(
        out / "summary.json",
        {"plan_sha256": registration, "rows": rows, "groups": groups, "cpu_seconds": cpu_seconds()},
    )
    print(groups)


if __name__ == "__main__":
    tyro.cli(run)
