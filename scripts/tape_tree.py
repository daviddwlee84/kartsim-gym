"""Small UCT ablation over edits to a trusted, finished action tape. No policy calls."""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np
import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OUTCOMES

BLOCK, DEPTH = 32, 6


def menu(tape):
    """Keep or shift the first internal edge of steering/throttle/drift one decision."""
    start = len(tape) - BLOCK * DEPTH
    if start < 0:
        raise ValueError("need at least 192 decisions")
    windows = []
    for i in range(DEPTH):
        block = tape[start + i * BLOCK : start + (i + 1) * BLOCK]
        heads = actions.decode_many(block)
        options = [block.copy()]
        for head in (0, 1, 2):
            edges = np.flatnonzero(np.diff(heads[:, head])) + 1
            if len(edges):
                edge = int(edges[0])
                for dst, src in ((edge - 1, edge), (edge, edge - 1)):
                    edited = heads.copy()
                    edited[dst, head] = heads[src, head]
                    options.append(actions.encode(edited))
        windows.append(options)
    return windows


@dataclass
class Node:
    visits: int = 0
    total: float = 0.0
    children: dict[int, Node] = field(default_factory=dict)


def choose(root, sizes, rng):
    """Descend by UCB1, expand one child, then sample the remaining suffix uniformly."""
    path = [root]
    edits = []
    for i, size in enumerate(sizes):
        node = path[-1]
        untried = [a for a in range(size) if a not in node.children]
        if untried:
            move = rng.choice(untried)
            child = node.children[move] = Node()
            path.append(child)
            edits.append(move)
            edits.extend(rng.randrange(n) for n in sizes[i + 1 :])
            break
        bonus = math.log(node.visits) * 2

        def ucb(move, node=node, bonus=bonus):
            child = node.children[move]
            return child.total / child.visits + math.sqrt(bonus / child.visits)

        move = max(node.children, key=ucb)
        edits.append(move)
        path.append(node.children[move])
    return tuple(edits), path


def utility(ms, reward, base_ms, base_reward, shaped):
    """Finish dominates. Local reward can guide exploration, never choose the final record."""
    pace = -1.0 if ms is None else 0.5 + 0.5 * math.tanh((base_ms - ms) / 64)
    if not shaped:
        return pace
    return 0.75 * pace + 0.25 * math.tanh((reward - base_reward) / 5)


def rollout(proc, tape, cut):
    proc.reset()
    reward = 0.0
    # A later finish could never replace the incumbent. Stop after the seed tape.
    for i in range(len(tape)):
        result = proc.step(tape[i : i + 1])
        if i >= cut:
            reward += float(result.reward[0])
        if result.done[0]:
            state = OUTCOMES[int(result.outcome[0])]
            return (int(result.race_ms[0]) if state == "finished" else None), reward, i + 1, state
    return None, reward, len(tape), "budget_cut"


def subset_choices(edits, sizes):
    if len(edits) != len(sizes) or any(not 0 <= e < n for e, n in zip(edits, sizes, strict=True)):
        raise ValueError("need a valid choice for each window")
    return product(*[(0, e) if e else (0,) for e in edits])


def run(
    source: Path,
    out: Path,
    budget: int = 48,
    seeds: tuple[int, ...] = (71, 72, 73),
    subsets: tuple[int, ...] = (),
):
    """Use an actions JSON, not a raw 8/16 ms board input. All arms start from the same tape."""
    if budget < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("need a positive budget and distinct seeds")
    data = json.loads(source.read_text())
    if (
        data["format"] != "kartsim-gym-actions-v1"
        or data["outcome"] != "finished"
        or any(type(a) is not int or not 0 <= a < actions.N_ACTIONS for a in data["actions"])
    ):
        raise ValueError("expected a valid finished action tape")
    config = EnvConfig(**data["config"])
    if config.repeat != 2 or data["repeat"] != 2:
        raise ValueError("requires repeat 2")
    track = data["track"]
    ws = runtime.workspace((track,), auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("simulator pin mismatch")
    starter = evaluate.replay(source, ws)
    if (
        not starter.finished
        or starter.seconds != data["seconds"]
        or starter.actions != data["actions"]
    ):
        raise ValueError("initial JS replay mismatch")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    tape = np.asarray(data["actions"], dtype=np.uint8)
    windows = menu(tape)
    sizes = [len(w) for w in windows]
    cut = len(tape) - BLOCK * DEPTH
    base_ms = round(data["seconds"] * 1000)
    subset_grid = list(subset_choices(subsets, sizes)) if subsets else []
    report = {
        "schema": "tape-uct-v1",
        "pin": KARTSIM_COMMIT,
        "source_sha256": file_sha256(source),
        "track": track,
        "kart": config.kart,
        "base_ms": base_ms,
        "cut": cut,
        "sizes": sizes,
        "budget": len(subset_grid) or budget,
        "subsets": subsets,
        "runs": [],
    }
    with KRL1Process(
        ws, track, 1, evaluate.EVAL_SEED, config, mode="eval", engine="native", fallback=False
    ) as proc:
        ms, base_reward, n, _ = rollout(proc, tape, cut)
        if ms != base_ms or n != len(tape):
            raise ValueError("initial native replay mismatch")
        report["base_suffix_reward"] = base_reward
        for seed in (0,) if subsets else seeds:
            for arm in ("subsets",) if subsets else ("random", "uct_time", "uct_reward"):
                rng = random.Random(seed)
                tree = Node()
                seen = set()
                counts = Counter()
                steps = 0
                best, best_ms, best_edits = tape, base_ms, None
                for trial in range(len(subset_grid) or budget):
                    if subsets:
                        edits, path = subset_grid[trial], []
                    elif arm == "random":
                        edits, path = tuple(rng.randrange(n) for n in sizes), []
                    else:
                        edits, path = choose(tree, sizes, rng)
                    seen.add(edits)
                    candidate = np.concatenate(
                        [tape[:cut], *(w[e] for w, e in zip(windows, edits, strict=True))]
                    )
                    ms, reward, used, outcome = rollout(proc, candidate, cut)
                    counts[outcome] += 1
                    steps += used
                    value = utility(ms, reward, base_ms, base_reward, arm == "uct_reward")
                    for node in path:
                        node.total += value
                        node.visits += 1
                    if subsets:
                        report.setdefault("trials", []).append(
                            {"edits": edits, "ms": ms, "outcome": outcome}
                        )
                    if ms is not None and ms < best_ms:
                        best, best_ms, best_edits = candidate[:used], ms, edits
                dest = out / f"{arm}-{seed}.json"
                payload = {**data, "actions": best.tolist(), "seconds": best_ms / 1000}
                dest.write_text(json.dumps(payload, allow_nan=False))
                verified = evaluate.replay(dest, ws)
                if (
                    not verified.finished
                    or verified.seconds != payload["seconds"]
                    or verified.actions != payload["actions"]
                ):
                    raise RuntimeError("best JS replay mismatch")
                evaluate.save_actions(verified, dest, track=track, config=config)
                row = {
                    "seed": seed,
                    "arm": arm,
                    "unique": len(seen),
                    "outcomes": dict(counts),
                    "decisions": steps,
                    "best_ms": best_ms,
                    "edits": best_edits,
                    "js_verified": True,
                }
                report["runs"].append(row)
                print(row, flush=True)
    report["wall_s"] = time.monotonic() - start
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
