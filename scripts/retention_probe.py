"""Recheck final checkpoints and one fixed logit mixture; no per-road selection."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import tyro
from road_diversity import ADDED, BASE, DEV, PARENT

from kartsim_gym import KARTSIM_COMMIT, actions, evaluate, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

TRACKS = (BASE[0], *DEV, *ADDED)
ARMS = ("default", "official75")


def mixture(parent, child):
    """One observation, separate normalisers and one greedy decision per head."""

    @torch.no_grad()
    def act(obs):
        x = torch.as_tensor(obs, dtype=torch.float32)
        logits = (parent.actor(parent.norm(x)) + child.actor(child.norm(x))) * 0.5
        return torch.stack([part.argmax(-1) for part in logits.split(actions.HEADS, -1)], 1).numpy()

    return act


def verify(row, result):
    if (
        result.outcome != row["outcome"]
        or result.seconds != row["seconds"]
        or result.decisions != row["decisions"]
        or not math.isclose(result.progress, row["progress_m"], rel_tol=0, abs_tol=0.001)
        or not math.isfinite(result.progress)
    ):
        raise RuntimeError("JS control did not reproduce the original evaluation")


def run(init: Path, studies: tuple[Path, ...], workspace: Path, out: Path, diagnose: bool = False):
    """Use trusted local studies and the prepared JS workspace from the second road scout."""
    from kartsim_gym.baselines import ppo

    if file_sha256(init) != PARENT or not studies:
        raise ValueError("expected historical eight-track parent and paired studies")
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, workspace.resolve(), source.node_bin)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong pin")
    hashes = {t: file_sha256(ws.track_file(t)) for t in TRACKS}
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    parent = ppo.load(init)[0].eval()
    initial = None
    seen = set()
    rows = []
    mismatches = []

    def control_result(expected, actor, track, arm, seed):
        race = evaluate.race(actor, ws, track)
        try:
            verify(expected, race)
        except RuntimeError:
            detail = {
                "track": track,
                "arm": arm,
                "seed": seed,
                "reference": expected,
                "local": {
                    "outcome": race.outcome,
                    "seconds": race.seconds,
                    "decisions": race.decisions,
                    "progress_m": race.progress,
                },
            }
            with (out / "mismatches.jsonl").open("a") as log:
                log.write(json.dumps(detail, allow_nan=False) + "\n")
            if not diagnose:
                raise
            mismatches.append(detail)
        return race.seconds

    local_parent = {}
    for directory in studies:
        plan = json.loads((directory / "plan.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        if (
            plan["schema"] != "road-start-study-v1"
            or plan["pin"] != KARTSIM_COMMIT
            or plan["parent"] != PARENT
            or plan["seed"] in seen
            or plan["rounds"] != 128
            or plan["training_overrides"] != {"default": {}, "official75": {"official": 0.75}}
            or any(summary[arm]["decisions"] != 1_048_576 for arm in ARMS)
            or tuple(plan["source"]) != BASE
            or tuple(plan["added"]) != ADDED
            or tuple(plan["development"]) != DEV
            or any(not h or h != plan["hashes"][t] for t, h in hashes.items())
        ):
            raise ValueError("study membership, track digest or budget mismatch")
        seen.add(plan["seed"])
        if initial is None:
            initial = summary["initial"]
            for track in TRACKS:
                local_parent[track] = control_result(
                    initial[track], parent.as_policy(True), track, "parent", None
                )
        elif initial != summary["initial"]:
            raise ValueError("different parent results")
        for arm in ARMS:
            path = directory / arm / "last.pt"
            if file_sha256(path) != summary[arm]["sha256"]:
                raise ValueError("checkpoint mismatch")
            child = ppo.load(path)[0].eval()
            mixed = mixture(parent, child)
            for track in TRACKS:
                control = summary[arm]["evaluation"][track]
                local_child = control_result(
                    control, child.as_policy(True), track, arm, plan["seed"]
                )
                result = evaluate.race(mixed, ws, track)
                rows.append(
                    {
                        "seed": plan["seed"],
                        "arm": arm,
                        "child": summary[arm]["sha256"],
                        "track": track,
                        "parent_finish": local_parent[track],
                        "child_finish": local_child,
                        "mixed_finish": result.seconds,
                        "outcome": result.outcome,
                        "progress_m": result.progress,
                    }
                )
            print(plan["seed"], arm, "complete", flush=True)
    report = {
        "schema": "retention-probe-v1",
        "pin": KARTSIM_COMMIT,
        "parent": PARENT,
        "engine": "js",
        "seed": evaluate.EVAL_SEED,
        "parent_weight": 0.5,
        "diagnostic_only": diagnose,
        "control_mismatches": mismatches,
        "hashes": hashes,
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
