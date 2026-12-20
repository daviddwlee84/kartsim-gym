"""Query frozen source teachers on verified student visits, never on the evaluation panel."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from anchor_transfer import LOG
from gap_student import DONOR
from ground_loss import RUNS
from independent_duels import policy
from mirror_imitation import SOURCE_LOG, controls
from novel_roads import freeze
from pass_forks import checked
from recovery_rescues import build, check_counter
from retention_anchor import ROOT, inputs
from road_vote import cpu_seconds
from source_distill import SINGLE
from source_width import SEEDS
from stall_trace import control
from target_only_fit import REFERENCE, load
from teacher_disagreement import SOURCES, TARGET, sources
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, actions, runtime
from kartsim_gym.baselines.student import greedy
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

LIMIT = 240


def label_count(steps, events):
    """Exclude the whole decision containing the first rescue, on either tick."""
    if steps <= 0 or any(e < 0 or e >= 2 * steps for e in events) or events != sorted(set(events)):
        raise ValueError("invalid rescue history")
    return events[0] // 2 if events else steps


def teacher_for(track):
    if track not in SOURCES:
        raise ValueError("not a source road")
    return DONOR if track == TARGET else SINGLE


def validate_grid(rows):
    if [(r["seed"], r["track"]) for r in rows] != list(product(SEEDS, SOURCES)):
        raise ValueError("missing or reordered student run")
    for row in rows:
        if (
            row["model"] != f"w256-{row['seed']}"
            or row["teacher"] != teacher_for(row["track"])
            or row["labels"] != label_count(row["decisions"], row["events"])
            or not row["verified"]
            or not row["data_sha256"]
            or not row["tape_sha256"]
            or not 0 <= row["disagreements"] <= row["labels"]
        ):
            raise ValueError("invalid student visit")
    return {
        "labels": sum(r["labels"] for r in rows),
        "disagreements": sum(r["disagreements"] for r in rows),
        "pass": all(r["labels"] > 0 for r in rows),
    }


def verify_parent(row, commands, counter, expected, prior_counter):
    if (
        row["decisions"] != len(commands)
        or row["decisions"] != expected["steps"]
        or any(row[k] != expected[k] for k in ("model", "track", "outcome", "seconds"))
        or counter != prior_counter
    ):
        raise ValueError("R28 control mismatch")
    events = check_counter(counter, 0, len(commands))
    if len(events) != expected["rescues"]:
        raise ValueError("R28 rescue mismatch")
    if row["outcome"] == "finished":
        tape = ROOT / "{model}-{track}.json".format(**row)
        if json.loads(checked(tape, expected["tape_sha256"]).read_bytes())["actions"] != commands:
            raise ValueError("R28 actions changed")
    return events


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("student-state-labels"):
        raise ValueError("use a fresh student-state-labels directory")
    _, tracks, weights, previous = inputs()
    _, paths, refs = sources()
    if refs != weights or tuple(tracks) != SOURCES:
        raise ValueError("source bank changed")
    baseline = controls(ROOT, previous, SOURCE_LOG, tracks)
    expected = {(r["model"], r["track"]): r for r in baseline}
    logs = checked(ROOT / LOG, SOURCE_LOG).read_bytes().splitlines()
    prior = {
        (r["model"], r["track"]): json.loads(line)
        for r, line in zip(previous["rows"], logs, strict=True)
    }
    parents = {f"w256-{s}": previous["models"][f"w256-{s}"]["sha256"] for s in SEEDS}
    teachers = {
        k: policy(torch.load(checked(paths[k], sha), map_location="cpu", weights_only=True))
        for k, sha in weights.items()
    }
    src = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = Workspace(src.upstream, RUNS / "fold-screen-a/workspace", src.node_bin)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r28": REFERENCE,
            "counters": SOURCE_LOG,
            "parents": parents,
            "tracks": tracks,
            "teachers": weights,
            "seeds": SEEDS,
            "kart": 0,
            "reset": 999,
            "repeat": 2,
            "cpu_limit": LIMIT,
            "rule": "Replay all student starts, including failures. Label pre-action states strictly before the first rescue decision. Require nonempty verified labels on every road for every seed.",
        },
    )
    ws = build(out, tracks, roads=stock)
    rows = []
    for seed in SEEDS:
        name = f"w256-{seed}"
        student = load(ROOT / f"{name}.pt", parents[name])
        for track in SOURCES:
            row, packets = control(ws, track, name, student.as_policy(True), start_limit=LIMIT - 15)
            commands = [a for a, _, _ in packets[1:]]
            recorded = (ws.client / "counts.jsonl").read_bytes().splitlines()
            if len(recorded) != len(rows) + 1:
                raise ValueError("missing or duplicate rescue counter")
            key = (name, track)
            events = verify_parent(
                row, commands, json.loads(recorded[-1]), expected[key], prior[key]
            )
            replay(stock, track, commands, row)
            n = label_count(len(commands), events)
            # packets[0] is reset and packets[-1] is terminal. Neither a future
            # observation nor the teacher action is used to generate this rollout.
            states = np.stack([obs for _, obs, _ in packets[:-1]])[:n].copy()
            x = torch.from_numpy(states)
            teacher = teacher_for(track)
            net = teachers[teacher]
            logits = net.actor(net.norm(x))
            if not torch.isfinite(x).all() or not torch.isfinite(logits).all():
                raise ValueError("nonfinite state or label")
            proposals = actions.encode(greedy(logits).numpy())
            path = out / f"{name}-{track}.npz"
            np.savez(path, states=states, logits=logits.numpy())
            row.update(
                seed=seed,
                teacher=teacher,
                labels=n,
                events=events,
                verified=True,
                disagreements=int(np.count_nonzero(proposals != np.asarray(commands[:n]))),
                data_sha256=file_sha256(path),
                tape_sha256=freeze(path.with_suffix(".json"), commands),
            )
            rows.append(row)
    result = validate_grid(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "rows": rows,
                "counters_sha256": file_sha256(out / LOG),
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
