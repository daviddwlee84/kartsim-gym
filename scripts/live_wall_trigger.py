"""Predict a wall flag from current features and test a single bounded handoff."""

from __future__ import annotations

import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from anchor_transfer import LOG
from gap_student import TARGET
from ground_loss import RUNS
from novel_roads import freeze
from pass_forks import checked
from recovery_rescues import build, check_counter
from retention_anchor import ROOT
from road_vote import cpu_seconds
from source_width import SEEDS
from stall_trace import control
from student_recovery_coverage import prefix
from student_state_labels import teacher_for, validate_grid
from student_state_rehearsal import COLLECTION, LABELS, read
from target_only_fit import load
from teacher_action_forks import WALL, prepare
from teacher_disagreement import SOURCES
from torch import nn
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, observation, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

R57 = "4fe252b6c758e3d0396d20c2d9325d68d8c0183d9b526cdfeb4f2a4aa24ac7e8"
HORIZON = 16
DURATION = 8
THRESHOLD = 0.5
LIMIT = 360
UPDATES = 256
HALF = 128
WIDTH = 32
LR = 0.001
ARMS = ("student", "reactive", "predictive")
FEATURES = (
    "forward_speed",
    "lateral_speed",
    "vertical_speed",
    "yaw_rate",
    "pitch",
    "roll",
    "steering",
    "drifting",
    "drift_direction",
    "slip_angle",
    "airborne",
    *observation.GATES,
    *observation.RAYS,
)
COLUMNS = [observation.index(k) for k in FEATURES]


def split(rows, held):
    if held not in SEEDS:
        raise ValueError("unknown seed")
    selected = [r for r in rows if r["seed"] != held and r["track"] != TARGET]
    expected = [(s, t) for s, t in product(SEEDS, SOURCES) if s != held and t != TARGET]
    if [(r["seed"], r["track"]) for r in selected] != expected:
        raise ValueError("incomplete detector split")
    return selected


def examples(states):
    """Only clear frames with an observed, within-trajectory future window."""
    if (
        states.ndim != 2
        or states.shape[1] != OBS_DIM
        or len(states) <= HORIZON
        or not np.isfinite(states).all()
    ):
        raise ValueError("invalid source trajectory")
    flags = states[:, WALL].astype(bool)
    eligible = ~flags[:-HORIZON]
    future = np.lib.stride_tricks.sliding_window_view(flags[1:], HORIZON).any(axis=1)
    return states[:-HORIZON][eligible][:, COLUMNS], future[eligible]


class Risk(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(FEATURES)))
        self.register_buffer("scale", torch.ones(len(FEATURES)))
        self.net = nn.Sequential(nn.Linear(len(FEATURES), WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1))

    def forward(self, x):
        return self.net(((x - self.mean) / self.scale).clamp(-8, 8)).squeeze(-1)

    @torch.no_grad()
    def risk(self, obs):
        current = torch.as_tensor(obs[:, COLUMNS], dtype=torch.float32)
        return self(current).sigmoid().item()


def train(out, held, rows):
    records = split(rows, held)
    chunks = []
    for row in records:
        path = COLLECTION / "{model}-{track}.npz".format(**row)
        with np.load(checked(path, row["data_sha256"]), allow_pickle=False) as data:
            states = data["states"]
            if len(states) != row["labels"]:
                raise ValueError("unexpected pre-rescue length")
            chunks.append(examples(states))
    x, y = (torch.from_numpy(np.concatenate(group)) for group in zip(*chunks, strict=True))
    classes = [torch.where(y == flag)[0] for flag in (False, True)]
    if not all(len(c) for c in classes):
        raise ValueError("missing training class")
    torch.manual_seed(58000 + held)
    model = Risk()
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-5))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(UPDATES):
        idx = torch.cat([c[torch.randint(len(c), (HALF,))] for c in classes])
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[idx]), y[idx].float())
        if not torch.isfinite(loss):
            raise ValueError("nonfinite risk loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    path = out / f"risk-{held}.pt"
    torch.save(model.state_dict(), path)
    return {
        "inputs": [r["data_sha256"] for r in records],
        "positive": len(classes[1]),
        "negative": len(classes[0]),
        "sha256": file_sha256(path),
    }


class Driver:
    """The detector gets no timing, outcome, progress or future observations."""

    def __init__(self, student, teacher, arm, risk):
        if arm not in ARMS:
            raise ValueError("unknown driver")
        self.student, self.teacher, self.arm, self.risk = student, teacher, arm, risk
        self.trigger = None
        self.closed = False
        self.step = 0
        self.changes = []
        self.trigger_score = None

    def __call__(self, obs):
        i = self.step
        self.step += 1
        action = self.student(obs)
        if not self.closed and self.arm != "student":
            if obs[0, WALL]:
                self.closed = True
                if self.arm == "reactive":
                    self.trigger = i
            elif self.arm == "predictive":
                score = self.risk(obs)
                if not 0 <= score <= 1:
                    raise ValueError("invalid risk score")
                if score >= THRESHOLD:
                    self.trigger, self.trigger_score, self.closed = i, score, True
        if self.trigger is not None and i < self.trigger + DURATION:
            choice = self.teacher(obs)
            if not np.array_equal(choice, action):
                self.changes.append(i)
            return choice
        return action


def alert(trigger, wall, steps):
    if trigger is None:
        return "miss" if wall is not None else "clear"
    if wall is not None:
        if trigger >= wall:
            raise ValueError("non-anticipatory trigger")
        return "hit" if wall - trigger <= HORIZON else "false_alarm"
    return "false_alarm" if trigger + HORIZON < steps else "censored"


def summarize(rows):
    if [(r["seed"], r["track"]) for r in rows] != list(product(SEEDS, SOURCES)):
        raise ValueError("incomplete panel")
    stats = {}
    for section, target in [("target", True), ("other", False)]:
        group = [r for r in rows if (r["track"] == TARGET) == target]
        stats[section] = {"alerts": dict(Counter(r["alert"] for r in group))}
        for arm in ARMS:
            cases = [r[arm] for r in group]
            stats[section][arm] = {
                "finished": sum(c["outcome"] == "finished" for c in cases),
                "strict": sum(c["outcome"] == "finished" and not c["events"] for c in cases),
                "rescues": sum(len(c["events"]) for c in cases),
                "triggered": sum(c["trigger"] is not None for c in cases),
                "noops": sum(c["trigger"] is not None and not c["changes"] for c in cases),
                "short": sum(
                    c["trigger"] is not None and c["decisions"] <= c["trigger"] + DURATION
                    for c in cases
                ),
            }

    def strict(c):
        return c["outcome"] == "finished" and not c["events"]

    gains, losses = [], []
    for r in rows:
        p = r["predictive"]
        if r["track"] == TARGET:
            if (
                strict(p)
                and p["changes"]
                and p["trigger"] is not None
                and p["decisions"] > p["trigger"] + DURATION
                and not strict(r["student"])
                and not strict(r["reactive"])
            ):
                gains.append(r["seed"])
        elif strict(r["student"]) and not strict(p):
            losses.append([r["seed"], r["track"]])
    return {
        "stats": stats,
        "gains": gains,
        "losses": losses,
        "pass": len(gains) >= 2 and not losses,
    }


@torch.inference_mode()
def evaluate(out, models):
    # Read the target observations and the retrospective wall times only after fitting.
    _, tracks, _, parents, teachers, records, labels, _ = prepare()
    old = read(RUNS / "pre-wall-handoffs-r57/summary.json", R57)
    reactive = {r["seed"]: r for r in old["rows"] if r["lead"] == 0 and r["duration"] == DURATION}
    src = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = Workspace(src.upstream, RUNS / "fold-screen-a/workspace", src.node_bin)
    ws = build(out, tracks, roads=stock)
    rows = []
    count = 0
    for ref in records:
        s, t, name = ref["seed"], ref["track"], ref["model"]
        student = load(ROOT / f"{name}.pt", parents[name]).as_policy(True)
        teacher = teachers[teacher_for(t)].as_policy(True)
        item = {"seed": s, "track": t}
        for arm in ARMS:
            actor = Driver(student, teacher, arm, models[s].risk)
            row, packets = control(ws, t, f"{name}-{arm}", actor, start_limit=LIMIT - 15)
            count += 1
            logs = (ws.client / "counts.jsonl").read_bytes().splitlines()
            if len(logs) != count:
                raise ValueError("counter mismatch")
            events = check_counter(json.loads(logs[-1]), 0, row["decisions"])
            tape = [a for a, _, _ in packets[1:]]
            replay(stock, t, tape, row)
            wall = next((i for i, (_, x, _) in enumerate(packets[:-1]) if x[WALL]), None)
            cut = actor.trigger
            if arm == "student":
                history, original, first = packets, tape, wall
                x = labels[s][t][0].numpy()
                if (
                    read(COLLECTION / f"{name}-{t}.json", ref["tape_sha256"]) != tape
                    or events != ref["events"]
                    or any(
                        row[k] != ref[k] for k in ("outcome", "seconds", "progress_m", "decisions")
                    )
                    or not np.array_equal(x, np.stack([o for _, o, _ in packets[: len(x)]]))
                ):
                    raise ValueError("student drift")
            else:
                if cut is not None and prefix(packets, cut) != prefix(history, cut):
                    raise ValueError("pre-trigger drift")
                if not actor.changes and (tape != original or events != ref["events"]):
                    raise ValueError("no-op drift")
                if arm == "reactive" and cut != first:
                    raise ValueError("reactive trigger drift")
                if arm == "predictive":
                    item["alert"] = alert(cut, first, len(original))
            sha = freeze(out / f"{name}-{arm}-{t}.json", tape)
            if (
                arm == "reactive"
                and t == TARGET
                and (sha != reactive[s]["tape_sha256"] or events != reactive[s]["events"])
            ):
                raise ValueError("R57 lead-zero mismatch")
            item[arm] = {
                **row,
                "trigger": cut,
                "trigger_score": actor.trigger_score,
                "changes": actor.changes,
                "first_wall": wall,
                "events": events,
                "tape_sha256": sha,
            }
        rows.append(item)
    return rows


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("live-wall-trigger"):
        raise ValueError("use a fresh live-wall-trigger directory")
    report = read(COLLECTION / "summary.json", LABELS)
    if not validate_grid(report["rows"])["pass"]:
        raise ValueError("unverified histories")
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "source": LABELS,
            "reactive": R57,
            "target": TARGET,
            "seeds": SEEDS,
            "arms": ARMS,
            "features": FEATURES,
            "horizon": HORIZON,
            "duration": DURATION,
            "threshold": THRESHOLD,
            "lr": LR,
            "width": WIDTH,
            "updates": UPDATES,
            "per_class": HALF,
            "detector_seed_offset": 58000,
            "training": {s: [r["data_sha256"] for r in split(report["rows"], s)] for s in SEEDS},
            "cpu_limit": LIMIT,
            "gate": "Two changed and released strict target gains over both controls, without strict student losses on other roads. No clock or target data in the detector.",
        },
    )
    exports = {s: train(out, s, report["rows"]) for s in SEEDS}
    digest = freeze(out / "exports.json", exports)
    models = {}
    for s in SEEDS:
        net = Risk()
        net.load_state_dict(
            torch.load(
                checked(out / f"risk-{s}.pt", exports[s]["sha256"]),
                map_location="cpu",
                weights_only=True,
            )
        )
        models[s] = net.eval()
    rows = evaluate(out, models)
    result = summarize(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "exports_sha256": digest,
                "counters_sha256": file_sha256(out / LOG),
                "rows": rows,
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
