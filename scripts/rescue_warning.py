"""Fit a pre-rescue warning on three roads and test a live pulse on other roads."""

from __future__ import annotations

import json
import time
from pathlib import Path

import assisted_timing as timing
import live_wall_trigger as wall
import numpy as np
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_recovery_coverage import prefix
from student_state_rehearsal import read
from transfer_wall_response import LOG, ReplayLedger, strict

from kartsim_gym.manifest import file_sha256

search = timing.search
R82 = RUNS / "assisted-timing-r82"
REPORT = "115c5ece83bba03e99133b64b4f3b318bdf23ab8814f27d85819423b9fa626aa"
TRAIN = {"gold_R03", "ice_R03", "mine_R06"}
TEST = {"china_R01", "china_R09"}
CLEAN = "beach_R04"
SEED = 8301
LIMIT = 420


def inputs():
    ws, actors, old, refs, original = timing.inputs()
    saved = read(R82 / "summary.json", REPORT)
    if read(R82 / "plan.json", saved["plan_sha256"]) != json.loads(json.dumps(old)):
        raise ValueError("R82 plan drift")
    train = [p for p in old["pairs"] if p[1] in TRAIN]
    test = [p for p in old["pairs"] if p[1] in TEST]
    clean = [(m, CLEAN) for m in sorted(actors)]
    if (len(train), len(test), len(clean)) != (6, 4, 9) or set(old["tracks"]) != TRAIN | TEST:
        raise ValueError("wrong split")
    extra = search.references(clean)
    if any(r["rescues"] for r in extra.values()):
        raise ValueError("unexpected assisted negative control")
    refs.update(extra)
    _, _, catalog, _ = search.ice.replication.r29.panel(
        RUNS / "fold-screen-a", RUNS / "fold-drive-a"
    )
    digest = next(r["track_sha256"] for r in catalog if r["track"] == CLEAN)
    if file_sha256(ws.track_file(CLEAN)) != digest:
        raise ValueError("negative road mismatch")
    _, _, _, _, _, spec = search.ice.inputs()
    plan = {
        "pin": old["pin"],
        "r82": REPORT,
        "r81": timing.REPORT,
        "tracks": {**old["tracks"], CLEAN: digest},
        "models": spec["models"],
        "train": train,
        "test": test + clean,
        "targets": old["targets"],
        "seed": SEED,
        "reset": 999,
        "kart": 0,
        "features": wall.FEATURES,
        "width": wall.WIDTH,
        "lr": wall.LR,
        "updates": wall.UPDATES,
        "half": wall.HALF,
        "window": [88, 104],
        "threshold": 0.5,
        "consecutive": 2,
        "duration": search.approach.DURATION,
        "cpu_limit": LIMIT,
        "gate": "Recover both oracle winners after actual edits and release; no clean alarms or lost strict control.",
    }
    return ws, actors, plan, refs, {(r["model"], r["track"]): r["live"] for r in original}


def examples(track, states, events):
    if track not in TRAIN or not events:
        raise ValueError("not a training trace")
    stop = events[0] // 2
    if not 104 <= stop < len(states) or not np.isfinite(states).all():
        raise ValueError("invalid training trace")
    lead = stop - np.arange(stop)
    return states[:stop, wall.COLUMNS], (lead >= 88) & (lead <= 104)


def fit(out, chunks):
    x, y = (torch.from_numpy(np.concatenate(group)) for group in zip(*chunks, strict=True))
    classes = [torch.where(y == label)[0] for label in (False, True)]
    if len(classes[1]) != 102 or not len(classes[0]):
        raise ValueError("wrong training labels")
    torch.manual_seed(SEED)
    net = wall.Risk()
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-5))
    opt = torch.optim.Adam(net.parameters(), lr=wall.LR)
    for _ in range(wall.UPDATES):
        indices = torch.cat([ids[torch.randint(len(ids), (wall.HALF,))] for ids in classes])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            net(x[indices]), y[indices].float()
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    path = out / "warning.pt"
    torch.save(net.state_dict(), path)
    return net.eval().requires_grad_(False), {
        "negative": len(classes[0]),
        "positive": len(classes[1]),
        "sha256": file_sha256(path),
    }


class Driver:
    def __init__(self, policy, net):
        self.policy, self.net = policy, net
        self.step = 0
        self.previous = False
        self.pulse = None

    def __call__(self, obs):
        if self.pulse is None:
            high = self.net.risk(obs) >= 0.5
            if self.previous and high:
                self.pulse = search.approach.Approach(self.policy, self.step, "back")
                self.pulse.step = self.step
            self.previous = high
        self.step += 1
        return self.policy(obs) if self.pulse is None else self.pulse(obs)


def alarm(scores):
    if not all(0 <= s <= 1 for s in scores):
        raise ValueError("invalid warning scores")
    return next((i for i in range(1, len(scores)) if min(scores[i - 1], scores[i]) >= 0.5), None)


def evaluate(out, ledger, m, t, actor, net, control, history, tape):
    scores = [net.risk(obs[None, :]) for _, obs, _ in history[:-1]]
    driver = Driver(actor, net)
    run, packets, commands, _ = ledger.drive(t, m, driver, "warning")
    cut = alarm(scores)
    pulse = driver.pulse
    if cut != (None if pulse is None else pulse.cut):
        raise ValueError("live warning differs from control prefix")
    changes = []
    if cut is not None:
        if pulse is None:
            raise ValueError("missing pulse for warning")
        if prefix(history, cut) != prefix(packets, cut) or [
            e for e in control["events"] if e < 2 * cut
        ] != [e for e in run["events"] if e < 2 * cut]:
            raise ValueError("different pre-alert history")
        changes = search.approach.check_pulse(commands, pulse.proposals, cut, "back")
        if changes:
            i = changes[0]
            if commands[:i] != tape[:i] or pulse.proposals[i - cut] != tape[i]:
                raise ValueError("first change drift")
    if not changes and (commands != tape or run != control):
        raise ValueError("unchanged commands diverged")
    return {
        "model": m,
        "track": t,
        "live": control,
        "warning": run,
        "cut": cut,
        "changes": changes,
        "proposals": [] if pulse is None else pulse.proposals,
        "scores_sha256": freeze(out / f"{m}-{t}-scores.json", scores),
    }


def summarize(rows, plan):
    if [(r["model"], r["track"]) for r in rows] != plan["test"]:
        raise ValueError("incomplete warning grid")
    wins = []
    alarms = []
    losses = []
    for r in rows:
        cut = r["cut"]
        if r["track"] == CLEAN:
            if not strict(r["live"]):
                raise ValueError("non-strict negative control")
            if cut is not None:
                alarms.append(r["model"])
            if not strict(r["warning"]):
                losses.append(r["model"])
        elif (
            cut is not None
            and r["changes"]
            and r["warning"]["decisions"] > cut + 16
            and strict(r["warning"])
        ):
            wins.append([r["model"], r["track"]])
    return {
        "wins": wins,
        "alarms": alarms,
        "losses": losses,
        "pass": all(p in wins for p in plan["targets"]) and not alarms and not losses,
    }


def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rescue-warning-") or out.exists():
        raise ValueError("use a fresh runs/rescue-warning-* directory")
    ws, actors, plan, refs, original = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    ledger = ReplayLedger(out, plan["tracks"], ws, LIMIT)
    chunks = []
    controls = []
    rows = []
    with torch.inference_mode():
        for m, t in plan["train"]:
            live, history, tape, _ = ledger.drive(t, m, actors[m], "live")
            search.check_control(live, tape, refs[m, t])
            if live != original[m, t]:
                raise ValueError("source control drift")
            chunks.append(examples(t, np.stack([x for _, x, _ in history[:-1]]), live["events"]))
            controls.append(live)
    net, training = fit(out, chunks)
    with torch.inference_mode():
        for m, t in plan["test"]:
            live, history, tape, _ = ledger.drive(t, m, actors[m], "live")
            search.check_control(live, tape, refs[m, t], assisted=t != CLEAN)
            if t != CLEAN and live != original[m, t]:
                raise ValueError("target control drift")
            rows.append(evaluate(out, ledger, m, t, actors[m], net, live, history, tape))
    result = summarize(rows, plan)
    cpu = cpu_seconds()
    if cpu >= LIMIT or ledger.races != 32:
        raise RuntimeError("incomplete study or CPU limit exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "counters_sha256": file_sha256(out / LOG),
                "training": training,
                "controls": controls,
                "rows": rows,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
