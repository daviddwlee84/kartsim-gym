"""R94: wait for two consecutive wall flags before R88's one Right pulse."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import steering_retention as retention
import torch
import tyro
import wall_steering as steering
from ground_loss import RUNS
from novel_roads import freeze
from pass_forks import checked
from recovery_rescues import PROFILES, SERVER, check_counter
from road_vote import cpu_seconds
from student_state_rehearsal import read
from transfer_wall_response import LOG, MODELS, WALL, ReplayLedger, strict

from kartsim_gym import KARTSIM_COMMIT, evaluate
from kartsim_gym._upstream import Upstream
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.build import Workspace
from kartsim_gym.config import EnvConfig
from kartsim_gym.manifest import file_sha256

R88 = RUNS / "steering-retention-r88"
REPORT = "d1d8400a187fdd3ca93ed959a13c46bca6d03a22860282a87d5c754c2907e726"
COUNTER = "62986612c701e15f8bc37c7c93a07c95067425bc63ca8f2c15bc1ec183ce02aa"
PRACTICE = "b2340e2f9fb23e7df2da75d7fed20da6a05555c2c7d338aaab82a718d8b159b9"
LIMIT = 360


class WaitForTwo(steering.Steer):
    """Pass the unmodified observation to the Student even on isolated contacts."""

    def __init__(self, policy):
        super().__init__(policy, "right")
        self.previous = False

    def __call__(self, obs):
        previous, self.previous = self.previous, bool(obs[0, WALL])
        if self.cut is not None or previous:
            return super().__call__(obs)
        self.step += 1
        return self.policy(obs)


def trigger(flags):
    return next((i for i in range(1, len(flags)) if flags[i - 1] and flags[i]), None)


def controls():
    report = read(R88 / "summary.json", REPORT)
    plan = read(R88 / "plan.json", report["plan_sha256"])
    rows = report["rows"]
    scores = retention.summarize(rows, plan["clean"])
    if (
        any(report[k] != v for k, v in scores.items())
        or plan["pin"] != KARTSIM_COMMIT
        or plan["target"] != retention.TARGET
        or plan["pairs"] != [[r["model"], r["track"]] for r in rows]
        or list(plan["tracks"]) != [retention.TARGET, *plan["clean"]]
        or tuple(plan["models"]) != MODELS
        or (plan["duration"], steering.DURATION, plan["steer"]) != (8, 8, "right")
        or (plan["kart"], plan["reset"]) != (0, 999)
        or (EnvConfig().kart, EnvConfig().repeat, evaluate.EVAL_SEED) != (0, 2, 999)
    ):
        raise ValueError("R88 registration or score drift")
    lines = checked(R88 / LOG, report["counters_sha256"]).read_bytes().splitlines()
    if len(lines) != 102:
        raise ValueError("incomplete R88 counters")
    panel = []
    for i, row in enumerate(rows):
        stem = "{model}-{track}".format(**row)
        flags = read(R88 / f"{stem}-flags.json", row["flags_sha256"])
        cut = flags.index(True) if any(flags) else None
        if len(flags) != row["live"]["decisions"] or cut != row["cut"]:
            raise ValueError("R88 flag mismatch")
        tapes = {}
        for j, arm in enumerate(("live", "right")):
            run = row[arm]
            tape = read(R88 / f"{stem}-{arm}.json", run["tape_sha256"])
            if (
                len(tape) != run["decisions"]
                or check_counter(json.loads(lines[2 * i + j]), 0, len(tape)) != run["events"]
                or any(run[k] != row[k] for k in ("model", "track"))
            ):
                raise ValueError("R88 control mismatch")
            tapes[arm] = tape
        edits = []
        if cut is not None:
            edits = steering.check_actions(
                "right", cut, row["proposals"], tapes["right"], tapes["live"]
            )
        if edits != row["changes"] or (not edits and row["live"] != row["right"]):
            raise ValueError("R88 edit mismatch")
        panel.append((row, flags, tapes["live"]))
    return plan, panel


def inputs():
    source, panel = controls()
    # Use only the already prepared 17 directions and hash-bound R28 checkpoints.
    stock = Workspace(Upstream(R88, None), RUNS / "fold-screen-a/workspace")
    stock.ensure_node(R88, allow_download=False)
    checked(stock.client / "env-server.mjs", SERVER)
    checked(stock.client / "kart-profiles.json", PROFILES)
    checked(stock.client / "practiceV1-param.xml", PRACTICE)
    for t, sha in source["tracks"].items():
        checked(stock.track_file(t), sha)
    actors = {}
    for m, sha in source["models"].items():
        path = checked(RUNS / f"source-width-r28/{m}.pt", sha)
        net = Policy(hidden=256).eval()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
            raise ValueError("nonfinite Student")
        actors[m] = net.as_policy(True)
    plan = {
        **source,
        "r88": REPORT,
        "engine": "js",
        "stock": SERVER,
        "counter": COUNTER,
        "track_info": {t: file_sha256(stock.track_info_file(t)) for t in source["tracks"]},
        "cpu_limit": LIMIT,
        "rule": "Once at the second of the first adjacent pair of pre-action wall flags; otherwise Live.",
        "gate": "48/48 strict clean finishes and 3/3 strict conversions after edits and handoff.",
    }
    return stock, plan, actors, panel


class OfflineLedger(ReplayLedger):
    """Use the R88 counter bundle in a fresh cwd, not its original output log."""

    def __init__(self, out, tracks, stock):
        self.out, self.stock, self.limit = out, stock, LIMIT
        self.races = 0
        self.ws = Workspace(stock.upstream, out / "workspace", stock.node_bin)
        self.ws.client.mkdir(parents=True)
        self.ws.site.symlink_to(stock.site.resolve(strict=True))
        bundle = checked((R88 / LOG).with_name("env-server.mjs"), COUNTER)
        shutil.copyfile(bundle, self.ws.client / bundle.name)
        for name in ("kart-profiles.json", "practiceV1-param.xml"):
            (self.ws.client / name).symlink_to(stock.client / name)
        for t in tracks:
            self.ws.track_file(t).symlink_to(stock.track_file(t))
            self.ws.track_info_file(t).symlink_to(stock.track_info_file(t))


def trial(ledger, policy, old, flags, tape):
    m, t = old["model"], old["track"]
    cut = trigger(flags)
    live = old["live"]
    row = {
        "model": m,
        "track": t,
        "first": old["cut"],
        "cut": cut,
        "live": live,
        "r88": old["right"],
    }
    if cut is None:
        # No adjacent flags anywhere on Live: no command can diverge under this rule.
        return {**row, "right": live, "changes": [], "proposals": [], "source": "r88-live"}
    actor = WaitForTwo(policy)
    run, packets, commands, _ = ledger.drive(t, m, actor, "right")
    observed = [bool(x[WALL]) for _, x, _ in packets[:-1]]
    if (
        actor.cut != cut
        or actor.step != len(commands)
        or observed[: cut + 1] != flags[: cut + 1]
        or any(e < 2 * cut for e in run["events"])
    ):
        raise ValueError("unmatched contact prefix")
    edits = steering.check_actions("right", cut, actor.proposals, commands, tape)
    if not edits and (run != live or observed != flags):
        raise ValueError("no-op result drift")
    return {
        **row,
        "source": "stock-replayed",
        "right": run,
        "changes": edits,
        "proposals": actor.proposals,
        "flags_sha256": freeze(ledger.out / f"{m}-{t}-flags.json", observed),
    }


def counts(rows):
    return {
        **retention.counts(rows),
        "no_contact": sum(r["first"] is None for r in rows),
        "isolated_only": sum(r["first"] is not None and r["cut"] is None for r in rows),
        "recovered": [r["track"] for r in rows if not strict(r["r88"]) and strict(r["right"])],
        "new_losses": [r["track"] for r in rows if strict(r["r88"]) and not strict(r["right"])],
    }


def summarize(rows, clean):
    # Recheck the original paired grid without requiring the new conversions to succeed.
    grid = [(m, t) for t in [retention.TARGET, *clean] for m in MODELS]
    if len(clean) != 16 or len(set(grid)) != 51 or [(r["model"], r["track"]) for r in rows] != grid:
        raise ValueError("invalid R94 grid")
    targets, controls = rows[:3], rows[3:]
    if not all(strict(r["live"]) for r in controls) or not all(
        r["live"]["outcome"] != "finished" and strict(r["r88"]) for r in targets
    ):
        raise ValueError("invalid R88 controls")
    conversions = [
        r["model"]
        for r in targets
        if r["cut"] is not None
        and r["changes"]
        and r["right"]["decisions"] > r["cut"] + steering.DURATION
        and strict(r["right"])
    ]
    overall = counts(controls)
    return {
        "all": overall,
        "models": {m: counts([r for r in controls if r["model"] == m]) for m in MODELS},
        "conversions": conversions,
        "pass": overall["strict"] == 48 and len(conversions) == 3,
    }


@torch.inference_mode()
def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("steering-abstention-") or out.exists():
        raise ValueError("use a fresh runs/steering-abstention-* directory")
    stock, plan, actors, panel = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    print("plan", digest, flush=True)
    ledger = OfflineLedger(out, plan["tracks"], stock)
    rows = [trial(ledger, actors[r["model"]], r, flags, tape) for r, flags, tape in panel]
    result = summarize(rows, plan["clean"])
    new = [r for r in rows if r["cut"] is not None]
    cpu = cpu_seconds()
    if cpu >= LIMIT or ledger.races != len(new):
        raise RuntimeError("incomplete study or CPU allowance exhausted")
    summary = {
        "plan_sha256": digest,
        "counters_sha256": file_sha256(out / LOG),
        "rows": rows,
        **result,
        "new_races": ledger.races,
        "new_decisions": sum(r["right"]["decisions"] for r in new),
        "cpu_s": cpu,
        "wall_s": time.monotonic() - start,
    }
    print(freeze(out / "summary.json", summary), result["pass"])


if __name__ == "__main__":
    tyro.cli(run)
