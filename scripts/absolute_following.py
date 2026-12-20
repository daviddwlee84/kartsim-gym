"""R36: replicate R35 on disjoint training histories with an absolute gate."""

from __future__ import annotations

import json
import resource
from pathlib import Path

import following_response as r35
import torch
import tyro
from novel_roads import freeze
from peer_substitution import read

PROTOCOL = r35.PROTOCOL.with_name("absolute-following.md")
OUT = Path("runs/absolute-following")
R35_SHA256 = "9d5c44f4386bfa8a3c59f54f3005b70fd434e0dbb443aa41eab6aab406f0858e"
GATE_KEYS = ("following", "contacts", "interrupted")


def block(index):
    return json.loads(PROTOCOL.read_text().split("```json\n")[index].split("```", 1)[0])


def cases(grid):
    return [case for group in grid for case in group["cases"]]


def select(histories, excluded):
    available = {h["prefix_sha256"] for h in histories if h["cut"] is not None}
    if len(excluded) != 6 or not set(excluded) <= available or len(set(excluded)) != 6:
        raise ValueError("expected six distinct R35 cuts from this panel")
    remaining = [h for h in histories if h["cut"] is None or h["prefix_sha256"] not in excluded]
    return r35.select(remaining, 3)


def registration():
    spec = block(1)
    if spec["r35_sha256"] != R35_SHA256:
        raise ValueError("unexpected R35 digest")
    prior = read(r35.OUT / "summary.json", R35_SHA256)
    plan = read(r35.OUT / "plan.json", prior["plan_sha256"])
    inherited = r35.registration()
    histories = read(r35.r23.R22 / "panel.json", inherited["panel_sha256"])["histories"]
    r35.validate(histories)
    if plan["grid"] != r35.select(histories, 3) or any(plan[k] != v for k, v in inherited.items()):
        raise ValueError("R35 registration mismatch")
    old = cases(plan["grid"])
    excluded = [c["prefix_sha256"] for c in old]
    if {r["prefix_sha256"] for r in prior["rows"]} != set(excluded):
        raise ValueError("R35 exclusion mismatch")
    return {**plan, **spec, "excluded": excluded, "grid": select(histories, excluded)}


def summarize(selected, rows):
    # R35 already requires the exact grid, complete pairs, slowing in both modes,
    # positive following contrast and nonpositive contact and interruption contrasts.
    result = r35.summarize(selected, rows)
    for slot in result["slots"]:
        v, m = (slot[mode]["pulse"] for mode in r35.MODES)
        absolute = {k: v[k] - m[k] if slot["complete"] else None for k in GATE_KEYS}
        slot["absolute"] = absolute
        slot["pass"] = (
            slot["pass"]
            and absolute["following"] > 0
            and absolute["contacts"] <= 0
            and absolute["interrupted"] <= 0
        )
    result["pass"] = all(s["pass"] for s in result["slots"])
    return result


def recount(out):
    expected = block(2)
    saved = read(out / "summary.json", expected["summary_sha256"])
    plan = read(out / "plan.json", saved["plan_sha256"])
    if plan != registration():
        raise ValueError("absolute following plan mismatch")
    result = summarize(cases(plan["grid"]), saved["rows"])
    if result != {k: saved[k] for k in result} or not 0 < saved["cpu_s"] <= r35.LIMIT:
        raise ValueError("absolute following recount mismatch")
    for field in ("absolute", "contrast"):
        if [[s[field][k] for k in GATE_KEYS] for s in result["slots"]] != expected[field]:
            raise ValueError(f"wrong {field} comparison")
    if result["pass"] != expected["pass"]:
        raise ValueError("wrong gate")
    print("Recount verified. Gate:", result["pass"], "CPU seconds:", saved["cpu_s"])


@torch.inference_mode()
def run(out: Path = OUT, verify: bool = False):
    if verify:
        return recount(out)
    # One JS worker inherits this ceiling. Reserve 20 CPU seconds for setup and exit.
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (105, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = registration()
    selected = cases(plan["grid"])
    ws = r35.prepared_workspace()
    if r35.file_sha256(ws.track_file(r35.TRACK)) != plan["track_hash"]:
        raise ValueError("changed Home track")
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    print("Frozen plan:", digest, flush=True)
    _, reference = r35.r23.training_panel(plan["track_hash"])
    if reference["panel_sha256"] != plan["panel_sha256"] or plan["r22_sha256"] != r35.r23.REFERENCE:
        raise ValueError("wrong training controls")
    archive = read(Path("runs/pass-interruptions/summary.json"), plan["r23_sha256"])
    base = r35.exported(r35.INPUTS / "focal.pt", plan["base"])
    rival = r35.exported(r35.INPUTS / "trainer.pt", plan["rival"])
    with r35.PackEnv(
        track=r35.TRACK, racers=2, collisions=True, slipstream=True, workspace=ws
    ) as env:
        obs, _ = env.reset(seed=r35.RESET)
        if r35.child_cpu() > 10:
            raise RuntimeError("setup exceeded CPU allowance")
        models = r35.adapters(obs["peers"].shape[1:])
        prefixes, rows = r35.controls(env, selected, base, rival, models, reference, archive)
        print("Controls verified:", len(prefixes), "base and", 2 * len(rows), "adapter", flush=True)
        for row in rows:
            prefix = prefixes[row["prefix_sha256"]]
            model = models[row["seed"]]
            row["pulse"] = {m: r35.drive(prefix, model, rival, m, pulse=True) for m in r35.MODES}
    result = summarize(selected, rows)
    cpu = r35.cpu_seconds()
    if cpu > r35.LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    summary = freeze(
        out / "summary.json", {"plan_sha256": digest, "cpu_s": cpu, "rows": rows, **result}
    )
    print("Summary:", summary, "Gate:", result["pass"], "CPU seconds:", cpu)
    for slot, stats in enumerate(result["slots"]):
        print(slot, stats["complete"], stats["absolute"], stats["contrast"])


if __name__ == "__main__":
    tyro.cli(run)
