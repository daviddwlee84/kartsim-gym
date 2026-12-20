"""Re-score the fixed R15 pairs with a zero-automatic-rescue finish criterion."""

from __future__ import annotations

import io
import json
from pathlib import Path

import tyro
from fold_drive import metrics
from ground_loss import RUNS, check_control, replay
from novel_roads import freeze
from rescue_free import BUNDLE, GREEDY, PILOT, SERVER, TRACK, verified
from road_vote import cpu_seconds
from stall_trace import budget, control

from kartsim_gym import KARTSIM_COMMIT, evaluate
from kartsim_gym.manifest import file_sha256

CPU_LIMIT = 900


def score_pair(rows, groups, measurements):
    standard = metrics(rows, groups)
    counts = {(r["model"], r["track"]): r["rescues"] for r in measurements}
    finishes = {(r["model"], r["track"]) for r in rows if r["outcome"] == "finished"}
    if len(counts) != len(measurements) or counts.keys() != finishes:
        raise ValueError("expected one measurement per finish")
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("invalid rescue count")
    # Change only the binary endpoint for scoring, not the archived outcomes.
    strict = metrics(
        [{**r, "outcome": "assisted"} if counts.get((r["model"], r["track"])) else r for r in rows],
        groups,
    )
    for model in ("parent", "candidate"):
        values = [n for (m, _), n in counts.items() if m == model]
        strict[model].update(
            starts=len(groups),
            assisted=sum(n > 0 for n in values),
            rescue_events=sum(values),
            unresolved=len(groups) - len(values),
        )
    return {"standard": standard, "metrics": strict}


def coverage(groups, ledgers):
    """Count roads by number of successful actors, not independent trials."""
    counts = dict.fromkeys(groups, 0)
    for rows in ledgers:
        for row in rows:
            counts[row["track"]] += int(row["rescues"] == 0)
    return {
        "directions_by_actor_count": [list(counts.values()).count(i) for i in range(7)],
        "none": sorted(t for t, n in counts.items() if n == 0),
        "only_one": sorted(t for t, n in counts.items() if n == 1),
    }


def recount(out, groups, batches):
    from scale_score import study_pass

    summary = json.loads((out / "summary.json").read_bytes())
    if summary["plan_sha256"] != file_sha256(out / "plan.json"):
        raise ValueError("unexpected audit plan")
    scores = []
    ledgers = []
    for seed, _, rows, _ in batches:
        stored = json.loads(
            verified(out / f"seed-{seed}.json", summary["ledger_sha256"][str(seed)])
        )
        measurements = stored.pop("rows")
        original = [r for r in rows if r["outcome"] == "finished"]
        if [{k: v for k, v in r.items() if k != "rescues"} for r in measurements] != original:
            raise ValueError("changed finish identity or replay")
        pair = {"training_seed": seed, **score_pair(rows, groups, measurements)}
        if json.loads(json.dumps(pair)) != stored:
            raise ValueError("inconsistent per-seed scores")
        scores.append(stored)
        ledgers.append(measurements)
    if summary["pairs"] != scores or summary["strict_comparison_pass"] != study_pass(scores):
        raise ValueError("inconsistent aggregate scores")
    print(json.dumps(coverage(groups, ledgers)))


def run(out: Path, summarize_only: bool = False):
    import torch
    from exposure_score import R15_SHA256, verify_reference
    from fresh_score import policy
    from scale_score import ARMS, audit, panel, study_pass

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ws, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    helper = PILOT / "kartsim-gym-ground.mjs"
    if (
        len(groups) != 59
        or ws.upstream.commit != KARTSIM_COMMIT
        or evaluate.EVAL_SEED != 999
        or file_sha256(ws.client / "env-server.mjs") != SERVER
        or file_sha256(helper) != BUNDLE
        or not (PILOT / "kart-profiles.json").samefile(ws.client / "kart-profiles.json")
    ):
        raise ValueError("unexpected probe or workspace")
    batches = []
    for seed, digest in GREEDY.items():
        folder = RUNS / f"r15-score/seed-{seed}"
        registered, rows, _ = verify_reference(folder, seed, groups)
        summary = json.loads(verified(folder / "summary.json", digest))
        plan = json.loads(verified(folder / "plan.json", summary["plan_sha256"]))
        batch = "b" if seed == 152 else "a"
        actual, weights, actors = audit(RUNS / f"r15-scale-{batch}/out/seed-{seed}", hashes)
        if actual != seed or registered != digest or weights != plan["checkpoints"]:
            raise ValueError("mismatched training export")
        batches.append((seed, folder, rows, actors))
    registration_data = {
        "pin": KARTSIM_COMMIT,
        "seed": evaluate.EVAL_SEED,
        "r15": R15_SHA256,
        "pairs": GREEDY,
        "probe": BUNDLE,
        "server": SERVER,
        "cpu_limit": CPU_LIMIT,
        "audit": "reproduce every finish; unmeasured DNF rescue counts remain unknown",
        "comparison": "more zero-rescue finishes with no worse weakest fold for every seed",
    }
    if summarize_only:
        if json.loads((out / "plan.json").read_bytes()) != json.loads(
            json.dumps(registration_data)
        ):
            raise ValueError("wrong registration")
        return recount(out, groups, batches)
    out.mkdir(parents=True, exist_ok=False)
    registration = freeze(out / "plan.json", registration_data)
    scores = []
    digests = {}
    for seed, folder, rows, actors in batches:
        drivers = {m: policy(io.BytesIO(actors[arm])) for m, arm in ARMS.items()}
        measurements = []
        for ref in rows:
            if ref["outcome"] != "finished":
                continue
            track, model = ref["track"], ref["model"]
            row, packets = control(ws, track, model, drivers[model], start_limit=CPU_LIMIT - 25)
            check_control(row, packets, ref, folder)
            budget(CPU_LIMIT - 15)
            measured, _, _ = replay(ws, helper, row, packets)
            if (seed, model, track) == (153, "candidate", TRACK) and measured["rescues"] != 1:
                raise ValueError("China R09 disagrees with the hard-road audit")
            measurements.append({**ref, "rescues": measured["rescues"]})
        pair = {"training_seed": seed, **score_pair(rows, groups, measurements)}
        scores.append(pair)
        digests[seed] = freeze(out / f"seed-{seed}.json", {"rows": measurements, **pair})
        print(seed, len(measurements), cpu_seconds(), flush=True)
    comparison = study_pass(scores)
    budget(CPU_LIMIT)
    freeze(
        out / "summary.json",
        {
            "plan_sha256": registration,
            "ledger_sha256": digests,
            "pairs": scores,
            "strict_comparison_pass": comparison,
            "cpu_seconds": cpu_seconds(),
        },
    )
    print("strict comparison", comparison, "CPU seconds", cpu_seconds())


if __name__ == "__main__":
    tyro.cli(run)
