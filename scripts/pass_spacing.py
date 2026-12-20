"""Audit R22 paired passing outcomes with R23's archived geometry and motion flags."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

from challenge_train import BASE, SEEDS, TRAINER
from independent_duels import TRACK
from novel_roads import freeze
from pass_feasibility import SLOTS
from pass_forks import HOLD, HORIZON, RESET
from pass_interruptions import R22, REFERENCE
from peer_substitution import MODES, WEIGHTS, read, summarize
from same_base_passes import validate

from kartsim_gym import KARTSIM_COMMIT

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/research/pass-spacing.md"
R23 = Path("runs/pass-interruptions")
OUT = Path("runs/pass-spacing")
BUDGET = 180


def check_replay(original, replay):
    """Project the instrumented rows back to every original score, not just totals."""
    for before, after in zip(original["controls"], replay["controls"], strict=True):
        if not after.items() >= before.items():
            raise ValueError("base control mismatch")
    for before, after in zip(original["rows"], replay["rows"], strict=True):
        for key in ("prefix_sha256", "slot", "seed"):
            if before[key] != after[key]:
                raise ValueError("different paired prefix, slot or seed")
        for mode in MODES:
            if not after[mode].items() >= before[mode].items():
                raise ValueError("R23 changed an original branch")


def archive():
    spec = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("```", 1)[0])
    source = read(R22 / "summary.json", spec["r22_sha256"])
    panel = read(R22 / "panel.json", source["panel_sha256"])
    plan = read(R22 / "plan.json", panel["plan_sha256"])
    replay = read(R23 / "summary.json", spec["r23_sha256"])
    replay_plan = read(R23 / "plan.json", replay["plan_sha256"])
    common = {
        "pin": KARTSIM_COMMIT,
        "base": BASE,
        "rival": TRAINER,
        "adapters": {str(s): WEIGHTS[s] for s in SEEDS},
        "seed": RESET,
        "horizon": HORIZON,
    }
    histories = panel["histories"]
    cases = validate(histories)
    rows = replay["rows"]
    if (
        not all(p.items() >= common.items() for p in (plan, replay_plan))
        or (plan["track"], plan["hold"]) != (TRACK, HOLD)
        or spec["r22_sha256"] != REFERENCE
        or replay_plan["reference_sha256"] != REFERENCE
        or replay_plan["panel_sha256"] != source["panel_sha256"]
        or (len(histories), len(cases), len(rows))
        != (spec["starts"], spec["setups"], spec["pairs"])
    ):
        raise ValueError("wrong training archive")
    check_replay(source, replay)
    if [(c["prefix_sha256"], c["slot"]) for c in replay["controls"]] != [
        (h["prefix_sha256"], h["slot"]) for h in cases
    ]:
        raise ValueError("unmatched controls")
    # JSON archives key the per-seed subtotals by string, not integer.
    gate = json.loads(json.dumps(summarize(cases, rows)))
    if gate != replay["r22"] or gate != {k: source[k] for k in gate}:
        raise ValueError("original clean gate mismatch")
    return {**spec, **common, "panel_sha256": source["panel_sha256"]}, histories, rows, gate


def flags(arm):
    interrupted = arm["status"] == "interrupted"
    contact = arm["contacts"] > 0
    crossing, lead = arm["close"], arm["lead"]
    if not isinstance(crossing, bool) or not isinstance(lead, bool):
        raise ValueError("missing geometry flags")
    clear_lead = lead and not interrupted and not contact
    if interrupted != (arm["first_interruption"] is not None) or arm["clean_pass"] != (
        clear_lead and crossing
    ):
        raise ValueError("inconsistent motion or clean pass")
    return {
        "crossing": crossing,
        "held_lead": lead,
        "contact": contact,
        "interrupted": interrupted,
        "clear_lead": clear_lead,
        "clear_lead_without_crossing": clear_lead and not crossing,
        "clean_pass": arm["clean_pass"],
    }


def compare(histories, rows):
    setups = sum(h["cut"] is not None for h in histories)
    result: dict[str, object] = {
        "starts": len(histories),
        "no_setup": len(histories) - setups,
        "setups": setups,
        "pairs": len(rows),
    }
    pairs = [(flags(r["visible"]), flags(r["masked"])) for r in rows]
    for name in pairs[0][0] if pairs else ():
        both = sum(v[name] and m[name] for v, m in pairs)
        visible = sum(v[name] for v, _ in pairs)
        masked = sum(m[name] for _, m in pairs)
        result[name] = {
            "visible": visible,
            "masked": masked,
            "both": both,
            "visible_only": visible - both,
            "masked_only": masked - both,
            "neither": len(rows) - visible - masked + both,
            "interrupted_hits": {
                "visible": sum(v[name] and v["interrupted"] for v, _ in pairs),
                "masked": sum(m[name] and m["interrupted"] for _, m in pairs),
            },
        }
    ticks = [(r["visible"]["contacts"], r["masked"]["contacts"]) for r in rows]
    result["contact_ticks"] = {
        "visible": sum(v for v, _ in ticks),
        "masked": sum(m for _, m in ticks),
        "visible_fewer": sum(v < m for v, m in ticks),
        "visible_more": sum(v > m for v, m in ticks),
        "equal": sum(v == m for v, m in ticks),
    }
    return result


def run():
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (BUDGET - 10, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    plan, histories, rows, gate = archive()
    OUT.mkdir(parents=True, exist_ok=False)
    digest = freeze(OUT / "plan.json", {**plan, "budget_seconds": BUDGET})
    result = {
        "plan_sha256": digest,
        "original_gate": gate,
        "overall": compare(histories, rows),
        "by_slot": {
            s: compare(
                [h for h in histories if h["slot"] == s], [r for r in rows if r["slot"] == s]
            )
            for s in SLOTS
        },
        "by_seed": {s: compare(histories, [r for r in rows if r["seed"] == s]) for s in SEEDS},
        "cpu_seconds": time.process_time(),
    }
    freeze(OUT / "summary.json", result)
    print(result["overall"], "original gate", gate["pass"], "CPU seconds", result["cpu_seconds"])


if __name__ == "__main__":
    run()
