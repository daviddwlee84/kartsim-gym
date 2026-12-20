"""Compare frozen R22 pre-cut geometry with every R23 training continuation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import tyro
from challenge_train import BASE, SEEDS, TRAINER
from novel_roads import freeze
from pass_forks import HORIZON, RESET
from pass_geometry import LEAD_AT
from pass_interruptions import REFERENCE, training_panel
from peer_substitution import MODES, WEIGHTS, read, summarize

from kartsim_gym import KARTSIM_COMMIT

R23 = Path("runs/pass-interruptions")
INTERRUPTIONS = "24a3fb9af7cf68e93bce4b8082e09b33cb0dffd216459db7906240e2e26a64dc"
TRACK_HASH = "85f4bccb58587fa3e6d384e8af1f26606d3693a1085cceef00858bdc0d45f994"
REASONS = ("interrupted", "no_crossing", "no_lead", "contact", "clean")


def inputs():
    # Each pinned summary authenticates its own ancestors, including the R22 start grid.
    cases, original = training_panel(TRACK_HASH)
    replay = read(R23 / "summary.json", INTERRUPTIONS)
    plan = read(R23 / "plan.json", replay["plan_sha256"])
    if (
        plan["reference_sha256"] != REFERENCE
        or plan["panel_sha256"] != original["panel_sha256"]
        or plan["pin"] != KARTSIM_COMMIT
        or plan["base"] != BASE
        or plan["rival"] != TRAINER
        or plan["adapters"] != {str(s): WEIGHTS[s] for s in SEEDS}
        or (plan["seed"], plan["horizon"]) != (RESET, HORIZON)
    ):
        raise ValueError("wrong R23 training lineage")
    return cases, original, replay


def prediction(geometry):
    """Audit pass_geometry.geometry at the saved first cut, never select a later one."""
    projected = geometry["gap_m"] + LEAD_AT * geometry["closing_m_per_step"]
    lateral = abs(geometry["right_m"]) <= 8
    eligible = projected >= 5 and lateral
    if projected != geometry["projected_gap_m"] or eligible != geometry["eligible"]:
        raise ValueError("inconsistent frozen projection")
    return {"projected_lead": projected >= 5, "lateral_ok": lateral, "eligible": eligible}


def check_arm(arm, expected):
    if arm["steps"] != HORIZON or any(arm[k] != v for k, v in expected.items()):
        raise ValueError("R22 score mismatch")
    interrupted = arm["first_interruption"] is not None
    if interrupted != (arm["status"] == "interrupted"):
        raise ValueError("inconsistent interruption")
    # Same precedence as handoff_control.diagnose; contacts can overlap earlier failures.
    checks = (interrupted, not arm["close"], not arm["lead"], arm["contacts"] > 0, True)
    reason = next(name for name, hit in zip(REASONS, checks, strict=True) if hit)
    if arm["reason"] != reason or arm["clean_pass"] != (reason == "clean"):
        raise ValueError("inconsistent R23 diagnosis")


def join(cases, original, replay):
    # Both grids must be exactly panel order x seed order, not just the same length.
    for data in (original, replay):
        summarize(cases, data["rows"])
    histories = []
    pairs = iter(zip(original["rows"], replay["rows"], strict=True))
    for case, base, control in zip(cases, original["controls"], replay["controls"], strict=True):
        if any(control[k] != case[k] for k in ("prefix_sha256", "slot")):
            raise ValueError("misaligned base control")
        check_arm(control, base)
        rows = []
        for _ in SEEDS:
            expected, row = next(pairs)
            for mode in MODES:
                check_arm(row[mode], expected[mode])
            rows.append(row)
        histories.append(
            {**case, "prediction": prediction(case["geometry"]), "base": control, "pairs": rows}
        )
    return histories


def outcomes(groups):
    """Count windows and distinct histories with each reason (nonexclusive across seeds)."""
    windows, histories = Counter(), Counter()
    ticks = 0
    for arms in groups:
        reasons = [arm["reason"] for arm in arms]
        windows.update(reasons)
        histories.update(set(reasons))
        ticks += sum(arm["contacts"] for arm in arms)
    return {
        "windows": {r: windows[r] for r in REASONS},
        "histories": {r: histories[r] for r in REASONS},
        "contact_ticks": ticks,
    }


def breakdown(histories):
    pairs, prefixes = Counter(), Counter()
    any_clean = 0
    for history in histories:
        cells = [f"{r['visible']['reason']}/{r['masked']['reason']}" for r in history["pairs"]]
        pairs.update(cells)
        prefixes.update(set(cells))
        any_clean += any(r[m]["clean_pass"] for r in history["pairs"] for m in MODES)
    return {
        "histories": len(histories),
        "pairs": pairs.total(),
        "any_adapter_clean_histories": any_clean,
        "base": outcomes([[h["base"]] for h in histories]),
        **{m: outcomes([[r[m] for r in h["pairs"]] for h in histories]) for m in MODES},
        "visible_masked": {
            cell: {"pairs": n, "histories": prefixes[cell]} for cell, n in sorted(pairs.items())
        },
    }


def run(out: Path = Path("runs/pass-gap")):
    cases, original, replay = inputs()
    out.mkdir(parents=True, exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r22_sha256": REFERENCE,
            "interruptions_sha256": INTERRUPTIONS,
            "panel_sha256": original["panel_sha256"],
            "seeds": SEEDS,
            "horizon": HORIZON,
            "rule": f"First cut only: projected gap at step {LEAD_AT} >= 5 m and |right| <= 8 m",
            "gate": "Keep all R22 controls and pairs; compare predictions to fixed R23 reasons.",
        },
    )
    histories = join(cases, original, replay)
    overall = breakdown(histories)
    groups = {
        label: breakdown([h for h in histories if h["prediction"]["eligible"] == eligible])
        for label, eligible in (("eligible", True), ("ineligible", False))
    }
    freeze(
        out / "summary.json",
        {
            "plan_sha256": plan,
            "histories": histories,
            "overall": overall,
            "by_prediction": groups,
            "lateral_ok": sum(h["prediction"]["lateral_ok"] for h in histories),
            "projected_lead": sum(h["prediction"]["projected_lead"] for h in histories),
        },
    )
    for label, group in groups.items():
        print(label, group["histories"], "histories", group["pairs"], "pairs")
        print(group["visible_masked"])


if __name__ == "__main__":
    tyro.cli(run)
