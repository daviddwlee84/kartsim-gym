"""Prepare an unsigned evidence handoff. Never read or authorize reserved layouts."""

from __future__ import annotations

import json
from pathlib import Path

import exposure_inventory as source
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT

R45 = RUNS / "exposure-inventory-r45"
REPORT = "1fa2719a67b8f5c3055a878c49f93555d11119b14e8f03f7c47e85d88e557985"
QUESTIONS = {
    "runtime kart identity": "Which independent runtime records confirm the configured kart?",
    "complete inspection history": "Which training, teacher, adaptation and inspection records are missing or external?",
    "layout independence": "Which aliases, reverse directions or shared segments still need independent comparison?",
    "reserve support": "What independent support evidence covers the full population, including unresolved cases?",
}


def worksheet(report, expected, evidence):
    if report["independent_attestation"] is not None or report["sealed_authorized"] is not False:
        raise ValueError("not an unsigned inventory")
    if any(report.get(k) != v for k, v in expected.items()) or report["unresolved"] != list(
        QUESTIONS
    ):
        raise ValueError("inventory drift")
    entries = report["entries"]
    if (
        len({r["direction"] for r in entries}) != len(entries)
        or len(entries) != report["counts"]["union"]
    ):
        raise ValueError("duplicate or missing exposure")
    if report["rows_sha256"] != evidence["rows"]:
        raise ValueError("evaluation ledger mismatch")
    return {
        "schema": "unsigned-exposure-worksheet-v1",
        "pin": KARTSIM_COMMIT,
        "evidence": evidence,
        "scope": "Historical exposure only. Missing IDs do not imply freshness. No eligibility decisions.",
        "counts": report["counts"],
        "entries": entries,
        "checks": [
            {
                "topic": k,
                "question": q,
                "status": "unresolved",
                "evidence": None,
                "review_date": None,
            }
            for k, q in QUESTIONS.items()
        ],
        "independent_attestation": None,
        "sealed_authorized": False,
    }


def build():
    report = read(R45 / "summary.json", REPORT)
    plan = read(R45 / "plan.json", report["plan_sha256"])
    required = {
        "pin": KARTSIM_COMMIT,
        "candidate": source.ACTOR,
        "origin": source.ORIGIN,
        "prior": source.PLAN,
        "folds": source.FOLDS,
    }
    if any(plan[k] != v for k, v in required.items()):
        raise ValueError("R45 protocol drift")
    origin, prior, groups, rows, ledger = source.records()
    expected = source.inventory(origin, prior, groups, rows)
    evidence = {
        **required,
        "inventory": REPORT,
        "plan": report["plan_sha256"],
        "rows": ledger,
        "manifest": source.MANIFEST,
        "score": origin["score"],
        "study_plan": origin["study_plan"],
    }
    return worksheet(report, expected, evidence)


def verify(path, expected):
    if json.loads(path.read_bytes()) != expected:
        raise ValueError("worksheet differs from unsigned evidence")


def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("exposure-worksheet-") or out.exists():
        raise ValueError("use a fresh runs/exposure-worksheet-* directory")
    packet = build()
    out.mkdir(exist_ok=False)
    path = out / "worksheet.json"
    digest = freeze(path, packet)
    verify(path, packet)
    print(
        freeze(
            out / "summary.json",
            {
                "inventory_sha256": REPORT,
                "worksheet_sha256": digest,
                "counts": packet["counts"],
                "unresolved": list(QUESTIONS),
                "independent_attestation": None,
                "sealed_authorized": False,
                "cpu_s": cpu_seconds(),
            },
        )
    )


if __name__ == "__main__":
    tyro.cli(run)
