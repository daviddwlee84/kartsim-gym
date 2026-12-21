"""R98: add a single eight-decision Left pulse to the frozen R88 panel."""

from __future__ import annotations

import time
from itertools import combinations, product
from pathlib import Path

import steering_abstention as archive
import steering_retention as retention
import torch
import tyro
import wall_steering as steering
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from transfer_wall_response import LOG, WALL, strict

from kartsim_gym.manifest import file_sha256

ARMS = ("live", "right", "left")


def registration(source, panel):
    if len(panel) != 51 or sum(r["cut"] is not None for r, _, _ in panel) != 39:
        raise ValueError("unexpected R88 contact panel")
    return {
        **source,
        "steer": "left",
        "controls": ["live", "right"],
        "rule": "First pre-action wall_contact once; override only steer, then hand back.",
        "gate": "Compare 48 strict retentions and 3 conversions separately. Unions are hindsight.",
        "contacts": 39,
    }


def trial(ledger, policy, old, flags, tape):
    cut = old["cut"]
    if cut is None:
        return {
            **old,
            "left": old["live"],
            "source": "r88-live",
            "left_changes": [],
            "left_proposals": [],
        }
    m, t = old["model"], old["track"]
    actor = steering.Steer(policy, "left")
    run, packets, commands, _ = ledger.drive(t, m, actor, "left")
    observed = [bool(x[WALL]) for _, x, _ in packets[:-1]]
    if (
        actor.cut != cut
        or actor.step != len(commands)
        or len(actor.proposals) != steering.DURATION
        or actor.proposals[0] != old["proposals"][0]
    ):
        raise ValueError("contact or first proposal drift")
    edits = steering.check_actions("left", cut, actor.proposals, commands, tape)
    # Until the first actual change even a triggered actor must see the same flags.
    first = edits[0] if edits else len(tape)
    if observed[: first + 1] != flags[: first + 1] or any(e < 2 * first for e in run["events"]):
        raise ValueError("contact prefix drift")
    if not edits and (run != old["live"] or observed != flags):
        raise ValueError("no-op drift")
    return {
        **old,
        "left": run,
        "source": "stock-replayed",
        "left_changes": edits,
        "left_proposals": actor.proposals,
        "left_flags_sha256": freeze(ledger.out / f"{m}-{t}-flags.json", observed),
    }


def coverage(rows):
    """Partition by exact strict outcomes, distinct from the union of available arms."""
    winners = [tuple(strict(r[a]) for a in ARMS) for r in rows]
    return {
        "strict_patterns": {
            "".join(map(str, bits)): winners.count(bits) for bits in product((0, 1), repeat=3)
        },
        "only_left": [
            [r["model"], r["track"]]
            for r, bits in zip(rows, winners, strict=True)
            if bits == (False, False, True)
        ],
        "hindsight": {
            "+".join(group): sum(any(strict(r[a]) for a in group) for r in rows)
            for n in (2, 3)
            for group in combinations(ARMS, n)
        },
    }


def summarize(rows, clean):
    # Revalidate the original grid, positive controls and clean Live denominator.
    retention.summarize(rows, clean)
    targets, controls = rows[:3], rows[3:]
    arms = {}
    for arm in ARMS:
        arms[arm] = {
            "retained": sum(strict(r[arm]) for r in controls),
            "losses": [[r["model"], r["track"]] for r in controls if not strict(r[arm])],
            "conversions": [r["model"] for r in targets if strict(r[arm])],
            "strict": sum(strict(r[arm]) for r in rows),
        }
        if arm == "live":
            continue
        key = "left_changes" if arm == "left" else "changes"
        if any(
            strict(r[arm]) and (not r[key] or r[arm]["decisions"] <= r["cut"] + steering.DURATION)
            for r in targets
        ):
            raise ValueError("conversion without edits and handoff")
        arms[arm].update(
            changed=sum(bool(r[key]) for r in rows),
            noop=sum(r["cut"] is not None and not r[key] for r in rows),
            edits=sum(len(r[key]) for r in rows),
        )
    return {
        "arms": arms,
        "miss": sum(r["cut"] is None for r in rows),
        "pattern_order": list(ARMS),
        "clean": coverage(controls),
        "target": coverage(targets),
        "all": coverage(rows),
    }


@torch.inference_mode()
def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("contact-direction-control-") or out.exists():
        raise ValueError("use a fresh runs/contact-direction-control-* directory")
    stock, source, actors, panel = archive.inputs()
    plan = registration(source, panel)
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    print("plan", digest, flush=True)
    ledger = archive.OfflineLedger(out, plan["tracks"], stock)
    rows = [trial(ledger, actors[r["model"]], r, flags, tape) for r, flags, tape in panel]
    result = summarize(rows, plan["clean"])
    cpu = cpu_seconds()
    if cpu >= plan["cpu_limit"] or ledger.races != plan["contacts"]:
        raise RuntimeError("incomplete study or CPU allowance exhausted")
    summary = {
        "plan_sha256": digest,
        "counters_sha256": file_sha256(out / LOG),
        "rows": rows,
        **result,
        "new_races": ledger.races,
        "new_decisions": sum(r["left"]["decisions"] for r in rows if r["cut"] is not None),
        "cpu_s": cpu,
        "wall_s": time.monotonic() - start,
    }
    print("summary", freeze(out / "summary.json", summary))


if __name__ == "__main__":
    tyro.cli(run)
