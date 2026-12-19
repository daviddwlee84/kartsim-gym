"""Replay the transfer panel with a count-preserving wrong teammate marker."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import team_transfer as transfer
import torch
import tyro

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, TeamRaceEnv

PANEL = tuple(product(transfer.PARTNERS, transfer.SEEDS, transfer.RIVALS, transfer.GRIDS))
REFERENCE = Path("runs/team-transfer/summary.json")


def permute_focal(own):
    """Rotate the single 2v2 flag one valid peer forward, wrapping nearest-first."""
    flags = own["teammates"][0]
    if not own["active"][0] or not flags.any():
        return False
    valid = np.flatnonzero(own["mask"][0, :MAX_PEERS])
    if len(valid) < 2:
        return False
    # TeamRaceEnv validates that flags never mark padding. Only the private
    # context is writable here; the radio row is what PackPolicy encodes.
    index = flags[valid].argmax()
    flags[valid[index]] = False
    flags[valid[(index + 1) % len(valid)]] = True
    own["peers"][0, MAX_PEERS + 1, :MAX_PEERS] = flags
    return True


class LabelProbe:
    """Use the original race loop, including its separate zero-flag probe."""

    def __init__(self, model, wrong):
        self.model = model
        self.wrong = wrong
        self.changes = self.exposures = 0

    def greedy(self, own):
        if self.wrong:
            permute_focal(own)
            return self.model.greedy(own)

        picks = self.model.greedy(own)
        # The transfer loop's masked query has no flag, so it never contributes.
        # Its mask clears either marker before that query. Return only true picks.
        if permute_focal(own):
            self.exposures += 1
            self.changes += int(np.any(picks[0] != self.model.greedy(own)[0]))
        return picks


def pair(env, model, rival, mate, team, expected):
    probe = LabelProbe(model, wrong=False)
    normal = transfer.race(env, probe, rival, mate, team, masked=False)
    if normal != expected:
        raise ValueError(f"normal control mismatch: {normal} != {expected}")
    wrong = transfer.race(env, LabelProbe(model, wrong=True), rival, mate, team, masked=False)
    # Do not report the original zero-flag diagnostic as an identity probe.
    for arm in (normal, wrong):
        del arm["changes"], arm["exposures"]
    normal.update(changes=probe.changes, exposures=probe.exposures)
    return normal, wrong


def controls(reference, hashes):
    if (
        reference["schema"] != "team-transfer-v1"
        or reference["pin"] != KARTSIM_COMMIT
        or reference["track"] != transfer.TRACK
        or reference["sha256"] != hashes
    ):
        raise ValueError("incompatible team-transfer reference")
    by_key = {
        (r["partner"], r["seed"], r["rival"], tuple(r["team"])): r["normal"]
        for r in reference["rows"]
    }
    if len(reference["rows"]) != len(PANEL) or set(by_key) != set(PANEL):
        raise ValueError("missing or duplicate team-transfer controls")
    return by_key


def summarize(rows):
    def totals(subset):
        # Reuse transfer's paired differences, substituting wrong for masked.
        result = transfer.paired([{"normal": r["normal"], "masked": r["wrong"]} for r in subset])
        for arm in ("normal", "wrong"):
            result[arm] = {
                "points": sum(r[arm]["points"][0] for r in subset),
                "contacts": sum(r[arm]["contacts"] for r in subset),
                "dnf": [sum(r[arm]["dnf"][i] for r in subset) for i in range(2)],
            }
        return result

    clean = [r for r in rows if not any(r["normal"]["dnf"] + r["wrong"]["dnf"])]
    return {"all": totals(rows), "all_finished": totals(clean)}


def run(init: Path, out: Path = Path("runs/partner-placebo")):
    """Evaluate frozen, local checkpoints against the original matched controls."""
    start = perf_counter()
    torch.set_num_threads(1)
    reference = json.loads(REFERENCE.read_text())
    directories = {s: Path(f"runs/team-gauge-r4-{s}") for s in transfer.SEEDS}
    paths = {name: Path(f"runs/r2-clean/{name}.pt") for name in transfer.RIVALS}
    hashes = {"expert": file_sha256(init)}
    hashes.update({f"radio-{s}": file_sha256(d / "radio.pt") for s, d in directories.items()})
    hashes.update({name: file_sha256(path) for name, path in paths.items()})
    expected = controls(reference, hashes)
    base = ppo.load(init)[0].requires_grad_(False).eval()
    models = {
        s: transfer.load_adapter(base, hashes["expert"], d, s)[0] for s, d in directories.items()
    }
    rivals = {
        name: ppo.load(path)[0].requires_grad_(False).eval().as_policy(True)
        for name, path in paths.items()
    }
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with TeamRaceEnv(track=transfer.TRACK) as env:
        for key in PANEL:
            partner, seed, name, team = key
            mate = base.as_policy(True) if partner == "expert" else None
            normal, wrong = pair(env, models[seed], rivals[name], mate, team, expected[key])
            row = {"partner": partner, "seed": seed, "rival": name, "team": team}
            rows.append({**row, "normal": normal, "wrong": wrong})
            print(key, normal["points"], wrong["points"], flush=True)

    summary = {p: summarize([r for r in rows if r["partner"] == p]) for p in transfer.PARTNERS}
    summary["pooled"] = summarize(rows)
    report = {
        "schema": "partner-placebo-v1",
        "pin": KARTSIM_COMMIT,
        "track": transfer.TRACK,
        "sha256": hashes,
        "reference_sha256": file_sha256(REFERENCE),
        "matched_controls": len(rows),
        "seconds": perf_counter() - start,
        "summary": summary,
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    tyro.cli(run)
