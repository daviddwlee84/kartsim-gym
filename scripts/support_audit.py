"""Check pinned JS catalogue admission without opening roads or running KartSim."""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path

import tyro

from kartsim_gym._upstream import KARTSIM_COMMIT

if __package__:
    from . import coverage_registry as registry
    from .family_audit import unique_keys
else:
    import coverage_registry as registry
    from family_audit import unique_keys

MAPS = "kart-train/webclone/rl/maps.json"
# Frozen by coverage-registry v2, not a configurable subset.
TOTAL = 114
MEMBERSHIP = "e9bcc2cc4d081eb56fc956ddc2544aa39f8e42fda27121b37a235231ce1e76a8"


def categories(blockers):
    """Return only known labels. Never print details or unseen track IDs."""
    known = {
        "moving-road",
        "road-descriptor",
        "special-surface",
        "rail-config",
        "no-lap-count-in-the-track-table",
    }
    tags = known.intersection(blockers)
    tags.update(
        b.partition(":")[0] for b in blockers if b.startswith(("runtime-object:", "game-mode:"))
    )
    return tags


def admission(entry, reverse):
    """Only classify explicit catalogue decisions, never infer support from pack presence."""
    if entry is None or entry["track"].casefold().endswith("_rvs") != reverse:
        return "unconfirmed"
    blockers = entry.get("blockers")
    if not isinstance(blockers, list) or not all(isinstance(b, str) and b for b in blockers):
        return "unconfirmed"
    # track-info.ts: a load error alone is not a diagnosed incompatibility.
    if entry.get("trainable") is False and categories(blockers):
        return "catalog_blocked"
    laps = entry.get("laps")
    if (
        entry.get("trainable") is True
        and not blockers
        and entry.get("gameType") == "speed"
        and type(laps) is int
        and laps > 0
    ):
        return "catalog_trainable"
    return "unconfirmed"


def audit(directory, accepted, maps, frozen):
    # Ask the registry for its development partition; never reimplement its exclusions.
    inventory = registry.inventory(directory, accepted, folds=2, include_development_ids=True)
    development = {key for fold in inventory["development_validation_ids"] for key in fold}
    reserved = [r for r in directory if r["gameType"] == "speed" and r["id"] not in development]
    digest = registry.fingerprint(sorted((r["id"].casefold(), r["reverse"]) for r in reserved))
    if (
        len(reserved) != TOTAL
        or digest != MEMBERSHIP
        or frozen["speed"]["reserved"] != inventory["speed"]["reserved"]
    ):
        raise ValueError("reserved membership mismatch")

    index = {m["track"].casefold(): m for m in maps}
    if not index or len(index) != len(maps):
        raise ValueError("empty or ambiguous admission catalogue")
    counts = Counter()
    reasons = Counter()
    for row in reserved:
        # Require the canonical direction itself. An alias can contradict, not replace it.
        entry = index.get(row["id"].casefold())
        verdict = admission(entry, row["reverse"])
        if verdict != "unconfirmed":
            for alias in row["aliases"]:
                other = index.get(alias.casefold())
                if other and (
                    admission(other, row["reverse"]) != verdict
                    or other.get("laps") != entry.get("laps")
                ):
                    verdict = "unconfirmed"
                    break
        counts[verdict] += 1
        if verdict == "catalog_blocked" and entry is not None:
            reasons.update(categories(entry["blockers"]))
    return {
        "reserved_total": len(reserved),
        "blocker_counts_nonexclusive": dict(reasons),
        "membership_sha256": digest,
        "catalog_trainable": counts["catalog_trainable"],
        "catalog_blocked": counts["catalog_blocked"],
        "unconfirmed": counts["unconfirmed"],
        "runtime_support": "unconfirmed",
    }


def main(upstream: Path, registry_file: Path = Path("runs/coverage-registry/v2.json")) -> int:
    """Read the pinned Git blobs and an existing registry. Emit aggregate JSON only."""
    git = ["git", "--no-lazy-fetch", "-C", str(upstream)]

    def read(*args):
        return subprocess.check_output([*git, *args], stderr=subprocess.DEVNULL)

    try:
        frozen = json.loads(registry_file.read_bytes(), object_pairs_hook=unique_keys)
        if (
            frozen["schema"] != "coverage-registry-v2"
            or frozen["pin"] != KARTSIM_COMMIT
            or read("rev-parse", "HEAD").decode().strip() != KARTSIM_COMMIT
        ):
            raise ValueError("pin or schema mismatch")
        tables = []
        for path in (registry.CATALOG + "track-directory.json", registry.CATALOG + "tracks.json"):
            raw = read("show", f"{KARTSIM_COMMIT}:{path}")
            if sha256(raw).hexdigest() != frozen["metadata_sha256"][path]:
                raise ValueError("catalogue mismatch")
            tables.append(json.loads(raw, object_pairs_hook=unique_keys)["tracks"])
        raw = read("show", f"{KARTSIM_COMMIT}:{MAPS}")
        result = audit(*tables, json.loads(raw, object_pairs_hook=unique_keys), frozen)
        result["maps_sha256"] = sha256(raw).hexdigest()
    except (
        OSError,
        subprocess.CalledProcessError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ):
        # Never interpolate input data, Git diagnostics or exception messages.
        print(json.dumps({"audit": "unconfirmed"}))
        return 4
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(tyro.cli(main))
