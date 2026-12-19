"""Check a proposed transfer split offline. Never load a checkpoint or run a race."""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Annotated, Literal

import tyro
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from kartsim_gym._upstream import KARTSIM_COMMIT
from kartsim_gym.benchmark import HOME_TRACK, ZERO_SHOT_TRACKS

POOL = {
    HOME_TRACK,
    "village_R03",
    "forest_R02",
    "desert_R01",
    "village_R04",
    "forest_R04",
    "desert_R02",
    "forest_R05",
}
DEVELOPMENT = {HOME_TRACK, *ZERO_SHOT_TRACKS}
# Separate from DEVELOPMENT so that replaying the historical scouting panel
# still uses its original list of comparison tracks, including its own exclusions.
RETIRED_THEMES = {
    "beach",
    "brodi",
    "castle",
    "factory",
    "fairy",
    "gold",
    "jurassic",
    "mechanic",
    "mine",
    "moonhill",
    "nemo",
    "northeu",
    "ice",
}
REQUIRED = {"source": 4, "adaptation": 4, "sealed": 4}
Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")]


def nonzero(value: str) -> str:
    if value == "0" * 64:
        raise ValueError("null digest is not evidence")
    return value


Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$"), AfterValidator(nonzero)]


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class Ancestor(Record):
    checkpoint: Digest
    parent: Digest | Literal["random"]
    manifest_sha256: Digest
    tracks: list[Id] = Field(min_length=1)
    karts: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)


class Layout(Record):
    track: Id
    sha256: Digest
    aliases: list[Id]


class Family(Record):
    family: Id
    split: Literal["source", "development", "adaptation", "sealed"]
    layouts: list[Layout] = Field(min_length=1)


class Review(Record):
    left: Digest
    right: Digest
    verdict: Literal["disjoint"]
    evidence_sha256: Digest


class Manifest(Record):
    schema_version: Literal["transfer-v1"]
    kartsim_commit: str
    engine: Literal["native"]
    init: Literal["random"]
    settings_sha256: Digest
    seeds: list[int]
    history_sha256: Digest
    lineage: list[Ancestor] = Field(min_length=1)
    inspected: list[Id] = Field(min_length=1)
    families: list[Family]
    reviews: list[Review]


def audit(data: object) -> dict[str, int]:
    m = Manifest.model_validate(data)
    if m.kartsim_commit != KARTSIM_COMMIT or m.seeds != [1, 2, 3]:
        raise ValueError("expected the installed KartSim pin and paired seeds [1, 2, 3]")

    # Parent-first order rules out dangling references and cycles, including self-links.
    known = {"random"}
    trained: set[str] = set()
    for node in m.lineage:
        if node.parent not in known or node.checkpoint in known:
            raise ValueError("missing/out-of-order parent or duplicate checkpoint")
        known.add(node.checkpoint)
        trained.update(node.tracks)
    exposed = trained.union(m.inspected)
    if not trained >= POOL or not exposed >= DEVELOPMENT:
        raise ValueError("incomplete historical training or inspection inventory")

    names: dict[str, Family] = {}
    routes: dict[str, str] = {}
    hashes: dict[str, str] = {}
    ids: set[str] = set()
    for group in m.families:
        if group.family.casefold() in ids:
            raise ValueError(f"duplicate family: {group.family}")
        ids.add(group.family.casefold())
        if group.split == "source" and group.layouts[0].track not in POOL - DEVELOPMENT:
            raise ValueError("source must be an eligible historical training layout")
        for layout in group.layouts:
            if layout.sha256 in hashes:
                raise ValueError("duplicate track hash: register identical layouts as aliases")
            hashes[layout.sha256] = group.family
            for label in (layout.track, *layout.aliases):
                key = label.casefold()
                if group.split != "development" and key.partition("_")[0] in RETIRED_THEMES:
                    raise ValueError(f"previously scouted theme: {label}")
                if key in names:
                    raise ValueError(f"duplicate track or alias: {label}")
                names[key] = group
                route = key.removesuffix("_rvs")
                if routes.setdefault(route, group.family) != group.family:
                    raise ValueError(f"reverse or alias crosses families: {label}")

    for label in sorted(exposed | POOL | DEVELOPMENT):
        group = names.get(label.casefold())
        if group is None:
            raise ValueError(f"missing historical track: {label}")
        if group.split in ("adaptation", "sealed") or (
            label in DEVELOPMENT and group.split != "development"
        ):
            raise ValueError(f"previous exposure conflicts with {group.split}: {label}")

    counts = Counter(g.split for g in m.families)
    if any(counts[split] != n for split, n in REQUIRED.items()):
        raise ValueError(f"expected {REQUIRED} distinct families; got {dict(counts)}")

    # One explicit, reviewed comparison per cross-family layout pair, not just exemplars.
    pending = {frozenset((a, b)) for a, b in combinations(hashes, 2) if hashes[a] != hashes[b]}
    for review in m.reviews:
        pair = frozenset((review.left, review.right))
        if pair not in pending:
            raise ValueError("duplicate, unknown or within-family review pair")
        pending.remove(pair)
    if pending:
        raise ValueError(f"missing route evidence for {len(pending)} cross-family pairs")
    return dict(counts)


def unique_keys(items: list[tuple[str, object]]) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def main(manifest: Path) -> int:
    """Check transfer-v1 JSON; a blocked split is for development only."""
    try:
        text = manifest.read_text(encoding="utf-8")
        counts = audit(json.loads(text, object_pairs_hook=unique_keys))
    except (OSError, ValueError) as exc:
        print(f"Blocked (development only): {exc}", file=sys.stderr)
        return 4
    print(json.dumps({"families": counts}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(tyro.cli(main))
