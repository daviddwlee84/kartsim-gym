"""Inventory pinned catalogue metadata, never geometry, outcomes or simulator state."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import tyro

from kartsim_gym._upstream import KARTSIM_COMMIT

if __package__:
    from .family_audit import DEVELOPMENT, POOL, RETIRED_THEMES
else:
    from family_audit import DEVELOPMENT, POOL, RETIRED_THEMES

CATALOG = "server-go/internal/data/economy/"
INDEX = "kart-train/webclone/probe2/___p3553_resources.json"


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pack_count(folder, entries):
    """Stat only; LFS pointers do not count as locally available packs."""
    seen = set()
    for entry in entries:
        name, size = entry["name"], entry["size"]
        if not name or name != Path(name).name or name in seen or size <= 0:
            raise ValueError("invalid or duplicate pack")
        seen.add(name)
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError("missing pack, pointer or size mismatch")
    if not seen:
        raise ValueError("empty resource index")
    return len(seen)


def difficulty(row):
    value = row.get("difficulty")
    if value is None:
        return "missing"
    if type(value) is not int or value < 0:
        raise ValueError("invalid difficulty")
    return str(value)


def balanced_folds(rows, family, k):
    """Greedy group stratification on catalogue codes, not on driving outcomes."""
    groups = defaultdict(list)
    for row in rows:
        groups[family(row["id"].casefold())].append(row)
    if k < 2 or k > len(groups):
        raise ValueError("folds must be between two and the number of development groups")

    def features(members):
        return Counter([difficulty(r) for r in members]) | Counter(
            size=len(members), reverse=sum(r["reverse"] for r in members)
        )

    totals = features(rows)
    batches = [sorted(g, key=lambda r: r["id"]) for g in groups.values()]
    batches.sort(key=lambda g: (min(totals[difficulty(r)] for r in g), -len(g), g[0]["id"]))
    result = [[] for _ in range(k)]
    loads = [Counter() for _ in range(k)]
    for batch in batches:
        counts = features(batch)

        # Increment in squared deviation, scaled by global supply of each feature.
        def cost(i, counts=counts):
            delta = sum(
                n * (2 * loads[i][label] + n) / totals[label] for label, n in counts.items()
            )
            return (bool(result[i]), delta, loads[i]["size"], i)

        slot = min(range(k), key=cost)
        loads[slot].update(counts)
        result[slot].extend(batch)
    return result


def inventory(directory, accepted, exposed=(), *, folds=0, include_development_ids=False):
    """Merge aliases and variants transitively; quarantine ambiguous history by theme."""
    names = {}
    parent = {}
    themes = set()
    labels = {}

    def group(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in directory:
        key = row["id"].casefold()
        theme = row["theme"].casefold()
        if not theme or not key or type(row["reverse"]) is not bool:
            raise ValueError("invalid directory metadata")
        themes.add(theme)
        parent[key] = key
        for name in (row["id"], *row["aliases"]):
            alias = name.casefold()
            if not alias or alias in names:
                raise ValueError("ambiguous canonical or alias ID")
            names[alias] = row
            # Group lexical variants, never certify geometry from their names.
            base = alias.removeprefix("facelift_").removesuffix("_rvs")
            match = re.match(r"(.+?_[a-z]\d+)(?:_|$)", base)
            stem = match[1] if match else base
            other = labels.setdefault(stem, key)
            parent[group(key)] = group(other)
    if (
        not names
        or len(accepted) != len(names)
        or {r["id"].casefold() for r in accepted} != names.keys()
    ):
        raise ValueError("catalogues disagree on accepted IDs")
    for row in accepted:
        if row["gameType"] != names[row["id"].casefold()]["gameType"]:
            raise ValueError("catalogues disagree on game type")

    retired = set(RETIRED_THEMES)
    for key in POOL | DEVELOPMENT | set(exposed):
        if key.casefold() not in names:
            raise ValueError("exposure not resolved by catalogue; review history")
        retired.add(names[key.casefold()]["theme"].casefold())
    # A theme mentioned in a regional ID can cross the primary theme boundary.
    # Propagate exclusions to the complete affected proxy and theme.
    links = {}
    for alias, row in names.items():
        linked = links.setdefault(group(row["id"].casefold()), set())
        linked.add(row["theme"].casefold())
        linked.update(themes.intersection(alias.split("_")))
    while True:
        previous = len(retired)
        for linked in links.values():
            if retired.intersection(linked):
                retired.update(linked)
        if len(retired) == previous:
            break

    def counts(rows):
        members = sorted((r["id"].casefold(), r["reverse"]) for r in rows)
        return {
            "accepted": sum(1 + len(r["aliases"]) for r in rows),
            "canonical": len(rows),
            "forward": sum(not rev for _, rev in members),
            "reverse": sum(rev for _, rev in members),
            "themes": len({r["theme"].casefold() for r in rows}),
            "family_proxies": len({group(key) for key, _ in members}),
            "membership_sha256": fingerprint(members),
            "difficulty": dict(Counter(difficulty(r) for r in rows)),
            "groups_per_difficulty": dict(
                Counter(
                    level for level, _ in {(difficulty(r), group(r["id"].casefold())) for r in rows}
                )
            ),
        }

    def partition(rows):
        return {
            "all": counts(rows),
            "development": counts([r for r in rows if r["theme"].casefold() in retired]),
            "reserved": counts([r for r in rows if r["theme"].casefold() not in retired]),
        }

    speed = [r for r in directory if r["gameType"] == "speed"]
    report = {
        "all_types": partition(directory),
        "speed": partition(speed),
        "exclusions_sha256": fingerprint(sorted(retired)),
    }

    if include_development_ids and not folds:
        raise ValueError("development assignments require folds")
    if folds:
        dev = [r for r in speed if r["theme"].casefold() in retired]
        parts = balanced_folds(dev, group, folds)
        report["development_folds"] = [counts(part) for part in parts]
        if include_development_ids:
            report["development_validation_ids"] = [sorted(r["id"] for r in part) for part in parts]
    return report


def register(
    upstream: Path,
    out: Path = Path("runs/coverage-registry/v2.json"),
    exposed: tuple[str, ...] = (),
    folds: int = 0,
    include_development_ids: bool = False,
):
    """Freeze aggregate metadata. Optional --folds K partitions development proxies only."""

    def git(*args):
        return subprocess.check_output(["git", "-C", str(upstream), *args])

    if git("rev-parse", "HEAD").decode().strip() != KARTSIM_COMMIT:
        raise ValueError("upstream is not at the installed pin")
    paths = [INDEX, CATALOG + "track-directory.json", CATALOG + "tracks.json"]
    raw = [git("show", f"HEAD:{path}") for path in paths]
    manifest, directory, accepted = map(json.loads, raw)
    report = {
        "schema": "coverage-registry-v2",
        "pin": KARTSIM_COMMIT,
        "metadata_sha256": {p: sha256(b).hexdigest() for p, b in zip(paths, raw, strict=True)},
        "packs_size_checked": pack_count(upstream / "mirror/p3553", manifest["files"]),
        "geometry_reviewed": False,
        "support_verified": False,
        "coverage_gate": "not_evaluated",
        **inventory(
            directory["tracks"],
            accepted["tracks"],
            exposed,
            folds=folds,
            include_development_ids=include_development_ids,
        ),
    }
    text = json.dumps(report, sort_keys=True, indent=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        handle.write(text + "\n")
    report.pop("development_validation_ids", None)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    tyro.cli(register)
