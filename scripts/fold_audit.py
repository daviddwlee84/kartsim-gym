"""Seal a development-only catalogue screen. Never open tracks or load policies."""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import tyro

from kartsim_gym._upstream import KARTSIM_COMMIT

if __package__:
    from . import novel_roads, road_updates, selection_audit, support_audit
else:
    import novel_roads
    import road_updates
    import selection_audit
    import support_audit

registry = support_audit.registry
FOLDS = 5


def exposure(path):
    """Read registration metadata only, not the geometry screen or its results."""
    plan = selection_audit.read(path, selection_audit.PLAN)
    prior = plan["prior"]
    visits = {key for key, _ in plan["layouts"]}
    scouts = set(novel_roads.road_scout.TRACKS + novel_roads.TRACKS)
    blocked = scouts.difference(prior)
    extra = set(road_updates.EXTRA)
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["reserved_sha256"] != support_audit.MEMBERSHIP
        or len(prior) != 21
        or len(visits) != 12
        or len(extra) != 11
        or not extra < visits
        or len(blocked) != 3
    ):
        raise ValueError("history mismatch")
    return {
        "train": prior[:16],
        "development": prior[16:],
        "first_visit": sorted(extra),
        "overlap": sorted(visits - extra),
        "blocked_scout": sorted(blocked),
    }


def development_groups(directory, accepted):
    """Ask the registry for exactly one bin per proxy, including transitive alias links."""
    speed = registry.inventory(directory, accepted)["speed"]
    reserve = speed["reserved"]
    if (
        reserve["canonical"] != support_audit.TOTAL
        or reserve["membership_sha256"] != support_audit.MEMBERSHIP
    ):
        raise ValueError("reserve changed")
    count = speed["development"]["family_proxies"]
    split = registry.inventory(directory, accepted, folds=count, include_development_ids=True)
    if any(part["family_proxies"] != 1 for part in split["development_folds"]):
        raise ValueError("registry no longer isolates proxies")
    return split["development_validation_ids"]


def admission(row, index):
    # Match support_audit: an alias can contradict, never replace, a canonical verdict.
    entry = index.get(row["id"].casefold())
    verdict = support_audit.admission(entry, row["reverse"])
    if verdict != "unconfirmed":
        for alias in row["aliases"]:
            other = index.get(alias.casefold())
            if other and (
                support_audit.admission(other, row["reverse"]) != verdict
                or other.get("laps") != entry.get("laps")
            ):
                return "unconfirmed"
    return verdict


def audit(directory, accepted, maps, history):
    groups = development_groups(directory, accepted)
    proxy = {key.casefold(): min(group) for group in groups for key in group}
    rows = sorted((r for r in directory if r["id"].casefold() in proxy), key=lambda r: r["id"])
    names = {n.casefold(): r["id"] for r in rows for n in (r["id"], *r["aliases"])}
    index = {m["track"].casefold(): m for m in maps}
    if not index or len(index) != len(maps):
        raise ValueError("empty or ambiguous admission catalogue")
    prior = {}
    for role, keys in history.items():
        for key in keys:
            canonical = names.get(key.casefold())
            if not canonical or canonical in prior:
                raise ValueError("unknown, reserved or duplicate exposure")
            prior[canonical] = role
    retired = {proxy[key.casefold()] for key in prior}
    train = {key for key, role in prior.items() if role == "train"}
    trained = {proxy[key.casefold()] for key in train}

    ledger = []
    eligible = []
    codes = defaultdict(Counter)
    for row in rows:
        key = row["id"]
        group = proxy[key.casefold()]
        code = registry.difficulty(row)
        support = admission(row, index)
        if group in retired:
            reason = prior.get(key, "relative")
        elif support != "catalog_trainable":
            reason = support
        else:
            reason = "eligible"
            eligible.append(row)
        codes[code][reason] += 1
        codes[code]["aliases"] += len(row["aliases"])
        ledger.append(
            {
                "id": key,
                "aliases": sorted(row["aliases"]),
                "proxy": group,
                "reverse": row["reverse"],
                "code": code,
                "admission": support,
                "reason": reason,
            }
        )

    parts = registry.balanced_folds(eligible, proxy.__getitem__, FOLDS)
    folds = [sorted(r["id"] for r in part) for part in parts]
    members = [key for fold in folds for key in fold]
    if sorted(members) != [r["id"] for r in eligible]:
        raise ValueError("changed denominator")
    seen = set()
    balance = []
    for part in parts:
        families = {proxy[r["id"].casefold()] for r in part}
        if not families or families & (seen | retired):
            raise ValueError("empty fold or proxy leakage")
        seen.update(families)
        balance.append(
            {
                "directions": len(part),
                "proxies": len(families),
                "reverse": sum(r["reverse"] for r in part),
                "codes": Counter(registry.difficulty(r) for r in part),
            }
        )
    admitted = [r for r in ledger if r["admission"] == "catalog_trainable"]
    summary = {
        "gate": "metadata_pass",
        "admitted_training_ids": sum(r["id"] in train for r in admitted),
        "admitted_in_training_proxies": sum(r["proxy"] in trained for r in admitted),
        "admitted_in_exposed_proxies": sum(r["proxy"] in retired for r in admitted),
        "development": len(rows),
        "aliases": len(names) - len(rows),
        "admission": Counter(r["admission"] for r in ledger),
        "disposition": Counter(r["reason"] for r in ledger),
        "by_code": codes,
        "balance": balance,
        "eligible_proxies": len(seen),
        "training_proxies": len(trained),
        "training_id_overlap": len(set(members) & train),
        "training_proxy_overlap": len(seen & trained),
        "exposed_proxy_overlap": len(seen & retired),
    }
    return {"summary": summary, "ledger": ledger, "folds": folds}


def prepare(upstream, registration):
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-lazy-fetch", "-C", str(upstream), *args], stderr=subprocess.DEVNULL
        )

    if git("rev-parse", "HEAD").decode().strip() != KARTSIM_COMMIT:
        raise ValueError("wrong pin")
    hashes = {}

    def table(path):
        raw = git("show", f"{KARTSIM_COMMIT}:{path}")
        hashes[path] = sha256(raw).hexdigest()
        return json.loads(raw, object_pairs_hook=support_audit.unique_keys)

    result = audit(
        table(registry.CATALOG + "track-directory.json")["tracks"],
        table(registry.CATALOG + "tracks.json")["tracks"],
        table(support_audit.MAPS),
        exposure(registration),
    )
    return {
        "schema": "development-folds-v1",
        "pin": KARTSIM_COMMIT,
        "metadata_sha256": hashes,
        "registration_sha256": selection_audit.PLAN,
        "reserved_sha256": support_audit.MEMBERSHIP,
        "geometry_reviewed": False,
        "runtime_verified": False,
        "protocol": {
            "start": "official, deterministic JS, stock 0, default assists, official laps",
            "seed": 999,
            "attempts_per_direction": 1,
            "primary": "minimum over folds of mean within-proxy finish fractions",
            "secondary": "pooled equal-proxy mean, worst proxy, direction rate by code and reverse",
            "missing": "absent strata NA; no replacements; unresolved or errored rows block scoring",
            "gate": "review geometry, runtime support and candidate lineage before driving",
            "comparison": "one frozen policy per arm across all folds; paired gains and losses",
        },
        **result,
    }


def seal(plan, out):
    raw = (json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with out.open("xb") as stream:
        stream.write(raw)
    return sha256(raw).hexdigest()


def main(
    upstream: Path,
    registration: Path = Path("runs/first-visits-b/plan.json"),
    out: Path = Path("runs/fold-audit.json"),
) -> int:
    """Write a new local plan. Print only aggregate development counts and its digest."""
    try:
        if (
            out.parent != Path("runs")
            or not out.name.startswith("fold-audit")
            or out.parent.is_symlink()
        ):
            raise ValueError("expected local runs/fold-audit output")
        plan = prepare(upstream, registration)
        digest = seal(plan, out)
    except (
        OSError,
        subprocess.CalledProcessError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ):
        print(json.dumps({"gate": "blocked"}))
        return 4
    print(json.dumps({"sha256": digest, **plan["summary"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(tyro.cli(main))
