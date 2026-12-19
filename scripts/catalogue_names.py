"""Local, read-only name lookup. Do not publish the upstream catalogues."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from kartsim_gym.names import LOCALES, Catalogue
from kartsim_gym.settings import Settings


def workspace_checkout():
    """Prefer an explicit environment setting, then a local superproject checkout."""
    configured = Settings().kartsim_root
    if configured is not None:
        return configured
    for directory in Path(__file__).resolve().parents:
        candidate = directory / "third_party" / "KartSim"
        if (directory / ".gitmodules").is_file() and (candidate / ".git").exists():
            return candidate
    return None


def references(value):
    """Read only track/kart fields and keyed PPO splits, not arbitrary player text."""
    if isinstance(value, dict):
        for key, data in value.items():
            if key in ("track", "home_track") and isinstance(data, str):
                yield "track", data
            elif key in ("kart", "kart_id") and type(data) is int:
                yield "kart", str(data)
            elif key in ("decisions_by_track", "track_sha256") and isinstance(data, dict):
                yield from (("track", name) for name in data)
            elif key in ("worker_tracks", "training_tracks", "extra_tracks") and isinstance(
                data, list
            ):
                for item in data:
                    if isinstance(item, str):
                        yield "track", item
                    else:
                        yield from references(item)
            elif (
                isinstance(data, dict)
                and {"outcome", "progress_m", "decisions", "seconds"} <= data.keys()
                and isinstance(key, str)
                and "_" in key
                and any(c.isdigit() for c in key)
            ):
                yield "track", key
            elif isinstance(data, (dict, list)):
                yield from references(data)
    elif isinstance(value, list):
        for row in value:
            if isinstance(row, (dict, list)):
                yield from references(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", help="track IDs or numeric KartSim kart IDs")
    parser.add_argument("--upstream", type=Path, help="full checkout at the pinned revision")
    parser.add_argument(
        "--search", help="substring in any display name, ID, alias or internal model"
    )
    parser.add_argument(
        "--tw-kart", type=int, help="original Taiwan kart ID (documented imports only)"
    )
    parser.add_argument("--report", type=Path, help="print a name key for a local JSON report")
    parser.add_argument(
        "--json",
        action="store_true",
        help="print structured matches, including aliases and Taiwan source IDs",
    )
    parser.add_argument("--stats", action="store_true", help="show only aggregate label coverage")
    args = parser.parse_args()
    if not (args.ids or args.search or args.report or args.tw_kart is not None or args.stats):
        parser.error("supply an ID, --search, --tw-kart or --report")
    try:
        catalog = Catalogue.load(args.upstream or workspace_checkout())
        if args.stats:
            if args.ids or args.search or args.report or args.tw_kart is not None:
                parser.error("--stats does not accept lookup filters")
            stats = {}
            for kind in ("track", "kart"):
                entries = [e for e in catalog.entries if e.kind == kind]
                stats[kind] = {
                    "canonical": len(entries),
                    "aliases": sum(len(e.aliases) for e in entries),
                    "without_labels": sum(not e.labels for e in entries),
                    "labels": {loc: sum(loc in e.labels for e in entries) for loc in LOCALES},
                }
            print(json.dumps(stats, indent=2))
            return 0
        ids = [("kart" if key.isdecimal() else "track", key) for key in args.ids]
        if args.report:
            ids.extend(references(json.loads(args.report.read_text("utf-8-sig"))))
        if args.tw_kart is not None:
            matches = catalog.taiwan_karts(args.tw_kart)
            if not matches:
                raise ValueError("no explicit Taiwan import for this source ID")
            ids.extend((e.kind, e.id) for e in matches)
        rows = []
        for kind, key in dict.fromkeys(ids):
            entry = catalog.lookup(kind, key)
            rows.append(
                {"query": key, **asdict(entry)}
                if entry
                else {"query": key, "kind": kind, "id": key, "labels": {}, "unknown": True}
            )
        if args.search:
            rows.extend({"query": args.search, **asdict(r)} for r in catalog.search(args.search))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print("Kind | ID | Taiwan | Chinese | Korean | English | Notes")
        for row in rows:
            notes = []
            if row.get("unknown"):
                notes.append("unknown ID")
            if row["id"].casefold() != row["query"].casefold() and row["query"] != args.search:
                notes.append("alias: " + row["query"])
            for field, label in [
                ("internal", "model"),
                ("tw_source_id", "TW source"),
                ("cn_variant_of", "variant of CN"),
            ]:
                if row.get(field) is not None:
                    notes.append(f"{label}: {row[field]}")
            print(
                " | ".join(
                    [
                        row["kind"],
                        row["id"],
                        *(row["labels"].get(loc, "—") for loc in LOCALES),
                        "; ".join(notes),
                    ]
                )
            )
    return 0 if rows and not any(r.get("unknown") for r in rows) else 4


if __name__ == "__main__":
    raise SystemExit(main())
