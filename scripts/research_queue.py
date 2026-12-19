"""Rank a research DAG, keep evidence separate from proposals, run reviewed offline probes."""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "backlog/research.toml"
RUNNERS = ("portfolio", "leaveout", "theme-proxy")
CLAIMS = ROOT / "runs/research-claims"


def dependencies(item):
    return [*item.get("after", []), *item.get("requires", [])]


def rank(data, completed=()):
    ideas = data["ideas"]
    graph = {k: dependencies(v) for k, v in ideas.items()}
    for key, item in ideas.items():
        if set(item) - {
            "title",
            "gate",
            "lane",
            "impact",
            "feasibility",
            "learning",
            "cost",
            "after",
            "requires",
        }:
            raise ValueError(f"unknown fields: {key}")
        if not re.fullmatch("[a-z][a-z0-9-]*", key) or set(graph[key]) - ideas.keys():
            raise ValueError(f"unknown dependency or invalid id: {key}")
        if (
            item["lane"] not in ("offline", "local", "colab", "review")
            or not item["title"].strip()
            or not item["gate"].strip()
        ):
            raise ValueError(f"missing execution contract: {key}")
        if any(
            type(item[x]) is not int or not 1 <= item[x] <= 5
            for x in ("impact", "feasibility", "learning", "cost")
        ):
            raise ValueError(f"ratings must be integers from 1 to 5: {key}")
    tuple(TopologicalSorter(graph).static_order())
    verdicts = {}
    shifts = dict.fromkeys(ideas, 0)
    for event in data.get("evidence", []):
        if set(event) - {"id", "page", "result", "finding", "adjust"}:
            raise ValueError("unknown evidence field")
        key = event["id"]
        if (
            key not in ideas
            or key in verdicts
            or event["result"] not in ("pass", "mixed", "negative")
            or not event["finding"].strip()
        ):
            raise ValueError(f"invalid evidence: {key}")
        if any(d not in verdicts for d in graph[key]) or any(
            verdicts[d] != "pass" for d in ideas[key].get("requires", [])
        ):
            raise ValueError(f"premature evidence: {key}")
        if (
            not re.fullmatch("[a-z0-9-]+", event["page"])
            or not (ROOT / "docs/research" / f"{event['page']}.md").is_file()
        ):
            raise ValueError(f"missing evidence page: {key}")
        verdicts[key] = event["result"]
        for target, change in event.get("adjust", {}).items():
            if (
                target not in ideas
                or target in verdicts
                or type(change) is not int
                or not -3 <= change <= 3
            ):
                raise ValueError(f"invalid adjustment: {target}")
            shifts[target] += change
    rows = []
    for key, item in ideas.items():
        if key in verdicts or key in completed:
            continue
        missing = [d for d in item.get("after", []) if d not in verdicts and d not in completed]
        gates = [d for d in item.get("requires", []) if verdicts.get(d) != "pass"]
        score = (item["impact"] * item["feasibility"] + item["learning"]) / item["cost"] + shifts[
            key
        ]
        state = "blocked" if missing or gates else "review" if item["lane"] == "review" else "ready"
        rows.append(
            dict(
                id=key,
                score=round(score, 2),
                adjust=shifts[key],
                state=state,
                waiting=missing + [f"{d}:pass" for d in gates],
                **item,
            )
        )
    return sorted(
        rows,
        key=lambda r: ({"ready": 0, "review": 1, "blocked": 2}[r["state"]], -r["score"], r["id"]),
    )


def claim(rows, key, owner, *, release=False):
    if not re.fullmatch("[a-z][a-z0-9-]*", key) or not re.fullmatch("[a-z0-9-]{1,64}", owner):
        raise ValueError("invalid claim or owner")
    path = CLAIMS / key
    if release:
        if path.read_text() != owner:
            raise ValueError("owner mismatch")
        path.unlink()
        return
    if not any(r["id"] == key and r["state"] == "ready" for r in rows):
        raise ValueError("only ready items can be claimed")
    CLAIMS.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(owner)


def live(rows):
    return [{**row, "state": "claimed"} if (CLAIMS / row["id"]).exists() else row for row in rows]


def run_ready(data, study, out, *, replay=False):
    from road_portfolio import SUMMARY_SHA256, analyze, load_panel, theme_proxy

    rank(data)
    out.mkdir(parents=True, exist_ok=False)
    completed = []
    if replay:
        # Recompute artifacts without erasing evidence needed by later reviews.
        for key in RUNNERS:
            if not any(e["id"] == key for e in data.get("evidence", [])):
                raise ValueError("replay requires reviewed probes")
    while True:
        rows = live(rank(data, completed))
        ready = [
            r["id"]
            for r in rows
            if r["id"] in RUNNERS and r["lane"] == "offline" and r["state"] == "ready"
        ]
        if replay:
            ready = [k for k in RUNNERS if k not in completed]
        if not ready:
            return completed
        key = ready[0]
        if not replay:
            claim(rows, key, "offline-runner")
        try:
            report = (
                {"source": SUMMARY_SHA256, "result": theme_proxy(load_panel(study))}
                if key == "theme-proxy"
                else analyze(study, folds=key == "leaveout")
            )
            with (out / f"{key}.json").open("x") as f:
                json.dump(report, f, allow_nan=False, indent=2)
        finally:
            if not replay:
                claim(rows, key, "offline-runner", release=True)
        completed.append(key)
        print(f"{key}: computed, not yet reviewed")


def render(data):
    rows = rank(data)
    todo = [
        "# TODO",
        "",
        "Generated by `just research-queue --write`. Edit [the ledger](backlog/research.toml), not this file. See [decision rules](docs/research/research-loop.md).",
    ]
    page = [
        "## Research queue",
        "",
        "Scores are planning estimates, **not** expected finish rates. Dependencies take precedence. See [decision rules](research-loop.md).",
        "",
        "| ID | State | Score (adjustment) | Lane | Hypothesis or task | Advance only if |",
        "|---|---|---:|---|---|---|",
    ]
    lanes = {"P1": [], "P2": [], "P3": [], "P?": []}
    for r in rows:
        key = r["id"]
        state = ", ".join(r["waiting"]) or r["state"]
        if r["waiting"]:
            state = "needs " + state
        lane = (
            "P?"
            if r["state"] != "ready"
            else "P1"
            if r["score"] >= 8
            else "P2"
            if r["score"] >= 4
            else "P3"
        )
        effort = ("S", "S", "M", "L", "XL")[r["cost"] - 1]
        tag = ("?/" if lane == "P?" else "") + effort
        lanes[lane].append(
            f"- [ ] **[{tag}] {key}: {r['title']}** — {state}; {r['lane']}; score {r['score']}. {r['gate']}"
        )
        page.append(
            f"| `{key}` | {state} | {r['score']} ({r['adjust']:+d}) | {r['lane']} | {r['title']} | {r['gate']} |"
        )
    for name, lines in lanes.items():
        todo.extend(["", f"## {name}", "", *lines])
    todo.extend(
        [
            "",
            "## Done",
            "",
            "See [reviewed evidence](docs/research/research-queue.md#reviewed-evidence) for results, including negatives.",
        ]
    )
    page.extend(["", "## Reviewed evidence", ""])
    for e in reversed(data.get("evidence", [])):
        changes = ", ".join(f"{k} {v:+d}" for k, v in e.get("adjust", {}).items())
        page.append(
            f"- [{e['id']}]({e['page']}.md) ({e['result']}): {e['finding']}"
            + (f" Priority: {changes}." if changes else "")
        )
    return {
        ROOT / "TODO.md": "\n".join(todo) + "\n",
        ROOT / "docs/research/research-queue.md": "# Research priorities\n\n"
        + "\n".join(page)
        + "\n",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for name in ("write", "check", "json", "run-ready", "replay"):
        mode.add_argument("--" + name, action="store_true")
    mode.add_argument("--claim")
    mode.add_argument("--release")
    parser.add_argument("--owner")
    parser.add_argument("--study", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = tomllib.loads(LEDGER.read_text())
    rows = live(rank(data))
    if args.claim or args.release:
        if not args.owner:
            parser.error("provide an --owner token")
        claim(rows, args.claim or args.release, args.owner, release=bool(args.release))
    elif args.run_ready or args.replay:
        if not args.study or not args.out:
            parser.error("provide --study and a fresh --out")
        if not run_ready(data, args.study, args.out, replay=args.replay):
            print("No reviewed offline runner is ready.")
    elif args.write or args.check:
        for path, text in render(data).items():
            if args.write:
                path.write_text(text)
            elif path.read_text() != text:
                raise SystemExit(f"stale {path.name}; run just research-queue --write")
    elif args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(r["state"], r["score"], r["lane"], r["id"], r["title"], *r["waiting"])


if __name__ == "__main__":
    main()
