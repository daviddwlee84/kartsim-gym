"""How much can an oracle gain by switching among already evaluated drivers?"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

from road_clusters import SUMMARY_SHA256, load_panel


def portfolios(rows):
    roads = sorted({row["track"] for row in rows})
    models = sorted({row["model"] for row in rows})
    covers = {
        model: {r["track"] for r in rows if r["model"] == model and r["outcome"] == "finished"}
        for model in models
    }
    groups = [
        {"models": group, "covered": sorted(set().union(*(covers[m] for m in group)))}
        for size in range(1, len(models) + 1)
        for group in combinations(models, size)
    ]
    return {"roads": roads, "groups": groups}


def frontier(data):
    result = []
    for size in sorted({len(g["models"]) for g in data["groups"]}):
        choices = [g for g in data["groups"] if len(g["models"]) == size]
        best = max(len(g["covered"]) for g in choices)
        result.append(
            {"size": size, "maximum": best, "ties": sum(len(g["covered"]) == best for g in choices)}
        )
    return result


def leave_one_out(data):
    folds = []
    for road in data["roads"]:
        for size in (1, 2, 3):
            choices = [g for g in data["groups"] if len(g["models"]) == size]
            counts = [len(set(g["covered"]) - {road}) for g in choices]
            high = max(counts)
            held = [road in g["covered"] for g, n in zip(choices, counts, strict=True) if n == high]
            folds.append(
                {
                    "road": road,
                    "size": size,
                    "train_max": high,
                    "ties": len(held),
                    "hits": sum(held),
                }
            )
    return folds


def analyze(study: Path, *, folds: bool):
    data = portfolios(load_panel(study))
    return {"source": SUMMARY_SHA256, "result": leave_one_out(data) if folds else frontier(data)}


def theme_proxy(rows):
    """Choose among children on other themes. Never use omitted outcomes to break ties."""
    roads = {r["track"] for r in rows}
    models = sorted({r["model"] for r in rows} - {"parent"})
    wins = {
        m: {r["track"] for r in rows if r["model"] == m and r["outcome"] == "finished"}
        for m in ["parent", *models]
    }
    results = []
    for theme in sorted({t.partition("_")[0] for t in roads}):
        held = {t for t in roads if t.partition("_")[0] == theme}
        fit = roads - held
        base = wins["parent"] & fit
        keys = {m: (len(base & wins[m]), len(wins[m] & fit)) for m in models}
        for rule, scores in [
            ("uniform", dict.fromkeys(models, 0)),
            ("count", {m: k[1] for m, k in keys.items()}),
            ("retain", keys),
        ]:
            selected = [m for m in models if scores[m] == max(scores.values())]
            results.append(
                {
                    "rule": rule,
                    "theme": theme,
                    "selected": selected,
                    "roads": len(held),
                    "hits": sum(len(held & wins[m]) for m in selected) / len(selected),
                }
            )
    return results
