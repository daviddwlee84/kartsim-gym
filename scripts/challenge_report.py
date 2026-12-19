"""Audit R17 against the exact ordinary-training R15 starts and closing setups."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import tyro
from novel_roads import freeze
from pace_score import RIVALS, SEEDS, summarize
from pass_forks import MODES, totals

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

REFERENCE = {
    "score": {
        "plan.json": "3a15cd4a301189c61c5b3830a7b995a884e78be248a6e51701160805e3c24afc",
        "summary.json": "7b8ccea560339851a21a2d203d6c4ca971673feea05639041b9cefb2551b65b1",
    },
    "forks": {
        "plan.json": "30a5bf29840e95abd78408e106252f0e901988f25f1b4a489e199612bcf45e22",
        "forks.json": "00afa852b636bcabdff861105f5f2517920a124fc57d9456b8ce4f6c8f7da208",
    },
}


def read(folder, name):
    return json.loads((folder / name).read_text())


def keys(report):
    cases = [(r["seed"], r["rival"], r["slot"], r["start"]) for r in report["rows"]]
    expected = {
        (s, setup["rival"], setup["slot"], start)
        for s, setup in product(SEEDS, report["setups"])
        for start in setup["included"]
    }
    if (
        len(cases) != len(expected)
        or set(cases) != expected
        or any(set(r["arms"]) != set(MODES) for r in report["rows"])
    ):
        raise ValueError("missing or duplicate matched branch")
    return expected


def compare(old, new, old_forks, new_forks):
    if old_forks["setups"] != new_forks["setups"] or keys(old_forks) != keys(new_forks):
        raise ValueError("different closing setups")
    results = {}
    for rival in RIVALS:
        cells = {}
        for arm, races, forks in [("ordinary", old, old_forks), ("challenge", new, new_forks)]:
            full = summarize([r for r in races if r["rival"] == rival], rivals=(rival,))
            local = totals([r for r in forks["rows"] if r["rival"] == rival])
            cells[arm] = {"full": full["visible"], "forks": local}
        a, b = cells["ordinary"], cells["challenge"]
        cells["improved"] = b["forks"]["visible"]["clean"] > a["forks"]["visible"]["clean"] and all(
            b["full"][k] <= a["full"][k] for k in ("contacts", "driver_dnf", "rival_dnf")
        )
        cells["peer_advantage"] = b["forks"]["better"]
        results[rival] = cells
    return {
        "promotion": all(v["improved"] for v in results.values()),
        "peer_advantage": all(v["peer_advantage"] for v in results.values()),
        "rivals": results,
    }


def run(
    score: Path,
    forks: Path,
    out: Path,
    reference: Path = Path("runs/r15-pace-score"),
    reference_forks: Path = Path("runs/r15-pace-forks"),
):
    for name, folder in [("score", reference), ("forks", reference_forks)]:
        if any(file_sha256(folder / f) != h for f, h in REFERENCE[name].items()):
            raise ValueError("unexpected ordinary-training controls")
    new_plan = read(score, "plan.json")
    for folder, old, branch in [(score, reference, False), (forks, reference_forks, True)]:
        plan = read(folder, "plan.json")
        previous = read(old, "plan.json")
        if (
            not plan["challenge"]
            or plan["forks"] != branch
            or plan["pin"] != KARTSIM_COMMIT
            or plan["adapters"] != new_plan["adapters"]
            or any(
                plan[k] != previous[k] for k in ("actors", "rivals", "seed", "max_windows_per_grid")
            )
        ):
            raise ValueError("changed participant or setup protocol")
    ordinary = read(reference, "summary.json")["rows"]
    challenge = read(score, "summary.json")["rows"]
    old_forks = read(reference_forks, "forks.json")
    new_forks = read(forks, "forks.json")
    result = compare(ordinary, challenge, old_forks, new_forks)
    result.update(
        ordinary=summarize(ordinary),
        challenge=summarize(challenge),
        branches=totals(new_forks["rows"]),
    )
    out.mkdir(parents=True, exist_ok=False)
    freeze(out / "summary.json", result)
    print(result["promotion"], result["peer_advantage"], result["branches"])


if __name__ == "__main__":
    tyro.cli(run)
