"""Verify frozen warning summaries and compare retrospective windows with first alerts."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

import tyro
from fall_warning import REFERENCES, WINDOWS
from novel_roads import freeze

from kartsim_gym.manifest import file_sha256

REPORTS = {
    151: "1e27c18ae59c91d0f799304369ab8328c5627f6a834e2f2b706716631def8fd6",
    152: "7b6d1e5acd02dd114ef35142a497007d3d43feb8ce8b7d1e3504c94f167ce104",
    153: "14e97f88e5c558d9f0d1d941d05bc422179f326c29a4951b693d9eeaba37014f",
}


def counts(rows):
    lead = [r["steps"] - r["first"] for r in rows if r["first"] is not None]
    return {
        "n": len(rows),
        "any": len(lead),
        "first_over_96": sum(i > 96 for i in lead),
        "median_first_lead": median(lead) if lead else None,
        "warnings": sum(r["warned"] for r in rows),
        "decisions": sum(r["steps"] for r in rows),
        **{
            name: [
                sum(r["windows"][name] is True for r in rows),
                sum(r["windows"][name] is not None for r in rows),
            ]
            for name in WINDOWS
        },
    }


def contrast(rows):
    fell = counts([r for r in rows if r["outcome"] == "fell"])
    other = counts([r for r in rows if r["outcome"] != "fell"])
    a, b = fell["early"]
    c, d = other["early"]
    passed = b == fell["n"] and d == other["n"] and b > 0 and d > 0 and a * d > c * b
    return {"fell": fell, "other": other, "pass": passed}


def run(studies: tuple[Path, Path, Path], out: Path):
    panels = {}
    for folder in studies:
        path = folder / "summary.json"
        data = json.loads(path.read_text())
        seed = data["seed"]
        if seed not in REPORTS or seed in panels or file_sha256(path) != REPORTS[seed]:
            raise ValueError("missing, duplicate or modified warning panel")
        plan = json.loads((folder / "plan.json").read_text())
        if (
            plan["seed"] != seed
            or plan["source"] != REFERENCES[seed]
            or plan["windows"] != {k: list(v) for k, v in WINDOWS.items()}
        ):
            raise ValueError("wrong reference or windows")
        panels[seed] = data["rows"]
    if panels.keys() != REPORTS.keys():
        raise ValueError("incomplete coverage")
    rows = [r for batch in panels.values() for r in batch]
    seeds = {k: contrast(v) for k, v in panels.items()}
    result = {
        "pass": all(v["pass"] for v in seeds.values()),
        "per_seed": seeds,
        "pooled": contrast(rows),
        "finished": counts([r for r in rows if r["outcome"] == "finished"]),
        "by_road": {
            t: contrast([r for r in rows if r["track"] == t])
            for t in sorted({r["track"] for r in rows})
        },
    }
    out.mkdir(parents=True, exist_ok=False)
    freeze(out / "summary.json", result)
    print(result["pass"], result["pooled"], result["finished"])


if __name__ == "__main__":
    tyro.cli(run)
