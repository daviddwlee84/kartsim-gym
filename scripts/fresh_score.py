"""Score two independent scratch actors on the exposed, revised fold-drive panel."""

from __future__ import annotations

import io
import json
from pathlib import Path

import torch
import tyro
from direction_gap import PLAN, SERVER
from fold_drive import SCREEN, metrics
from novel_roads import drive, freeze
from road_diversity import BASE

from kartsim_gym import KARTSIM_COMMIT, evaluate, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

ARMS = {"parent": "single", "candidate": "eight"}
SOURCES = {"single": list(BASE[:1]), "eight": list(BASE)}
DECISIONS = 5_242_880


def panel(screened: Path, baseline: Path):
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (screened / "workspace").resolve(), source.node_bin)
    for path, digest in (
        (baseline / "plan.json", PLAN),
        (screened / "screen.json", SCREEN),
        (ws.client / "env-server.mjs", SERVER),
    ):
        if file_sha256(path) != digest:
            raise ValueError(f"changed fold input: {path}")
    previous = json.loads((baseline / "plan.json").read_text())
    screen = json.loads((screened / "screen.json").read_text())
    if file_sha256(screened / "plan.json") != screen["registration"]:
        raise ValueError("changed screen registration")
    registration = json.loads((screened / "plan.json").read_text())
    if (
        not (source.upstream.commit == previous["pin"] == registration["pin"] == KARTSIM_COMMIT)
        or previous["screen"] != SCREEN
        or previous["seed"] != evaluate.EVAL_SEED
    ):
        raise ValueError("pin, screen or seed mismatch")

    hashes = {t: file_sha256(ws.track_file(t)) for t in BASE}
    if (
        None in hashes.values()
        or len(set(hashes.values())) != 8
        or any(
            registration["history"].get(t) != h or screen["hashes"].get(t) != h
            for t, h in hashes.items()
        )
    ):
        raise ValueError("training track mismatch")
    groups = previous["groups"]
    # The revised plan merges the internal geometry conflict, retaining all directions.
    roads = [{**r, "status": "eligible"} for r in screen["roads"]]
    if (
        len(roads) != 59
        or len(groups) != 59
        or {r["track"] for r in roads} != groups.keys()
        or len({g["proxy"] for g in groups.values()}) != 51
        or groups.keys() & hashes.keys()
        or any(r["track_sha256"] in hashes.values() for r in roads)
    ):
        raise ValueError("changed split or training overlap")
    for road in roads:
        if file_sha256(ws.track_file(road["track"])) != road["track_sha256"]:
            raise ValueError(f"changed direction: {road['track']}")
    return ws, groups, roads, hashes


def audit(study: Path, hashes, schedule="original"):
    from fresh_driver import SCHEDULES

    if schedule not in SCHEDULES:
        raise ValueError("unexpected schedule")
    plan = json.loads((study / "plan.json").read_text())
    report = json.loads((study / "summary.json").read_text())
    expected = {
        "schema": "scratch-pair-v1",
        "pin": KARTSIM_COMMIT,
        "rounds": 128,
        "seeds": SCHEDULES[schedule],
        "sources": SOURCES,
        "hashes": hashes,
        "parent": None,
    }
    if plan != expected or report.keys() != SOURCES.keys():
        raise ValueError("wrong scratch plan or arms")
    for name, tracks in SOURCES.items():
        folder = study / name
        totals = json.loads((folder / "summary.json").read_text())
        actor = file_sha256(folder / "actor.pt")
        last = file_sha256(folder / "last.pt")
        if (
            not actor
            or not last
            or report[name] != {"actor_sha256": actor, "sha256": last, "decisions": DECISIONS}
            or totals["rounds"] != plan["rounds"]
            or totals["decisions"] != DECISIONS
            or totals["decisions_by_track"] != dict.fromkeys(tracks, DECISIONS // len(tracks))
        ):
            raise ValueError(f"invalid {name} checkpoint or training budget")
    if report["single"]["actor_sha256"] == report["eight"]["actor_sha256"]:
        raise ValueError("duplicate scratch actors")
    return report


def policy(path: Path | io.BytesIO, *, mirror: bool = False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = ppo.Policy()
    expected = model.state_dict()
    if (
        not isinstance(state, dict)
        or state.keys() != expected.keys()
        or any(
            not isinstance(v, torch.Tensor)
            or v.shape != expected[k].shape
            or v.dtype != expected[k].dtype
            or not torch.isfinite(v).all()
            for k, v in state.items()
        )
        or (state["obs_var"] < 0).any()
    ):
        raise ValueError(f"invalid flat PPO state: {path}")
    model.load_state_dict(state, strict=True)
    if mirror:
        from mirror_probe import symmetric

        return symmetric(model.eval())
    return model.eval().as_policy(True)


def run(
    study: Path,
    screened: Path,
    baseline: Path,
    out: Path,
    mirror: bool = False,
    schedule: str = "original",
):
    """Use the old split only; score both final actors anew, including a separate Home check."""
    torch.set_num_threads(1)
    ws, groups, roads, hashes = panel(screened, baseline)
    report = audit(study, hashes, schedule)
    policies = {key: policy(study / arm / "actor.pt", mirror=mirror) for key, arm in ARMS.items()}
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "schema": "fresh-score-v1",
            "mirror": mirror,
            "schedule": schedule,
            "pin": KARTSIM_COMMIT,
            "engine": "js",
            "seed": evaluate.EVAL_SEED,
            "kart": 0,
            "server": SERVER,
            "screen": SCREEN,
            "fold_plan": PLAN,
            "study_plan": file_sha256(study / "plan.json"),
            "arms": ARMS,
            "checkpoints": report,
            "primary": "minimum fold mean over proxy means",
            "diagnostic": BASE[0],
        },
    )
    rows = drive(ws, roads, policies, out)
    scores = metrics(rows, groups)
    home = {"track": BASE[0], "track_sha256": hashes[BASE[0]], "status": "eligible"}
    diagnostic = drive(ws, [home], policies, out)
    if (
        len(diagnostic) != 2
        or {r["model"] for r in diagnostic} != ARMS.keys()
        or any(r["track"] != BASE[0] or r["status"] != "evaluated" for r in diagnostic)
    ):
        raise ValueError("incomplete Home diagnostic")
    delta = {
        k: scores["candidate"][k] - scores["parent"][k] for k in ("primary", "pooled", "finishes")
    }
    summary = {
        "plan_sha256": digest,
        "rows_sha256": freeze(out / "rows.json", rows),
        "metrics": scores,
        "delta": delta,
        "home": diagnostic,
    }
    freeze(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    tyro.cli(run)
