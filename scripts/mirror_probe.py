"""Frozen local-frame reflection at inference; no route-specific controller choices."""

from __future__ import annotations

import json
import time
from pathlib import Path

import tyro
from fold_drive import SCREEN, metrics
from fold_screen import CANDIDATE, PARENT
from novel_roads import drive, freeze

from kartsim_gym import KARTSIM_COMMIT, actions, runtime
from kartsim_gym import observation as ob
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

PLAN = "b418d6f3e6ef75bc75f7bbf0c259281e2cd97fb9c9a4c730eb6b5c62bf1de311"
ROWS = "b29562d34f76bf227024a94a3e75c033e3e3a2cb2c5aa15fcd84d3af4b2eb721"
ODD = [
    ob.index(k)
    for k in (
        "lateral_speed",
        "yaw_rate",
        "roll",
        "steering",
        "drift_direction",
        "slip_angle",
        "prev_steer",
    )
] + [ob.index(k) for k in ob.GATES if k.endswith("_right")]
RAYS = [ob.index(k) for k in ob.RAYS]
PERM = [0, 2, 1, 3, *range(4, sum(actions.HEADS))]


def reflect(obs):
    result = obs.copy()
    result[..., ODD] *= -1
    n = len(ob.RAY_DEGREES)
    result[..., RAYS] = obs[..., RAYS[:n][::-1] + RAYS[n:][::-1]]
    return result


def symmetric(model):
    import torch

    @torch.no_grad()
    def policy(obs):
        def logits(raw):
            return model.actor(model.norm(torch.as_tensor(raw, dtype=torch.float32)))

        avg = 0.5 * (logits(obs) + logits(reflect(obs))[:, PERM])
        return torch.stack([h.argmax(-1) for h in avg.split(actions.HEADS, dim=-1)], dim=-1).numpy()

    return policy


def run(
    init: Path,
    baseline: Path,
    screened: Path,
    out: Path,
    candidate: Path | None = None,
    prior: Path | None = None,
    recovery: Path | None = None,
):
    import torch

    from kartsim_gym.baselines import ppo

    for path, digest in [
        (init, PARENT),
        (baseline / "rows.json", ROWS),
        (baseline / "plan.json", PLAN),
        (screened / "screen.json", SCREEN),
    ]:
        if file_sha256(path) != digest:
            raise ValueError("changed parent or panel")
    if candidate is not None and file_sha256(candidate) != CANDIDATE:
        raise ValueError("wrong continuation")
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    if source.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong simulator")
    ws = Workspace(source.upstream, (screened / "workspace").resolve(), source.node_bin)
    if recovery is not None:
        from donor_recovery import TRACK, paired

        if (
            candidate
            or prior
            or file_sha256(recovery / "summary.json")
            != "35009241d7ad09c1637d246622367c908882d24c4d83367f4150a98dc0cd86a4"
        ):
            raise ValueError("expected mirrored parent on prior panel")
        rows = json.loads((recovery / "summary.json").read_text())["rows"]
        (reference,) = [r for r in rows if r["track"] == TRACK]
        if (
            file_sha256(ws.track_file(TRACK))
            != json.loads((screened / "screen.json").read_text())["hashes"][TRACK]
        ):
            raise ValueError("unexpected track hash")
        torch.set_num_threads(1)
        return paired(
            ws,
            out,
            symmetric(ppo.load(init)[0].eval()),
            reference,
            PARENT,
            PARENT,
            time.monotonic(),
            "mirror parent",
        )
    groups = json.loads((baseline / "plan.json").read_text())["groups"]
    roads = [
        {**r, "status": "eligible"}
        for r in json.loads((screened / "screen.json").read_text())["roads"]
    ]
    parent = [r for r in json.loads((baseline / "rows.json").read_text()) if r["model"] == "parent"]
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "parent": PARENT,
            "reference": ROWS,
            "candidate": file_sha256(candidate) if candidate else None,
            "prior": bool(prior),
            "split": PLAN,
            "method": "equal logit reflection",
            "odd": ODD,
            "gate": "more finishes and no weakest-fold decline",
        },
    )
    torch.set_num_threads(1)
    policy = ppo.load(init)[0].eval()
    if candidate is not None:
        policy.load_state_dict(torch.load(candidate, weights_only=True, map_location="cpu"))
        parent = [
            {**r, "model": "parent"}
            for r in json.loads((baseline / "rows.json").read_text())
            if r["model"] == "candidate"
        ]
    if prior is not None:
        from road_diversity import ADDED, BASE, DEV
        from road_updates import EXTRA

        tracks = (*DEV, *EXTRA, BASE[0], *ADDED)
        if (
            file_sha256(prior / "summary.json")
            != "1478d98a37c6da2b5632293b6e3b57bd70c73070df696ed396340f264871a133"
        ):
            raise ValueError("changed prior scores")
        lookup = "control-101" if candidate else "parent"
        parent = [
            r
            for r in json.loads((prior / "summary.json").read_text())["rows"]
            if r["model"] == lookup
        ]
        if set(tracks) != {r["track"] for r in parent}:
            raise ValueError("wrong old panel")
        roads = [
            {
                "track": t,
                "status": "eligible",
                "track_sha256": json.loads((screened / "screen.json").read_text())["hashes"][t],
            }
            for t in tracks
        ]
    rows = drive(ws, roads, {"candidate": symmetric(policy)}, out)
    if prior is None:
        report = metrics([*parent, *rows], groups)
    else:
        if any(r["status"] != "evaluated" for r in rows):
            raise ValueError("incomplete prior panel")
        from road_updates import delta

        base = {r["track"]: r for r in parent}
        table = {r["track"]: r for r in rows}
        report = {
            "dev": delta(base, table, DEV + EXTRA),
            "added": delta(base, table, ADDED),
            "home": table[BASE[0]]["seconds"],
        }

    freeze(out / "summary.json", {"rows": rows, "metrics": report})
    print(report)


if __name__ == "__main__":
    tyro.cli(run)
