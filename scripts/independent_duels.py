"""Replay the R12 contact intervention against two scratch lineages, without training."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import torch
import tyro
from contact_duels import SEEDS
from matched_duels import actor_equal
from pack_eval import play
from pack_ppo import PackPolicy
from racecraft_probe import ObservedRace, measure
from road_diversity import BASE

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

TRACK = "village_R01"
RIVALS = {"single": 141, "eight": 142}
DECISIONS = 5_242_880
COSTS = {"own": 0.0, "contact": 0.05}
ARMS = tuple(product(COSTS, ("visible", "masked")))
PARENT = "222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786"
TRAINER = "6641c1ffc1b88f8cf5bf00464070b5c2cbea64690519f6db9ca4d0239b69f360"
# Freeze the six original visible finals, not just whichever file a local summary names.
FINALS = {
    (121, "own"): "d175506a6d2ebd11c4ccfc4455dc7408cbd5b8400ec713d9d944181e3210245f",
    (121, "contact"): "da7b55cf7afafee448cae12377b5b6a43d53c349895e38306c7fb9c4b161a6d3",
    (122, "own"): "4215702e88fc1243a595a5f5088bc50db952c440b32d972fcfb2ec45496e3e2b",
    (122, "contact"): "0cbd516a45b5295184eec7e88663bb988f377126a6aea224c5341ea38f40de2d",
    (123, "own"): "2d4cd5b10932073abe18758d19013d3a819fc8e56596e8fb64c30a6c416042c9",
    (123, "contact"): "f9d7d1c32891f31d414753e6fb67f3982cf53e171312495e292d79e3d50367ae",
}


def check_fields(record, expected, label):
    for key, value in expected.items():
        if key not in record or record[key] != value:
            raise ValueError(f"{label}: unexpected {key}")


def checked(path, digest):
    if not digest or file_sha256(path) != digest:
        raise ValueError(f"checkpoint digest mismatch: {path}")
    return path


def policy(state):
    model = ppo.Policy()
    expected = model.state_dict()
    if (
        not isinstance(state, dict)
        or state.keys() != expected.keys()
        or any(
            not isinstance(t, torch.Tensor)
            or t.shape != expected[k].shape
            or t.dtype != expected[k].dtype
            or not torch.isfinite(t).all()
            for k, t in state.items()
        )
        or (state["obs_var"] < 0).any()
    ):
        raise ValueError("invalid PPO policy tensors")
    model.load_state_dict(state, strict=True)
    return model.eval()


def scratch(study, ws, base, excluded):
    plan = json.loads((study / "plan.json").read_text())
    summary = json.loads((study / "summary.json").read_text())
    hashes = {track: file_sha256(ws.track_file(track)) for track in BASE}
    if (
        ws.upstream.commit != KARTSIM_COMMIT
        or None in hashes.values()
        or len(set(hashes.values())) != 8
    ):
        raise ValueError("workspace pin or training tracks changed")
    sources = {"single": [TRACK], "eight": list(BASE)}
    expected = {
        "schema": "scratch-pair-v1",
        "pin": KARTSIM_COMMIT,
        "rounds": 128,
        "seeds": RIVALS,
        "sources": sources,
        "hashes": hashes,
        "parent": None,
    }
    if plan != expected or summary.keys() != RIVALS.keys():
        raise ValueError("expected the complete parent-free scratch pair")
    seen = set(excluded)
    rivals = {}
    for name, tracks in sources.items():
        folder = study / name
        totals = json.loads((folder / "summary.json").read_text())
        check_fields(
            totals,
            {
                "track": TRACK,
                "rounds": 128,
                "decisions": DECISIONS,
                "decisions_by_track": dict.fromkeys(tracks, DECISIONS // len(tracks)),
            },
            name,
        )
        manifest = folder / "manifest.json"
        if manifest.exists():
            record = json.loads(manifest.read_text())
            args = record["command"]["args"]
            check_fields(args, {"init": None, "seed": RIVALS[name]}, name)
            if record.get("init_sha256") is not None:
                raise ValueError("scratch rival has a parent")
        meta = summary[name]
        check_fields(meta, {"decisions": DECISIONS}, name)
        if set(meta) != {"actor_sha256", "sha256", "decisions"}:
            raise ValueError("unexpected scratch export metadata")
        lineage = ("init", "init_sha256", "parent", "parent_sha256")
        if any(totals.get(k) is not None for k in lineage):
            raise ValueError("scratch rival has a parent")
        # Never deserialize a full scratch checkpoint (optimizer and NumPy state).
        for filename, key in (("last.pt", "sha256"), ("actor.pt", "actor_sha256")):
            checked(folder / filename, meta[key])
            if meta[key] in seen:
                raise ValueError("reused checkpoint in scratch panel")
            seen.add(meta[key])
        model = policy(torch.load(folder / "actor.pt", map_location="cpu", weights_only=True))
        if any(actor_equal(model, other) for other in (base, *rivals.values())):
            raise ValueError("reused actor in scratch panel")
        rivals[name] = model
    return rivals, {"plan": plan, "finals": summary}


def adapter(root, seed, reward, base):
    folder = root / f"{seed}-visible"
    plan = json.loads((root / "plan.json").read_text())
    meta = json.loads((folder / "summary.json").read_text())
    shared = {
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "rounds": 128,
        "rollout": 128,
        "contact_cost": COSTS[reward],
        "relative": False,
    }
    check_fields(
        plan,
        {**shared, "schema": "matched-duels-v1", "seeds": [seed], "evaluation_seed": 999},
        root,
    )
    check_fields(plan["sources"], {"parent": PARENT, "trainer": TRAINER}, root)
    digest = FINALS[seed, reward]
    settings = {
        **shared,
        "schema": "pack-ppo-v1",
        "seed": seed,
        "racers": 2,
        "blind": False,
        "parent_sha256": PARENT,
        "opponents_sha256": [TRAINER],
        "epochs": 4,
    }
    check_fields(
        meta,
        {**settings, "last_sha256": digest, "active_decisions": 16384, "updates": 512},
        folder,
    )
    path = checked(folder / "last.pt", digest)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    check_fields(saved, settings, path)
    if list(saved["peer_shape"]) != meta["peer_shape"] or meta["peer_shape"] != [7, 8]:
        raise ValueError("incompatible peer shape")
    state = saved["model"]
    if any(not torch.equal(t, state[f"base.{k}"]) for k, t in base.state_dict().items()):
        raise ValueError("adapter base differs from frozen parent")
    model = PackPolicy(base, saved["peer_shape"])
    model.load_state_dict(state, strict=True)
    return model.eval(), plan["sources"]


def encounters(events):
    scored = [e for e in events if e["status"] == "scored"]
    clean = [e for e in scored if e["clean"]]
    return {
        "short": sum(e["status"] == "short" for e in events),
        "interrupted": sum(e["status"] == "interrupted" for e in events),
        "opportunities": len(scored),
        "success": sum(e["success"] for e in scored),
        "clean_opportunities": len(clean),
        "clean_success": sum(e["success"] for e in clean),
        "clean_rate": sum(e["success"] for e in clean) / len(clean) if clean else None,
    }


def metrics(rows, seeds=SEEDS, rivals=RIVALS):
    cases = {(r["seed"], r["rival"], r["slot"], r["reward"], r["mode"]): r for r in rows}
    pairs = list(product(seeds, rivals, (0, 1)))
    if len(cases) != len(rows) or cases.keys() != {(*p, *arm) for p in pairs for arm in ARMS}:
        raise ValueError("incomplete or duplicate independent duel grid")
    common = [p for p in pairs if all(None not in cases[*p, *arm]["ms"].values() for arm in ARMS)]
    cells = {}
    for reward, mode in ARMS:
        races = [cases[*p, reward, mode] for p in pairs]
        finished = [r for r in races if None not in r["ms"].values()]
        wins = sum(r["winner"] == "driver" for r in finished)
        paired = [cases[*p, reward, mode] for p in common]
        behavior = [r["behavior"] for r in paired]
        cells[f"{reward}-{mode}"] = {
            "starts": len(races),
            "driver_dnf": sum(r["ms"]["driver"] is None for r in races),
            "rival_dnf": sum(r["ms"]["rival"] is None for r in races),
            "both_finished": len(finished),
            "wins": wins,
            "ties": sum(r["winner"] == "tie" for r in finished),
            "win_rate": wins / len(finished) if finished else None,
            "win_ceiling": bool(finished) and wins == len(finished),
            "win_headroom": len(finished) - wins,
            "contacts": sum(r["contacts"] for r in races),
            "common": len(common),
            "common_contacts": sum(r["contacts"] for r in paired),
            "draft_bursts": sum(r["draft_bursts"] for r in paired),
            **{k: sum(b[k] for b in behavior) for k in ("joint", "behind", "following", "bouts")},
            **{
                role: encounters([e for b in behavior for e in b[role]])
                for role in ("pass", "retain")
            },
        }
    return cells


def run(study: Path, out: Path, init: Path = Path("runs/r2-state-a-send/init.pt")):
    """Score two scratch rivals against all six frozen R12 visible adapters on CPU/JS."""
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    parent = torch.load(checked(init, PARENT), map_location="cpu", weights_only=True)
    base = policy(parent["policy"])
    models = {}
    sources = None
    for seed, reward in product(SEEDS, COSTS):
        batch = "b" if seed == 122 else "a"
        root = Path(f"runs/r12-contact-{batch}/out/seed-{seed}") / reward
        models[seed, reward], panel = adapter(root, seed, reward, base)
        if sources is not None and sources != panel:
            raise ValueError("inconsistent R12 source panel")
        sources = panel
    ws = runtime.workspace(BASE, auto_setup=False, allow_node_download=False)
    rivals, provenance = scratch(study, ws, base, {*sources.values(), *FINALS.values()})
    opponents = {name: model.as_policy(True) for name, model in rivals.items()}
    rows = []
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        for seed, name, slot, (reward, mode) in product(SEEDS, RIVALS, (0, 1), ARMS):
            race = ObservedRace(env, slot, presence=False)
            row = play(race, models[seed, reward], opponents[name], slot, mode)
            rows.append(
                {
                    "seed": seed,
                    "rival": name,
                    "reward": reward,
                    **row,
                    "behavior": measure(race.frames),
                }
            )
    report = {
        "schema": "independent-duels-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "evaluation_seed": 999,
        "engine": "js",
        "draft": True,
        "collisions": True,
        "scratch": provenance,
        "sources": sources,
        "costs": COSTS,
        "adapters": {f"{s}-{r}": digest for (s, r), digest in FINALS.items()},
        "rows": rows,
        "all": metrics(rows),
        "seeds": {s: metrics([r for r in rows if r["seed"] == s], (s,)) for s in SEEDS},
        "rivals": {
            name: metrics([r for r in rows if r["rival"] == name], rivals=(name,))
            for name in RIVALS
        },
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    tyro.cli(run)
