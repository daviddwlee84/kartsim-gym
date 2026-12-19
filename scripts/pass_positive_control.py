"""Can a frozen solo expert pass from the previously registered closing windows?"""

from __future__ import annotations

import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch
import tyro
from challenge_report import REFERENCE
from fresh_score import policy
from head_start import fork
from independent_duels import PARENT
from novel_roads import freeze
from pace_grid import FOCAL, HOME, inputs, select
from pace_score import RIVALS, closing_sources
from pass_forks import HOLD, HORIZON, RESET, RecordedRace, branch, checked, solo

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv


class Solo:
    """Accept the pack interface but give a solo policy only the focal state."""

    def __init__(self, act):
        self.act = act

    def greedy(self, ego):
        return self.act(ego["state"])


def summarize(setups, rows):
    grid = {(s["rival"], s["slot"]) for s in setups}
    expected = {(s["rival"], s["slot"], i) for s in setups for i in s["included"]}
    actual = {(r["rival"], r["slot"], r["start"]) for r in rows}
    if (
        grid != set(product(RIVALS, (0, 1)))
        or len(setups) != len(grid)
        or len(expected) != sum(len(s["included"]) for s in setups)
        or expected != actual
        or len(rows) != len(expected)
    ):
        raise ValueError("missing or duplicated opportunity")
    cells = {}
    for rival in RIVALS:
        group = [r for r in rows if r["rival"] == rival]
        cell = {"n": len(group)}
        for mode in ("original", "expert"):
            outcomes = [r[mode] for r in group]
            if any(
                r["clean_pass"]
                and (r["status"] != "scored" or r["contacts"] != 0 or r["steps"] != HORIZON)
                for r in outcomes
            ):
                raise ValueError("invalid clean conversion")
            cell[mode] = {
                "clean": sum(r["clean_pass"] for r in outcomes),
                "contacts": sum(r["contacts"] for r in outcomes),
                "interrupted": sum(r["status"] == "interrupted" for r in outcomes),
                "short": sum(r["status"] == "short" for r in outcomes),
            }
        cells[rival] = cell
    return {"by_rival": cells, "pass": all(c["expert"]["clean"] > 0 for c in cells.values())}


def run(
    out: Path,
    init: Path = Path("runs/r2-state-a-send/init.pt"),
    reference: Path = Path("runs/r15-pace-forks"),
):
    torch.set_num_threads(1)
    for filename, digest in REFERENCE["forks"].items():
        checked(reference / filename, digest)
    setups = json.loads((reference / "forks.json").read_text())["setups"]
    previous = json.loads((reference / "plan.json").read_text())
    ws = runtime.workspace((HOME,), auto_setup=False, allow_node_download=False)
    actors, paths = inputs(Path("runs"), file_sha256(ws.track_file(HOME)))
    if (
        ws.upstream.commit != KARTSIM_COMMIT
        or actors != previous["actors"]
        or list(RIVALS) != previous["rivals"]
        or {k for k, v in select(actors).items() if v == "held-out"} != set(RIVALS)
        or previous["seed"] != RESET
    ):
        raise ValueError("previous grid or pin mismatch")
    expert = Solo(solo(checked(init, PARENT)).as_policy(True))
    original = Solo(policy(paths[FOCAL]))
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": HOME,
            "seed": RESET,
            "reference": REFERENCE["forks"],
            "expert": PARENT,
            "setups": setups,
            "horizon": HORIZON,
            "gate": "one clean expert pass per rival on original setups",
        },
    )
    rows = []
    with PackEnv(track=HOME, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        for setup in setups:
            rival, slot = setup["rival"], setup["slot"]
            opponent = policy(paths[rival])
            source = RecordedRace(env, slot)
            obs, _ = source.reset(seed=RESET)
            while obs["active"].all():
                commands = opponent(obs["state"]).copy()
                commands[slot] = original.act(obs["state"][slot : slot + 1])[0]
                obs, *_ = source.step(commands)
            starts, omitted = closing_sources(source)
            if starts != setup["included"] or omitted != setup["omitted"]:
                raise ValueError("different setup membership")
            controls = {
                start: branch(source, start, original, opponent, "visible") for start in starts
            }
            for start in reversed(starts):
                stop = start + HOLD - 1
                source.commands = source.commands[:stop]
                check = fork(source, original, opponent, "visible")
                if check != controls[start]:
                    raise RuntimeError("original fork mismatch")
                rows.append(
                    {
                        "rival": rival,
                        "slot": slot,
                        "start": start,
                        "prefix_sha256": sha256(b"".join(source.packets[: stop + 1])).hexdigest(),
                        "original": check,
                        "expert": fork(source, expert, opponent, "visible"),
                    }
                )
    result = summarize(setups, rows)
    freeze(out / "summary.json", {**result, "rows": rows})
    print(result)


if __name__ == "__main__":
    tyro.cli(run)
