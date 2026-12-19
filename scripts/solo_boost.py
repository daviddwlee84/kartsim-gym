"""Personal versus team nitro in a single-car time trial; no lobby or teammate."""

from __future__ import annotations

import json
import tempfile
from hashlib import sha256
from pathlib import Path

import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, runtime
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"

# Inspect the installed simulator after each physics tick, not only at policy decisions.
# No state from this extra playback is available to the controller.
_PROBE = """
import { readFileSync } from 'node:fs';
import { KartEnv } from CLIENT/kartenv;
import { RlEnv, buildTrackInfo } from CLIENT/kartrl;
import { loadRailRegistry } from CLIENT/rail-config;
const {track: id, actions, config} = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const track = `${id}-track.1s`;
const scene = new KartEnv({track, trackId: id, param: 'practiceV1-param.xml',
    laps: 2, booster: config.race_booster === 1, speedGrade: 7,
    railConfig: await loadRailRegistry(track)});
const race = new RlEnv(scene, buildTrackInfo(scene), {
    repeat: 2, maxSteps: 9375, officialProb: 1, finishAware: true,
    finishDriftGuard: false, rng: () => 0.5,
});
race.reset(true);
const env = race.env;
const step = env.step.bind(env);
let uses = 0, fills = 0, blueTicks = 0, lockedTicks = 0, peak = 0;
env.step = (...args) => {
    const before = env.v.runtime.physicsState;
    const result = step(...args);
    const r = env.v.runtime;
    peak = Math.max(peak, r.teamGaugeValue);
    if (r.speedSlots.includes(14)) blueTicks++;
    if (r.speedSlotDisabled.some(Boolean)) lockedTicks++;
    if (before !== 4 && r.physicsState === 4) uses++;
    if (env.v.consumeTeamGaugeFullAnimation()) fills++;
    return result;
};
let done = 0;
for (const action of actions) {
    if (done) throw Error('actions after terminal frame');
    done = race.step(action)[1];
}
if (!done) throw Error('playback did not reach terminal frame');
console.log(JSON.stringify({team: env.v.teamBooster, direct: env.v.teamBoosterDirect,
    external: env.v.externalTeamGauge, peak, fills, blueTicks, lockedTicks, uses,
    raceMs: race.raceMs, decisions: race.steps}));
"""


def instrument(ws, root: Path):
    entry = root / "inspect.ts"
    program = _PROBE
    for name in ("kartenv", "kartrl", "rail-config"):
        program = program.replace(f"CLIENT/{name}", json.dumps(str(ws.client / f"{name}.ts")))
    entry.write_text(program)
    (root / "kart-profiles.json").write_bytes((ws.client / "kart-profiles.json").read_bytes())
    bundle = root / "inspect.mjs"
    ws.run("node", "esbuild-bench.mjs", str(entry), str(bundle))
    return bundle


def check(reference, replay, counters, team):
    if (
        not reference.finished
        or not replay.finished
        or replay.seconds != reference.seconds
        or replay.actions != reference.actions
        or counters["raceMs"] != round(reference.seconds * 1000)
        or counters["decisions"] != len(reference.actions)
    ):
        raise ValueError("incomplete or inconsistent replay")
    if counters["team"] != team or counters["external"] or counters["direct"]:
        raise ValueError("expected standard solo physics")
    if not team and any(counters[k] for k in ("peak", "fills", "blueTicks", "lockedTicks", "uses")):
        raise ValueError("unexpected team events under personal rules")


def study(expert: Path, generalist: Path, out: Path, native: bool = False):
    """Use two trusted local PPO checkpoints and an already prepared workspace."""
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    ws = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT or ws.track_info(TRACK)["laps"] != 2:
        raise ValueError("unexpected checkout or lap count")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with tempfile.TemporaryDirectory(dir=out.resolve()) as temp:
        probe = instrument(ws, Path(temp))
        for name, path in (("expert", expert), ("generalist", generalist)):
            drive = ppo.load(path)[0].eval().as_policy(True)
            for booster in (0, 1):
                config = EnvConfig(race_booster=booster)
                race = evaluate.race(drive, ws, TRACK, config)
                saved = evaluate.save_actions(
                    race, out / f"{name}-{booster}.json", track=TRACK, config=config
                )
                replay = evaluate.replay(saved, ws)
                counters = json.loads(ws.run("node", str(probe), str(saved.resolve())))
                check(race, replay, counters, bool(booster))
                if native:
                    other = evaluate.race(drive, ws, TRACK, config, engine="native")
                    if other.engine != "native":
                        raise ValueError("not native")
                    check(race, other, counters, bool(booster))
                row = {
                    "driver": name,
                    "race_booster": booster,
                    "seconds": race.seconds,
                    "checkpoint_sha256": file_sha256(path),
                    "native_match": native or None,
                    "action_sha256": sha256(bytes(race.actions)).hexdigest(),
                    "events": counters,
                }
                rows.append(row)
                print(name, booster, counters, flush=True)
    summary = {
        "schema": "solo-boost-v1",
        "pin": KARTSIM_COMMIT,
        "seed": evaluate.EVAL_SEED,
        "track": TRACK,
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(study)
