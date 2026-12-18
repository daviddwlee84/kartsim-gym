// JS-only experimental observation endpoint. One physics authority; no replay or auto-reset.
import { createInterface } from 'node:readline';
import { KartEnv } from './kartenv';
import { buildTrackInfo, RlEnv } from './kartrl';
import { loadRailRegistry } from './rail-config';
import { rayGridFor } from './ray-grid';
import { cameraFrame } from './kartsim-gym-pinhole';

const [id, laps, width, height] = process.argv.slice(2);
const track = `${id}-track.1s`;
const scene = new KartEnv({track, trackId: id, param: 'practiceV1-param.xml',
  laps: Number(laps), railConfig: await loadRailRegistry(track)});
const rays = rayGridFor(scene.world.surface);
const race = new RlEnv(scene, buildTrackInfo(scene), {
  repeat: 2, maxSteps: 9375, officialProb: 1, finishAware: true,
  finishDriftGuard: false, rng: () => 0.5,
});
let episode = 0, active = false, start = 0;
for await (const line of createInterface({input: process.stdin})) {
  let reward = 0, done = 0;
  if (line === 'start') {
    race.reset(true);
    start = race.env.now;
    active = true;
    episode++;
  } else {
    const action = Number(line);
    if (!active || !Number.isInteger(action) || action < 0 || action >= 96)
      throw new Error('invalid camera transition');
    [reward, done] = race.step(action);
    active = !done;
  }
  const frame = cameraFrame(race.env.v.body, rays, Number(width), Number(height));
  const meta = {episode, decision: race.steps, elapsed: race.env.now - start,
    reward: Math.fround(reward), done, outcome: race.outcome,
    progress: Math.fround(race.progress), raceMs: Math.fround(race.raceMs)};
  // The reader consumes the fixed-size RGB payload before issuing another command.
  process.stdout.write(`CAM1 ${JSON.stringify(meta)}\n`);
  process.stdout.write(frame);
}
