// JS-only experimental observation endpoint. One physics authority; no replay or auto-reset.
import { createInterface } from 'node:readline';
import { KartEnv } from './kartenv';
import { buildTrackInfo, RlEnv } from './kartrl';
import { loadRailRegistry } from './rail-config';
import { rayGridFor } from './ray-grid';
import { cameraFrame } from './kartsim-gym-pinhole';

const [id, laps, width, height, channel] = process.argv.slice(2);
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
  const header = channel === '--speed' ? 'CAMS' : 'CAM1';
  process.stdout.write(`${header} ${JSON.stringify(meta)}\n`);
  process.stdout.write(frame);
  if (channel === '--speed') {
    // Only signed, normalized forward_speed leaves JS for hybrid evaluation.
    const speed = Buffer.alloc(4);
    speed.writeFloatLE(race.obs[0]);
    process.stdout.write(speed);
  } else if (channel === '--teacher') {
    // Collection only: a snapshot of the same state, never part of the image or info.
    const side = Buffer.alloc(race.obs.length * 4);
    race.obs.forEach((value, i) => side.writeFloatLE(value, i * 4));
    process.stdout.write(side);
  }
}
