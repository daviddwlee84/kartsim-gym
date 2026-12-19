// Offline, one official race per process. Observe both ticks of each held action.
import { createInterface } from 'node:readline';
import { KartEnv } from './kartenv';
import { buildTrackInfo, RlEnv } from './kartrl';
import { loadRailRegistry } from './rail-config';

const [id, laps] = process.argv.slice(2);
const track = `${id}-track.1s`;
const scene = new KartEnv({track, trackId: id, param: 'practiceV1-param.xml',
  laps: Number(laps), railConfig: await loadRailRegistry(track)});
const race = new RlEnv(scene, buildTrackInfo(scene), {repeat: 2, maxSteps: 9375,
  officialProb: 1, finishAware: true, finishDriftGuard: false, rng: () => 0.5});
const car = race.env;
const ticks: {ground: boolean; reset: boolean; y: number; resetY?: number}[] = [];
let resetY: number | undefined;
const rescue = car.resetFromCurrentSection.bind(car);
car.resetFromCurrentSection = () => {
  resetY = car.v.body.position.y;
  return rescue();
};
const advance = car.step.bind(car);
car.step = keys => {
  const before = car.rescues;
  resetY = undefined;
  const result = advance(keys);
  ticks.push({ground: car.v.wheels.grounded, reset: car.rescues !== before, resetY,
    y: car.v.body.position.y});
  return result;
};
const xyz = (v: {x: number; y: number; z: number}) => [v.x, v.y, v.z];
race.reset(true);
function emit(done: boolean) {
  const body = car.v.body;
  const pose = {episode: 1, nowMs: car.now, tickMs: car.tickMs,
    position: xyz(body.position), forward: xyz(body.forward), right: xyz(body.right)};
  console.log('PROBE ' + JSON.stringify({pose, steps: race.steps, obs: Array.from(race.obs),
    progress: race.progress, outcome: race.outcome, done, raceMs: race.raceMs,
    ticks, grounded: car.v.wheels.grounded}));
}
ticks.length = 0;
emit(false);
for await (const line of createInterface({input: process.stdin})) {
  const action = Number(line);
  if (!Number.isInteger(action) || action < 0 || action >= 96) throw new Error('invalid action');
  ticks.length = 0;
  const [, done] = race.step(action);
  emit(Boolean(done));
  if (done) break;
}
