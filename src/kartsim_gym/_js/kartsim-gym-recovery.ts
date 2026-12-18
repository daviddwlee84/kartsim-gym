// Research adapter, bundled at runtime alongside the installed simulator.
// A rescue consumes one neutral decision. It is NOT a new KRL1 action.
import { createInterface } from 'node:readline';
import { KartEnv } from './kartenv';
import { buildTrackInfo, RlEnv } from './kartrl';
import { loadRailRegistry } from './rail-config';

const [id, laps, mode] = process.argv.slice(2);
const track = `${id}-track.1s`;
const scene = new KartEnv({track, trackId: id, param: 'practiceV1-param.xml',
  laps: Number(laps), railConfig: await loadRailRegistry(track)});
const info = buildTrackInfo(scene);
const sections = [...new Set(info.starts.map(s => s.section))];
const emit = (value: unknown) => console.log('PROBE ' + JSON.stringify(value));
emit({sections});
const race = new RlEnv(scene, info, {repeat: 2, maxSteps: 9375, officialProb: 1,
  finishAware: true, finishDriftGuard: false, rng: () => 0.5});
const car = race.env;
const route = () => car.world.getRouteState(car.v);
let initialRescues = 0;
let episode = 0;
const xyz = (v: {x: number; y: number; z: number}) => [v.x, v.y, v.z];
function state(done = false) {
  const pose = mode === '--pose' ? {
    episode, nowMs: car.now, tickMs: car.tickMs,
    position: xyz(car.v.body.position), forward: xyz(car.v.body.forward), right: xyz(car.v.body.right),
  } : undefined;
  emit({pose, obs: Array.from(race.obs), steps: race.steps, progress: race.progress,
    lap: route().lap, section: route().section, rescues: car.rescues - initialRescues,
    done, outcome: race.outcome, raceMs: race.raceMs});
}
for await (const line of createInterface({input: process.stdin})) {
  if (line === 'start') {
    race.reset(true);
    episode++;
    initialRescues = car.rescues;
    state();
    continue;
  }
  if (line === 'rescue') {
    const {section, lap} = route();
    const {now, startAt, rescues} = car;
    car.resetFromCurrentSection();
    if (car.rescues !== rescues + 1 || route().section !== section || route().lap !== lap ||
        car.now !== now || car.startAt !== startAt) throw new Error('Invalid section rescue');
  }
  const action = line === 'rescue' ? 0 : Number(line);
  if (!Number.isInteger(action) || action < 0 || action >= 96) throw new Error('Invalid action');
  const [, done] = race.step(action);
  state(Boolean(done));
}
