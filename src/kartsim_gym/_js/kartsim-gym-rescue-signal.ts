// Private training bundle. Install the observer before the server creates environments.
import { appendFileSync } from 'node:fs';
import { KartEnv } from './kartenv';
import { RlEnv } from './kartrl';

const cost = Number(process.env.KARTSIM_EXTRA_RESCUE_COST);
const log = process.env.KARTSIM_RESCUE_LOG?.replace('{worker}', String(process.pid));
if (![0, 0.375].includes(cost) || process.argv[6] !== 'train') {
  throw new Error('unexpected training intervention');
}
const advance = KartEnv.prototype.step;
const ticks = new WeakMap<KartEnv, number>();
if (log) {
  KartEnv.prototype.step = function (keys) {
    const start = this.rescues;
    const state = advance.call(this, keys);
    const delta = this.rescues - start;
    if (delta < 0 || !Number.isInteger(delta)) throw new Error('invalid physics counter');
    ticks.set(this, (ticks.get(this) ?? 0) + delta);
    return state;
  };
}
const decide = RlEnv.prototype.step;
let index = 0;
RlEnv.prototype.step = function (action) {
  const car = this.env;
  const before = car.rescues;
  if (log) ticks.delete(car);
  const result = decide.call(this, action);
  const delta = car.rescues - before;
  if (!Number.isInteger(delta) || delta < 0 || (log && ticks.get(car) !== delta)) {
    throw new Error('decision and physics rescue counters disagree');
  }
  if (delta) {
    if (log) appendFileSync(log, JSON.stringify({index, delta, reward: result[0]}) + '\n');
    result[0] -= cost * delta;
  }
  index++;
  return result;
};
await import('./env-server');
