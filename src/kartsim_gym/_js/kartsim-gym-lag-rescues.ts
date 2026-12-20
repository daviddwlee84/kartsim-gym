// Observe one eval environment. The server auto-resets after the terminal step.
import { appendFileSync } from 'node:fs';
import { KartEnv } from './kartenv';
import { RlEnv } from './kartrl';

if (process.argv[4] !== '1' || process.argv[6] !== 'eval' || process.argv[7] !== '2') {
  throw new Error('expected single eval with two ticks per decision');
}
const advance = KartEnv.prototype.step;
const decide = RlEnv.prototype.step;
let active: KartEnv | undefined;
let start = 0, ticks = 0;
const events: number[] = [];
KartEnv.prototype.step = function (keys) {
  if (this !== active) return advance.call(this, keys);
  const before = this.rescues;
  const result = advance.call(this, keys);
  const delta = this.rescues - before;
  if (delta !== 0 && delta !== 1) throw new Error('unexpected rescue increment');
  if (delta) events.push(ticks);
  ticks++;
  return result;
};
RlEnv.prototype.step = function (action) {
  const car = this.env;
  if (this.steps === 0) {
    start = car.rescues;
    ticks = events.length = 0;
  }
  if (ticks !== 2 * this.steps) throw new Error('missing physics tick');
  active = car;
  const result = decide.call(this, action);
  active = undefined;
  if (car.rescues - start !== events.length) throw new Error('counter mismatch');
  if (result[1]) {
    appendFileSync('counts.jsonl', JSON.stringify({kart: car.kartItemId, steps: this.steps,
      start, end: car.rescues, ticks, events}) + '\n');
  }
  return result;
};
await import('./env-server');
