// R21's tick audit, also at nonterminal tape boundaries, before any reset.
import { appendFileSync, readFileSync } from 'node:fs';
import { KartEnv } from './kartenv';
import { RlEnv } from './kartrl';

if (process.argv[4] !== '1' || process.argv[6] !== 'eval' || process.argv[7] !== '2') {
  throw new Error('expected one eval car with two ticks per decision');
}
const advance = KartEnv.prototype.step;
const decide = RlEnv.prototype.step;
let active: KartEnv | undefined;
let start = 0, ticks = 0, limit = 0;
const events: number[] = [], walls: number[] = [];
KartEnv.prototype.step = function (keys) {
  if (this !== active) return advance.call(this, keys);
  const before = this.rescues;
  const result = advance.call(this, keys);
  const delta = this.rescues - before;
  if (delta !== 0 && delta !== 1) throw new Error('unexpected rescue increment');
  if (delta) events.push(ticks);
  if (result.wall) walls.push(ticks);
  ticks++;
  return result;
};
RlEnv.prototype.step = function (action) {
  const car = this.env;
  if (this.steps === 0) {
    limit = Number(readFileSync('limit.txt', 'utf8'));
    if (!Number.isInteger(limit) || limit < 1) throw new Error('invalid observation limit');
    start = car.rescues;
    ticks = events.length = walls.length = 0;
  }
  if (ticks !== 2 * this.steps) throw new Error('missing physics tick');
  active = car;
  const result = decide.call(this, action);
  active = undefined;
  if (car.rescues - start !== events.length) throw new Error('counter mismatch');
  if (result[1] || this.steps === limit) {
    appendFileSync('counts.jsonl', JSON.stringify({kart: car.kartItemId, steps: this.steps,
      terminal: !!result[1], start, end: car.rescues, ticks, events, walls}) + '\n');
  }
  return result;
};
await import('./env-server');
