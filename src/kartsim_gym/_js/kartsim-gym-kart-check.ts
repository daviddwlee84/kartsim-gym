// Observe the training fleet at the first decision of every slot and check every step.
import { appendFileSync } from 'node:fs';
import { RlEnv } from './kartrl';

const log = process.env.KARTSIM_KART_LOG;
const requested = Number(process.argv[15]);
if (!log || process.argv[6] !== 'train' || ![0, 354].includes(requested)) {
  throw new Error('unexpected training kart or mode');
}
const observed = new WeakSet<RlEnv>();
const step = RlEnv.prototype.step;
RlEnv.prototype.step = function (action) {
  const actual = this.env.kartItemId;
  if (actual !== requested) throw new Error('kart identity mismatch');
  if (!observed.has(this)) {
    appendFileSync(log.replace('{worker}', String(process.pid)), JSON.stringify({
      track: process.argv[2], seed: Number(process.argv[5]), requested, actual,
    }) + '\n');
    observed.add(this);
  }
  return step.call(this, action);
};
await import('./env-server');
