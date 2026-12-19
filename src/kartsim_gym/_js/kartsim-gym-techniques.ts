// Workspace-only adapter: replay the original edges, sample the vehicle after each step.
import { readFileSync, writeFileSync } from 'node:fs';
import { KartEnv } from './kartenv';
import { GhostRecorder } from './ksv';
import { driveByEdges, parseTrajectory, standardProblems } from './live-trajectory';

const [input, track, look, ghost, samples] = process.argv.slice(2);
const raw = JSON.parse(readFileSync(input, 'utf8').replace(/^\uFEFF/, ''));
const errors = standardProblems(raw);
if (errors.length) throw new Error(errors.join('; '));
const run = parseTrajectory(raw);
const sim = new KartEnv({
  track, trackId: run.track, kartItemId: run.kart, kartBuild: run.build,
  tickMs: run.tickMs, laps: run.laps, param: 'practiceV1-param.xml',
  speedGrade: run.speed, version: run.region, booster: run.booster === 1,
  dualBoost: run.dualBoostAuto ? 'auto' : 'keys',
});
const driver = driveByEdges(sim);
const recording = new GhostRecorder(run.track);
sim.reset();
recording.capture(sim.v, 0);
const frames = [];
let consumed = 0;
for (const tick of run.ticks) {
  if (frames.length * run.tickMs > run.raceMs) break;
  driver.edges = tick.edges!;
  consumed += driver.edges.length;
  const before = sim.rescues;
  const result = sim.step(driver.held);
  const {state, runtime} = sim.v;
  recording.capture(sim.v, Math.max(0, sim.now - sim.startAt));
  frames.push({
    phase: runtime.physicsState, exceed: !!runtime.instantAccelerationActive,
    mini_remaining: runtime.driftLifecycleB44 ?? 0, drifting: !!state.drifting,
    gauge: state.boostGauge, yaw_rate: state.yawRate, interrupted: result.wall || sim.rescues !== before,
  });
  if (result.done) break;
}
if (sim.done !== 'finished') throw new Error(`incomplete fingering: ${sim.done || 'not finished'}`);
const timeMs = sim.raceMs - run.tickMs;
writeFileSync(ghost, recording.file(readFileSync(look), timeMs, 'player', {kart: run.kart}));
writeFileSync(samples, JSON.stringify({frames, timeMs, consumed}));
