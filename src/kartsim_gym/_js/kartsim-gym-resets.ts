// Run as ESM in a private run directory. Observe the archived ground probe as-is.
import { writeFileSync } from 'node:fs';
import { Session } from 'node:inspector';

const bundle = new URL('../ground-loss-d/kartsim-gym-ground.mjs', import.meta.url);
// One-based lines, zero-based minimum columns in the SHA-locked bundle. In
// particular, stop on the assignment, not the preceding surface/geometry test.
const sites = [
  ['reset_surface', 44144, 44], ['rail_return', 44389, 6], ['rail_geometry', 44491, 61],
  ['section_reset', 141140, 2], ['rescue_increment', 139731, 4],
  ['finished', 140876, 6], ['engine_or_missing_ground', 140879, 6], ['rescue_limit', 140883, 6],
] as const;
const callers = new Map([[139837, 'low_height'], [139838, 'request'], [139848, 'stall']]);
const session = new Session();
session.connect(); // Same process only; no debugger port.
const pending = new Map<string, typeof sites[number]>();
const resolved = new Map<string, string>();
const hits: {site: string; decision: number; tick: number; caller?: string;
  mode?: number; hasRouteCheck?: boolean}[] = [];
let failure: string | undefined;
session.on('Debugger.breakpointResolved', ({params: {breakpointId, location}}) => {
  const site = pending.get(breakpointId);
  if (!site || location.lineNumber + 1 !== site[1] || location.columnNumber < site[2]) {
    failure = `unexpected breakpoint location: ${JSON.stringify(location)}`;
  } else {
    resolved.set(breakpointId, site[0]);
  }
});
session.on('Debugger.paused', ({params: {hitBreakpoints, callFrames}}) => {
  const site = resolved.get(hitBreakpoints?.[0] ?? '');
  if (!site || hitBreakpoints?.length !== 1) failure = 'unexpected pause';
  else {
    // RlEnv increments steps after the physics loop. The probe appends a tick
    // after the rescue returns. At terminal assignment both are already counted.
    const terminal = ['finished', 'engine_or_missing_ground', 'rescue_limit'].includes(site);
    const caller = site === 'section_reset' ? callers.get(callFrames[1].location.lineNumber + 1) : undefined;
    // Inspect the taken branch without invoking the route check a second time.
    const expression = site === 'rail_return'
      ? '[race.steps, ticks.length, runtime.motionMode, !!track2.associateRoute]'
      : '[race.steps, ticks.length]';
    session.post('Debugger.evaluateOnCallFrame', {
      callFrameId: callFrames[0].callFrameId, expression,
      throwOnSideEffect: true, returnByValue: true,
    }, (err, reply) => {
      if (err || reply.exceptionDetails || !Array.isArray(reply.result.value)) {
        failure = `unreadable clock at ${site}: ${err || reply.result.description}`;
        return;
      }
      const [steps, offset, mode, hasRouteCheck] = reply.result.value;
      const decision = steps + (terminal ? 0 : 1);
      const tick = 2 * (decision - 1) + offset + (terminal ? 0 : 1);
      hits.push({site, caller, decision, tick, mode, hasRouteCheck});
    });
  }
  session.post('Debugger.resume');
});
session.post('Debugger.enable');
for (const site of sites) {
  session.post('Debugger.setBreakpointByUrl', {
    url: bundle.href, lineNumber: site[1] - 1, columnNumber: site[2],
  }, (err, reply) => {
    if (err) failure = err.message;
    else pending.set(reply.breakpointId, site);
  });
}
await import(bundle.href);
session.disconnect();
if (failure || resolved.size !== sites.length) throw new Error(failure ?? 'unresolved reset sites');
writeFileSync(new URL('hits.json', import.meta.url), JSON.stringify(hits), {flag: 'wx'});
