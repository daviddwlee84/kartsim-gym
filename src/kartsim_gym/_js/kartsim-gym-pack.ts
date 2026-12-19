// Local entry point for the installed simulator's race-probe builder. One shared
// world, one request per decision. All positions and velocities are privileged.
import { createInterface } from "node:readline";
import { RaceProbe } from "./race-probe-core";
import { KartEnv, type Keys } from "./kartenv";
import { decodeAction, steerObservation } from "./action-space";
import { loadRailRegistry } from "./rail-config";
import { Observer, buildLiveTrack } from "../live/live-observe";

const [path, trackId, laps, size, contact, draft, roster = "", gauge = "0"] = process.argv.slice(2);
const shared = new KartEnv({ track: path, trackId, param: "", laps: Number(laps),
  railConfig: await loadRailRegistry(path), booster: !!roster, kartItemId: 0, dualBoost: "auto" });
const route = buildLiveTrack(shared.road.sections, shared.world.surface, trackId, shared.road.firstSection);
const n = Number(size);
const observers = Array.from({ length: n }, () => new Observer(shared.world.surface, route, 82, shared.laps));
let race: RaceProbe;
let previous: number[][];
let initial: number[];
let hits: number[];
let touched: boolean[];
const distance = (env: KartEnv) => env.world.getRouteState(env.v).distance;

// Local transport for the pinned vehicle gauge: no network or live lobby.
const teams = Array.from(roster, Number);
let target: number[], pending: number[], sent: number[], fills: number[], uses: number[];
function configureTeam() {
  for (const {v} of race.envs) {
    v.externalTeamGauge = true;
    v.teamBoosterDirect = false;
  }
}

function deliverCharge() {
  const now = race.ticks * 16;
  for (const [i, car] of race.envs.entries()) {
    if (car.done) continue;
    const charge = car.v.consumeMultiplayerTeamCharge();
    if (gauge !== "1") continue;
    pending[i] = Math.fround(pending[i] + charge);
    if (pending[i] <= 0 || now - sent[i] < 100) continue;
    const team = teams[i];
    const fraction = Math.min(1, target[team] + pending[i] / 8000);
    pending[i] = 0;
    sent[i] = now;
    target[team] = fraction === 1 ? 0 : fraction;
    if (fraction === 1) fills[team]++;
    for (const [j, peer] of race.envs.entries()) {
      if (!peer.done && teams[j] === team) peer.v.enqueueMultiplayerTeamTarget(fraction);
    }
  }
}

function reset() {
  race = new RaceProbe(shared, contact === "1", draft === "1", false, n);
  if (roster) {
    configureTeam();
    target = [0, 0]; fills = [0, 0];
    pending = Array(n).fill(0); sent = Array(n).fill(0); uses = Array(n).fill(0);
  }
  initial = race.envs.map(distance);
  previous = race.envs.map(() => [0, 0, 0, 0, 0]);
  hits = race.envs.map(() => 0);
  touched = race.envs.map(() => false);
}

function step(ids: number[]) {
  if (ids.length !== n) throw Error("missing pack action");
  const keys: Keys[] = ids.map((id, i) => {
    if (race.envs[i].done) return {};
    const [steer, accel, drift, boost, exceed] = decodeAction(id);
    previous[i] = [steerObservation(steer, previous[i][0]), [0, 1, -1][accel], drift, boost, exceed];
    return { left: Boolean(steer & 1), right: Boolean(steer & 2), up: accel === 1,
      down: accel === 2, drift: !!drift, boost: !!boost, exceed: !!exceed };
  });
  touched.fill(false);
  for (let tick = 0; tick < 2; tick++) {
    const blue = roster ? race.envs.map(e => e.v.runtime.physicsState === 4) : [];
    race.step(keys);
    if (roster) {
      configureTeam(); // checkpoint rescue may replace the vehicle
      for (const [i, e] of race.envs.entries()) {
        if (!blue[i] && e.v.runtime.physicsState === 4) uses[i]++;
      }
      deliverCharge();
    }
    for (const { slot } of race.kartImpacts) hits[slot]++;
    for (const [slot, env] of race.envs.entries()) {
      touched[slot] ||= !!env.v.runtime.collisionMotionHit;
      env.v.consumeCollisionAudioStrength();
    }
    if (race.envs.every(env => env.done)) break;
  }
}

type Vec = { x: number; y: number; z: number };
const dot = (a: Vec, b: Vec) => a.x * b.x + a.y * b.y + a.z * b.z;
const diff = (a: Vec, b: Vec) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });

function send() {
  // Header followed by fixed-size slot rows, little-endian float32 throughout.
  const packet = [race.ticks, race.contacts];
  for (const [i, env] of race.envs.entries()) {
    const status = ["", "finished", "fell", "stuck"].indexOf(env.done);
    if (status < 0) throw Error(`unexpected outcome: ${env.done}`);
    const here = env.world.getRouteState(env.v);
    const ego = env.v.body;
    const others = race.envs.flatMap((peer, j) => {
      if (env.done || peer.done || i === j) return [];
      const body = peer.v.body;
      const p = diff(body.position, ego.position), v = diff(body.linearVelocity, ego.linearVelocity);
      const axes = [ego.forward, ego.right, ego.up];
      return [{ slot: j, squared: dot(p, p), features: [
        ...axes.map(axis => dot(p, axis) / 30), ...axes.map(axis => dot(v, axis) / 60),
        dot(body.forward, ego.forward), dot(body.forward, ego.right),
      ] }];
    }).sort((a, b) => a.squared - b.squared);
    observers[i].observe(env.v, here.section, touched[i], previous[i], race.ticks * 16 < 100, here);
    packet.push(status, here.distance - initial[i], env.raceMs, hits[i], race.draft.counts[i],
      env.rescues, others.length, here.distance, ...observers[i].obs);
    for (let j = 0; j < 7; j++) packet.push(...(others[j]?.features ?? Array(8).fill(0)));
    if (roster) {
      for (let j = 0; j < 7; j++) packet.push(+(!!others[j] && teams[i] === teams[others[j].slot]));
      const rt = env.v.runtime;
      packet.push(rt.teamGaugeValue, rt.speedSlots.filter((slot: number) => slot === 14).length,
        +rt.speedSlotDisabled.some(Boolean), fills[teams[i]], uses[i], target[teams[i]]);
    }
  }
  const bytes = Buffer.allocUnsafe(4 * packet.length);
  packet.forEach((value, i) => bytes.writeFloatLE(value, 4 * i));
  process.stdout.write(bytes);
}

for await (const command of createInterface({ input: process.stdin })) {
  if (command === "reset") reset();
  else step(command.split(" ").map(Number));
  send();
}
