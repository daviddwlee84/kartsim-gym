// kartsim-gym render helper (MIT, part of kartsim-gym; not KartSim code).
// kartsim-gym copies this file next to the KartSim client in the user's workspace and bundles it there
// with the client's own esbuild script, so it reads the game files on the user's machine at run time.
// Run from webclone/KartSim-src/client:
//   node kartsim-gym-render.mjs map TRACK_ID TRACK.1s PARAM.xml OUT.json   top-down road map
//   node kartsim-gym-render.mjs ksv FILE.ksv TRACK_ID OUT.json              a ghost file's poses
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { KartEnv } from "./kartenv";
import { buildTrackInfo } from "./kartrl";
import { loadRailRegistryFromSite } from "./rail-config";
import { ksvCompression } from "./src/codecs/ksv-compression";
import { decodeKsvFile } from "./src/game/ghost/ksv-codec";
import { ghostZCeiling } from "./src/timeattack/ranked-race";

const FORMAT_MAP = "kartsim-gym-map-v1", FORMAT_KSV = "kartsim-gym-ksv-v1";
const r2 = (n: number) => Math.round(n * 100) / 100;

async function map(trackId: string, track: string, param: string, out: string): Promise<void> {
  const mirror = (process.env.KART_RESOURCE_ROOT
    ? path.resolve(process.env.KART_RESOURCE_ROOT, "webclone/site")
    : fileURLToPath(new URL("../../site/", import.meta.url))).replace(/\\/g, "/");
  const railConfig = await loadRailRegistryFromSite(mirror);
  const env = new KartEnv({ track, trackId, param, laps: 1, railConfig });
  const info = buildTrackInfo(env);
  const road: any = env.road;
  // Floor triangles (x, z of a, b, c) and wall triangles, flattened; the renderer only needs the top view.
  const floor: number[] = [], wall: number[] = [];
  for (const t of road.collisionTriangles as any[]) {
    const target = Math.abs(t.normal.y) > 0.5 ? floor : wall;
    target.push(r2(t.a.x), r2(t.a.z), r2(t.b.x), r2(t.b.z), r2(t.c.x), r2(t.c.z));
  }
  const point = (p: { x: number; z: number }) => [r2(p.x), r2(p.z)];
  const sections = road.sections.map((s: any, id: number) => ({
    id,
    points: [info.gateIn[id]!.c, ...s.frames.map((f: any) => f.position), info.gateOut[id]!.c].map(point),
    next: s.outgoing.map((edge: any) => edge.section),
    length: r2(s.length),
  }));
  writeFileSync(out, JSON.stringify({
    format: FORMAT_MAP, track: trackId, lapLength: r2(info.lapLength), first: road.firstSection,
    start: { point: point(road.start.position), forward: point(road.start.forward) },
    floor, wall, sections,
  }));
  console.log(`RESULT map track=${trackId} floor=${floor.length / 6} wall=${wall.length / 6} sections=${sections.length}`);
}

function ksv(file: string, trackId: string, out: string): void {
  const ghost: any = decodeKsvFile(readFileSync(file), ghostZCeiling(trackId), ksvCompression);
  const record: any = ghost.records[0] ?? {};
  const stamps: any[] = (Object.values(record).find(Array.isArray) as any[]) ?? [];
  writeFileSync(out, JSON.stringify({
    format: FORMAT_KSV, track: ghost.trackName, bestTimeMs: ghost.bestTimeMs,
    player: ghost.players[0]?.playerName ?? "", stamps,
  }));
  console.log(`RESULT ksv track=${ghost.trackName} time=${(ghost.bestTimeMs / 1000).toFixed(3)} stamps=${stamps.length}`);
}

const [command, ...rest] = process.argv.slice(2);
if (command === "map" && rest.length === 4) await map(rest[0]!, rest[1]!, rest[2]!, rest[3]!);
else if (command === "ksv" && rest.length === 3) ksv(rest[0]!, rest[1]!, rest[2]!);
else { console.error("usage: map TRACK_ID TRACK.1s PARAM.xml OUT.json | ksv FILE.ksv TRACK_ID OUT.json"); process.exit(2); }
