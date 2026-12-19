// Synthetic chase view of the collision surface, independent of the policy observation.
type Vec = { x: number; y: number; z: number };

function unit(v: Vec): Vec {
  const length = Math.hypot(v.x, v.y, v.z);
  if (!(length > 1e-8)) throw new RangeError("Degenerate camera basis");
  return { x: v.x / length, y: v.y / length, z: v.z / length };
}

function cross(a: Vec, b: Vec): Vec {
  return { x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x };
}

/** Top-to-bottom, tightly packed HWC RGB. The mount follows body pitch and roll. */
export function cameraFrame(
  body: any,
  rays: { queryBest(origin: any, movement: any, includeWalls: boolean): number },
  width: number,
  height: number,
): Uint8Array {
  const p = body.position;
  const forward = unit(body.forward);
  const up = unit(cross(forward, body.right));
  const right = cross(up, forward);
  // Retract along the mount when a wall or ceiling would separate it from the kart.
  const anchor = { x: p.x + up.x * 0.5, y: p.y + up.y * 0.5, z: p.z + up.z * 0.5 };
  const boom = {
    x: 2.1 * up.x - 4 * forward.x,
    y: 2.1 * up.y - 4 * forward.y,
    z: 2.1 * up.z - 4 * forward.z,
  };
  const reach = Math.max(0, Math.min(1, rays.queryBest(anchor, boom, true) - 0.03));
  const origin = {
    x: anchor.x + reach * boom.x, y: anchor.y + reach * boom.y, z: anchor.z + reach * boom.z,
  };
  const pitch = 13 * Math.PI / 180;
  const c = Math.cos(pitch), s = Math.sin(pitch);
  const pixel = 2 / width; // 90 degree horizontal field of view, square pixels.
  const rgb = new Uint8Array(width * height * 3);
  const move = { x: 0, y: 0, z: 0 };
  let i = 0;
  for (let y = 0; y < height; y++) {
    const v = (height / 2 - y - 0.5) * pixel;
    const f = c + v * s, u = v * c - s;
    const dx = f * forward.x + u * up.x;
    const dy = f * forward.y + u * up.y;
    const dz = f * forward.z + u * up.z;
    for (let x = 0; x < width; x++) {
      const h = (x + 0.5 - width / 2) * pixel;
      const range = 72;
      move.x = range * (dx + h * right.x);
      move.y = range * (dy + h * right.y);
      move.z = range * (dz + h * right.z);
      const hit = rays.queryBest(origin, move, true);
      if (hit === Infinity) {
        rgb[i++] = 135;
        rgb[i++] = 201;
        rgb[i++] = 245;
        continue;
      }
      const depth = range * hit;
      const contrast = 1 / (1 + depth / 22);
      // Both queries use the identical segment, so a ground hit has the same fraction.
      if (rays.queryBest(origin, move, false) > hit) {
        rgb[i++] = 148 + 102 * contrast;
        rgb[i++] = 132 - 30 * contrast;
        rgb[i++] = 125 - 80 * contrast;
      } else {
        // Two-metre world-space checks fade with distance to soften horizon aliasing.
        const tx = Math.floor((origin.x + hit * move.x) / 2);
        const tz = Math.floor((origin.z + hit * move.z) / 2);
        const shade = 150 - contrast * (78 + ((tx ^ tz) & 1) * 35 * contrast);
        rgb[i++] = shade;
        rgb[i++] = shade + 15;
        rgb[i++] = shade + 22;
      }
    }
  }
  return rgb;
}
