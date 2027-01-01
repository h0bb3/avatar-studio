/**
 * Checks that ears are whole: no sheet of skin may be folded over another. The registrations of the scans once laid the top
 * of the rim double and tore the front of the lobe, in the average head and in every face made from it (t1599).
 *
 *   node tools/check-ears.mjs [gnm_identity.bin]     verify.mjs runs it too
 */
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const ASSETS = new URL('../public/assets/', import.meta.url);

/** Edges in both ears where the skin turns more than 90 degrees: on the `average` head, and on 40 random ones the `usual` and `most`. */
export function checkEars(file = new URL('gnm_identity.bin', ASSETS)) {
  const meta = JSON.parse(fs.readFileSync(new URL('gnm_meta.json', ASSETS))), mesh = fs.readFileSync(new URL('gnm_mesh.bin', ASSETS));
  const read = (buf, offset, count, Type) => new Type(buf.buffer.slice(buf.byteOffset + offset, buf.byteOffset + offset + count * Type.BYTES_PER_ELEMENT));
  const part = ({ offset, count }, Type) => read(mesh, offset, count, Type);
  const own = part(meta.parts.skin.renderToOrig, Uint16Array), base = part(meta.canonical.positions, Float32Array);
  const faces = part(meta.parts.skin.indices, Uint32Array).map((v) => own[v]);

  // The average head and the learned modes, read as gnmModel.js reads them
  const id = fs.readFileSync(file), K = id.readUInt32LE(0), n = id.readUInt32LE(4) * 3, joints = 8 + K * 52;
  const step = id.readFloatLE(joints + 48) / 32767, mean = read(id, joints + 52, n, Int16Array), modes = joints + 52 + n * 2 + ((n * 2) % 4);
  const learned = Array.from({ length: 64 }, (_, k) => ({ step: id.readFloatLE(8 + k * 4) / 32767, moves: read(id, modes + k * n * 2, n, Int16Array) }));

  const { points } = JSON.parse(fs.readFileSync(new URL('semantic_sliders.json', ASSETS))).ears;
  const mirror = part(meta.canonical.mirrorIndices, Uint16Array), ear = new Set(points.flatMap((o) => [o, mirror[o]]));
  const corners = [...ear].flatMap((o) => [o * 3, o * 3 + 1, o * 3 + 2]), edges = new Map();
  for (let t = 0; t < faces.length; t += 3) {
    const f = [faces[t] * 3, faces[t + 1] * 3, faces[t + 2] * 3];
    if (!f.every((v) => ear.has(v / 3))) continue;
    f.forEach((a, k) => { const b = f[(k + 1) % 3], key = Math.min(a, b) * 1e6 + Math.max(a, b); edges.set(key, [...(edges.get(key) || []), f]); });
  }
  const pairs = [...edges.values()].filter((e) => e.length === 2);
  const facing = (P, [a, b, c]) => {
    const u = [0, 1, 2].map((k) => P[b + k] - P[a + k]), v = [0, 1, 2].map((k) => P[c + k] - P[a + k]);
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  };
  const folded = (P) => pairs.filter(([a, b]) => { const p = facing(P, a), q = facing(P, b); return p[0] * q[0] + p[1] * q[1] + p[2] * q[2] < 0; }).length;

  let seed = 1;
  const random = () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647; };
  const head = (spread) => {
    const P = new Float64Array(n), w = learned.map(() => spread * Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random()));
    for (const i of corners) { P[i] = base[i] + mean[i] * step; learned.forEach((m, k) => { P[i] += w[k] * m.step * m.moves[i]; }); }
    return P;
  };
  const others = Array.from({ length: 40 }, () => folded(head(0.8))).sort((a, b) => a - b);
  return { edges: pairs.length, average: folded(head(0)), usual: others[20], most: others[39] };
}

/** 6, 5 and 13 now, in the fold behind the ear and at the canal. The folded ears had 58, 70 and 352. */
export const earsOk = ({ edges, average, usual, most }) => edges > 2500 && average <= 12 && usual <= 15 && most <= 35;

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const found = checkEars(process.argv[2]);
  console.log(earsOk(found) ? 'PASS' : 'FAIL', JSON.stringify(found));
  process.exitCode = earsOk(found) ? 0 : 1;
}
