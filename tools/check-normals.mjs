/**
 * Checks that evening out the skin's normals (`calmNormals` in src/rig/finer.js) does not make them lean. The net of the
 * average head is laid on a smooth ellipsoid, where the right normal of every point is known. Where the net goes from large
 * triangles to small ones halfway along the jaw, points once leaned by up to 1.4 degrees in a row, and the edge of the
 * light bent there like a corner (t1588).
 *
 *   node tools/check-normals.mjs     verify.mjs runs it too
 */
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { calmNormals } from '../src/rig/finer.js';

const ASSETS = new URL('../public/assets/', import.meta.url);

/** Which way every point faces, as the rig reckons it: the triangles round it, each by its size. */
function facing(faces, P) {
  const N = new Float32Array(P.length);
  for (let t = 0; t < faces.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => faces[t + k] * 3), u = [0, 1, 2].map((k) => P[b + k] - P[a + k]), v = [0, 1, 2].map((k) => P[c + k] - P[a + k]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (const i of [a, b, c]) for (let k = 0; k < 3; k++) N[i + k] += n[k];
  }
  for (let i = 0; i < N.length; i += 3) { const len = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1; for (let k = 0; k < 3; k++) N[i + k] /= len; }
  return N;
}

/** How far the normals of the jaw lie from the right ones, in degrees: `mean`, `most`, and the number of `points`. */
export function checkNormals() {
  const meta = JSON.parse(fs.readFileSync(new URL('gnm_meta.json', ASSETS))), mesh = fs.readFileSync(new URL('gnm_mesh.bin', ASSETS));
  const read = ({ offset, count }, Type) => new Type(mesh.buffer.slice(mesh.byteOffset + offset, mesh.byteOffset + offset + count * Type.BYTES_PER_ELEMENT));
  const own = read(meta.parts.skin.renderToOrig, Uint16Array), base = read(meta.canonical.positions, Float32Array);
  const faces = read(meta.parts.skin.indices, Uint32Array).map((v) => own[v]);
  // The average head, read as gnmModel.js reads it
  const identity = fs.readFileSync(new URL('gnm_identity.bin', ASSETS)), joints = 8 + identity.readUInt32LE(0) * 52, scale = identity.readFloatLE(joints + 48) / 32767;
  const head = base.map((v, i) => v + identity.readInt16LE(joints + 52 + i * 2) * scale);

  const middle = [0, 0.27, 0.02], size = [0.075, 0.11, 0.095];       // of a head, in metres
  const P = new Float32Array(head.length), right = new Float32Array(head.length);
  for (let i = 0; i < head.length; i += 3) {
    const d = middle.map((m, k) => head[i + k] - m), far = Math.hypot(...d.map((x, k) => x / size[k])), n = d.map((x, k) => x / size[k] ** 2), len = Math.hypot(...n);
    for (let k = 0; k < 3; k++) { P[i + k] = middle[k] + d[k] / far; right[i + k] = n[k] / len; }
  }
  const N = facing(faces, P), outward = facing(faces, head);
  calmNormals(faces, head)(N);       // weighed on the average head and used on another shape, as in the rig

  let sum = 0, most = 0, points = 0;
  for (const o of new Set(faces)) {
    const i = o * 3, [x, y, z] = [head[i], head[i + 1], head[i + 2]];
    if (Math.abs(x) < 0.03 || y < 0.19 || y > 0.235 || z < 0.03) continue;       // both sides of the jaw, chin and ears left out
    if (outward[i] * right[i] + outward[i + 1] * right[i + 1] + outward[i + 2] * right[i + 2] < 0) continue;       // the inside of the mouth
    const off = (Math.acos(Math.min(1, N[i] * right[i] + N[i + 1] * right[i + 1] + N[i + 2] * right[i + 2])) * 180) / Math.PI;
    sum += off; most = Math.max(most, Number.isFinite(off) ? off : 180); points++;
  }
  return { points, mean: sum / points, most };
}

/**
 * 0.16 and 0.45 degrees now: the net's own unevenness on a round shape. Alike weights give 0.46 and 1.44, no evening 0.28
 * and 1.06, and the nearest miss of five wrong formulas (the two sides of a triangle mixed up) 0.27 and 0.74.
 */
export const normalsOk = ({ points, mean, most }) => points > 400 && mean < 0.22 && most < 0.65;

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const found = checkNormals();
  console.log(normalsOk(found) ? 'PASS' : 'FAIL', JSON.stringify(found));
  process.exitCode = normalsOk(found) ? 0 : 1;
}
