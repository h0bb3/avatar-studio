/**
 * More points where the skin bends: GNM has three to five millimetres between its points on brow, nose and cheek, and
 * seen close up the outline was a row of straight lines. An edge that bends gets a point in the middle, laid on the curve
 * that its two ends and their normals ask for (Vlachos et al. 2001, curved PN triangles). Which edges is settled once, on
 * the average head; laying the points out is two short sums each, every time the face moves.
 */

/**
 * @param {Uint32Array} index       triangles of the drawn skin
 * @param {(v: number) => number} own  the point of the head a drawn point stands for (the map's seams hold some twice)
 * @param {Float32Array} positions  of the head's points, three numbers each, in metres
 * @param {(a: number, b: number, bends: number) => boolean} choose  whether to split the edge between two of the head's
 *   points that bends this much: how far the skin lies off the straight line, in metres
 * @param {number} first            the number the first new point gets
 */
export function splitEdges(index, own, positions, choose, first) {
  const P = positions, N = new Float32Array(P.length);
  const key = (a, b) => (a < b ? a * 65536 + b : b * 65536 + a);
  const sides = new Map();      // how many triangles share an edge: the rim of the skin keeps its points
  for (let t = 0; t < index.length; t += 3) {
    const v = [own(index[t]), own(index[t + 1]), own(index[t + 2])], [a, b, c] = v.map((i) => i * 3);
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    for (const i of [a, b, c]) { N[i] += uy * vz - uz * vy; N[i + 1] += uz * vx - ux * vz; N[i + 2] += ux * vy - uy * vx; }
    for (let i = 0; i < 3; i++) { const k = key(v[i], v[(i + 1) % 3]); sides.set(k, (sides.get(k) || 0) + 1); }
  }
  const apart = (a, b) => Math.hypot(P[a * 3] - P[b * 3], P[a * 3 + 1] - P[b * 3 + 1], P[a * 3 + 2] - P[b * 3 + 2]);
  const split = new Set();
  for (const [k, n] of sides) {
    if (n < 2) continue;
    const a = Math.floor(k / 65536), b = k % 65536, i = a * 3, j = b * 3;
    const cos = (N[i] * N[j] + N[i + 1] * N[j + 1] + N[i + 2] * N[j + 2]) / (Math.hypot(N[i], N[i + 1], N[i + 2]) * Math.hypot(N[j], N[j + 1], N[j + 2]) || 1);
    if (choose(a, b, (apart(a, b) * Math.acos(Math.min(1, Math.max(-1, cos)))) / 8)) split.add(k);
  }

  const from = [], tris = [], made = new Map();
  const middle = (a, b) => {
    if (!split.has(key(own(a), own(b)))) return -1;
    const k = key(a, b);
    if (!made.has(k)) { made.set(k, first + from.length / 2); from.push(a, b); }
    return made.get(k);
  };
  for (let t = 0; t < index.length; t += 3) {
    let v = [index[t], index[t + 1], index[t + 2]], m = v.map((a, i) => middle(a, v[(i + 1) % 3]));
    const n = m.filter((x) => x >= 0).length;
    if (n === 0) { tris.push(...v); continue; }
    if (n === 3) { tris.push(v[0], m[0], m[2], m[0], v[1], m[1], m[2], m[1], v[2], m[0], m[1], m[2]); continue; }
    // Turned so that the first edge is split, and with two of them the last one is not
    const turn = n === 1 ? m.findIndex((x) => x >= 0) : (m.findIndex((x) => x < 0) + 1) % 3;
    v = v.map((_, i) => v[(i + turn) % 3]); m = m.map((_, i) => m[(i + turn) % 3]);
    if (n === 1) tris.push(v[0], m[0], v[2], m[0], v[1], v[2]);
    else tris.push(m[0], v[1], m[1], v[0], m[0], m[1], v[0], m[1], v[2]);
  }
  const ends = Uint32Array.from(from), count = ends.length / 2;

  /** Gives the new points the mean of their ends, for any value the points have. */
  function mean(values, size) {
    for (let k = 0, o = first * size; k < count; k++) {
      const a = ends[k * 2] * size, b = ends[k * 2 + 1] * size;
      for (let i = 0; i < size; i++) values[o++] = (values[a + i] + values[b + i]) / 2;
    }
    return values;
  }

  /**
   * Lays the new points on the curve between their ends. They face halfway between them: the curve's own normal made
   * every unevenness of the scans a dent in the light.
   */
  function curve(p, n) {
    for (let k = 0, o = first * 3; k < count; k++, o += 3) {
      const a = ends[k * 2] * 3, b = ends[k * 2 + 1] * 3;
      const x = p[b] - p[a], y = p[b + 1] - p[a + 1], z = p[b + 2] - p[a + 2];
      const ax = n[a], ay = n[a + 1], az = n[a + 2], bx = n[b], by = n[b + 1], bz = n[b + 2];
      const da = x * ax + y * ay + z * az, db = -(x * bx + y * by + z * bz);
      p[o] = (p[a] + p[b]) / 2 - (da * ax + db * bx) / 8;
      p[o + 1] = (p[a + 1] + p[b + 1]) / 2 - (da * ay + db * by) / 8;
      p[o + 2] = (p[a + 2] + p[b + 2]) / 2 - (da * az + db * bz) / 8;
      const nx = ax + bx, ny = ay + by, nz = az + bz, len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
      n[o] = nx / len; n[o + 1] = ny / len; n[o + 2] = nz / len;
    }
  }

  return { count, index: Uint32Array.from(tris), mean, curve };
}

/**
 * Evens out which way the points of flat skin face, among their neighbours: the scans leave each of them a tenth of a
 * millimetre out of place, and on a cheek the light showed that as small flat fields. Where the skin bends (lips, nostrils,
 * the edge of an ear) nothing changes.
 *
 * @param {Uint32Array} index       triangles between points of the head
 * @param {Float32Array} positions  of the average head
 * @returns {(normals: Float32Array) => void}
 */
export function calmNormals(index, positions, rounds = 3) {
  const P = positions, N = new Float32Array(P.length), near = new Map();
  for (let t = 0; t < index.length; t += 3) {
    const v = [index[t], index[t + 1], index[t + 2]], [a, b, c] = v.map((i) => i * 3);
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    for (const i of [a, b, c]) { N[i] += uy * vz - uz * vy; N[i + 1] += uz * vx - ux * vz; N[i + 2] += ux * vy - uy * vx; }
    for (const i of v) { if (!near.has(i)) near.set(i, new Set()); for (const j of v) if (j !== i) near.get(i).add(j); }
  }
  const at = [], share = [], start = [0], next = [];
  for (const [i, set] of near) {
    let bends = 0;      // degrees to the neighbours, on the average
    for (const j of set) {
      const [a, b] = [i * 3, j * 3], len = Math.hypot(N[a], N[a + 1], N[a + 2]) * Math.hypot(N[b], N[b + 1], N[b + 2]) || 1;
      bends += (Math.acos(Math.min(1, (N[a] * N[b] + N[a + 1] * N[b + 1] + N[a + 2] * N[b + 2]) / len)) * 180) / Math.PI / set.size;
    }
    const w = Math.min(1, Math.max(0, (14 - bends) / 6));
    if (!w) continue;
    at.push(i * 3); share.push(w); next.push(...[...set].map((j) => j * 3)); start.push(next.length);
  }
  const points = Uint32Array.from(at), shares = Float32Array.from(share), starts = Uint32Array.from(start), nexts = Uint32Array.from(next);
  const out = new Float32Array(points.length * 3);
  return (n) => {
    for (let round = 0; round < rounds; round++) {
      for (let k = 0; k < points.length; k++) {
        let x = 0, y = 0, z = 0;
        for (let q = starts[k]; q < starts[k + 1]; q++) { const j = nexts[q]; x += n[j]; y += n[j + 1]; z += n[j + 2]; }
        const i = points[k], w = shares[k], m = w / (starts[k + 1] - starts[k]);
        x = n[i] * (1 - w / 2) + (x * m) / 2; y = n[i + 1] * (1 - w / 2) + (y * m) / 2; z = n[i + 2] * (1 - w / 2) + (z * m) / 2;
        const len = Math.sqrt(x * x + y * y + z * z) || 1;
        out[k * 3] = x / len; out[k * 3 + 1] = y / len; out[k * 3 + 2] = z / len;
      }
      for (let k = 0; k < points.length; k++) { const i = points[k]; n[i] = out[k * 3]; n[i + 1] = out[k * 3 + 1]; n[i + 2] = out[k * 3 + 2]; }
    }
  };
}
