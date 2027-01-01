/**
 * Where straight lines go through the skin. Glasses rest on the head, and its points lie three millimetres apart at the
 * nose, so the nearest point says too little.
 */

/** The triangles of `index` with a corner for which `keep(x, y, z)` holds. */
export function trianglesNear(pos, index, keep) {
  const kept = (i) => keep(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
  const out = [];
  for (let t = 0; t < index.length; t += 3) {
    if (kept(index[t]) || kept(index[t + 1]) || kept(index[t + 2])) out.push(index[t], index[t + 1], index[t + 2]);
  }
  return out;
}

/**
 * Lines along one axis (0 x, 1 y, 2 z). The answer is a function of the two other coordinates, in order, and gives every
 * place the line meets the triangles, the largest first: `at` along the axis, and `out`, above 0 where the skin faces that way.
 */
export function linesAlong(axis, pos, triangles, cell = 0.002) {
  const [u, v] = [0, 1, 2].filter((a) => a !== axis);
  const key = (a, b) => (a + 500) * 1000 + b + 500;
  const cells = new Map();
  const of = (i, a) => pos[triangles[i] * 3 + a];
  for (let i = 0; i < triangles.length; i += 3) {
    const [u0, u1, u2, v0, v1, v2] = [of(i, u), of(i + 1, u), of(i + 2, u), of(i, v), of(i + 1, v), of(i + 2, v)];
    const last = [Math.floor(Math.max(u0, u1, u2) / cell), Math.floor(Math.max(v0, v1, v2) / cell)];
    for (let a = Math.floor(Math.min(u0, u1, u2) / cell); a <= last[0]; a++) {
      for (let b = Math.floor(Math.min(v0, v1, v2) / cell); b <= last[1]; b++) {
        const k = key(a, b);
        if (cells.has(k)) cells.get(k).push(i);
        else cells.set(k, [i]);
      }
    }
  }
  return (p, q) => {
    const hits = [];
    for (const i of cells.get(key(Math.floor(p / cell), Math.floor(q / cell))) || []) {
      const [u0, v0, w0] = [of(i, u), of(i, v), of(i, axis)];
      const [a1, b1, a2, b2] = [of(i + 1, u) - u0, of(i + 1, v) - v0, of(i + 2, u) - u0, of(i + 2, v) - v0];
      const area = a1 * b2 - a2 * b1;
      if (Math.abs(area) < 1e-14) continue;
      const s = ((p - u0) * b2 - a2 * (q - v0)) / area;
      const t = (a1 * (q - v0) - (p - u0) * b1) / area;
      if (s < -1e-9 || t < -1e-9 || s + t > 1 + 1e-9) continue;
      hits.push({ at: w0 + s * (of(i + 1, axis) - w0) + t * (of(i + 2, axis) - w0), out: axis === 1 ? -area : area });
    }
    return hits.sort((a, b) => b.at - a.at);
  };
}

/** How far along `d` from `o` (three numbers each) the nearest skin that faces the line is, behind `o` too. */
export function castAt(pos, triangles, o, d) {
  let best = Infinity;
  for (let i = 0; i < triangles.length; i += 3) {
    const [a, b, c] = [triangles[i] * 3, triangles[i + 1] * 3, triangles[i + 2] * 3];
    const e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2];
    const e2x = pos[c] - pos[a], e2y = pos[c + 1] - pos[a + 1], e2z = pos[c + 2] - pos[a + 2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const det = -(d[0] * nx + d[1] * ny + d[2] * nz);
    if (det < 1e-14) continue;
    const sx = o[0] - pos[a], sy = o[1] - pos[a + 1], sz = o[2] - pos[a + 2];
    const qx = sy * d[2] - sz * d[1], qy = sz * d[0] - sx * d[2], qz = sx * d[1] - sy * d[0];
    const s = (e2x * qx + e2y * qy + e2z * qz) / det, t = -(e1x * qx + e1y * qy + e1z * qz) / det;
    if (s >= 0 && t >= 0 && s + t <= 1) best = Math.min(best, (sx * nx + sy * ny + sz * nz) / det);
  }
  return best;
}
