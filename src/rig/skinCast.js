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
 * place the line meets the triangles, the largest first: `at` along the axis, and `out`, 1 where the skin faces that way and -1 where it faces the other.
 */
export function linesAlong(axis, pos, triangles, cell = 0.003) {
  const [u, v] = [0, 1, 2].filter((a) => a !== axis);
  const key = (a, b) => (a + 500) * 1000 + b + 500;
  const cells = new Map();
  // For every triangle: a corner (u, v, along), the two edges from it, its area seen along the axis, and `out`
  const flat = new Float64Array(triangles.length / 3 * 11);
  for (let i = 0, f = 0; i < triangles.length; i += 3, f += 11) {
    const [p, q, r] = [triangles[i] * 3, triangles[i + 1] * 3, triangles[i + 2] * 3];
    const [u0, u1, u2, v0, v1, v2, w0] = [pos[p + u], pos[q + u], pos[r + u], pos[p + v], pos[q + v], pos[r + v], pos[p + axis]];
    const area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
    if (Math.abs(area) < 1e-14) continue;
    const [w1, w2] = [pos[q + axis] - w0, pos[r + axis] - w0];
    const whole = Math.hypot(area, (v1 - v0) * w2 - (v2 - v0) * w1, w1 * (u2 - u0) - w2 * (u1 - u0));
    flat.set([u0, v0, w0, u1 - u0, v1 - v0, w1, u2 - u0, v2 - v0, w2, area, (axis === 1 ? -area : area) / whole], f);
    const last = [Math.floor(Math.max(u0, u1, u2) / cell), Math.floor(Math.max(v0, v1, v2) / cell)];
    for (let a = Math.floor(Math.min(u0, u1, u2) / cell); a <= last[0]; a++) {
      for (let b = Math.floor(Math.min(v0, v1, v2) / cell); b <= last[1]; b++) {
        const k = key(a, b);
        if (cells.has(k)) cells.get(k).push(f);
        else cells.set(k, [f]);
      }
    }
  }
  return (p, q) => {
    const hits = [];
    for (const f of cells.get(key(Math.floor(p / cell), Math.floor(q / cell))) || []) {
      const [du, dv, area] = [p - flat[f], q - flat[f + 1], flat[f + 9]];
      const s = (du * flat[f + 7] - flat[f + 6] * dv) / area;
      const t = (flat[f + 3] * dv - du * flat[f + 4]) / area;
      if (s < -1e-9 || t < -1e-9 || s + t > 1 + 1e-9) continue;
      hits.push({ at: flat[f + 2] + s * flat[f + 5] + t * flat[f + 8], out: flat[f + 10] });
    }
    return hits.length > 1 ? hits.sort((a, b) => b.at - a.at) : hits;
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
