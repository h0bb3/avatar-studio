/**
 * The point on the front of the head at `(x, y)` of the resting head model, as
 * three vertices and weights, so that it follows the face when it changes shape.
 */
let cache = null;

function frontTriangles(basePos, renderToOrig, indices) {
  if (cache?.basePos === basePos) return cache.list;
  const list = [];
  for (let t = 0; t < indices.length; t += 3) {
    const v = [0, 1, 2].map((k) => renderToOrig[indices[t + k]]);
    const [a, b, c] = v.map((i) => [basePos[i * 3], basePos[i * 3 + 1], basePos[i * 3 + 2]]);
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    // The forehead and brow region is all that is asked for
    if (area > 1e-10 && Math.min(a[2], b[2], c[2]) > 0.02 && Math.max(a[1], b[1], c[1]) > 0.29) list.push({ v, a, b, c, area });
  }
  cache = { basePos, list };
  return list;
}

export function bindFrontPoint(basePos, renderToOrig, indices, x, y) {
  let best = null;
  let bestZ = -Infinity;
  for (const { v, a, b, c, area } of frontTriangles(basePos, renderToOrig, indices)) {
    const w1 = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / area;
    const w2 = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / area;
    const w0 = 1 - w1 - w2;
    if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
    const z = w0 * a[2] + w1 * b[2] + w2 * c[2];
    if (z > bestZ) {
      bestZ = z;
      best = { verts: v, weights: [w0, w1, w2] };
    }
  }
  return best;
}
