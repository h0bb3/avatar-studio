/**
 * Avatar Studio — everybody's own teeth.
 *
 * The head model has one set of 32 teeth for everyone. Each tooth is a piece of its own, so here it is turned,
 * tilted and shifted around its root, and made longer or shorter from its edge up, since the edge has to meet the lip. Which tooth goes where follows the face's seed.
 */

function noise(seed) {
  let h = (Math.floor(seed * 7919) ^ 0x2545f491) >>> 0;
  return () => {
    h = (h + 0x6d2b79f5) >>> 0;
    let t = Math.imul(h ^ (h >>> 15), 1 | h);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (((t ^ (t >>> 14)) >>> 0) / 4294967296) * 2 - 1;
  };
}

/** The teeth of one jaw, from right to left: their vertices and their own axes (out of the mouth, along the row). */
function findTeeth({ renderToOrig, indices, geom }, at, upper) {
  const mask = geom.attributes.toothMask;
  const parent = new Map();
  const root = (v) => { while (parent.get(v) !== v) v = parent.get(v); return v; };
  for (let i = 0; i < renderToOrig.length; i++) if (mask.getX(i) > 0.5) parent.set(renderToOrig[i], renderToOrig[i]);
  for (let i = 0; i < indices.length; i += 3) {
    const tri = [0, 1, 2].map((k) => renderToOrig[indices[i + k]]).filter((v) => parent.has(v));
    for (let k = 1; k < tri.length; k++) parent.set(root(tri[k]), root(tri[0]));
  }
  const pieces = new Map();
  for (const v of parent.keys()) {
    const r = root(v);
    if (!pieces.has(r)) pieces.set(r, []);
    pieces.get(r).push(v);
  }
  return [...pieces.values()].filter((p) => p.length > 20).map((verts) => {
    const c = [0, 1, 2].map((a) => verts.reduce((s, v) => s + at[v * 3 + a], 0) / verts.length);
    const len = Math.hypot(c[0], c[2] - 0.085);
    const out = [c[0] / len, (c[2] - 0.085) / len]; // x and z
    const ys = verts.map((v) => at[v * 3 + 1]);
    const across = verts.map((v) => (at[v * 3] - c[0]) * out[1] - (at[v * 3 + 2] - c[2]) * out[0]);
    return {
      verts, upper, out, x: c[0], z: c[2],
      gum: upper ? Math.max(...ys) : Math.min(...ys), edge: upper ? Math.min(...ys) : Math.max(...ys),
      half: Math.max(...across.map(Math.abs)),
    };
  }).sort((a, b) => a.x - b.x);
}

/**
 * @param jaws `{ upper, lower }`: the parts of the head mesh
 * @param at their positions in the template
 */
export function createTeeth(jaws, at) {
  const teeth = [];
  for (const [name, part] of Object.entries(jaws)) {
    const own = findTeeth(part, at, name === 'upper');
    // For the shader: where on its tooth a point is (across -1 to 1, from gum to edge 0 to 1) and which tooth
    const where = new Float32Array(part.renderToOrig.length * 3);
    const byVert = new Map(own.flatMap((t, k) => t.verts.map((v) => [v, [t, k]])));
    part.renderToOrig.forEach((v, i) => {
      const hit = byVert.get(v);
      if (!hit) return;
      const [t, k] = hit;
      where[i * 3] = ((at[v * 3] - t.x) * t.out[1] - (at[v * 3 + 2] - t.z) * t.out[0]) / t.half;
      where[i * 3 + 1] = (at[v * 3 + 1] - t.gum) / (t.edge - t.gum);
      where[i * 3 + 2] = k + (t.upper ? 1 : 21);
    });
    part.geom.setAttribute('aTooth', new part.geom.attributes.position.constructor(where, 3));
    // Number from the middle: 0 central incisor, 1 lateral, 2 canine ...
    for (const side of [own.filter((t) => t.x < 0).reverse(), own.filter((t) => t.x >= 0)]) side.forEach((t, n) => { t.n = n; });
    teeth.push(...own);
  }

  /** Moves the teeth in `rest`. crooked 0 to 1, size -1 to 1. */
  return function shape(rest, { crooked = 0, size = 0, seed = 1 }) {
    const rnd = noise(seed);
    // What a person's teeth have in common, left and right
    const long = [0, 1, 2, 3, 4, 5, 6, 7].map((n) => (n < 3 ? rnd() * 0.09 : rnd() * 0.03));
    long[1] -= 0.05; // the lateral incisor is the shorter one
    const wide = 1.02 + rnd() * 0.025;
    const eye = rnd();
    for (const t of teeth) {
      const [yaw, tilt, lean, push, drop, slide] = [rnd(), rnd(), rnd(), rnd(), rnd(), rnd()];
      const front = t.n < 3 ? 1 : 0.4;
      const amount = crooked * front * (t.upper ? 1 : 1.35);
      const a = yaw * 0.28 * amount, b = tilt * 0.16 * amount, l = lean * 0.10 * amount;
      const [ox, oz] = t.out, tx = oz, tz = -ox;
      const c = [0, 1, 2].map((k) => t.verts.reduce((s, v) => s + rest[v * 3 + k], 0) / t.verts.length);
      const up = t.upper ? 1 : -1;
      const tall = Math.abs(t.gum - t.edge);
      const sy = 1 + size * 0.16 + (0.35 + 0.65 * crooked) * long[Math.min(t.n, 7)];
      const gum = c[1] + up * tall * 0.5;
      const lift = up * tall * (sy - 1) + drop * 0.0007 * amount;
      const sw = wide * (1 + size * 0.05);
      const blunt = t.n === 2 ? 0.35 + 0.25 * eye : 0; // how worn the point of the canine is
      for (const v of t.verts) {
        const dx = rest[v * 3] - c[0], dz = rest[v * 3 + 2] - c[2];
        let y = rest[v * 3 + 1] - gum;
        const tip = -y * up - tall * 0.24;
        if (tip > 0) y += up * tip * blunt;
        y *= sy;
        let o = dx * ox + dz * oz, s = (dx * tx + dz * tz) * sw;
        [o, s] = [o * Math.cos(a) - s * Math.sin(a), o * Math.sin(a) + s * Math.cos(a)];
        o += -y * up * b + (push - 1) * 0.0005 * amount;
        s += -y * up * l + slide * 0.00025 * amount;
        rest[v * 3] = c[0] + ox * o + tx * s;
        rest[v * 3 + 2] = c[2] + oz * o + tz * s;
        rest[v * 3 + 1] = gum + y + lift;
      }
    }
  };
}
