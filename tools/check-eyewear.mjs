/**
 * Spectacles rest on the head. The pads lie flat against the nose, the temples reach the ears, and nothing cuts into the
 * skin. Measured from every point of every piece to the nearest place on the skin.
 */
import { EYEWEAR_STYLES } from '../src/api/eyewearStyles.js';

const PRESETS = ['nordicStudio', 'elin', 'silverSage', 'warmEditorial', 'eastAsianPortrait', 'afroTexturedStudio', 'androgynousMinimal', 'leila', 'amara'];
const NOSES = [{ noseWidth: 1 }, { noseWidth: -1 }, { noseBridge: 1 }, { noseBridge: -1 }, { noseLength: 1, eyeSpacing: -1 }, { eyeDepth: 1, browRidge: 1 }];
const FRAMES = [{}, { size: 0.7 }, { size: 1.3 }, { lensHeight: 1.5 }, { lensHeight: 0.6 }, { thickness: 2 }, { thickness: 0.5 }, { height: 1 }, { height: -1 }, { size: 0.7, lensHeight: 0.6 }, { size: 1.3, lensHeight: 1.5 }];
const CROOKED = [{ asymmetry: 1, noseDeviation: 1, eyeHeightAsym: -1 }, { asymmetry: 1, asymmetrySeed: 5, noseDeviation: -1, eyeHeightAsym: 1 }];

/** In the page: how far the points of each piece are from the skin, in millimetres and below 0 inside it. Nothing is looked for beyond 5.
 * `above`: how far a temple hangs straight over skin that faces up, the top of an ear's root. */
export function eyewearDistances({ pieces, head, index }) {
  const cell = 0.005;
  const key = (x, y, z) => ((x + 512) * 1024 + y + 512) * 1024 + z + 512;
  const at = (i) => [head[i * 3], head[i * 3 + 1], head[i * 3 + 2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const normals = new Float64Array(head.length);
  const cells = new Map();
  const tops = []; // skin flat enough to carry something, as the top of an ear's root is and the side of the head is not
  for (let t = 0; t < index.length; t += 3) {
    const corners = [at(index[t]), at(index[t + 1]), at(index[t + 2])];
    const [u, v] = [sub(corners[1], corners[0]), sub(corners[2], corners[0])];
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    if (n[1] > 0.35 * Math.hypot(...n)) tops.push(t);
    for (let k = 0; k < 3; k++) for (let a = 0; a < 3; a++) normals[index[t + k] * 3 + a] += n[a];
    const [low, high] = [Math.min, Math.max].map((f, side) => [0, 1, 2].map((a) => Math.floor((f(...corners.map((c) => c[a])) + (side ? cell : -cell)) / cell)));
    for (let x = low[0]; x <= high[0]; x++) {
      for (let y = low[1]; y <= high[1]; y++) {
        for (let z = low[2]; z <= high[2]; z++) {
          const k = key(x, y, z);
          if (cells.has(k)) cells.get(k).push(t);
          else cells.set(k, [t]);
        }
      }
    }
  }
  /** The nearest place on a triangle as weights of its corners (Ericson, Real-Time Collision Detection). */
  const nearest = (p, a, b, c) => {
    const [ab, ac, ap, bp, cp] = [sub(b, a), sub(c, a), sub(p, a), sub(p, b), sub(p, c)];
    const [d1, d2, d3, d4, d5, d6] = [dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)];
    if (d1 <= 0 && d2 <= 0) return [1, 0, 0];
    if (d3 >= 0 && d4 <= d3) return [0, 1, 0];
    if (d6 >= 0 && d5 <= d6) return [0, 0, 1];
    const [va, vb, vc] = [d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2];
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return [1 - d1 / (d1 - d3), d1 / (d1 - d3), 0];
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return [1 - d2 / (d2 - d6), 0, d2 / (d2 - d6)];
    if (va <= 0 && d4 >= d3 && d5 >= d6) return [0, 1 - (d4 - d3) / (d4 - d3 + d5 - d6), (d4 - d3) / (d4 - d3 + d5 - d6)];
    return [va / (va + vb + vc), vb / (va + vb + vc), vc / (va + vb + vc)];
  };
  const distance = (p) => {
    let [best, sign] = [Infinity, 1];
    for (const t of cells.get(key(...p.map((v) => Math.floor(v / cell)))) || []) {
      const ids = [index[t], index[t + 1], index[t + 2]];
      const corners = ids.map(at);
      const w = nearest(p, ...corners);
      const away = sub(p, [0, 1, 2].map((a) => w[0] * corners[0][a] + w[1] * corners[1][a] + w[2] * corners[2][a]));
      const d = Math.hypot(...away);
      if (d >= best) continue;
      best = d;
      const n = [0, 1, 2].map((a) => ids.reduce((sum, id, k) => sum + (w[k] * normals[id * 3 + a]) / (Math.hypot(...normals.subarray(id * 3, id * 3 + 3)) || 1), 0));
      sign = dot(away, n) < 0 ? -1 : 1;
    }
    return best < cell ? best * sign * 1000 : Infinity;
  };
  /** Is a point inside the head? The skin is folded in places, where its nearest triangle says the opposite, so all of it is asked. */
  const inside = (p) => {
    let angle = 0;
    for (let t = 0; t < index.length; t += 3) {
      const [a, b, c] = [sub(at(index[t]), p), sub(at(index[t + 1]), p), sub(at(index[t + 2]), p)];
      const [la, lb, lc] = [Math.hypot(...a), Math.hypot(...b), Math.hypot(...c)];
      const volume = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
      angle += 2 * Math.atan2(volume, la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb);
    }
    return angle > 2 * Math.PI;
  };
  /** How far down from a point the nearest of `tops` is. */
  const drop = ([x, y, z]) => {
    let least = Infinity;
    for (const t of tops) {
      const [a, b, c] = [index[t] * 3, index[t + 1] * 3, index[t + 2] * 3];
      if (Math.min(head[a], head[b], head[c]) > x || Math.max(head[a], head[b], head[c]) < x) continue;
      if (Math.min(head[a + 2], head[b + 2], head[c + 2]) > z || Math.max(head[a + 2], head[b + 2], head[c + 2]) < z) continue;
      const [u1, w1, u2, w2] = [head[b] - head[a], head[b + 2] - head[a + 2], head[c] - head[a], head[c + 2] - head[a + 2]];
      const area = w1 * u2 - u1 * w2;
      const [h1, h2] = [head[b + 1] - head[a + 1], head[c + 1] - head[a + 1]];
      const [s, r] = [((z - head[a + 2]) * u2 - (x - head[a]) * w2) / area, (w1 * (x - head[a]) - u1 * (z - head[a + 2])) / area];
      if (s < 0 || r < 0 || s + r > 1) continue;
      const gap = (y - head[a + 1] - s * h1 - r * h2) * 1000;
      // Skin above the point counts only when the point is in it, and not when it hangs over it as the ear does over a temple's end
      if (gap > -2 && gap < least && (gap > 0 || inside([x, y, z]))) least = gap;
    }
    return least;
  };
  return pieces.map(({ part, points }) => {
    const all = [];
    for (let i = 0; i < points.length; i += part === 'pad' ? 3 : 9) {
      const p = [points[i], points[i + 1], points[i + 2]];
      const d = distance(p);
      all.push(d < -0.3 && !inside(p) ? -d : d);
    }
    return {
      part,
      least: Math.min(...all),
      above: part === 'temple' ? Math.min(...Array.from({ length: points.length / 3 }, (_, i) => drop(points.slice(i * 3, i * 3 + 3)))) : 0,
      close: all.filter((d) => d < 0.25).length / all.length,
    };
  });
}

/** What is wrong with a frame, in words. */
export function eyewearFaults(pieces) {
  // Skin gives way a little under a pad and behind an ear, and not under a rim
  const deepest = { pad: -0.4, temple: -0.9 };
  return pieces.flatMap(({ part, least, above, close }) => [
    least < (deepest[part] ?? -0.05) && `${part} ${least.toFixed(2)} mm into the skin`,
    part === 'pad' && close < 0.25 && `only ${Math.round(close * 100)} % of a pad touches the nose`,
    part === 'temple' && above > 1 && `temple ${above.toFixed(1)} mm above the ear`,
  ]).filter(Boolean);
}

export async function checkEyewear(page, { assertCheck }) {
  const wear = async (list) => page.evaluate((cases, source) => {
    const s = window.__avatarStudio;
    const distances = new Function(`return ${source}`)();
    return cases.map(({ preset, sliders, asymmetry, eyewear }) => {
      s.applyPreset(preset);
      if (sliders) s.setSemanticSliders(sliders);
      if (asymmetry) s.setAsymmetry(asymmetry);
      s.setEyewear({ style: 'none', size: 1, lensHeight: 1, thickness: 1, height: 0, ...eyewear });
      return { name: JSON.stringify({ preset, ...sliders, ...asymmetry, ...eyewear }), pieces: distances(s.getEyewearFit()) };
    });
  }, list, eyewearDistances.toString());
  const styles = Object.keys(EYEWEAR_STYLES).filter((id) => id !== 'none');
  const cases = [
    ...PRESETS.flatMap((preset) => styles.map((style) => ({ preset, eyewear: { style } }))),
    ...NOSES.map((sliders, i) => ({ preset: 'nordicStudio', sliders, eyewear: { style: styles[i % styles.length] } })),
    ...FRAMES.map((eyewear, i) => ({ preset: PRESETS[i % PRESETS.length], eyewear: { style: styles[i % styles.length], ...eyewear } })),
    ...CROOKED.flatMap((asymmetry) => ['round', 'classic'].map((style) => ({ preset: 'afroTexturedStudio', asymmetry, eyewear: { style } }))),
  ];
  const results = await wear(cases);
  const faults = results.map(({ name, pieces }) => ({ name, faults: eyewearFaults(pieces) })).filter((r) => r.faults.length);
  const pads = results.flatMap((r) => r.pieces.filter((p) => p.part === 'pad'));
  assertCheck('eyewear_rests_on_nose_and_ears', faults.length === 0 && pads.length === cases.length * 2, { frames: results.length, pads: pads.length, leastOfAPadTouching: Number(Math.min(...pads.map((p) => p.close)).toFixed(2)), faults: faults.slice(0, 6) });
  await page.evaluate(() => {
    window.__avatarStudio.setEyewear({ style: 'none' });
    window.__avatarStudio.applyPreset('nordicStudio');
  });
}
