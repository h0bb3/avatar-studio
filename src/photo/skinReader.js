/**
 * The skin controls that make the avatar's skin look like the skin in the photos.
 *
 * A photo is skin times light. The skin model (skinComposer.js) says how skin varies between
 * people, and light on a face varies slowly with where the surface points. So the controls, the
 * variation maps and the light of each photo are solved together, in log colour, by least squares.
 * What a control cannot explain, such as hair, glasses, highlights and cast shadows, is weighed down.
 */
import { buildRotationYXZ, HEAD_PIVOT } from './landmarkMap.js';
import { computeSkinNormals, deformCanonicalPositions } from './albedoProjector.js';
import { skinFromControls } from '../render/skinComposer.js';

const LIN = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// How bright cameras make things look: a little brighter than the skin itself, and they lift dark faces
const EXPOSURE = { mean: 0.45, sd: 0.4 };
const LIGHT = 11; // brightness, two of colour, eight of direction
const SHADED_ROWS = 3; // of the five rows of points on each lip, from the inside: with two, a smile's teeth still count as lip

function solve(A, b, n) {
  for (let i = 0; i < n; i++) { // Cholesky, in place
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / A[j * n + j];
    }
  }
  const x = Float64Array.from(b);
  for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) x[i] -= A[i * n + k] * x[k]; x[i] /= A[i * n + i]; }
  for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) x[i] -= A[k * n + i] * x[k]; x[i] /= A[i * n + i]; }
  return x;
}

/** Inverse of a correlation matrix, kept away from the singular. */
function inverse(C) {
  const m = C.length;
  const A = Float64Array.from(C.flatMap((r, i) => r.map((v, j) => (i === j ? 1.05 : v))));
  const cols = C.map((_, c) => solve(Float64Array.from(A), Float64Array.from(C, (_r, i) => (i === c ? 1 : 0)), m));
  return C.map((_, r) => cols.map((col) => col[r]));
}

/** Mean linear colour of a small square, so single pores and noise do not count. */
function patch({ data, width, height }, u, v, r) {
  if (u < r || v < r || u > width - 1 - r || v > height - 1 - r) return null;
  const c = [0, 0, 0];
  const step = Math.max(1, r / 2);
  let n = 0;
  for (let y = -r; y <= r; y += step) for (let x = -r; x <= r; x += step, n++) {
    const o = (Math.round(v + y) * width + Math.round(u + x)) * 4;
    for (let q = 0; q < 3; q++) {
      if (data[o + q] > 250) return null; // burnt out, so the colour is gone
      c[q] += LIN[data[o + q]];
    }
  }
  return c.map((s) => Math.log(Math.max(s / n, 1e-3)));
}

/**
 * @param {Array<{ imageData }>} photos with their solved `poses`
 * @param {object} model `composer.sampleModel(uvs)`: log colour of the mean and of each map per render vertex
 * @param {object} shape { sliders, identityDetail, restingFace, lights } lights: linear colour of the light per photo, or null
 * @returns {{ settings, controls, cast }} the appearance settings and the plain numbers behind them, or null when too little skin is seen
 */
export function readSkin(photos, poses, gnmData, model, { sliders, identityDetail, restingFace, lights = [] }) {
  const { basePos, skinRenderToOrig: r2o, skinIndices, mouthSock } = gnmData;
  const pos = deformCanonicalPositions(gnmData, sliders, identityDetail, restingFace);
  const norm = computeSkinNormals(pos, r2o, skinIndices);
  // Even weight per area, not per vertex
  const area = new Float32Array(r2o.length);
  for (let t = 0; t < skinIndices.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((q) => r2o[skinIndices[t + q]] * 3);
    const e = [0, 1, 2].map((q) => basePos[b + q] - basePos[a + q]);
    const f = [0, 1, 2].map((q) => basePos[c + q] - basePos[a + q]);
    const s = Math.hypot(e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]);
    for (let q = 0; q < 3; q++) area[skinIndices[t + q]] += s * 1e6;
  }
  const { names, scales, mean, maps, open, k } = model;
  const S = k; // the named properties, then the variations
  const n = S + LIGHT * photos.length;

  // Where the lips meet they lie in each other's shade, and in a smile those points land on the teeth
  const shaded = new Set([gnmData.lips.upper, gnmData.lips.lower].flatMap((lip) => lip.slice(0, SHADED_ROWS).flat()));
  const rows = []; // { w, f: Float32Array(n * 3), y: [3] }
  photos.forEach(({ imageData }, p) => {
    const pose = poses[p];
    const R = buildRotationYXZ(pose.yaw, pose.pitch, pose.roll);
    const light = lights[p];
    for (let i = 0; i < r2o.length; i++) {
      const o = r2o[i] * 3;
      const [bx, by, bz] = [Math.abs(basePos[o]), basePos[o + 1], basePos[o + 2]];
      // The face: not the brows and lashes, the scalp, the ears, the nostrils or the inside of the mouth
      if (by < 0.2 || by > 0.352 || bz < 0.03 || (mouthSock && mouthSock[i] > 0.1) || shaded.has(r2o[i])) continue;
      if (by > 0.305 && by < 0.327 && bx > 0.004 && bx < 0.062) continue;
      if (by > 0.288 && by < 0.306 && bx > 0.014 && bx < 0.050) continue;
      if (by > 0.255 && by < 0.264 && bx > 0.003 && bx < 0.013) continue;
      const N = [norm[o], norm[o + 1], norm[o + 2]];
      const nx = R[0] * N[0] + R[1] * N[1] + R[2] * N[2];
      const ny = R[3] * N[0] + R[4] * N[1] + R[5] * N[2];
      const nz = R[6] * N[0] + R[7] * N[1] + R[8] * N[2];
      if (nz < 0.3) continue;
      const [x, y, z] = [pos[o] - HEAD_PIVOT[0], pos[o + 1] - HEAD_PIVOT[1], pos[o + 2] - HEAD_PIVOT[2]];
      const s = pose.scale / Math.max(0.25, 1 - (R[6] * x + R[7] * y + R[8] * z) * (pose.invD || 0));
      const c = patch(imageData, pose.tx + s * (R[0] * x + R[1] * y + R[2] * z), pose.ty - s * (R[3] * x + R[4] * y + R[5] * z), Math.max(1, s * 0.0012));
      if (!c) continue;
      const f = new Float32Array(n * 3);
      const shade = Math.log(open[i] / (1 - 0.35 * (1 - open[i]))); // a hollow sees less light, but skin shines back into it
      const y3 = [0, 0, 0];
      for (let q = 0; q < 3; q++) {
        const row = q * n;
        const at = (m) => scales[m] * maps[(i * k + m) * 3 + q];
        y3[q] = c[q] - shade - mean[i * 3 + q] - (light ? Math.log(light[q] / light[1]) : 0);
        for (let m = 0; m < k; m++) f[row + m] = at(m);
        const L = row + S + LIGHT * p;
        f[L] = 1;
        f[L + 1] = q === 0 ? 1 : 0;
        f[L + 2] = q === 2 ? 1 : 0;
        [nx, ny, nz - 0.8, nx * ny, nx * nz, ny * nz, nx * nx - ny * ny, 3 * nz * nz - 1].forEach((g, j) => { f[L + 3 + j] = g; });
      }
      rows.push({ w: Math.min(area[i], 40) * nz, f, y: y3 });
    }
  });
  if (rows.length < 600) return null;

  // Before looking: an ordinary person. Dark skin goes with less contrast to the lips, and so on.
  const P = new Float64Array(n * n);
  const expect = new Float64Array(n);
  const inv = inverse(model.together);
  inv.forEach((r, a) => r.forEach((v, b) => { P[a * n + b] = v; }));
  for (let v = names.length; v < S; v++) P[v * n + v] = 1;
  photos.forEach((_, p) => {
    const L = S + LIGHT * p;
    const chroma = 0.12; // the white of the eye is a rough guide to the light
    expect[L] = EXPOSURE.mean;
    for (let m = 0; m < LIGHT; m++) P[(L + m) * n + L + m] = 1 / (m === 0 ? EXPOSURE.sd : m < 3 ? chroma : 0.35) ** 2;
  });
  const total = rows.reduce((s, r) => s + r.w, 0);
  // Neighbouring points say much the same, so a face counts as a few hundred measurements
  const unit = 400 / total / 0.10 ** 2;
  let x = new Float64Array(n);
  for (let round = 0; round < 9; round++) {
    const A = new Float64Array(n * n);
    const b = new Float64Array(n);
    for (const { w, f, y } of rows) {
      let e2 = 0;
      for (let q = 0; q < 3; q++) {
        let e = y[q];
        for (let j = 0; j < n; j++) e -= f[q * n + j] * x[j];
        e2 += e * e;
      }
      const trust = round ? 1 / (1 + e2 / (round < 3 ? 0.12 : 0.04)) : 1;
      const g = w * unit * trust * trust;
      for (let q = 0; q < 3; q++) for (let i = 0; i < n; i++) {
        const fi = f[q * n + i] * g;
        if (fi === 0) continue;
        b[i] += fi * y[q];
        for (let j = 0; j <= i; j++) A[i * n + j] += fi * f[q * n + j];
      }
    }
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { b[i] += P[i * n + j] * expect[j]; if (j <= i) A[i * n + j] += P[i * n + j]; }
    x = solve(A, b, n);
  }
  const controls = Object.fromEntries(names.map((name, j) => [name, Number(x[j].toFixed(2))]));
  // Colour of the light, relative to green, on average over the photos
  const cast = [0, 1, 2].map((q) => Math.exp(photos.reduce((s, _, p) => s + Math.log((lights[p]?.[q] ?? 1) / (lights[p]?.[1] ?? 1)) + (q === 1 ? 0 : x[S + LIGHT * p + (q === 0 ? 1 : 2)]), 0) / photos.length));
  return { cast, settings: skinFromControls(controls, Array.from(x.slice(names.length, S)), model.stats), controls };
}
