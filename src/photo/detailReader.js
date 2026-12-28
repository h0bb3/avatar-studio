/**
 * Wrinkles, pores, freckles, sun spots and stubble from photos.
 *
 * How strong a detail looks depends on the size of the face in the photo, its sharpness and the light.
 * So the avatar is drawn from the camera of each photo, without a trait and with it, and the same
 * measurement is made on all three pictures. The setting follows from where the photo lies between them.
 */
import { buildRotationYXZ, HEAD_PIVOT } from './landmarkMap.js';
import { computeSkinNormals, deformCanonicalPositions } from './albedoProjector.js';

const LIN = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const median = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];

// Where to look, on the resting head in metres: |x|, y and the radius of the patch
const PLACES = {
  forehead: [[0, 0.344, 0.011], [0.026, 0.342, 0.010]],
  cheek: [[0.044, 0.268, 0.010], [0.034, 0.262, 0.008]],
  chin: [[0, 0.206, 0.008], [0.022, 0.212, 0.007]],
};
const light = (r, g, b) => Math.log(0.3 * r + 0.6 * g + 0.1 * b + 2e-3);
const brown = (r, g, b) => Math.log(b + 4e-3) - Math.log(r + 4e-3); // melanin takes blue first; shade takes all alike

// The band is the width of the detail in millimetres, the floor the contrast that smooth skin has in a photo
// (people of tools/likeness.mjs)
const TRAITS = [
  { id: 'poreStrength', at: ['cheek'], band: [0.22, 0.7], see: light, floor: 0.008, max: 0.9 },
  { id: 'wrinkles', at: ['forehead'], band: [0.5, 2.4], see: light, along: 3, floor: 0.012, max: 1 },
  { id: 'freckles', at: ['cheek'], band: [0.45, 1.4], see: brown, floor: 0.0100, max: 1 },
  { id: 'ageSpots', at: ['cheek', 'forehead'], band: [1.4, 4.5], see: brown, floor: 0.0125, max: 1 },
  { id: 'stubble', at: ['chin'], band: [0.22, 0.8], see: light, floor: 0.025, max: 1 },
];

function blur(src, n, sigma, along = null) {
  const r = Math.max(1, Math.ceil(sigma * 2.5));
  const k = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const sum = k.reduce((a, b) => a + b, 0);
  let a = src;
  for (const [dx, dy] of along ? [along] : [[1, 0], [0, 1]]) {
    const out = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      let v = 0;
      for (let i = -r; i <= r; i++) v += k[i + r] * a[clamp(y + dy * i, 0, n - 1) * n + clamp(x + dx * i, 0, n - 1)];
      out[y * n + x] = v / sum;
    }
    a = out;
  }
  return a;
}

/** Contrast of a detail of this width in a square patch, or null when the picture is too small for it. */
function contrast({ data, width, height }, { u, v, r, mm }, { band, see, along }) {
  const [s1, s2] = band.map((b) => b * mm * 0.5);
  if (s2 < 1.0) return null;
  const pad = Math.ceil(s2 * 2);
  const n = 2 * Math.round(r) + 2 * pad;
  const [x0, y0] = [Math.round(u) - (n >> 1), Math.round(v) - (n >> 1)];
  if (x0 < 0 || y0 < 0 || x0 + n > width || y0 + n > height) return null;
  let f = new Float32Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const o = ((y0 + y) * width + x0 + x) * 4;
    if (data[o] > 252) return null; // burnt out
    f[y * n + x] = see(LIN[data[o]], LIN[data[o + 1]], LIN[data[o + 2]]);
  }
  if (along) f = blur(f, n, along * mm * 0.5, [1, 0]); // lines lie across the face, pores and hairs do not
  const fine = s1 < 0.5 ? f : blur(f, n, s1);
  const wide = blur(f, n, s2);
  const e = [];
  for (let y = pad; y < n - pad; y++) for (let x = pad; x < n - pad; x++) e.push((fine[y * n + x] - wide[y * n + x]) ** 2);
  e.sort((a, b) => a - b);
  const keep = Math.floor(e.length * 0.98); // one mole or a stray hair is not a skin type
  return Math.sqrt(e.slice(0, keep).reduce((a, b) => a + b, 0) / keep);
}

/**
 * @param {Array<{ imageData }>} photos with their solved `poses`
 * @param {(index: number, appearance: object) => ImageData} render the avatar as photo `index` sees it, same size
 * @returns settings by name; a trait the photos are too small to show is left out
 */
export function readDetails(photos, poses, gnmData, { sliders, identityDetail, restingFace }, render) {
  const { basePos, skinRenderToOrig, skinIndices, mouthSock } = gnmData;
  const pos = deformCanonicalPositions(gnmData, sliders, identityDetail, restingFace);
  const norm = computeSkinNormals(pos, skinRenderToOrig, skinIndices);
  const outer = [...new Set(skinRenderToOrig.filter((_, i) => !(mouthSock?.[i] > 0.1)))].filter((v) => basePos[v * 3 + 2] > 0.04);
  const spots = [];
  for (const [place, list] of Object.entries(PLACES)) for (const [x, y, r] of list) for (const side of x ? [-1, 1] : [1]) {
    let best = outer[0];
    let d = Infinity;
    for (const v of outer) {
      const e = Math.hypot(basePos[v * 3] - side * x, basePos[v * 3 + 1] - y);
      if (e < d) { d = e; best = v; }
    }
    spots.push({ place, v: best, r });
  }
  const none = Object.fromEntries(TRAITS.map((t) => [t.id, 0]));
  const found = Object.fromEntries(TRAITS.map((t) => [t.id, []]));
  photos.forEach(({ imageData }, p) => {
    const pose = poses[p];
    const R = buildRotationYXZ(pose.yaw, pose.pitch, pose.roll);
    const seen = [];
    for (const s of spots) {
      const o = s.v * 3;
      const facing = R[6] * norm[o] + R[7] * norm[o + 1] + R[8] * norm[o + 2];
      if (facing < 0.62) continue;
      const [x, y, z] = [0, 1, 2].map((a) => pos[o + a] - HEAD_PIVOT[a]);
      const scale = pose.scale / Math.max(0.25, 1 - (R[6] * x + R[7] * y + R[8] * z) * (pose.invD || 0));
      seen.push({ ...s, r: s.r * scale * 0.7, mm: scale / 1000, u: pose.tx + scale * (R[0] * x + R[1] * y + R[2] * z), v: pose.ty - scale * (R[3] * x + R[4] * y + R[5] * z) });
    }
    // Hair over the forehead, glasses and burnt skin are not skin
    const tone = ({ u, v }) => {
      const o = (clamp(Math.round(v), 0, imageData.height - 1) * imageData.width + clamp(Math.round(u), 0, imageData.width - 1)) * 4;
      return light(LIN[imageData.data[o]], LIN[imageData.data[o + 1]], LIN[imageData.data[o + 2]]);
    };
    const cheeks = seen.filter((s) => s.place === 'cheek').map(tone);
    if (!cheeks.length) return;
    const usual = median(cheeks);
    const bare = render(p, none);
    for (const t of TRAITS) {
      const places = seen.filter((s) => t.at.includes(s.place) && (t.id === 'stubble' || Math.abs(tone(s) - usual) < 0.7));
      let full = null;
      for (const s of places) {
        const e = contrast(imageData, s, t);
        if (e === null) continue;
        full ??= render(p, { ...none, [t.id]: 1 });
        const [e0, e1] = [contrast(bare, s, t), contrast(full, s, t)];
        if (e0 === null || e1 === null || e1 < e0 * 1.05) continue;
        const from = Math.max(e0, t.floor);
        // Independent details add in energy
        found[t.id].push(Math.sqrt(clamp((e * e - from * from) / (e1 * e1 - e0 * e0), 0, t.max ** 2)));
      }
    }
  });
  return Object.fromEntries(TRAITS.filter((t) => found[t.id].length).map((t) => [t.id, Number(median(found[t.id]).toFixed(2))]));
}
