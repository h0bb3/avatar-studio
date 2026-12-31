/**
 * Colours of a face, separated from the light in the photo.
 *
 * A photo only gives reflectance times light. Two cues tell them apart: the
 * white of the eye shows the colour of the light, and the red/green ratio of
 * skin follows its melanin whatever the exposure. Brightness says more about the
 * exposure than about the skin, so it is not used.
 */
const RIGHT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7];
const LEFT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249];
const EYES = [{ rim: RIGHT_EYE, iris: 468 }, { rim: LEFT_EYE, iris: 473 }];
const BROWS = [
  { top: [70, 63, 105, 66, 107], bottom: [46, 53, 52, 65, 55] },
  { top: [300, 293, 334, 296, 336], bottom: [276, 283, 282, 295, 285] },
];
const SKIN = [50, 280, 151, 5, 199, 205, 425, 108, 337];
const LIPS = [0, 17, 37, 267, 84, 314];
// How the white of the eye reads in white light, relative to green (tools/calibrate-landmarks.mjs).
const SCLERA = [1.28, 1, 0.85];
// The white of the eye is small and often shaded, so it is not trusted fully.
const LIGHT_TRUST = 0.75;

const LINEAR = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const luminance = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
const encode = (v) => Math.round(255 * clamp(v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055, 0, 1));
const hex = (c) => `#${c.map((v) => encode(v).toString(16).padStart(2, '0')).join('')}`;

function median(list) {
  const s = [...list].sort((a, b) => a - b);
  return s.length ? s[s.length >> 1] : NaN;
}
const medianColor = (colors) => (colors.length ? [0, 1, 2].map((q) => median(colors.map((c) => c[q]))) : null);

function pixel(img, x, y) {
  const i = (clamp(Math.round(y), 0, img.height - 1) * img.width + clamp(Math.round(x), 0, img.width - 1)) * 4;
  return [LINEAR[img.data[i]], LINEAR[img.data[i + 1]], LINEAR[img.data[i + 2]]];
}

function patch(img, [cx, cy], r) {
  const out = [];
  const step = Math.max(1, r / 6);
  for (let y = -r; y <= r; y += step) for (let x = -r; x <= r; x += step) out.push(pixel(img, cx + x, cy + y));
  return medianColor(out);
}

function inside(poly, x, y) {
  let hit = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

function readEye(img, pts, { rim, iris }) {
  const poly = rim.map((i) => pts[i]);
  const c = pts[iris];
  const r = [1, 2, 3, 4].reduce((s, k) => s + Math.hypot(pts[iris + k][0] - c[0], pts[iris + k][1] - c[1]), 0) / 4;
  const [x0, x1] = [Math.min(...poly.map((p) => p[0])), Math.max(...poly.map((p) => p[0]))];
  const [y0, y1] = [Math.min(...poly.map((p) => p[1])), Math.max(...poly.map((p) => p[1]))];
  const white = [];
  const ring = [];
  for (let y = Math.ceil(y0); y <= y1; y++) for (let x = Math.ceil(x0); x <= x1; x++) {
    if (!inside(poly, x, y)) continue;
    const d = Math.hypot(x - c[0], y - c[1]) / r;
    if (d > 1.15) white.push(pixel(img, x, y));
    else if (d > 0.45 && d < 0.9 && y > c[1] - r * 0.1) ring.push(pixel(img, x, y)); // the lashes and lamps are above
  }
  if (r < 4 || white.length < 30 || ring.length < 16) return null;
  white.sort((a, b) => luminance(a) - luminance(b));
  const lit = white.slice(Math.floor(white.length * 0.6), Math.ceil(white.length * 0.95));
  const color = medianColor(lit);
  // Sunglasses and crushed shadows tell nothing about the light.
  if (Math.min(...color) < 0.01) return null;
  // Lamps and windows mirrored in the cornea lighten the iris; its darker half shows the colour
  ring.sort((a, b) => luminance(a) - luminance(b));
  return { white: color, iris: medianColor(ring.slice(Math.floor(ring.length * 0.15), Math.ceil(ring.length * 0.6))), size: r };
}

// eyeShader.js draws an iris duller than its setting
const irisColor = (c) => c.map((v) => Math.max(0.003, luminance(c) + (v - luminance(c)) / 0.74));

/** Darkness of the brow against the skin above and below, in eye widths. */
function readBrow(img, pts, { top, bottom }, eyeWidth) {
  let amount = 0;
  const colors = [];
  for (let k = 0; k < top.length - 1; k++) for (const f of [0.25, 0.75]) {
    const mix = (list) => [0, 1].map((q) => pts[list[k]][q] * (1 - f) + pts[list[k + 1]][q] * f);
    const [a, b] = [mix(top), mix(bottom)];
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (len < 2) return null;
    const line = [];
    for (let s = -1; s <= 2; s += 1 / (2 * len)) line.push(pixel(img, a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s));
    const skin = line.map(luminance).sort((x, y) => x - y)[Math.floor(line.length * 0.8)];
    for (const c of line) {
      const dark = 1 - luminance(c) / Math.max(skin, 1e-4);
      if (dark < 0.25) continue;
      amount += dark / 2;
      if (dark > 0.5) colors.push(c);
    }
  }
  colors.sort((x, y) => luminance(x) - luminance(y)).splice(Math.ceil(colors.length / 3));
  return { amount: amount / (2 * (top.length - 1)) / eyeWidth, colors };
}

// Skin tone from log(red/green), and the log(green/blue) of a neutral undertone
// at tones 0.05, 0.25 ... 0.85. Fitted on tools/verify-appearance.mjs and the presets.
const TONE_FROM_REDNESS = [0.084, 0.729];
const NEUTRAL_YELLOW = [0.08, 0.2, 0.49, 0.75, 0.64];

/**
 * @param {Array} photos `{ imageData, points478: [[x, y], ...] }` in pixels
 * @returns {object|null} colours as if seen in white light, or null without a usable eye
 */
export function readAppearance(photos) {
  const seen = [];
  const whites = [];
  const lights = photos.map(() => null);
  for (const [n, { imageData: img, points478: pts }] of photos.entries()) {
    if (!img?.data || !(pts?.length >= 478) || !pts.every((p) => Number.isFinite(p[0] + p[1]))) continue;
    const eyeWidth = Math.max(Math.hypot(pts[33][0] - pts[133][0], pts[33][1] - pts[133][1]), Math.hypot(pts[263][0] - pts[362][0], pts[263][1] - pts[362][1]));
    const eyes = EYES.map((e) => readEye(img, pts, e)).filter(Boolean);
    if (!eyes.length) continue;
    const skin = SKIN.map((i) => patch(img, pts[i], eyeWidth * 0.12)).filter((c) => c[0] > c[2] && luminance(c) > 0.01);
    if (skin.length < 3) continue;
    skin.sort((a, b) => luminance(b) - luminance(a));
    const lit = medianColor(skin.slice(0, Math.ceil(skin.length * 0.6)));
    const white = medianColor(eyes.map((e) => e.white));
    const light = [0, 1, 2].map((q) => clamp(((white[q] / white[1]) / SCLERA[q]) ** LIGHT_TRUST, 0.5, 2));
    lights[n] = light;
    whites.push(white.map((v) => v / white[1]));
    const balance = (c) => c.map((v, q) => v / light[q]);
    const brows = BROWS.map((b) => readBrow(img, pts, b, eyeWidth)).filter(Boolean);
    const widths = EYES.map(({ rim }) => Math.hypot(pts[rim[0]][0] - pts[rim[8]][0], pts[rim[0]][1] - pts[rim[8]][1]));
    seen.push({
      frontal: Math.min(...widths) / Math.max(...widths),
      light,
      skin: balance(lit),
      raw: lit,
      lips: balance(medianColor(LIPS.map((i) => patch(img, pts[i], eyeWidth * 0.05)))),
      // The iris lies in the same shade as the white around it. The gain and the
      // corneal haze come from tools/verify-appearance.mjs.
      iris: medianColor(eyes.map((e) => e.iris.map((v) => Math.max(0.004, (v / Math.max(luminance(e.white), 1e-3)) * 0.85 + 0.008)))),
      brow: brows.length ? median(brows.map((b) => b.amount)) : null,
      browColor: brows.some((b) => b.colors.length) ? balance(medianColor(brows.flatMap((b) => b.colors))) : null,
    });
  }
  if (!seen.length) return null;
  const mean = (key) => {
    const list = seen.map((s) => s[key]).filter(Boolean);
    return list.length ? [0, 1, 2].map((q) => list.reduce((t, c) => t + c[q], 0) / list.length) : null;
  };
  // From the side the iris is narrow and partly behind the lid, so its colour is read from the front
  const front = seen.reduce((a, b) => (b.frontal > a.frontal ? b : a));
  const skin = mean('skin');
  if (!skin.every((v) => v > 0)) return null;
  const tone = clamp(TONE_FROM_REDNESS[0] + TONE_FROM_REDNESS[1] * Math.log(skin[0] / skin[1]), 0, 1);
  const at = clamp((tone - 0.05) / 0.2, 0, 3.999);
  const i = Math.floor(at);
  const yellow = Math.log(skin[1] / skin[2]) - NEUTRAL_YELLOW[i] * (1 - at + i) - NEUTRAL_YELLOW[i + 1] * (at - i);
  const undertone = yellow > 0.1 ? 'warm' : yellow < -0.1 ? 'cool' : 'neutral';
  const browList = seen.map((s) => s.brow).filter(Number.isFinite);
  // On the people of tools/likeness.mjs the usual amount is 0.22.
  const browThickness = browList.length ? clamp(1 + (median(browList) - 0.22) / 0.16, 0.6, 1.8) : null;
  return {
    white: whites[0].map((v) => Number(v.toFixed(3))),
    lights, // colour of the light in each photo
    browThickness,
    skinLinear: skin.map((v) => Number(v.toFixed(4))),
    tone, undertone, yellow: Number(yellow.toFixed(2)),
    skinRgb: mean('raw').map(encode),
    eyeColor: hex(irisColor(front.iris.map((v, q) => v / front.light[q]))),
    eyeColorIn: (cast) => hex(irisColor(front.iris.map((v, q) => v / cast[q]))),
    lipColor: hex(mean('lips')),
    browAmount: browList.length ? median(browList) : null,
    browColor: mean('browColor') ? hex(mean('browColor')) : null,
  };
}
