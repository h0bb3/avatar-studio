/**
 * Offline browser-first face & landmark detector (zero CDN / external downloads).
 *
 * Supports two paths:
 *  1. Explicit `landmarks2D` passthrough (for deterministic tests, manual tweaks,
 *     or future MediaPipe integration) — validated and normalized.
 *  2. Pure pixel heuristic fallback: YCbCr + HSV skin mask, connected-region
 *     bounding box, asymmetry yaw estimate, and luminance/edge/chromaticity
 *     estimation for all 30 canonical GNM landmarks.
 *
 * Coordinate convention (matching a camera facing the avatar from +Z):
 *   - `*_l` (avatar's left) has larger `x` pixel coordinate (viewer's right).
 *   - `*_r` (avatar's right) has smaller `x` pixel coordinate (viewer's left).
 */
import { CANONICAL_LANDMARKS, getLandmarkByName } from './landmarkMap.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Convert sRGB byte tuple (0..255) to BT.601 YCbCr (0..255). */
export function rgbToYCbCr(r, g, b) {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return [y, cb, cr];
}

/** Convert sRGB byte tuple (0..255) to HSV (h in [0,360), s/v in [0,1]). */
export function rgbToHsv(r, g, b) {
  const rf = r / 255;
  const gf = g / 255;
  const bf = b / 255;
  const max = Math.max(rf, gf, bf);
  const min = Math.min(rf, gf, bf);
  const d = max - min;
  let h = 0;
  if (d > 1e-6) {
    if (max === rf) h = 60 * (((gf - bf) / d + 6) % 6);
    else if (max === gf) h = 60 * ((bf - rf) / d + 2);
    else h = 60 * ((rf - gf) / d + 4);
  }
  const s = max > 1e-6 ? d / max : 0;
  return [h, s, max];
}

/**
 * Load an Image / Canvas / ImageBitmap / Blob / File / data URL / ImageData
 * into `{ data: Uint8ClampedArray, width, height }`.
 */
export async function loadImageData(input) {
  if (!input) {
    throw new Error('loadImageData: missing image input');
  }
  if (input.data && input.width > 0 && input.height > 0) {
    return {
      data: input.data instanceof Uint8ClampedArray ? input.data : new Uint8ClampedArray(input.data),
      width: input.width,
      height: input.height,
    };
  }
  if (typeof document === 'undefined') {
    throw new Error('loadImageData: DOM canvas is unavailable in this environment');
  }

  let source = input;
  let revokeUrl = null;

  if (typeof input === 'string') {
    source = await new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Failed to decode image URL/dataURL'));
      img.src = input;
    });
  } else if (typeof Blob !== 'undefined' && input instanceof Blob) {
    if (typeof createImageBitmap === 'function') {
      source = await createImageBitmap(input);
    } else {
      const url = URL.createObjectURL(input);
      revokeUrl = url;
      source = await new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error('Failed to decode image Blob'));
        img.src = url;
      });
    }
  }

  try {
    const w = source.naturalWidth || source.videoWidth || source.width;
    const h = source.naturalHeight || source.videoHeight || source.height;
    if (!w || !h) {
      throw new Error('loadImageData: invalid image dimensions');
    }
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(source, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    return { data: imgData.data, width: w, height: h };
  } finally {
    if (revokeUrl) URL.revokeObjectURL(revokeUrl);
  }
}

/**
 * Normalize explicit `landmarks2D` passed as either an array of
 * `{ name, x, y, weight? }` or a dictionary `{ [name]: { x, y, weight? } | [x, y] }`.
 */
export function normalizeLandmarks2D(rawLandmarks, width = 0, height = 0) {
  const out = [];
  const entries = Array.isArray(rawLandmarks)
    ? rawLandmarks
    : rawLandmarks && typeof rawLandmarks === 'object'
      ? Object.entries(rawLandmarks).map(([name, val]) =>
          Array.isArray(val) ? { name, x: val[0], y: val[1] } : { name, ...val }
        )
      : [];

  for (const item of entries) {
    if (!item || typeof item.name !== 'string') continue;
    const def = getLandmarkByName(item.name);
    const x = Number(item.x);
    const y = Number(item.y);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    const weight =
      item.weight !== undefined && Number.isFinite(Number(item.weight))
        ? Math.max(0, Number(item.weight))
        : def
          ? def.weight
          : 1.0;
    const clampedX = width > 0 ? clamp(x, -width * 0.25, width * 1.25) : x;
    const clampedY = height > 0 ? clamp(y, -height * 0.25, height * 1.25) : y;
    out.push({ name: item.name, x: clampedX, y: clampedY, weight });
  }
  return out;
}

function bboxFromLandmarks(landmarks, width, height) {
  if (!landmarks.length) {
    const s = Math.min(width || 512, height || 512);
    return { x: (width - s * 0.5) * 0.5, y: (height - s * 0.6) * 0.5, width: s * 0.5, height: s * 0.6 };
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const lm of landmarks) {
    if (lm.x < minX) minX = lm.x;
    if (lm.y < minY) minY = lm.y;
    if (lm.x > maxX) maxX = lm.x;
    if (lm.y > maxY) maxY = lm.y;
  }
  const padX = Math.max(4, (maxX - minX) * 0.14);
  const padY = Math.max(4, (maxY - minY) * 0.14);
  const x = width > 0 ? Math.max(0, minX - padX) : minX - padX;
  const y = height > 0 ? Math.max(0, minY - padY) : minY - padY;
  const maxBx = width > 0 ? Math.min(width, maxX + padX) : maxX + padX;
  const maxBy = height > 0 ? Math.min(height, maxY + padY) : maxY + padY;
  return { x, y, width: Math.max(1, maxBx - x), height: Math.max(1, maxBy - y) };
}

function estimateYawFromLandmarks(landmarks) {
  const byName = new Map(landmarks.map((lm) => [lm.name, lm]));
  const eyeL = byName.get('eye_outer_l') || byName.get('eye_inner_l');
  const eyeR = byName.get('eye_outer_r') || byName.get('eye_inner_r');
  const nose = byName.get('nose_tip') || byName.get('nose_bridge');
  if (!eyeL || !eyeR || !nose) return 0;
  const span = eyeL.x - eyeR.x;
  if (Math.abs(span) < 1e-4) return 0;
  const mid = 0.5 * (eyeL.x + eyeR.x);
  // Nose shifted right (+x) relative to eye midpoint => avatar turned left (+yaw)
  const asym = clamp((nose.x - mid) / (Math.abs(span) * 0.55), -1, 1);
  return Math.asin(asym) * 0.85;
}

/**
 * Check whether an sRGB pixel looks like human skin across Fitzpatrick I-VI.
 */
function skinLikelihood(r, g, b) {
  const [y, cb, cr] = rgbToYCbCr(r, g, b);
  if (y < 28 || y > 246) return 0;
  const [h, s, v] = rgbToHsv(r, g, b);
  // Classic YCbCr broad melanin range (inclusive of fair rose through deep brown)
  const ycbcrOk = cb >= 74 && cb <= 132 && cr >= 130 && cr <= 182;
  // HSV hue near red-orange-yellow-brown
  const hueOk = (h <= 52 || h >= 332) && s >= 0.08 && s <= 0.78 && v >= 0.12;
  if (!ycbcrOk || !hueOk) return 0;
  // Smooth soft score peaked around typical dermal chrominance
  const cbScore = 1 - clamp(Math.abs(cb - 108) / 34, 0, 1);
  const crScore = 1 - clamp(Math.abs(cr - 149) / 29, 0, 1);
  const lumScore = 1 - clamp(Math.abs(y - 145) / 130, 0, 0.75);
  return clamp((cbScore * 0.45 + crScore * 0.45 + lumScore * 0.1) * (ycbcrOk ? 1 : 0), 0, 1);
}

/** Downsample RGBA buffer onto a compact working grid for fast detection. */
function downsampleImage(imageData, maxDim = 224) {
  const { data, width, height } = imageData;
  const scale = Math.min(1, maxDim / Math.max(width, height));
  const dw = Math.max(16, Math.round(width * scale));
  const dh = Math.max(16, Math.round(height * scale));
  const rgb = new Uint8Array(dw * dh * 3);
  const lum = new Float32Array(dw * dh);
  const crArr = new Float32Array(dw * dh);
  const cbArr = new Float32Array(dw * dh);
  const skin = new Float32Array(dw * dh);

  for (let y = 0; y < dh; y++) {
    const sy = Math.min(height - 1, Math.floor((y + 0.5) * height / dh));
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(width - 1, Math.floor((x + 0.5) * width / dw));
      const si = (sy * width + sx) * 4;
      const di = y * dw + x;
      const r = data[si];
      const g = data[si + 1];
      const b = data[si + 2];
      rgb[di * 3] = r;
      rgb[di * 3 + 1] = g;
      rgb[di * 3 + 2] = b;
      const [yv, cb, cr] = rgbToYCbCr(r, g, b);
      lum[di] = yv;
      cbArr[di] = cb;
      crArr[di] = cr;
      skin[di] = skinLikelihood(r, g, b);
    }
  }
  return { dw, dh, scaleX: width / dw, scaleY: height / dh, rgb, lum, crArr, cbArr, skin };
}

/** Find the most face-like 4-connected region inside the binary skin mask. */
function findPrimaryFaceRegion(grid) {
  const { dw, dh, skin } = grid;
  const mask = new Uint8Array(dw * dh);
  for (let i = 0; i < mask.length; i++) mask[i] = skin[i] > 0.22 ? 1 : 0;

  // Quick 3x3 majority smoothing to bridge eye/brow holes and drop speckles
  const smooth = new Uint8Array(dw * dh);
  for (let y = 1; y < dh - 1; y++) {
    for (let x = 1; x < dw - 1; x++) {
      let c = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) c += mask[(y + dy) * dw + (x + dx)];
      }
      smooth[y * dw + x] = c >= 4 ? 1 : 0;
    }
  }

  const visited = new Uint8Array(dw * dh);
  const stack = new Int32Array(dw * dh);
  let best = null;
  let bestScore = -1;

  for (let i = 0; i < smooth.length; i++) {
    if (!smooth[i] || visited[i]) continue;
    let sp = 0;
    stack[sp++] = i;
    visited[i] = 1;
    let area = 0;
    let sumX = 0;
    let sumY = 0;
    let minX = dw;
    let maxX = 0;
    let minY = dh;
    let maxY = 0;

    while (sp > 0) {
      const idx = stack[--sp];
      const y = (idx / dw) | 0;
      const x = idx - y * dw;
      area++;
      sumX += x;
      sumY += y;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      if (x > 0 && smooth[idx - 1] && !visited[idx - 1]) {
        visited[idx - 1] = 1;
        stack[sp++] = idx - 1;
      }
      if (x < dw - 1 && smooth[idx + 1] && !visited[idx + 1]) {
        visited[idx + 1] = 1;
        stack[sp++] = idx + 1;
      }
      if (y > 0 && smooth[idx - dw] && !visited[idx - dw]) {
        visited[idx - dw] = 1;
        stack[sp++] = idx - dw;
      }
      if (y < dh - 1 && smooth[idx + dw] && !visited[idx + dw]) {
        visited[idx + dw] = 1;
        stack[sp++] = idx + dw;
      }
    }

    if (area < dw * dh * 0.018) continue;
    const bw = Math.max(1, maxX - minX + 1);
    const bh = Math.max(1, maxY - minY + 1);
    const cx = sumX / area;
    const cy = sumY / area;
    const centerBias = 1 - Math.hypot((cx - dw * 0.5) / dw, (cy - dh * 0.45) / dh);
    const aspect = bh / bw;
    // Prefer upright oval face ratio ~1.15..1.55 (gently penalize wide shirts/backgrounds)
    const aspectScore = Math.exp(-Math.pow((aspect - 1.32) / 0.68, 2));
    const fill = area / (bw * bh);
    const score = (area / (dw * dh)) * (0.45 + 0.55 * centerBias) * (0.4 + 0.6 * aspectScore) * (0.5 + 0.5 * fill);

    if (score > bestScore) {
      bestScore = score;
      best = { minX, maxX, minY, maxY, bw, bh, cx, cy, area, mask: smooth };
    }
  }

  if (!best) {
    // Graceful centered portrait fallback when skin thresholding fails (e.g. heavy tint)
    const bw = Math.round(dw * 0.46);
    const bh = Math.round(dh * 0.58);
    const minX = Math.round((dw - bw) * 0.5);
    const minY = Math.round((dh - bh) * 0.42);
    return {
      minX,
      maxX: minX + bw - 1,
      minY,
      maxY: minY + bh - 1,
      bw,
      bh,
      cx: minX + bw * 0.5,
      cy: minY + bh * 0.5,
      area: 0,
      mask: smooth,
      fallback: true,
    };
  }

  // Trim elongated neck below chin if component is overly tall (bh / bw > 1.55)
  if (best.bh / best.bw > 1.55) {
    best.maxY = Math.min(best.maxY, Math.round(best.minY + best.bw * 1.44));
    best.bh = best.maxY - best.minY + 1;
  }
  return best;
}

/** Find darkest luminance/edge peak inside a rectangular grid window. */
function findDarkPeak(grid, x0, x1, y0, y1, edgeWeight = 0.55) {
  const { dw, dh, lum } = grid;
  const sx0 = clamp(Math.floor(x0), 1, dw - 2);
  const sx1 = clamp(Math.ceil(x1), sx0, dw - 2);
  const sy0 = clamp(Math.floor(y0), 1, dh - 2);
  const sy1 = clamp(Math.ceil(y1), sy0, dh - 2);

  let mean = 0;
  let cnt = 0;
  for (let y = sy0; y <= sy1; y++) {
    for (let x = sx0; x <= sx1; x++) {
      mean += lum[y * dw + x];
      cnt++;
    }
  }
  mean = cnt > 0 ? mean / cnt : 128;

  let bestScore = -1e9;
  let bx = 0.5 * (sx0 + sx1);
  let by = 0.5 * (sy0 + sy1);
  let wSum = 0;
  let wxSum = 0;
  let wySum = 0;

  for (let y = sy0; y <= sy1; y++) {
    for (let x = sx0; x <= sx1; x++) {
      const i = y * dw + x;
      const darkness = mean - lum[i];
      const gy = Math.abs(lum[i + dw] - lum[i - dw]);
      const score = darkness + gy * edgeWeight;
      if (score > bestScore) {
        bestScore = score;
        bx = x;
        by = y;
      }
      if (score > 8) {
        const w = score - 8;
        wSum += w;
        wxSum += x * w;
        wySum += y * w;
      }
    }
  }

  if (wSum > 0) {
    return { x: 0.65 * (wxSum / wSum) + 0.35 * bx, y: 0.65 * (wySum / wSum) + 0.35 * by, strength: bestScore };
  }
  return { x: bx, y: by, strength: Math.max(0, bestScore) };
}

/** Find redness / Cr-Cb peak for lip detection. */
function findLipPeak(grid, x0, x1, y0, y1) {
  const { dw, dh, crArr, cbArr, lum } = grid;
  const sx0 = clamp(Math.floor(x0), 1, dw - 2);
  const sx1 = clamp(Math.ceil(x1), sx0, dw - 2);
  const sy0 = clamp(Math.floor(y0), 1, dh - 2);
  const sy1 = clamp(Math.ceil(y1), sy0, dh - 2);

  let bestY = 0.5 * (sy0 + sy1);
  let bestRowScore = -1e9;
  const rowWidth = new Float32Array(sy1 - sy0 + 1);
  const rowCenter = new Float32Array(sy1 - sy0 + 1);

  for (let y = sy0; y <= sy1; y++) {
    let rowSum = 0;
    let wSum = 0;
    let wxSum = 0;
    let minX = sx1;
    let maxX = sx0;
    for (let x = sx0; x <= sx1; x++) {
      const i = y * dw + x;
      const lipScore = (crArr[i] - cbArr[i]) * 1.0 - lum[i] * 0.08;
      rowSum += lipScore;
      if (lipScore > 34) {
        const w = lipScore - 34;
        wSum += w;
        wxSum += x * w;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
      }
    }
    const rIdx = y - sy0;
    rowWidth[rIdx] = maxX > minX ? maxX - minX : 0;
    rowCenter[rIdx] = wSum > 0 ? wxSum / wSum : 0.5 * (sx0 + sx1);
    const meanScore = rowSum / Math.max(1, sx1 - sx0 + 1);
    if (meanScore > bestRowScore) {
      bestRowScore = meanScore;
      bestY = y;
    }
  }

  const rBest = clamp(Math.round(bestY - sy0), 0, rowCenter.length - 1);
  return {
    x: rowCenter[rBest],
    y: bestY,
    width: rowWidth[rBest],
    strength: bestRowScore,
  };
}

/**
 * Estimate skin mask left/right boundary along a horizontal row.
 */
function findMaskRowBounds(mask, dw, y, fallbackL, fallbackR) {
  const sy = clamp(Math.round(y), 0, Math.floor(mask.length / dw) - 1);
  let lx = -1;
  let rx = -1;
  for (let x = 0; x < dw; x++) {
    if (mask[sy * dw + x]) {
      lx = x;
      break;
    }
  }
  for (let x = dw - 1; x >= 0; x--) {
    if (mask[sy * dw + x]) {
      rx = x;
      break;
    }
  }
  if (lx < 0 || rx <= lx) return [fallbackL, fallbackR];
  return [lx, rx];
}

/**
 * Detect face bbox, yaw estimate, and 30 canonical landmarks from an image/ImageData.
 *
 * @param {ImageData|HTMLImageElement|HTMLCanvasElement|Blob|string|Object} input
 * @param {Object} [options]
 * @param {Array|Object} [options.landmarks2D] Optional explicit landmark override
 * @param {number} [options.yawEst] Optional explicit yaw override (radians)
 * @param {number} [options.width] Optional image width when only landmarks2D is supplied
 * @param {number} [options.height] Optional image height when only landmarks2D is supplied
 * @returns {Promise<{bbox, yawEst, landmarks2D, confidence, width, height, source}>}
 */
export async function detectFace(input, options = {}) {
  const hasExplicit = options.landmarks2D && (
    Array.isArray(options.landmarks2D)
      ? options.landmarks2D.length > 0
      : Object.keys(options.landmarks2D).length > 0
  );

  // Fast path: explicit landmarks2D passthrough (works in Node & browser without decoding)
  if (hasExplicit) {
    const imgW = input?.width || options.width || 0;
    const imgH = input?.height || options.height || 0;
    const landmarks2D = normalizeLandmarks2D(options.landmarks2D, imgW, imgH);
    const bbox = bboxFromLandmarks(landmarks2D, imgW, imgH);
    const yawEst = Number.isFinite(options.yawEst)
      ? Number(options.yawEst)
      : estimateYawFromLandmarks(landmarks2D);
    return {
      bbox,
      yawEst,
      landmarks2D,
      confidence: 1.0,
      width: imgW,
      height: imgH,
      source: 'explicit',
    };
  }

  const imageData = await loadImageData(input);
  const { width, height } = imageData;
  const grid = downsampleImage(imageData, options.maxDim || 224);
  const region = findPrimaryFaceRegion(grid);
  const { minX, maxX, minY, maxY, bw, bh, mask } = region;

  // Yaw estimate from horizontal skin mass asymmetry around vertical midline
  const midX = minX + bw * 0.5;
  let leftMass = 0;
  let rightMass = 0;
  const massY0 = Math.floor(minY + bh * 0.25);
  const massY1 = Math.ceil(minY + bh * 0.72);
  for (let y = massY0; y <= massY1; y++) {
    for (let x = minX; x <= maxX; x++) {
      if (!mask[y * grid.dw + x]) continue;
      if (x < midX) leftMass++;
      else rightMass++;
    }
  }
  const totalMass = Math.max(1, leftMass + rightMass);
  // Larger skin mass on viewer's left => avatar looking slightly left (+yaw) or right?
  // When avatar turns left (+yaw, nose toward viewer's right), right cheek fills more of frame.
  const massAsym = clamp((leftMass - rightMass) / totalMass, -0.55, 0.55);
  const yawEst = Number.isFinite(options.yawEst) ? Number(options.yawEst) : massAsym * 1.1;
  const yawShift = Math.sin(yawEst) * bw * 0.14;

  // Viewer's LEFT eye is avatar's RIGHT (`eye_*_r`); viewer's RIGHT eye is avatar's LEFT (`eye_*_l`).
  const eyeBandY0 = minY + bh * 0.28;
  const eyeBandY1 = minY + bh * 0.46;
  const viewerLeftEye = findDarkPeak(grid, minX + bw * 0.14, midX - bw * 0.05 + yawShift * 0.3, eyeBandY0, eyeBandY1);
  const viewerRightEye = findDarkPeak(grid, midX + bw * 0.05 + yawShift * 0.3, maxX - bw * 0.14, eyeBandY0, eyeBandY1);

  const eyeR = {
    x: clamp(viewerLeftEye.x, minX + bw * 0.16, midX - bw * 0.08),
    y: clamp(viewerLeftEye.y, minY + bh * 0.30, minY + bh * 0.46),
  };
  const eyeL = {
    x: clamp(viewerRightEye.x, midX + bw * 0.08, maxX - bw * 0.16),
    y: clamp(viewerRightEye.y, minY + bh * 0.30, minY + bh * 0.46),
  };
  const eyeSpan = Math.max(bw * 0.28, eyeL.x - eyeR.x);
  const eyeMidX = 0.5 * (eyeL.x + eyeR.x);
  const eyeMidY = 0.5 * (eyeL.y + eyeR.y);
  const eyeHalfW = eyeSpan * 0.20;
  const eyeHalfH = eyeSpan * 0.085;

  // Brows above eyes
  const browR = findDarkPeak(grid, eyeR.x - eyeHalfW, eyeR.x + eyeHalfW, eyeR.y - bh * 0.15, eyeR.y - bh * 0.04, 0.8);
  const browL = findDarkPeak(grid, eyeL.x - eyeHalfW, eyeL.x + eyeHalfW, eyeL.y - bh * 0.15, eyeL.y - bh * 0.04, 0.8);
  const browYOffset = clamp(0.5 * ((eyeR.y - browR.y) + (eyeL.y - browL.y)), bh * 0.06, bh * 0.12);

  // Nose ridge, tip & subnasale shadow
  const noseX = clamp(eyeMidX + yawShift * 0.85, minX + bw * 0.22, maxX - bw * 0.22);
  const noseShadow = findDarkPeak(
    grid,
    noseX - eyeSpan * 0.18,
    noseX + eyeSpan * 0.18,
    eyeMidY + bh * 0.12,
    eyeMidY + bh * 0.28,
    0.45
  );
  const subnasaleY = clamp(noseShadow.y, eyeMidY + bh * 0.15, minY + bh * 0.66);
  const noseTipY = subnasaleY - bh * 0.042;
  const noseTipX = clamp(0.5 * noseX + 0.5 * noseShadow.x, minX + bw * 0.22, maxX - bw * 0.22);
  const noseAlaHalf = eyeSpan * 0.28;

  // Lips via Cr-Cb redness peak
  const lip = findLipPeak(
    grid,
    eyeMidX - eyeSpan * 0.42,
    eyeMidX + eyeSpan * 0.42,
    subnasaleY + bh * 0.02,
    minY + bh * 0.84
  );
  const mouthCenterY = clamp(lip.y, subnasaleY + bh * 0.04, minY + bh * 0.80);
  const mouthCenterX = clamp(0.6 * lip.x + 0.4 * eyeMidX, minX + bw * 0.25, maxX - bw * 0.25);
  const mouthHalfW = clamp(lip.width * 0.5, eyeSpan * 0.36, eyeSpan * 0.56);
  const lipHalfH = bh * 0.026;

  // Mask boundary landmarks (jaw gonion, cheeks, chin, forehead)
  const [cheekRx, cheekLx] = findMaskRowBounds(mask, grid.dw, noseTipY - bh * 0.02, minX + bw * 0.08, maxX - bw * 0.08);
  const [jawRx, jawLx] = findMaskRowBounds(mask, grid.dw, mouthCenterY + bh * 0.03, minX + bw * 0.12, maxX - bw * 0.12);

  const chinY = clamp(Math.max(maxY - bh * 0.03, mouthCenterY + bh * 0.14), mouthCenterY + bh * 0.12, maxY);
  const foreheadY = clamp(eyeMidY - browYOffset - bh * 0.11, minY + bh * 0.04, eyeMidY - bh * 0.14);
  const glabellaY = eyeMidY - browYOffset * 0.85;

  const mapPt = (name, gx, gy) => {
    const def = getLandmarkByName(name);
    return {
      name,
      x: clamp(gx * grid.scaleX, 0, width - 1),
      y: clamp(gy * grid.scaleY, 0, height - 1),
      weight: def ? def.weight : 1.0,
    };
  };

  // Emit all 30 canonical landmarks matching landmarkMap.js
  const landmarks2D = [
    mapPt('forehead', eyeMidX, foreheadY),
    mapPt('glabella', eyeMidX, glabellaY),
    mapPt('nose_bridge', 0.6 * eyeMidX + 0.4 * noseTipX, eyeMidY + (noseTipY - eyeMidY) * 0.18),
    mapPt('nose_tip', noseTipX, noseTipY),
    mapPt('subnasale', noseTipX, subnasaleY),
    mapPt('lip_upper_center', mouthCenterX, mouthCenterY - lipHalfH),
    mapPt('lip_lower_center', mouthCenterX, mouthCenterY + lipHalfH),
    mapPt('chin', 0.6 * mouthCenterX + 0.4 * eyeMidX, chinY),

    mapPt('eye_inner_l', eyeL.x - eyeHalfW, eyeL.y + eyeHalfH * 0.12),
    mapPt('eye_inner_r', eyeR.x + eyeHalfW, eyeR.y + eyeHalfH * 0.12),
    mapPt('eye_outer_l', eyeL.x + eyeHalfW, eyeL.y + eyeHalfH * 0.08),
    mapPt('eye_outer_r', eyeR.x - eyeHalfW, eyeR.y + eyeHalfH * 0.08),
    mapPt('eyelid_upper_l', eyeL.x, eyeL.y - eyeHalfH),
    mapPt('eyelid_upper_r', eyeR.x, eyeR.y - eyeHalfH),
    mapPt('eyelid_lower_l', eyeL.x, eyeL.y + eyeHalfH),
    mapPt('eyelid_lower_r', eyeR.x, eyeR.y + eyeHalfH),

    mapPt('brow_inner_l', eyeL.x - eyeHalfW * 1.15, eyeL.y - browYOffset * 0.90),
    mapPt('brow_inner_r', eyeR.x + eyeHalfW * 1.15, eyeR.y - browYOffset * 0.90),
    mapPt('brow_peak_l', eyeL.x - eyeHalfW * 0.15, eyeL.y - browYOffset * 1.08),
    mapPt('brow_peak_r', eyeR.x + eyeHalfW * 0.15, eyeR.y - browYOffset * 1.08),
    mapPt('brow_outer_l', eyeL.x + eyeHalfW * 1.10, eyeL.y - browYOffset * 0.78),
    mapPt('brow_outer_r', eyeR.x - eyeHalfW * 1.10, eyeR.y - browYOffset * 0.78),

    mapPt('nose_ala_l', noseTipX + noseAlaHalf, subnasaleY - bh * 0.015),
    mapPt('nose_ala_r', noseTipX - noseAlaHalf, subnasaleY - bh * 0.015),

    mapPt('mouth_corner_l', mouthCenterX + mouthHalfW, mouthCenterY - bh * 0.004),
    mapPt('mouth_corner_r', mouthCenterX - mouthHalfW, mouthCenterY - bh * 0.004),

    mapPt('cheek_l', Math.min(maxX, cheekLx - bw * 0.06), noseTipY - bh * 0.025),
    mapPt('cheek_r', Math.max(minX, cheekRx + bw * 0.06), noseTipY - bh * 0.025),

    mapPt('jaw_gonion_l', Math.min(maxX, jawLx - bw * 0.04), mouthCenterY + bh * 0.03),
    mapPt('jaw_gonion_r', Math.max(minX, jawRx + bw * 0.04), mouthCenterY + bh * 0.03),
  ];

  // Ensure exact canonical ordering
  const order = new Map(CANONICAL_LANDMARKS.map((lm, idx) => [lm.name, idx]));
  landmarks2D.sort((a, b) => (order.get(a.name) ?? 99) - (order.get(b.name) ?? 99));

  const bbox = {
    x: minX * grid.scaleX,
    y: minY * grid.scaleY,
    width: bw * grid.scaleX,
    height: bh * grid.scaleY,
  };

  const regionConf = region.fallback ? 0.25 : clamp(0.45 + Math.min(0.35, region.area / (grid.dw * grid.dh) * 1.2), 0.35, 0.8);
  const featConf = clamp(
    (viewerLeftEye.strength > 15 ? 0.06 : 0) +
    (viewerRightEye.strength > 15 ? 0.06 : 0) +
    (lip.strength > 32 ? 0.08 : 0),
    0,
    0.2
  );

  return {
    bbox,
    yawEst,
    landmarks2D,
    confidence: clamp(regionConf + featConf, 0.1, 0.92),
    width,
    height,
    source: 'heuristic',
  };
}
