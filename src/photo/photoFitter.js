/**
 * Multi-view alternating damped Gauss-Newton / Levenberg-Marquardt optimizer
 * fitting Google GNM's 25 symmetric semantic identity sliders and per-photo
 * weak-perspective camera poses (`scale`, `yaw`, `pitch`, `roll`, `tx`, `ty`)
 * to 1-10 photographs.
 *
 * Uses the EXACT same linear PCA semantic slider basis as `gnmModel.js`:
 *   canonicalRest = basePos + sum_s theta_s * sum_k v_s[k] * (idScales[k]/32767) * idQ[k]
 */
import {
  ALL_LANDMARKS,
  CANONICAL_LANDMARKS,
  HEAD_PIVOT,
  LANDMARK_BY_NAME,
  buildRotationYXZ,
  projectLandmarkWeakPerspective,
} from './landmarkMap.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Solve a small dense symmetric/general linear system A * x = b using Gaussian
 * elimination with partial pivoting (in-place on copies).
 */
export function solveLinearSystem(A, b, n) {
  const M = new Float64Array(n * n);
  const rhs = new Float64Array(n);
  M.set(A);
  rhs.set(b);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let pivotAbs = Math.abs(M[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r * n + col]);
      if (v > pivotAbs) {
        pivotAbs = v;
        pivotRow = r;
      }
    }
    if (pivotAbs < 1e-14) {
      M[col * n + col] += 1e-10;
    } else if (pivotRow !== col) {
      for (let c = col; c < n; c++) {
        const tmp = M[col * n + c];
        M[col * n + c] = M[pivotRow * n + c];
        M[pivotRow * n + c] = tmp;
      }
      const tr = rhs[col];
      rhs[col] = rhs[pivotRow];
      rhs[pivotRow] = tr;
    }

    const diag = M[col * n + col];
    const inv = Math.abs(diag) > 1e-14 ? 1 / diag : 0;
    for (let r = col + 1; r < n; r++) {
      const f = M[r * n + col] * inv;
      if (f === 0) continue;
      M[r * n + col] = 0;
      for (let c = col + 1; c < n; c++) {
        M[r * n + c] -= f * M[col * n + c];
      }
      rhs[r] -= f * rhs[col];
    }
  }

  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let sum = rhs[r];
    for (let c = r + 1; c < n; c++) sum -= M[r * n + c] * x[c];
    const diag = M[r * n + r];
    x[r] = Math.abs(diag) > 1e-14 ? sum / diag : 0;
  }
  return x;
}

/** Huber-like IRLS weight for outlier robustness. */
function huberWeight(errAbs, delta) {
  if (errAbs <= delta) return 1.0;
  return delta / errAbs;
}

/**
 * Precompute the exact semantic-slider 3D landmark displacement basis matching
 * `gnmModel.js`.
 *
 * Returns `{ landmarkDefs, nameToIdx, numLandmarks, numSliders, baseCoords, basis }`,
 * where `basis` has layout `[landmarkIdx * numSliders * 3 + sliderIdx * 3 + axis]`.
 */
export function buildLandmarkBasis(gnmData, landmarkDefs = ALL_LANDMARKS) {
  const { basePos, idQ, idScales, sliderDefs, sliderVectors } = gnmData;
  const numOrig = Math.floor(basePos.length / 3);
  const K = idScales.length;
  const stride = numOrig * 3;
  const numLandmarks = landmarkDefs.length;
  const numSliders = sliderDefs.length;

  const nameToIdx = new Map();
  const baseCoords = new Float64Array(numLandmarks * 3);
  const basis = new Float64Array(numLandmarks * numSliders * 3);

  for (let l = 0; l < numLandmarks; l++) {
    const lm = landmarkDefs[l];
    nameToIdx.set(lm.name, l);
    const v3 = lm.vertexIndex * 3;
    baseCoords[l * 3] = basePos[v3];
    baseCoords[l * 3 + 1] = basePos[v3 + 1];
    baseCoords[l * 3 + 2] = basePos[v3 + 2];
  }

  for (let s = 0; s < numSliders; s++) {
    const def = sliderDefs[s];
    const vec = sliderVectors[def.id];
    if (!vec) continue;
    const activeK = Math.min(K, vec.length);
    for (let k = 0; k < activeK; k++) {
      const coeff = vec[k];
      if (Math.abs(coeff) < 1e-8) continue;
      const w = (coeff * idScales[k]) / 32767;
      const qBase = k * stride;
      for (let l = 0; l < numLandmarks; l++) {
        const v3 = landmarkDefs[l].vertexIndex * 3;
        const bIdx = (l * numSliders + s) * 3;
        basis[bIdx] += w * idQ[qBase + v3];
        basis[bIdx + 1] += w * idQ[qBase + v3 + 1];
        basis[bIdx + 2] += w * idQ[qBase + v3 + 2];
      }
    }
  }

  return { landmarkDefs, nameToIdx, numLandmarks, numSliders, baseCoords, basis };
}

/** Evaluate deformed 3D landmark coords `P(theta) = baseCoords + basis * theta`. */
export function evaluateLandmarks3D(lmBasis, theta, out = new Float64Array(lmBasis.numLandmarks * 3)) {
  const { numLandmarks, numSliders, baseCoords, basis } = lmBasis;
  out.set(baseCoords);
  for (let s = 0; s < numSliders; s++) {
    const ts = theta[s];
    if (Math.abs(ts) < 1e-9) continue;
    for (let l = 0; l < numLandmarks; l++) {
      const l3 = l * 3;
      const bIdx = (l * numSliders + s) * 3;
      out[l3] += ts * basis[bIdx];
      out[l3 + 1] += ts * basis[bIdx + 1];
      out[l3 + 2] += ts * basis[bIdx + 2];
    }
  }
  return out;
}

/** Initial weak-perspective pose from 2D-3D landmark correspondences. */
function initPose(obsList, coords3D, yawInit = 0, pivot = HEAD_PIVOT) {
  let sumX = 0;
  let sumY = 0;
  let sumW = 0;
  let sumRx = 0;
  let sumRy = 0;
  const R = buildRotationYXZ(yawInit, 0, 0);

  for (const obs of obsList) {
    const l3 = obs.idx * 3;
    const px = coords3D[l3] - pivot[0];
    const py = coords3D[l3 + 1] - pivot[1];
    const pz = coords3D[l3 + 2] - pivot[2];
    const rx = R[0] * px + R[1] * py + R[2] * pz;
    const ry = R[3] * px + R[4] * py + R[5] * pz;
    const w = obs.weight;
    sumX += obs.x * w;
    sumY += obs.y * w;
    sumW += w;
    sumRx += rx * w;
    sumRy += ry * w;
  }

  const meanX = sumW > 0 ? sumX / sumW : 0;
  const meanY = sumW > 0 ? sumY / sumW : 0;
  const meanRx = sumW > 0 ? sumRx / sumW : 0;
  const meanRy = sumW > 0 ? sumRy / sumW : 0;

  let var2D = 0;
  let var3D = 0;
  for (const obs of obsList) {
    const l3 = obs.idx * 3;
    const px = coords3D[l3] - pivot[0];
    const py = coords3D[l3 + 1] - pivot[1];
    const pz = coords3D[l3 + 2] - pivot[2];
    const rx = R[0] * px + R[1] * py + R[2] * pz;
    const ry = R[3] * px + R[4] * py + R[5] * pz;
    var2D += obs.weight * ((obs.x - meanX) ** 2 + (obs.y - meanY) ** 2);
    var3D += obs.weight * ((rx - meanRx) ** 2 + (ry - meanRy) ** 2);
  }
  const scale = var3D > 1e-8 ? Math.sqrt(var2D / var3D) : 2000;
  return {
    scale,
    yaw: yawInit,
    pitch: 0,
    roll: 0,
    tx: meanX - scale * meanRx,
    ty: meanY + scale * meanRy,
  };
}

/** Total weighted Huber loss for one photo's pose against 3D landmarks. */
function evalPoseLoss(obsList, coords3D, pose, huberDeltaPx, pivot = HEAD_PIVOT) {
  const R = buildRotationYXZ(pose.yaw, pose.pitch, pose.roll);
  const s = pose.scale;
  let loss = 0;
  for (const obs of obsList) {
    const l3 = obs.idx * 3;
    const px = coords3D[l3] - pivot[0];
    const py = coords3D[l3 + 1] - pivot[1];
    const pz = coords3D[l3 + 2] - pivot[2];
    const rx = R[0] * px + R[1] * py + R[2] * pz;
    const ry = R[3] * px + R[4] * py + R[5] * pz;
    const ex = s * rx + pose.tx - obs.x;
    const ey = -s * ry + pose.ty - obs.y;
    const r = Math.hypot(ex, ey);
    if (r <= huberDeltaPx) loss += 0.5 * obs.weight * r * r;
    else loss += obs.weight * huberDeltaPx * (r - 0.5 * huberDeltaPx);
  }
  return loss;
}

/**
 * Refine weak-perspective pose `[scale, yaw, pitch, roll, tx, ty]` with
 * Levenberg-Marquardt using numerical angle Jacobians and exact scale/tx/ty Jacobians.
 */
export function solveWeakPerspectivePose(obsList, coords3D, initialPose, opts = {}) {
  const maxIter = opts.maxIter ?? 8;
  const pivot = opts.pivot || HEAD_PIVOT;
  const huberDelta = opts.huberDeltaPx ?? Math.max(4, initialPose.scale * 0.012);
  let pose = { ...initialPose };
  let lambda = 1e-2;
  const epsAngle = 1e-4;
  const JtJ = new Float64Array(36);
  const Jtr = new Float64Array(6);
  const rotBase = new Float64Array(9);
  const rotY = new Float64Array(9);
  const rotP = new Float64Array(9);
  const rotR = new Float64Array(9);
  const jx = new Float64Array(6);
  const jy = new Float64Array(6);

  let currentLoss = evalPoseLoss(obsList, coords3D, pose, huberDelta, pivot);

  for (let iter = 0; iter < maxIter; iter++) {
    JtJ.fill(0);
    Jtr.fill(0);
    buildRotationYXZ(pose.yaw, pose.pitch, pose.roll, rotBase);
    buildRotationYXZ(pose.yaw + epsAngle, pose.pitch, pose.roll, rotY);
    buildRotationYXZ(pose.yaw, pose.pitch + epsAngle, pose.roll, rotP);
    buildRotationYXZ(pose.yaw, pose.pitch, pose.roll + epsAngle, rotR);
    const s = pose.scale;

    for (const obs of obsList) {
      const l3 = obs.idx * 3;
      const px = coords3D[l3] - pivot[0];
      const py = coords3D[l3 + 1] - pivot[1];
      const pz = coords3D[l3 + 2] - pivot[2];

      const rx = rotBase[0] * px + rotBase[1] * py + rotBase[2] * pz;
      const ry = rotBase[3] * px + rotBase[4] * py + rotBase[5] * pz;

      const ex = s * rx + pose.tx - obs.x;
      const ey = -s * ry + pose.ty - obs.y;
      const errMag = Math.hypot(ex, ey);
      const w = obs.weight * huberWeight(errMag, huberDelta);

      // Finite differences wrt [yaw, pitch, roll]
      const ryx = rotY[0] * px + rotY[1] * py + rotY[2] * pz;
      const ryy = rotY[3] * px + rotY[4] * py + rotY[5] * pz;
      const rpx = rotP[0] * px + rotP[1] * py + rotP[2] * pz;
      const rpy = rotP[3] * px + rotP[4] * py + rotP[5] * pz;
      const rrx = rotR[0] * px + rotR[1] * py + rotR[2] * pz;
      const rry = rotR[3] * px + rotR[4] * py + rotR[5] * pz;

      // Normalized scale parameter: delta_log_s -> ds = s * d_ls
      jx[0] = s * rx;
      jy[0] = -s * ry;
      jx[1] = s * (ryx - rx) / epsAngle;
      jy[1] = -s * (ryy - ry) / epsAngle;
      jx[2] = s * (rpx - rx) / epsAngle;
      jy[2] = -s * (rpy - ry) / epsAngle;
      jx[3] = s * (rrx - rx) / epsAngle;
      jy[3] = -s * (rry - ry) / epsAngle;
      jx[4] = 1;
      jy[4] = 0;
      jx[5] = 0;
      jy[5] = 1;

      for (let a = 0; a < 6; a++) {
        Jtr[a] -= w * (jx[a] * ex + jy[a] * ey);
        const row = a * 6;
        for (let b = a; b < 6; b++) {
          JtJ[row + b] += w * (jx[a] * jx[b] + jy[a] * jy[b]);
        }
      }
    }

    for (let a = 0; a < 6; a++) {
      for (let b = 0; b < a; b++) JtJ[a * 6 + b] = JtJ[b * 6 + a];
    }

    // Damped LM step with diagonal scaling
    const A = new Float64Array(JtJ);
    for (let a = 0; a < 6; a++) {
      const d = A[a * 6 + a];
      A[a * 6 + a] = d + lambda * Math.max(d, 1e-4);
    }
    const step = solveLinearSystem(A, Jtr, 6);
    const cand = {
      scale: clamp(pose.scale * Math.exp(clamp(step[0], -0.4, 0.4)), 10, 1e6),
      yaw: clamp(pose.yaw + clamp(step[1], -0.45, 0.45), -1.48, 1.48),
      pitch: clamp(pose.pitch + clamp(step[2], -0.35, 0.35), -0.95, 0.95),
      roll: clamp(pose.roll + clamp(step[3], -0.35, 0.35), -0.95, 0.95),
      tx: pose.tx + step[4],
      ty: pose.ty + step[5],
    };

    const candLoss = evalPoseLoss(obsList, coords3D, cand, huberDelta, pivot);
    if (candLoss < currentLoss) {
      const imp = (currentLoss - candLoss) / Math.max(1e-9, currentLoss);
      pose = cand;
      currentLoss = candLoss;
      lambda = Math.max(1e-5, lambda * 0.4);
      if (imp < 1e-5) break;
    } else {
      lambda = Math.min(1e4, lambda * 3.5);
    }
  }
  return pose;
}

/** Sample average sRGB inside a small box around `(cx, cy)` with optional color gate. */
function sampleRegionColor(imageData, cx, cy, halfSize, filterFn = null) {
  if (!imageData || !imageData.data || !imageData.width || !imageData.height) return null;
  const { data, width, height } = imageData;
  const x0 = clamp(Math.floor(cx - halfSize), 0, width - 1);
  const x1 = clamp(Math.ceil(cx + halfSize), 0, width - 1);
  const y0 = clamp(Math.floor(cy - halfSize), 0, height - 1);
  const y1 = clamp(Math.ceil(cy + halfSize), 0, height - 1);

  const rs = [];
  const gs = [];
  const bs = [];
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = (y * width + x) * 4;
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const a = data[i + 3];
      if (a < 200) continue;
      if (filterFn && !filterFn(r, g, b)) continue;
      rs.push(r);
      gs.push(g);
      bs.push(b);
    }
  }
  if (!rs.length) return null;
  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  bs.sort((a, b) => a - b);
  // Trimmed median resists highlights/shadows/specular glints
  const mid = rs.length >> 1;
  return [rs[mid], gs[mid], bs[mid]];
}

function rgbToHex(r, g, b) {
  const h = (v) => clamp(Math.round(v), 0, 255).toString(16).padStart(2, '0');
  return `#${h(r)}${h(g)}${h(b)}`;
}

function srgbToLinear(v) {
  const c = clamp(v / 255, 0, 1);
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/**
 * Calibrated appearance estimation from detected face regions across photos.
 * Gracefully falls back to neutral studio defaults when photos lack pixel data.
 */
export function estimateAppearanceFromPhotos(photos) {
  const skinSamples = [];
  const lipSamples = [];
  const eyeSamples = [];
  const hairSamples = [];

  for (const photo of photos) {
    const img = photo?.imageData;
    if (!img || !img.data || !img.width || !img.height) continue;
    const byName = new Map((photo.landmarks2D || []).map((lm) => [lm.name, lm]));
    const eyeL = byName.get('eye_outer_l');
    const eyeR = byName.get('eye_outer_r');
    const eyeIL = byName.get('eye_inner_l');
    const eyeIR = byName.get('eye_inner_r');
    const fh = byName.get('forehead');
    const gl = byName.get('glabella');
    const nb = byName.get('nose_bridge');
    const cl = byName.get('cheek_l');
    const cr = byName.get('cheek_r');
    const ul = byName.get('lip_upper_center');
    const ll = byName.get('lip_lower_center');

    const span = eyeL && eyeR ? Math.max(24, Math.abs(eyeL.x - eyeR.x)) : Math.min(img.width, img.height) * 0.28;
    const skinR = Math.max(3, span * 0.06);

    // Optional soft white-balance estimate from bright near-neutral pixels in image corners
    let wbR = 1;
    let wbG = 1;
    let wbB = 1;
    const bgSamples = [];
    const step = Math.max(4, Math.floor(Math.min(img.width, img.height) / 32));
    for (let y = 0; y < img.height; y += step) {
      for (let x = 0; x < img.width; x += step) {
        const edge = x < img.width * 0.14 || x > img.width * 0.86 || y < img.height * 0.12;
        if (!edge) continue;
        const i = (y * img.width + x) * 4;
        const r = img.data[i];
        const g = img.data[i + 1];
        const b = img.data[i + 2];
        const mx = Math.max(r, g, b);
        const mn = Math.min(r, g, b);
        if (mx > 130 && mx < 248 && mx - mn < 26) bgSamples.push([r, g, b]);
      }
    }
    if (bgSamples.length >= 8) {
      const mr = bgSamples.reduce((s, p) => s + p[0], 0) / bgSamples.length;
      const mg = bgSamples.reduce((s, p) => s + p[1], 0) / bgSamples.length;
      const mb = bgSamples.reduce((s, p) => s + p[2], 0) / bgSamples.length;
      const avg = (mr + mg + mb) / 3;
      wbR = clamp(avg / Math.max(1, mr), 0.86, 1.16);
      wbG = clamp(avg / Math.max(1, mg), 0.90, 1.10);
      wbB = clamp(avg / Math.max(1, mb), 0.86, 1.16);
    }

    const wb = (c) => (c ? [clamp(c[0] * wbR, 0, 255), clamp(c[1] * wbG, 0, 255), clamp(c[2] * wbB, 0, 255)] : null);

    // Skin samples: cheeks, forehead, nose bridge
    for (const pt of [cl, cr, fh, nb]) {
      if (!pt) continue;
      const s = wb(sampleRegionColor(img, pt.x, pt.y, skinR, (r, g, b) => {
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        return lum > 30 && lum < 245 && r >= b * 0.92;
      }));
      if (s) skinSamples.push(s);
    }

    // Lip samples: upper & lower lip center
    for (const pt of [ul, ll]) {
      if (!pt) continue;
      const s = wb(sampleRegionColor(img, pt.x, pt.y, Math.max(2, span * 0.032), (r, g, b) => r > g && r > b * 0.95));
      if (s) lipSamples.push(s);
    }

    // Eye iris samples: midpoint between inner/outer corners, filtering sclera & pupil
    for (const [a, b] of [[eyeIL, eyeL], [eyeIR, eyeR]]) {
      if (!a || !b) continue;
      const ex = 0.5 * (a.x + b.x);
      const ey = 0.5 * (a.y + b.y);
      const s = wb(sampleRegionColor(img, ex, ey, Math.max(2, span * 0.038), (r, g, b2) => {
        const lum = 0.299 * r + 0.587 * g + 0.114 * b2;
        return lum > 22 && lum < 175;
      }));
      if (s) eyeSamples.push(s);
    }

    // Hair sample: directly above forehead
    if (fh && gl) {
      const hy = clamp(fh.y - Math.abs(gl.y - fh.y) * 1.45, 4, img.height - 5);
      const s = wb(sampleRegionColor(img, fh.x, hy, Math.max(4, span * 0.09)));
      if (s) hairSamples.push(s);
    }
  }

  const avg = (list, fallback) => {
    if (!list.length) return fallback;
    const sum = [0, 0, 0];
    for (const c of list) {
      sum[0] += c[0];
      sum[1] += c[1];
      sum[2] += c[2];
    }
    return [sum[0] / list.length, sum[1] / list.length, sum[2] / list.length];
  };

  const skinRgb = avg(skinSamples, null);
  let skinTone = 0.36;
  let skinUndertone = 'neutral';
  if (skinRgb) {
    const linR = srgbToLinear(skinRgb[0]);
    const linG = srgbToLinear(skinRgb[1]);
    const linB = srgbToLinear(skinRgb[2]);
    const lum = 0.2126 * linR + 0.7152 * linG + 0.0722 * linB;
    // Map linear luminance [0.028 .. 0.76] onto Fitzpatrick scale [1.0 .. 0.0]
    skinTone = clamp(1 - (Math.pow(clamp(lum, 0.01, 0.9), 0.45) - 0.22) / 0.66, 0, 1);
    const rg = linR / Math.max(0.01, linG);
    const gb = linG / Math.max(0.01, linB);
    if (gb > 1.42 && rg < 1.38) skinUndertone = 'olive';
    else if (gb > 1.35 && rg >= 1.25) skinUndertone = 'warm';
    else if (rg > 1.15 && gb < 1.18) skinUndertone = 'cool';
    else skinUndertone = 'neutral';
  }

  const lipRgb = avg(lipSamples, [181, 100, 104]);
  const eyeRgb = avg(eyeSamples, [79, 115, 134]);
  const hairRgb = avg(hairSamples, [45, 34, 26]);

  return {
    skinTone: Number(skinTone.toFixed(3)),
    skinUndertone,
    eyeColor: rgbToHex(eyeRgb[0], eyeRgb[1], eyeRgb[2]),
    lipColor: rgbToHex(lipRgb[0], lipRgb[1], lipRgb[2]),
    hairColor: rgbToHex(hairRgb[0], hairRgb[1], hairRgb[2]),
    sampled: {
      skin: skinSamples.length,
      lip: lipSamples.length,
      eye: eyeSamples.length,
      hair: hairSamples.length,
    },
  };
}

/**
 * Fit GNM's 25 symmetric semantic sliders and per-photo weak-perspective poses
 * to 1-10 photographs.
 *
 * @param {Array} photos Array of `{ landmarks2D, yawEst?, weight?, imageData?, bbox? }`
 * @param {Object} gnmData `{ basePos, idQ, idScales, sliderDefs, sliderVectors, landmarkDefs? }`
 * @param {Object} [options]
 * @returns {{ sliders, appearance, poses, residuals, normalizedError, perPhotoErrors, landmarksUsed, iterations }}
 */
export function fitPhotos(photos, gnmData, options = {}) {
  if (!Array.isArray(photos) || photos.length === 0) {
    throw new Error('fitPhotos: requires at least 1 photo');
  }
  const activePhotos = photos.slice(0, 10);
  const sliderDefs = gnmData.sliderDefs;
  const numSliders = sliderDefs.length;
  const pivot = options.pivot || HEAD_PIVOT;
  const iterations = options.iterations ?? 16;
  const lambdaPrior = options.lambdaPrior ?? 1.5e-5;
  const lmDamp = options.lmDamp ?? 1e-5;
  const huberScaleFrac = options.huberScaleFrac ?? 0.055; // fraction of face span in normalized units

  const landmarkDefs = gnmData.landmarkDefs || ALL_LANDMARKS;
  const lmBasis = buildLandmarkBasis(gnmData, landmarkDefs);

  // Build normalized observation list per photo
  const photoObs = [];
  const usedNames = new Set();
  for (const p of activePhotos) {
    const pWeight = p.weight !== undefined ? Math.max(0.05, Number(p.weight)) : 1.0;
    const obs = [];
    for (const lm of p.landmarks2D || []) {
      const idx = lmBasis.nameToIdx.get(lm.name);
      if (idx === undefined) continue;
      if (!Number.isFinite(lm.x) || !Number.isFinite(lm.y)) continue;
      const def = LANDMARK_BY_NAME[lm.name];
      const w = (lm.weight !== undefined ? Math.max(0, Number(lm.weight)) : def?.weight ?? 1.0) * pWeight;
      if (w <= 0) continue;
      obs.push({ idx, name: lm.name, x: Number(lm.x), y: Number(lm.y), weight: w });
      usedNames.add(lm.name);
    }
    if (obs.length >= 4) {
      photoObs.push({ photo: p, obs });
    }
  }
  if (!photoObs.length) {
    throw new Error('fitPhotos: no photo has at least 4 recognized landmarks');
  }

  // Initialize theta = 0 and per-photo poses
  const theta = new Float64Array(numSliders);
  if (options.initialSliders) {
    for (let s = 0; s < numSliders; s++) {
      const id = sliderDefs[s].id;
      if (Number.isFinite(options.initialSliders[id])) {
        theta[s] = clamp(options.initialSliders[id], sliderDefs[s].min ?? -1, sliderDefs[s].max ?? 1);
      }
    }
  }

  const coords3D = evaluateLandmarks3D(lmBasis, theta);
  const poses = photoObs.map(({ photo, obs }) => {
    const yawSeed = Number.isFinite(photo.yawEst) ? Number(photo.yawEst) : 0;
    let bestPose = initPose(obs, coords3D, yawSeed, pivot);
    bestPose = solveWeakPerspectivePose(obs, coords3D, bestPose, { maxIter: 10, pivot });
    // Multi-angle seed fallback if yawEst was omitted (tests frontal, ±35°, ±60°)
    if (!Number.isFinite(photo.yawEst)) {
      let bestLoss = evalPoseLoss(obs, coords3D, bestPose, bestPose.scale * 0.02, pivot);
      for (const yCand of [-0.95, -0.52, 0.52, 0.95]) {
        let pCand = initPose(obs, coords3D, yCand, pivot);
        pCand = solveWeakPerspectivePose(obs, coords3D, pCand, { maxIter: 8, pivot });
        const loss = evalPoseLoss(obs, coords3D, pCand, pCand.scale * 0.02, pivot);
        if (loss < bestLoss) {
          bestLoss = loss;
          bestPose = pCand;
        }
      }
    }
    return bestPose;
  });

  // Face span reference in 3D meters for normalized residuals (~0.12m)
  const faceSpan3D = 0.12;
  const { basis } = lmBasis;
  const JtJ = new Float64Array(numSliders * numSliders);
  const Jtr = new Float64Array(numSliders);
  const jx = new Float64Array(numSliders);
  const jy = new Float64Array(numSliders);
  const rot = new Float64Array(9);

  // Measure normalized Huber objective across all views (shape + L2 prior)
  const evalJointObjective = (candTheta) => {
    const p3 = evaluateLandmarks3D(lmBasis, candTheta);
    let dataLoss = 0;
    let weightSum = 0;
    for (let i = 0; i < photoObs.length; i++) {
      const { obs } = photoObs[i];
      const pose = poses[i];
      buildRotationYXZ(pose.yaw, pose.pitch, pose.roll, rot);
      const normScale = 1 / Math.max(1e-6, pose.scale * faceSpan3D);
      for (const o of obs) {
        const l3 = o.idx * 3;
        const px = p3[l3] - pivot[0];
        const py = p3[l3 + 1] - pivot[1];
        const pz = p3[l3 + 2] - pivot[2];
        const rx = rot[0] * px + rot[1] * py + rot[2] * pz;
        const ry = rot[3] * px + rot[4] * py + rot[5] * pz;
        const ex = (pose.scale * rx + pose.tx - o.x) * normScale;
        const ey = (-pose.scale * ry + pose.ty - o.y) * normScale;
        const r = Math.hypot(ex, ey);
        if (r <= huberScaleFrac) dataLoss += 0.5 * o.weight * r * r;
        else dataLoss += o.weight * huberScaleFrac * (r - 0.5 * huberScaleFrac);
        weightSum += o.weight;
      }
    }
    let priorLoss = 0;
    for (let s = 0; s < numSliders; s++) priorLoss += candTheta[s] * candTheta[s];
    return dataLoss / Math.max(1, weightSum) + 0.5 * lambdaPrior * priorLoss;
  };

  let curDamp = lmDamp;
  let actualIters = 0;

  // Alternating optimization: (a) per-photo poses, (b) joint 25 semantic sliders
  for (let outer = 0; outer < iterations; outer++) {
    actualIters = outer + 1;
    evaluateLandmarks3D(lmBasis, theta, coords3D);

    // (a) Update per-photo weak-perspective pose
    for (let i = 0; i < photoObs.length; i++) {
      const huberPx = poses[i].scale * faceSpan3D * huberScaleFrac;
      poses[i] = solveWeakPerspectivePose(photoObs[i].obs, coords3D, poses[i], {
        maxIter: outer < 3 ? 10 : 6,
        huberDeltaPx: huberPx,
        pivot,
      });
    }

    // (b) Joint damped Gauss-Newton / LM step over the 25 symmetric semantic sliders
    JtJ.fill(0);
    Jtr.fill(0);
    let totalW = 0;
    for (let i = 0; i < photoObs.length; i++) {
      const { obs } = photoObs[i];
      const pose = poses[i];
      buildRotationYXZ(pose.yaw, pose.pitch, pose.roll, rot);
      const invSpan = 1 / Math.max(1e-6, faceSpan3D);
      const normScale = 1 / Math.max(1e-6, pose.scale * faceSpan3D);

      for (const o of obs) {
        const l3 = o.idx * 3;
        const px = coords3D[l3] - pivot[0];
        const py = coords3D[l3 + 1] - pivot[1];
        const pz = coords3D[l3 + 2] - pivot[2];
        const rx = rot[0] * px + rot[1] * py + rot[2] * pz;
        const ry = rot[3] * px + rot[4] * py + rot[5] * pz;
        const ex = (pose.scale * rx + pose.tx - o.x) * normScale;
        const ey = (-pose.scale * ry + pose.ty - o.y) * normScale;
        const errMag = Math.hypot(ex, ey);
        const w = o.weight * huberWeight(errMag, huberScaleFrac);
        totalW += o.weight;

        // Analytical Jacobian wrt semantic sliders in normalized image units
        const bBase = o.idx * numSliders * 3;
        for (let s = 0; s < numSliders; s++) {
          const b = bBase + s * 3;
          const bx = basis[b];
          const by = basis[b + 1];
          const bz = basis[b + 2];
          jx[s] = (rot[0] * bx + rot[1] * by + rot[2] * bz) * invSpan;
          jy[s] = -(rot[3] * bx + rot[4] * by + rot[5] * bz) * invSpan;
        }

        for (let a = 0; a < numSliders; a++) {
          Jtr[a] -= w * (jx[a] * ex + jy[a] * ey);
          const row = a * numSliders;
          for (let b = a; b < numSliders; b++) {
            JtJ[row + b] += w * (jx[a] * jx[b] + jy[a] * jy[b]);
          }
        }
      }
    }

    const invTotalW = 1 / Math.max(1, totalW);
    for (let a = 0; a < numSliders; a++) {
      for (let b = a; b < numSliders; b++) {
        JtJ[a * numSliders + b] *= invTotalW;
        JtJ[b * numSliders + a] = JtJ[a * numSliders + b];
      }
      Jtr[a] = Jtr[a] * invTotalW - lambdaPrior * theta[a];
      const diag = JtJ[a * numSliders + a];
      JtJ[a * numSliders + a] = diag + lambdaPrior + curDamp * Math.max(diag, 1e-5);
    }

    const curObj = evalJointObjective(theta);
    const step = solveLinearSystem(JtJ, Jtr, numSliders);
    const candTheta = new Float64Array(numSliders);
    let maxStep = 0;
    for (let s = 0; s < numSliders; s++) {
      const def = sliderDefs[s];
      candTheta[s] = clamp(theta[s] + step[s], def.min ?? -1, def.max ?? 1);
      maxStep = Math.max(maxStep, Math.abs(candTheta[s] - theta[s]));
    }

    const candObj = evalJointObjective(candTheta);
    if (candObj <= curObj) {
      theta.set(candTheta);
      curDamp = Math.max(1e-6, curDamp * 0.45);
      if (maxStep < 1e-4 && outer >= 6) break;
    } else {
      curDamp = Math.min(1e3, curDamp * 3.5);
    }
  }

  // Final pose polish & residual diagnostics
  evaluateLandmarks3D(lmBasis, theta, coords3D);
  const residuals = [];
  const perPhotoErrors = [];
  let sumSq = 0;
  let count = 0;

  for (let i = 0; i < photoObs.length; i++) {
    const { obs } = photoObs[i];
    poses[i] = solveWeakPerspectivePose(obs, coords3D, poses[i], {
      maxIter: 8,
      huberDeltaPx: poses[i].scale * faceSpan3D * huberScaleFrac,
      pivot,
    });
    const pose = poses[i];
    buildRotationYXZ(pose.yaw, pose.pitch, pose.roll, rot);
    const normScale = 1 / Math.max(1e-6, pose.scale * faceSpan3D);
    let pSq = 0;
    const pRes = [];
    for (const o of obs) {
      const l3 = o.idx * 3;
      const proj = projectLandmarkWeakPerspective(
        [coords3D[l3], coords3D[l3 + 1], coords3D[l3 + 2]],
        pose,
        pivot,
        rot
      );
      const ex = (proj.x - o.x) * normScale;
      const ey = (proj.y - o.y) * normScale;
      const e = Math.hypot(ex, ey);
      pRes.push({ name: o.name, ex, ey, error: e });
      pSq += e * e;
      sumSq += e * e;
      count++;
    }
    residuals.push(pRes);
    perPhotoErrors.push(Math.sqrt(pSq / Math.max(1, obs.length)));
  }

  const sliders = {};
  for (let s = 0; s < numSliders; s++) {
    const def = sliderDefs[s];
    sliders[def.id] = Number(clamp(theta[s], def.min ?? -1, def.max ?? 1).toFixed(4));
  }

  const appearance = estimateAppearanceFromPhotos(activePhotos);
  const normalizedError = Math.sqrt(sumSq / Math.max(1, count));

  return {
    sliders,
    appearance,
    poses,
    residuals,
    normalizedError,
    perPhotoErrors,
    landmarksUsed: usedNames.size,
    canonicalCount: CANONICAL_LANDMARKS.length,
    iterations: actualIters,
  };
}
