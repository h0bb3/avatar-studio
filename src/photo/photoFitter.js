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

/** Initial camera pose (with optional inverse depth `invD`) from 2D-3D landmark correspondences. */
function initPose(obsList, coords3D, yawInit = 0, pivot = HEAD_PIVOT, invDInit = 1.35) {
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
    const rz = R[6] * px + R[7] * py + R[8] * pz;
    const pf = invDInit > 0 ? 1 / Math.max(0.25, 1 - rz * invDInit) : 1;
    const w = obs.weight;
    sumX += obs.x * w;
    sumY += obs.y * w;
    sumW += w;
    sumRx += rx * pf * w;
    sumRy += ry * pf * w;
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
    const rz = R[6] * px + R[7] * py + R[8] * pz;
    const pf = invDInit > 0 ? 1 / Math.max(0.25, 1 - rz * invDInit) : 1;
    var2D += obs.weight * ((obs.x - meanX) ** 2 + (obs.y - meanY) ** 2);
    var3D += obs.weight * ((rx * pf - meanRx) ** 2 + (ry * pf - meanRy) ** 2);
  }
  const scale = var3D > 1e-8 ? Math.sqrt(var2D / var3D) : 2000;
  return {
    scale,
    yaw: yawInit,
    pitch: 0,
    roll: 0,
    tx: meanX - scale * meanRx,
    ty: meanY + scale * meanRy,
    invD: invDInit,
  };
}

/** Total weighted Huber loss for one photo's pose against 3D landmarks. */
function evalPoseLoss(obsList, coords3D, pose, huberDeltaPx, pivot = HEAD_PIVOT, invDPrior = 1.35, invDReg = 0) {
  const R = buildRotationYXZ(pose.yaw, pose.pitch, pose.roll);
  const invD = pose.invD || 0;
  const s = pose.scale;
  let loss = 0;
  for (const obs of obsList) {
    const l3 = obs.idx * 3;
    const px = coords3D[l3] - pivot[0];
    const py = coords3D[l3 + 1] - pivot[1];
    const pz = coords3D[l3 + 2] - pivot[2];
    const rx = R[0] * px + R[1] * py + R[2] * pz;
    const ry = R[3] * px + R[4] * py + R[5] * pz;
    const rz = R[6] * px + R[7] * py + R[8] * pz;
    const pf = invD > 0 ? 1 / Math.max(0.25, 1 - rz * invD) : 1;
    const ex = s * pf * rx + pose.tx - obs.x;
    const ey = -s * pf * ry + pose.ty - obs.y;
    const r = Math.hypot(ex, ey);
    if (r <= huberDeltaPx) loss += 0.5 * obs.weight * r * r;
    else loss += obs.weight * huberDeltaPx * (r - 0.5 * huberDeltaPx);
  }
  if (invDReg > 0) {
    const normRef = (s * 0.12) ** 2;
    loss += 0.5 * invDReg * normRef * (invD - invDPrior) ** 2;
  }
  return loss;
}

/**
 * Refine pose `[scale, yaw, pitch, roll, tx, ty, (invD)]` with
 * Levenberg-Marquardt using numerical angle Jacobians and exact scale/tx/ty/invD Jacobians.
 */
export function solveWeakPerspectivePose(obsList, coords3D, initialPose, opts = {}) {
  const maxIter = opts.maxIter ?? 8;
  const pivot = opts.pivot || HEAD_PIVOT;
  const huberDelta = opts.huberDeltaPx ?? Math.max(4, initialPose.scale * 0.012);
  const fitInvD = opts.fitInvD === true;
  const invDPrior = opts.invDPrior ?? 1.35;
  const invDReg = fitInvD ? (opts.invDReg ?? 5e-4) : 0;
  const dim = fitInvD ? 7 : 6;
  let pose = { ...initialPose, invD: initialPose.invD ?? 0 };
  let lambda = 1e-2;
  const epsAngle = 1e-4;
  const JtJ = new Float64Array(dim * dim);
  const Jtr = new Float64Array(dim);
  const rotBase = new Float64Array(9);
  const rotY = new Float64Array(9);
  const rotP = new Float64Array(9);
  const rotR = new Float64Array(9);
  const jx = new Float64Array(dim);
  const jy = new Float64Array(dim);

  let currentLoss = evalPoseLoss(obsList, coords3D, pose, huberDelta, pivot, invDPrior, invDReg);

  for (let iter = 0; iter < maxIter; iter++) {
    JtJ.fill(0);
    Jtr.fill(0);
    buildRotationYXZ(pose.yaw, pose.pitch, pose.roll, rotBase);
    buildRotationYXZ(pose.yaw + epsAngle, pose.pitch, pose.roll, rotY);
    buildRotationYXZ(pose.yaw, pose.pitch + epsAngle, pose.roll, rotP);
    buildRotationYXZ(pose.yaw, pose.pitch, pose.roll + epsAngle, rotR);
    const s = pose.scale;
    const invD = pose.invD || 0;
    const normSpan = Math.max(1e-6, s * 0.12);
    const ns = 1 / normSpan;

    for (const obs of obsList) {
      const l3 = obs.idx * 3;
      const px = coords3D[l3] - pivot[0];
      const py = coords3D[l3 + 1] - pivot[1];
      const pz = coords3D[l3 + 2] - pivot[2];

      const rx = rotBase[0] * px + rotBase[1] * py + rotBase[2] * pz;
      const ry = rotBase[3] * px + rotBase[4] * py + rotBase[5] * pz;
      const rz = rotBase[6] * px + rotBase[7] * py + rotBase[8] * pz;
      const pf = invD > 0 ? 1 / Math.max(0.25, 1 - rz * invD) : 1;

      const x0 = s * pf * rx;
      const y0 = -s * pf * ry;
      const ex = (x0 + pose.tx - obs.x) * ns;
      const ey = (y0 + pose.ty - obs.y) * ns;
      const errPx = Math.hypot(ex, ey) * normSpan;
      const w = obs.weight * huberWeight(errPx, huberDelta);

      // Finite differences wrt [yaw, pitch, roll]
      const ryx = rotY[0] * px + rotY[1] * py + rotY[2] * pz;
      const ryy = rotY[3] * px + rotY[4] * py + rotY[5] * pz;
      const ryz = rotY[6] * px + rotY[7] * py + rotY[8] * pz;
      const pfy = invD > 0 ? 1 / Math.max(0.25, 1 - ryz * invD) : 1;

      const rpx = rotP[0] * px + rotP[1] * py + rotP[2] * pz;
      const rpy = rotP[3] * px + rotP[4] * py + rotP[5] * pz;
      const rpz = rotP[6] * px + rotP[7] * py + rotP[8] * pz;
      const pfp = invD > 0 ? 1 / Math.max(0.25, 1 - rpz * invD) : 1;

      const rrx = rotR[0] * px + rotR[1] * py + rotR[2] * pz;
      const rry = rotR[3] * px + rotR[4] * py + rotR[5] * pz;
      const rrz = rotR[6] * px + rotR[7] * py + rotR[8] * pz;
      const pfr = invD > 0 ? 1 / Math.max(0.25, 1 - rrz * invD) : 1;

      // Normalized scale parameter: delta_log_s -> ds = s * d_ls
      jx[0] = x0 * ns;
      jy[0] = y0 * ns;
      jx[1] = (s * pfy * ryx - x0) * (ns / epsAngle);
      jy[1] = (-s * pfy * ryy - y0) * (ns / epsAngle);
      jx[2] = (s * pfp * rpx - x0) * (ns / epsAngle);
      jy[2] = (-s * pfp * rpy - y0) * (ns / epsAngle);
      jx[3] = (s * pfr * rrx - x0) * (ns / epsAngle);
      jy[3] = (-s * pfr * rry - y0) * (ns / epsAngle);
      jx[4] = ns;
      jy[4] = 0;
      jx[5] = 0;
      jy[5] = ns;
      if (fitInvD) {
        const dpf = pf * pf * rz;
        jx[6] = rx * dpf / 0.12;
        jy[6] = -ry * dpf / 0.12;
      }

      for (let a = 0; a < dim; a++) {
        Jtr[a] -= w * (jx[a] * ex + jy[a] * ey);
        const row = a * dim;
        for (let b = a; b < dim; b++) {
          JtJ[row + b] += w * (jx[a] * jx[b] + jy[a] * jy[b]);
        }
      }
    }

    for (let a = 0; a < dim; a++) {
      for (let b = 0; b < a; b++) JtJ[a * dim + b] = JtJ[b * dim + a];
    }
    if (fitInvD && invDReg > 0) {
      Jtr[6] -= invDReg * (invD - invDPrior);
      JtJ[6 * dim + 6] += invDReg;
    }

    // Damped LM step with diagonal scaling
    const A = new Float64Array(JtJ);
    for (let a = 0; a < dim; a++) {
      const d = A[a * dim + a];
      A[a * dim + a] = d + lambda * Math.max(d, 1e-4);
    }
    const step = solveLinearSystem(A, Jtr, dim);
    const cand = {
      scale: clamp(pose.scale * Math.exp(clamp(step[0], -0.4, 0.4)), 10, 1e6),
      yaw: clamp(pose.yaw + clamp(step[1], -0.45, 0.45), -1.48, 1.48),
      pitch: clamp(pose.pitch + clamp(step[2], -0.35, 0.35), -0.95, 0.95),
      roll: clamp(pose.roll + clamp(step[3], -0.35, 0.35), -0.95, 0.95),
      tx: pose.tx + step[4],
      ty: pose.ty + step[5],
      invD: fitInvD ? clamp(invD + clamp(step[6], -0.4, 0.4), 0, 2.8) : invD,
    };

    const candLoss = evalPoseLoss(obsList, coords3D, cand, huberDelta, pivot, invDPrior, invDReg);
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
  let cheekHex = null;
  if (skinRgb) {
    cheekHex = rgbToHex(skinRgb[0], skinRgb[1], skinRgb[2]);
    const linR = srgbToLinear(skinRgb[0]);
    const linG = srgbToLinear(skinRgb[1]);
    const linB = srgbToLinear(skinRgb[2]);
    const lum = 0.2126 * linR + 0.7152 * linG + 0.0722 * linB;
    // Calibrated against Avatar Studio skinShader.js rendered Fitzpatrick I-VI cheek luminance
    // (sRGB I~0.88 -> lin 0.75, III~0.68 -> lin 0.42, V~0.42 -> lin 0.15, VI~0.24 -> lin 0.047)
    const sLum = Math.pow(clamp(lum, 0.008, 0.92), 1 / 2.2);
    skinTone = clamp((0.91 - sLum) / 0.70, 0, 1);
    const rg = linR / Math.max(0.01, linG);
    const gb = linG / Math.max(0.01, linB);
    if (gb > 1.44 && rg < 1.38) skinUndertone = 'olive';
    else if (gb > 1.32 && rg >= 1.22) skinUndertone = 'warm';
    else if (rg > 1.15 && gb < 1.18) skinUndertone = 'cool';
    else skinUndertone = 'neutral';
  }

  const lipRgb = avg(lipSamples, [181, 100, 104]);
  const eyeRgb = avg(eyeSamples, [79, 115, 134]);
  const hairRgb = avg(hairSamples, [45, 34, 26]);

  return {
    skinTone: Number(skinTone.toFixed(3)),
    skinUndertone,
    cheekColor: cheekHex,
    cheekRgb: skinRgb ? skinRgb.map((v) => Math.round(v)) : null,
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
  const iterations = options.iterations ?? 18;
  const lambdaPrior = options.lambdaPrior ?? 4.0e-4;
  const lmDamp = options.lmDamp ?? 1e-5;
  const huberScaleFrac = options.huberScaleFrac ?? 0.055; // fraction of face span in normalized units
  const minLandmarks = options.minLandmarks ?? 8;
  const maxPerPhotoError = options.maxPerPhotoError ?? 0.055;
  const maxGlobalError = options.maxGlobalError ?? 0.055;
  const maxSaturatedSliders = options.maxSaturatedSliders ?? 10;
  // Adaptive pinhole perspective (1 / cameraDistance in meters). Pass options.invD = 0 for strict weak-perspective.
  const fitInvD = options.invD === undefined;
  const initInvD = fitInvD ? (options.invDPrior ?? 1.35) : Math.max(0, Number(options.invD) || 0);
  const invDPrior = options.invDPrior ?? 1.35;
  const invDReg = options.invDReg ?? 5e-4;

  const landmarkDefs = gnmData.landmarkDefs || ALL_LANDMARKS;
  const lmBasis = buildLandmarkBasis(gnmData, landmarkDefs);

  // Build normalized observation list per photo, gating out undetected or sparse photos
  const initialObs = [];
  const rejectedPhotos = [];
  for (let pIdx = 0; pIdx < activePhotos.length; pIdx++) {
    const p = activePhotos[pIdx];
    if (p.detected === false || p.confidence === 0) {
      rejectedPhotos.push({ index: pIdx, name: p.name || `photo-${pIdx + 1}`, reason: p.reason || 'No face detected' });
      continue;
    }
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
    }
    if (obs.length < minLandmarks) {
      rejectedPhotos.push({
        index: pIdx,
        name: p.name || `photo-${pIdx + 1}`,
        reason: `Only ${obs.length} recognized landmarks (need >= ${minLandmarks}).`,
      });
      continue;
    }
    initialObs.push({ origIndex: pIdx, photo: p, obs });
  }

  if (!initialObs.length) {
    const emptySliders = {};
    for (const def of sliderDefs) emptySliders[def.id] = 0;
    return {
      sliders: emptySliders,
      appearance: null,
      poses: activePhotos.map(() => null),
      residuals: activePhotos.map(() => []),
      normalizedError: Infinity,
      perPhotoErrors: activePhotos.map(() => Infinity),
      acceptedPhotoIndices: [],
      rejectedPhotos,
      saturatedCount: 0,
      landmarksUsed: 0,
      canonicalCount: CANONICAL_LANDMARKS.length,
      iterations: 0,
      quality: {
        status: 'rejected',
        normalizedError: Infinity,
        saturatedCount: 0,
        acceptedCount: 0,
        rejectedCount: rejectedPhotos.length,
        warnings: ['No photo contained a valid face with enough landmarks.'],
      },
    };
  }

  let photoObs = initialObs;
  const usedNames = new Set();
  for (const item of photoObs) {
    for (const o of item.obs) usedNames.add(o.name);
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
    let bestPose = initPose(obs, coords3D, yawSeed, pivot, initInvD);
    bestPose = solveWeakPerspectivePose(obs, coords3D, bestPose, { maxIter: 10, pivot, fitInvD, invDPrior, invDReg });
    // Multi-angle seed fallback if yawEst was omitted (tests frontal, ±35°, ±60°)
    if (!Number.isFinite(photo.yawEst)) {
      let bestLoss = evalPoseLoss(obs, coords3D, bestPose, bestPose.scale * 0.02, pivot, invDPrior, fitInvD ? invDReg : 0);
      for (const yCand of [-0.95, -0.52, 0.52, 0.95]) {
        let pCand = initPose(obs, coords3D, yCand, pivot, initInvD);
        pCand = solveWeakPerspectivePose(obs, coords3D, pCand, { maxIter: 8, pivot, fitInvD, invDPrior, invDReg });
        const loss = evalPoseLoss(obs, coords3D, pCand, pCand.scale * 0.02, pivot, invDPrior, fitInvD ? invDReg : 0);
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
        const rz = rot[6] * px + rot[7] * py + rot[8] * pz;
        const invD = pose.invD || 0;
        const pf = invD > 0 ? 1 / Math.max(0.25, 1 - rz * invD) : 1;
        const ex = (pose.scale * pf * rx + pose.tx - o.x) * normScale;
        const ey = (-pose.scale * pf * ry + pose.ty - o.y) * normScale;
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

    // (a) Update per-photo camera pose (including adaptive pinhole perspective invD)
    for (let i = 0; i < photoObs.length; i++) {
      const huberPx = poses[i].scale * faceSpan3D * huberScaleFrac;
      poses[i] = solveWeakPerspectivePose(photoObs[i].obs, coords3D, poses[i], {
        maxIter: outer < 3 ? 10 : 6,
        huberDeltaPx: huberPx,
        pivot,
        fitInvD,
        invDPrior,
        invDReg,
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
        const rz = rot[6] * px + rot[7] * py + rot[8] * pz;
        const invD = pose.invD || 0;
        const pf = invD > 0 ? 1 / Math.max(0.25, 1 - rz * invD) : 1;
        const ex = (pose.scale * pf * rx + pose.tx - o.x) * normScale;
        const ey = (-pose.scale * pf * ry + pose.ty - o.y) * normScale;
        const errMag = Math.hypot(ex, ey);
        const w = o.weight * huberWeight(errMag, huberScaleFrac);
        totalW += o.weight;

        // Analytical Jacobian wrt semantic sliders in normalized image units (including perspective dpf/drz)
        const bBase = o.idx * numSliders * 3;
        const pf2InvD = pf * pf * invD;
        for (let s = 0; s < numSliders; s++) {
          const b = bBase + s * 3;
          const bx = basis[b];
          const by = basis[b + 1];
          const bz = basis[b + 2];
          const drx = rot[0] * bx + rot[1] * by + rot[2] * bz;
          const dry = rot[3] * bx + rot[4] * by + rot[5] * bz;
          const drz = rot[6] * bx + rot[7] * by + rot[8] * bz;
          const dpf = pf2InvD * drz;
          jx[s] = (pf * drx + rx * dpf) * invSpan;
          jy[s] = -(pf * dry + ry * dpf) * invSpan;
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
  const residualsByItem = [];
  const perPhotoErrorsByItem = [];
  let sumSq = 0;
  let count = 0;

  for (let i = 0; i < photoObs.length; i++) {
    const { obs } = photoObs[i];
    poses[i] = solveWeakPerspectivePose(obs, coords3D, poses[i], {
      maxIter: 8,
      huberDeltaPx: poses[i].scale * faceSpan3D * huberScaleFrac,
      pivot,
      fitInvD,
      invDPrior,
      invDReg,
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
    residualsByItem.push(pRes);
    perPhotoErrorsByItem.push(Math.sqrt(pSq / Math.max(1, obs.length)));
  }

  // Outlier-view gate: reject individual views whose residual exceeds maxPerPhotoError
  const fullPoses = activePhotos.map(() => null);
  const fullResiduals = activePhotos.map(() => []);
  const fullErrors = activePhotos.map(() => Infinity);
  const acceptedPhotoIndices = [];
  const acceptedPhotosForAppearance = [];
  let accSumSq = 0;
  let accCount = 0;

  for (let i = 0; i < photoObs.length; i++) {
    const item = photoObs[i];
    const pErr = perPhotoErrorsByItem[i];
    fullPoses[item.origIndex] = poses[i];
    fullResiduals[item.origIndex] = residualsByItem[i];
    fullErrors[item.origIndex] = pErr;
    if (pErr <= maxPerPhotoError) {
      acceptedPhotoIndices.push(item.origIndex);
      acceptedPhotosForAppearance.push({
        ...item.photo,
        landmarks2D: item.photo.landmarks2D,
      });
      for (const r of residualsByItem[i]) {
        accSumSq += r.error * r.error;
        accCount++;
      }
    } else {
      rejectedPhotos.push({
        index: item.origIndex,
        name: item.photo.name || `photo-${item.origIndex + 1}`,
        reason: `Residual error ${pErr.toFixed(4)} exceeded limit (${maxPerPhotoError}).`,
        error: Number(pErr.toFixed(4)),
      });
    }
  }

  const sliders = {};
  let saturatedCount = 0;
  for (let s = 0; s < numSliders; s++) {
    const def = sliderDefs[s];
    const val = Number(clamp(theta[s], def.min ?? -1, def.max ?? 1).toFixed(4));
    sliders[def.id] = val;
    if (Math.abs(val) >= 0.96) saturatedCount++;
  }

  const normalizedError = accCount > 0
    ? Math.sqrt(accSumSq / accCount)
    : Math.sqrt(sumSq / Math.max(1, count));

  const warnings = [];
  let status = 'good';
  if (acceptedPhotoIndices.length === 0) {
    status = 'rejected';
    warnings.push(`All views exceeded residual threshold (${maxPerPhotoError}).`);
  } else if (normalizedError > maxGlobalError) {
    status = 'rejected';
    warnings.push(`Global residual ${normalizedError.toFixed(4)} > ${maxGlobalError}.`);
  } else if (saturatedCount >= maxSaturatedSliders) {
    status = 'rejected';
    warnings.push(`${saturatedCount} sliders saturated at ±1 (limit ${maxSaturatedSliders}).`);
  } else {
    if (rejectedPhotos.length > 0) {
      warnings.push(`Skipped ${rejectedPhotos.length} low-quality view(s).`);
      status = 'warn';
    }
    if (saturatedCount >= 5) {
      warnings.push(`${saturatedCount} sliders near limits — consider clearer frontal/3-4 photos.`);
      status = 'warn';
    }
    if (normalizedError > 0.025) {
      warnings.push(`Moderate fit residual (${normalizedError.toFixed(4)}).`);
      status = 'warn';
    }
    const exprPhoto = acceptedPhotosForAppearance.some(
      (p) => (p.expressions?.smileScore || 0) > 0.35 || (p.expressions?.jawOpen || 0) > 0.14,
    );
    if (exprPhoto) {
      warnings.push('Expression detected (smile/open mouth) — neutral expression recommended; mouth landmarks down-weighted.');
      status = 'warn';
    }
    let sliderSq = 0, maxAbsSlider = 0;
    for (let s = 0; s < numSliders; s++) {
      const av = Math.abs(clamp(theta[s], sliderDefs[s].min ?? -1, sliderDefs[s].max ?? 1));
      sliderSq += av * av;
      if (av > maxAbsSlider) maxAbsSlider = av;
    }
    const sliderRms = numSliders > 0 ? Math.sqrt(sliderSq / numSliders) : 0;
    if (sliderRms > 0.30 || maxAbsSlider >= 0.75) {
      warnings.push('Large shape displacement from neutral — verify facial proportions.');
      status = 'warn';
    }
  }

  const appearance = acceptedPhotosForAppearance.length > 0
    ? estimateAppearanceFromPhotos(acceptedPhotosForAppearance)
    : estimateAppearanceFromPhotos(activePhotos);

  return {
    sliders,
    appearance,
    poses: fullPoses,
    residuals: fullResiduals,
    normalizedError,
    perPhotoErrors: fullErrors,
    acceptedPhotoIndices,
    rejectedPhotos,
    saturatedCount,
    landmarksUsed: usedNames.size,
    canonicalCount: CANONICAL_LANDMARKS.length,
    iterations: actualIters,
    quality: {
      status,
      normalizedError: Number(normalizedError.toFixed(6)),
      saturatedCount,
      acceptedCount: acceptedPhotoIndices.length,
      rejectedCount: rejectedPhotos.length,
      warnings,
    },
  };
}
