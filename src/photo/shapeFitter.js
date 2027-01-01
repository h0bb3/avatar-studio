/**
 * Fit the full identity space (64 PCA modes) and the resting expression to all
 * 468 face points of each photo.
 *
 * The slider fit in photoFitter.js uses 38 points and 25 directions and gives a
 * robust start. This step refines it. Each point knows how much it wanders
 * (public/assets/face_points.json, from tools/calibrate-landmarks.mjs), and the
 * PCA modes have unit variance, so the balance between the photo and an average
 * face follows from the numbers. Expressions are solved per photo, so that a raised
 * brow or a lowered lid is not mistaken for the shape of the skull.
 */
import { lipSteps, mouthByItself, mouthMm, moveLips, plainSliders } from '../rig/sliders.js';
import { HEAD_PIVOT, buildRotationYXZ } from './landmarkMap.js';
import { solveLinearSystem, solveWeakPerspectivePose } from './photoFitter.js';

/** Expressions a face at rest may carry in a photo, with the spread we expect.
 * Not the pucker: it moves the lips a full centimetre, and the fit used it for lips that are simply full. */
const REST_SHAPES = [
  ['eyes_closed_l', 0.3], ['eyes_closed_r', 0.3],
  ['upper_lid_raiser_l', 0.2], ['upper_lid_raiser_r', 0.2],
  ['lid_tightener_l', 0.2], ['lid_tightener_r', 0.2],
  ['brow_lowerer_l', 0.3], ['brow_lowerer_r', 0.3],
  ['inner_brow_raiser_l', 0.3], ['inner_brow_raiser_r', 0.3],
  ['outer_brow_raiser_l', 0.3], ['outer_brow_raiser_r', 0.3],
  ['jaw_drop', 0.4],
  ['lip_corner_puller_l', 0.3], ['lip_corner_puller_r', 0.3],
  ['lip_corner_depressor_l', 0.3], ['lip_corner_depressor_r', 0.3],
  ['lip_stretcher_l', 0.2], ['lip_stretcher_r', 0.2],
  ['lip_pressor_l', 0.25], ['lip_pressor_r', 0.25],
  ['chin_raiser_b', 0.2],
  ['cheek_raiser_l', 0.2], ['cheek_raiser_r', 0.2],
];

/** Neighbouring points err together. This is roughly how many count as one. */
const POINTS_PER_OBSERVATION = 6;
const PRIOR_YAW_LIMIT = (62 * Math.PI) / 180;

// A good fit ends near 2 mm. Far above that the points do not belong to the shape.
const MAX_ERROR_MM = 6;

/**
 * @param {Array} photos `{ points478: [[x, y], ...], pose }` in pixels, with a start pose
 * @param {Object} gnm from `gnmModel.getPhotoFitData()`
 * @param {Object} table contents of face_points.json
 * @param {Object} [options] `{ start: Float64Array(K), iterations, strength }`
 * @returns {{ identity, expressions, poses, errorMm, photoErrorsMm } | null} null when it found no believable face
 */
export function fitShape(photos, gnm, table, options = {}) {
  const { meanPos, idQ, idScales, expressions, exprIndices, exprDeltas, lips } = gnm;
  const K = idScales.length;
  const stride = meanPos.length;
  const strength = options.strength ?? 6; // measured on people the model never saw: weaker is no truer, only blander
  const iterations = options.iterations ?? 14;
  const lean = 0.5; // the prior is centred halfway between the average face and the slider fit

  // Collect the vertices in use and their identity and expression directions.
  const slot = new Map();
  for (const row of table.vertex) for (const v of row) if (v >= 0 && !slot.has(v)) slot.set(v, slot.size);
  const n = slot.size;
  const base = new Float64Array(n * 3);
  const idDir = new Float64Array(n * 3 * K);
  for (const [v, i] of slot) {
    for (let a = 0; a < 3; a++) {
      base[i * 3 + a] = meanPos[v * 3 + a];
      for (let k = 0; k < K; k++) {
        const d = (idQ[k * stride + v * 3 + a] * idScales[k]) / 32767;
        // Where each face point lies was measured on heads that had no bow in their lips yet
        if (k === lips.before) base[i * 3 + a] += d;
        else idDir[(i * 3 + a) * K + k] = d;
      }
    }
  }
  const shapes = REST_SHAPES.map(([name, sigma]) => ({ info: expressions.find((e) => e.name === name), name, sigma })).filter((s) => s.info);
  const E = shapes.length;
  const exDir = new Float64Array(n * 3 * E);
  shapes.forEach(({ info }, e) => {
    for (let i = info.offset; i < info.offset + info.count; i++) {
      const at = slot.get(exprIndices[i]);
      if (at === undefined) continue;
      for (let a = 0; a < 3; a++) exDir[(at * 3 + a) * E + e] = (exprDeltas[i * 3 + a] * info.scale) / 32767;
    }
  });

  const P = photos.length;
  // Closed lips are closed: a millimetre of open jaw would show the teeth
  const JAW = shapes.findIndex((s) => s.name === 'jaw_drop');
  const shut = photos.map(({ points478: q }) => Math.hypot(q[13][0] - q[14][0], q[13][1] - q[14][1]) < 0.045 * Math.hypot(q[61][0] - q[291][0], q[61][1] - q[291][1]));
  const M = K + P * E;
  const x = new Float64Array(M);
  if (options.start) x.set(options.start);
  const poses = photos.map((p) => ({ ...p.pose }));
  const yawSteps = table.yaws.map((d) => (d * Math.PI) / 180);

  /** Position of a point: a blend of the two calibrated yaws around the pose. */
  const observations = (p) => {
    const yaw = Math.max(yawSteps[0], Math.min(yawSteps.at(-1), poses[p].yaw));
    let y = 0;
    while (y < yawSteps.length - 2 && yaw > yawSteps[y + 1]) y++;
    const f = (yaw - yawSteps[y]) / (yawSteps[y + 1] - yawSteps[y]);
    const out = [];
    for (let l = 0; l < 468; l++) {
      const pt = photos[p].points478[l];
      const [va, vb] = [table.vertex[y][l], table.vertex[y + 1][l]];
      if (!Number.isFinite(pt?.[0]) || !Number.isFinite(pt[1]) || va < 0 || vb < 0) continue;
      const mm = (1 - f) * table.spread[y][l] + f * table.spread[y + 1][l];
      const sigma = 0.0012 + mm * 0.001;
      out.push({ a: slot.get(va), b: slot.get(vb), f, x: pt[0], y: pt[1], w: 1 / (sigma * sigma * POINTS_PER_OBSERVATION) });
    }
    return out;
  };

  const point = (o, p, out) => {
    for (let a = 0; a < 3; a++) {
      let v = 0;
      for (const [i, f] of [[o.a, 1 - o.f], [o.b, o.f]]) {
        const r = i * 3 + a;
        let s = base[r];
        for (let k = 0; k < K; k++) s += x[k] * idDir[r * K + k];
        for (let e = 0; e < E; e++) s += x[K + p * E + e] * exDir[r * E + e];
        v += f * s;
      }
      out[a] = v;
    }
  };

  const R = new Float64Array(9);
  const q = new Float64Array(3);
  const jx = new Float64Array(K + E);
  const jy = new Float64Array(K + E);
  let errorMm = Infinity;
  const photoErrorsMm = new Array(P).fill(Infinity);
  let settled = false;

  // The last round only measures the final shape.
  for (let it = 0; it <= iterations; it++) {
    const H = new Float64Array(M * M);
    const g = new Float64Array(M);
    let sum = 0;
    let count = 0;
    for (let p = 0; p < P; p++) {
      const [sumBefore, countBefore] = [sum, count];
      const obs = observations(p);
      const coords = new Float64Array(obs.length * 3);
      obs.forEach((o, i) => {
        point(o, p, q);
        coords.set(q, i * 3);
      });
      const wMax = obs.reduce((m, o) => Math.max(m, o.w), 0);
      poses[p] = solveWeakPerspectivePose(
        obs.map((o, i) => ({ idx: i, x: o.x, y: o.y, weight: o.w / wMax })),
        coords,
        poses[p],
        { maxIter: 6, fitInvD: true, huberDeltaPx: poses[p].scale * 0.006 },
      );
      const pose = poses[p];
      buildRotationYXZ(pose.yaw, pose.pitch, pose.roll, R);
      const far = Math.max(0, Math.abs(pose.yaw) - PRIOR_YAW_LIMIT) > 0 ? 0.3 : 1;
      obs.forEach((o, i) => {
        const [px, py, pz] = [coords[i * 3] - HEAD_PIVOT[0], coords[i * 3 + 1] - HEAD_PIVOT[1], coords[i * 3 + 2] - HEAD_PIVOT[2]];
        const rx = R[0] * px + R[1] * py + R[2] * pz;
        const ry = R[3] * px + R[4] * py + R[5] * pz;
        const rz = R[6] * px + R[7] * py + R[8] * pz;
        const pf = 1 / Math.max(0.25, 1 - rz * pose.invD);
        const ex = pf * rx - (o.x - pose.tx) / pose.scale;
        const ey = pf * ry + (o.y - pose.ty) / pose.scale;
        const r = Math.hypot(ex, ey);
        sum += r;
        count++;
        const huber = r > 0.006 ? 0.006 / r : 1;
        const w = o.w * huber * far * strength;
        const d = pf * pf * pose.invD;
        const fill = (dir, dim, from) => {
          for (let c = 0; c < dim; c++) {
            const [bx, by, bz] = [0, 1, 2].map((a) => (1 - o.f) * dir[(o.a * 3 + a) * dim + c] + o.f * dir[(o.b * 3 + a) * dim + c]);
            const dz = R[6] * bx + R[7] * by + R[8] * bz;
            jx[from + c] = pf * (R[0] * bx + R[1] * by + R[2] * bz) + rx * d * dz;
            jy[from + c] = pf * (R[3] * bx + R[4] * by + R[5] * bz) + ry * d * dz;
          }
        };
        fill(idDir, K, 0);
        fill(exDir, E, K);
        const col = (c) => (c < K ? c : K + p * E + c - K);
        for (let a = 0; a < K + E; a++) {
          const ca = col(a);
          g[ca] -= w * (jx[a] * ex + jy[a] * ey);
          const [wa, wb] = [w * jx[a], w * jy[a]];
          for (let b = a; b < K + E; b++) H[ca * M + col(b)] += wa * jx[b] + wb * jy[b];
        }
      });
      photoErrorsMm[p] = (1000 * (sum - sumBefore)) / Math.max(1, count - countBefore);
    }
    errorMm = (1000 * sum) / Math.max(1, count);
    if (settled || it === iterations) break;
    for (let a = 0; a < M; a++) for (let b = 0; b < a; b++) H[a * M + b] = H[b * M + a];
    for (let a = 0; a < M; a++) {
      const sigma = a < K ? 1 : shapes[(a - K) % E].sigma;
      H[a * M + a] += 1 / (sigma * sigma);
      g[a] -= (x[a] - (a < K ? lean * (options.start?.[a] || 0) : 0)) / (sigma * sigma);
    }
    const step = solveLinearSystem(H, g, M);
    let largest = 0;
    for (let a = 0; a < M; a++) {
      const next = a < K ? Math.max(-3.5, Math.min(3.5, x[a] + step[a])) : Math.max(0, Math.min((a - K) % E === JAW && shut[Math.floor((a - K) / E)] ? 0 : 1, x[a] + step[a]));
      largest = Math.max(largest, Math.abs(next - x[a]));
      x[a] = next;
    }
    settled = largest < 0.004;
  }

  if (!x.every(Number.isFinite) || !(errorMm < MAX_ERROR_MM)) return null;
  return {
    identity: Array.from(x.subarray(0, K)),
    expressions: photos.map((_, p) => Object.fromEntries(shapes.map((s, e) => [s.name, x[K + p * E + e]]))),
    poses,
    errorMm,
    photoErrorsMm,
  };
}

/** Split a PCA shape into slider values (within their range) and the rest. */
export function splitIdentity(identity, { sliderDefs, sliderVectors, lips }) {
  const K = identity.length;
  // The lips are read off the head itself: how full they are, in steps of the slider
  const defs = sliderDefs.filter((s) => s.id !== 'lipFullness');
  const S = defs.length;
  const V = defs.map((s) => sliderVectors[s.id] || []);
  const dot = (a, b) => {
    let s = 0;
    for (let k = 0; k < K; k++) s += (a[k] || 0) * (b[k] || 0);
    return s;
  };
  const A = new Float64Array(S * S);
  const rhs = new Float64Array(S);
  for (let i = 0; i < S; i++) {
    rhs[i] = dot(V[i], identity);
    for (let j = 0; j < S; j++) A[i * S + j] = dot(V[i], V[j]);
    A[i * S + i] += 2.5; // keep overlapping sliders from pulling against each other
  }
  const values = solveLinearSystem(A, rhs, S);
  const within = (s, v) => Number(Math.max(s.min ?? -1, Math.min(s.max ?? 1, v)).toFixed(4));
  const detail = Array.from(identity);
  const sliders = {};
  for (const s of sliderDefs) sliders[s.id] = s.id === 'lipFullness' ? within(s, lipSteps(identity, lips)) : within(s, values[defs.indexOf(s)]);
  moveLips(detail, -sliders.lipFullness, sliderVectors, lips); // first off, since the rig puts it on last
  const plain = plainSliders(sliders, { sliderDefs, sliderVectors, lips }); // as the rig adds them, the mouth kept
  for (let k = 0; k < detail.length; k++) detail[k] -= plain[k] || 0;
  // The bow and the groove are read off it too, in mm, no deeper or flatter than the rig makes them: their sliders would stand still
  for (const [id, own] of Object.entries(lips.own)) {
    const byItself = mouthByItself(identity, id, sliders, { lips }), read = mouthMm(identity, id, lips);
    const mm = Math.min(own.most, Math.max(own.least, read));
    sliders[id] = within({}, (mm - own.mean - byItself) / own.step);
    detail[own.mode] += (mm - read - byItself - sliders[id] * own.step) / own.unit;
  }
  return { sliders, detail };
}
