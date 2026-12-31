/**
 * Where the brow hair grows, read from the photos.
 *
 * Each photo is laid out on the front of the fitted head, in the coordinates of
 * the head model at rest. The hair is then the dark ridge above the eye, whatever
 * the pose of the face. Both sides and all photos are averaged, since hair stays
 * in place while shadows and spectacle rims move with the view.
 */
import { buildRotationYXZ, HEAD_PIVOT } from './landmarkMap.js';
import { computeSkinNormals, deformCanonicalPositions } from './albedoProjector.js';
import { bindFrontPoint } from '../rig/skinPoint.js';

const X = Array.from({ length: 71 }, (_, i) => 3 + i); // mm from the middle of the face
const Y = Array.from({ length: 131 }, (_, i) => 298 + i * 0.5);
const KNOTS = 8;
const LID = 309.5; // below this the dark band is the fold of the eyelid, not hair
const START = X.indexOf(30);
// Upper and lower edge of the brow around its middle, for the avatar's left and right
const MARKS = { 1: [[334, 282], [293, 283]], [-1]: [[105, 52], [63, 53]] };

const lin = (c) => (c / 255) ** 2.2;
const median = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];

function luminanceAt({ data, width, height }, x, y) {
  if (!(x >= 0 && y >= 0 && x < width - 1 && y < height - 1)) return NaN;
  const [i, j] = [Math.floor(x), Math.floor(y)];
  const at = (a, b) => {
    const o = (b * width + a) * 4;
    return 0.2126 * lin(data[o]) + 0.7152 * lin(data[o + 1]) + 0.0722 * lin(data[o + 2]);
  };
  const [u, v] = [x - i, y - j];
  return (at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - v) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * v;
}

/** Distance from a point to the straight line through two others. */
function lineDistance([[ax, ay], [bx, by]], x, y) {
  return Math.abs((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / Math.max(1e-6, Math.hypot(bx - ax, by - ay));
}

/** Darkness against the forehead above, per column and row of the grid. */
function darknessMap(photos, poses, gnmData, sliders, detail, restingFace) {
  const { basePos, skinRenderToOrig, skinIndices } = gnmData;
  const pos = deformCanonicalPositions(gnmData, sliders, detail, restingFace);
  const norm = computeSkinNormals(pos, skinRenderToOrig, skinIndices);
  const sum = X.map(() => new Float64Array(Y.length));
  const weight = X.map(() => new Float64Array(Y.length));
  const guesses = [];
  const blend = (arr, b, q) => b.verts.reduce((s, v, k) => s + b.weights[k] * arr[v * 3 + q], 0);
  for (const side of [1, -1]) {
    const grid = X.map((x) => Y.map((y) => bindFrontPoint(basePos, skinRenderToOrig, skinIndices, side * x * 0.001, y * 0.001)));
    photos.forEach((photo, p) => {
      const pose = poses[p];
      const R = buildRotationYXZ(pose.yaw, pose.pitch, pose.roll);
      const marks = MARKS[side].map((pair) => [0, 1].map((q) => (photo.points478[pair[0]][q] + photo.points478[pair[1]][q]) / 2));
      grid.forEach((column, i) => {
        let nearest = Infinity;
        let guess = null;
        const lum = column.map((b, j) => {
          if (!b) return [NaN, 0];
          const [x, y, z] = [0, 1, 2].map((q) => blend(pos, b, q) - HEAD_PIVOT[q]);
          const facing = R[6] * blend(norm, b, 0) + R[7] * blend(norm, b, 1) + R[8] * blend(norm, b, 2);
          if (facing < 0.3) return [NaN, 0];
          const pf = 1 / Math.max(0.25, 1 - (R[6] * x + R[7] * y + R[8] * z) * (pose.invD || 0));
          const u = pose.tx + pose.scale * pf * (R[0] * x + R[1] * y + R[2] * z);
          const v = pose.ty - pose.scale * pf * (R[3] * x + R[4] * y + R[5] * z);
          if (i === START) {
            const d = lineDistance(marks, u, v);
            if (d < nearest) [nearest, guess] = [d, [Y[j], facing]];
          }
          return [luminanceAt(photo.imageData, u, v), facing * facing];
        });
        if (guess) guesses.push(guess);
        const skin = lum.slice(70, 110).map((l) => l[0]).filter(Number.isFinite);
        if (skin.length < 20) return;
        const ref = median(skin);
        lum.forEach(([l, w], j) => {
          if (!Number.isFinite(l)) return;
          sum[i][j] += w * Math.min(1, Math.max(0, 1 - l / Math.max(ref, 1e-4)));
          weight[i][j] += w;
        });
      });
    });
  }
  return {
    map: sum.map((c, i) => Array.from(c, (v, j) => (weight[i][j] > 0 ? v / weight[i][j] : 0))),
    startY: guesses.reduce((s, [y, w]) => s + w * y, 0) / guesses.reduce((s, [, w]) => s + w, 0),
  };
}

/** Strongest band of about brow height near `y`, then its middle and half height. */
function bandAt(column, y, reach) {
  const wide = 9; // rows, about 4.5 mm
  let best = { strength: 0, y };
  Y.forEach((yy, j) => {
    if (Math.abs(yy - y) > reach || yy < LID + 1 || j < wide || j >= Y.length - wide) return;
    const s = column.slice(j - (wide >> 1), j + (wide >> 1) + 1).reduce((a, b) => a + b, 0) / wide;
    if (s > best.strength) best = { strength: s, y: yy, j };
  });
  if (!best.j) return best;
  const limit = best.strength * 0.6;
  let [a, b] = [best.j, best.j];
  while (Y[a - 1] > LID && column[a - 1] > limit && best.j - a < 14) a--;
  while (b < Y.length - 1 && column[b + 1] > limit && b - best.j < 14) b++;
  return { strength: best.strength, y: (Y[a] + Y[b]) / 2, half: (Y[b] - Y[a]) / 2 };
}

/**
 * @param {Array<{ imageData, points478 }>} photos accepted photos and their fitted `poses`
 * @returns {number[][] | null} eight `[x, y, half height]` from the nose outwards, in mm,
 *   or null when no brow stands out from the skin
 */
export function readBrowLine(photos, poses, gnmData, { sliders, identityDetail, restingFace }) {
  const { map, startY } = darknessMap(photos, poses, gnmData, sliders, identityDetail, restingFace);
  const first = START;
  const middle = bandAt(map[first], startY, 4);
  if (!(middle.strength > 0.08)) return null;
  const found = new Map([[first, middle]]);
  for (const step of [1, -1]) {
    let [last, slope, misses] = [middle, 0, 0];
    for (let i = first + step; i >= 0 && i < X.length && misses < 3; i += step) {
      const band = bandAt(map[i], last.y + slope, 2.5);
      // It begins at once by the nose and thins out to a few hairs at the tail
      if (band.strength < middle.strength * (step > 0 ? 0.40 : 0.62)) {
        misses++;
        continue;
      }
      misses = 0;
      slope = 0.7 * slope + 0.3 * Math.max(-0.8, Math.min(0.8, band.y - last.y));
      last = { ...band, y: 0.5 * band.y + 0.5 * (last.y + slope) };
      found.set(i, last);
    }
  }
  const at = [...found.keys()].sort((a, b) => a - b);
  if (at.length < 18) return null;
  const smooth = (i, key) => {
    const near = at.filter((k) => Math.abs(k - i) <= 3).map((k) => found.get(k)[key]);
    return near.reduce((a, b) => a + b, 0) / near.length;
  };
  const [from, to] = [at[0], at[at.length - 1]];
  const line = Array.from({ length: KNOTS }, (_, k) => {
    const i = from + ((to - from) * k) / (KNOTS - 1);
    return [X[0] + i, smooth(i, 'y'), smooth(i, 'half')].map((v) => Number(v.toFixed(2)));
  });
  return line.slice(2, 6).every(([, y]) => y > LID) ? line : null;
}
