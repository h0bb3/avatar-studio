/**
 * Skin compared with skin, at the same places of the face.
 *
 * A fixed square of pixels lies on a cheek on one face and on the wing of the nose on the next, and the colour in a
 * photo is skin times light. So the places are points of the mesh, found in a picture through the camera that took it,
 * and two pictures are only compared when the same light falls on both.
 */
import { HEAD_PIVOT, buildRotationYXZ } from '../src/photo/landmarkMap.js';

const CELL = 0.008; // metres: larger than a pore or a freckle, smaller than a cheek

/**
 * Where the open skin of the face lies in a picture taken from `pose` (as the photo fit gives it).
 * @param {Float32Array} rest the points of the template, which say what part of the face a point is
 * @param {Float32Array} pos the same points on the head in the picture
 * @param {Iterable<number>} skin the points on the outside of the skin, so without teeth and the inside of the mouth
 * @returns {Array<{ cell: string, u: number, v: number }>} u and v in the pixels that the pose refers to
 */
export function skinPlaces(rest, pos, skin, pose) {
  const R = buildRotationYXZ(pose.yaw, pose.pitch, pose.roll);
  const out = [];
  for (const i of skin) {
    const o = i * 3;
    const [x, y, z] = [Math.abs(rest[o]), rest[o + 1], rest[o + 2]];
    if (z < 0.06 || y < 0.2 || y > 0.35 || x > 0.06) continue;
    if (y > 0.283 && y < 0.327 && x > 0.004) continue; // eyes and brows
    if (y > 0.25 && y < 0.268 && x < 0.014) continue; // nostrils
    if (y > 0.216 && y < 0.248 && x < 0.03) continue; // mouth
    const p = [0, 1, 2].map((q) => pos[o + q] - HEAD_PIVOT[q]);
    const [rx, ry, rz] = [0, 3, 6].map((r) => R[r] * p[0] + R[r + 1] * p[1] + R[r + 2] * p[2]);
    const s = pose.scale / Math.max(0.25, 1 - rz * (pose.invD || 0));
    out.push({ cell: `${Math.floor(rest[o] / CELL)},${Math.floor(y / CELL)}`, u: s * rx + pose.tx, v: pose.ty - s * ry });
  }
  return out;
}

/** Mean linear colour in each cell of a picture. `width`: how many of the pose's pixels the picture is wide. */
export function skinAt(page, url, places, width) {
  return page.evaluate(async (src, points, across) => {
    const img = new Image();
    img.src = src;
    await img.decode();
    const c = document.createElement('canvas');
    c.width = img.width;
    c.height = img.height;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.drawImage(img, 0, 0);
    const { data } = g.getImageData(0, 0, c.width, c.height);
    const linear = (v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4);
    const cells = {};
    for (const { cell, u, v } of points) {
      const [x, y] = [u, v].map((p) => Math.round((p * c.width) / across));
      if (!(x >= 0 && y >= 0 && x < c.width && y < c.height)) continue;
      const o = (y * c.width + x) * 4;
      const sum = (cells[cell] ??= [0, 0, 0, 0]);
      for (let q = 0; q < 3; q++) sum[q] += linear(data[o + q]);
      sum[3]++;
    }
    return Object.fromEntries(Object.entries(cells).filter(([, s]) => s[3] >= 3).map(([k, s]) => [k, s.slice(0, 3).map((v) => v / s[3])]));
  }, url, places, width);
}

/**
 * How far skin `a` lies from skin `b`, in percent of light (100 times the natural logarithm of the ratio).
 * @returns {{ shift: number[], colour: number, anywhere: number }} shift: red, green and blue in the middle place, so that
 *   hair over some of them does not count; colour: the size of that shift; anywhere: root mean square over all places,
 *   so that patches do
 */
export function skinDifference(a, b) {
  const d = Object.keys(a).filter((k) => b[k]).map((k) => a[k].map((v, q) => 100 * Math.log(Math.max(v, 1e-4) / Math.max(b[k][q], 1e-4))));
  if (d.length < 100) throw new Error(`Only ${d.length} places of the face are seen in both pictures.`);
  const rms = (v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0) / v.length);
  const shift = [0, 1, 2].map((q) => d.map((c) => c[q]).sort((x, y) => x - y)[d.length >> 1]);
  return { shift, colour: rms(shift), anywhere: rms(d.flat()) };
}
