/**
 * Rewrites the expressions of a binary glTF as sparse accessors: only the points that move are written.
 * three's exporter stores every expression in full, and most of that is zeros.
 */
const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;
const FLOAT = 5126;
const STILL = 1e-6; // metres

/** @param {ArrayBuffer} glb @returns {ArrayBuffer} */
export function sparseMorphs(glb) {
  const head = new DataView(glb);
  const jsonLength = head.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(glb, 20, jsonLength)));
  const bin = new Uint8Array(glb, 20 + jsonLength + 8);

  const views = [];
  const parts = [];
  let size = 0;
  const add = (bytes, view = {}) => {
    parts.push([size, bytes]);
    views.push({ ...view, buffer: 0, byteOffset: size, byteLength: bytes.byteLength });
    size += Math.ceil(bytes.byteLength / 4) * 4;
    return views.length - 1;
  };
  const moved = new Map(); // old view -> new view
  const keep = (old) => {
    if (!moved.has(old)) {
      const v = json.bufferViews[old];
      const from = v.byteOffset || 0;
      moved.set(old, add(bin.subarray(from, from + v.byteLength), v));
    }
    return moved.get(old);
  };

  const morphs = new Set((json.meshes || []).flatMap((m) => m.primitives).flatMap((p) => p.targets || []).flatMap((t) => Object.values(t)));
  (json.accessors || []).forEach((a, index) => {
    if (a.bufferView === undefined) return;
    if (!morphs.has(index) || a.componentType !== FLOAT || a.type !== 'VEC3' || json.bufferViews[a.bufferView].byteStride > 12) {
      a.bufferView = keep(a.bufferView);
      return;
    }
    const from = (json.bufferViews[a.bufferView].byteOffset || 0) + (a.byteOffset || 0);
    const all = new Float32Array(bin.slice(from, from + a.count * 12).buffer);
    const points = [];
    for (let i = 0; i < a.count; i++) {
      if (Math.max(Math.abs(all[i * 3]), Math.abs(all[i * 3 + 1]), Math.abs(all[i * 3 + 2])) > STILL) points.push(i);
    }
    delete a.bufferView; // without one, every point is zero
    delete a.byteOffset;
    if (!points.length) {
      a.min = [0, 0, 0];
      a.max = [0, 0, 0];
      return;
    }
    const short = a.count <= 65535;
    const values = new Float32Array(points.length * 3);
    points.forEach((p, n) => values.set(all.subarray(p * 3, p * 3 + 3), n * 3));
    const bytes = (array) => new Uint8Array(array.buffer);
    a.sparse = {
      count: points.length,
      indices: { bufferView: add(bytes(short ? Uint16Array.from(points) : Uint32Array.from(points))), componentType: short ? 5123 : 5125 },
      values: { bufferView: add(bytes(values)) },
    };
  });
  for (const image of json.images || []) if (image.bufferView !== undefined) image.bufferView = keep(image.bufferView);
  json.bufferViews = views;
  json.buffers = [{ byteLength: size }];

  const text = new TextEncoder().encode(JSON.stringify(json));
  const textSize = Math.ceil(text.length / 4) * 4;
  const out = new ArrayBuffer(28 + textSize + size);
  const view = new DataView(out);
  const u8 = new Uint8Array(out);
  [head.getUint32(0, true), 2, out.byteLength, textSize, JSON_CHUNK].forEach((v, i) => view.setUint32(i * 4, v, true));
  u8.fill(0x20, 20, 20 + textSize);
  u8.set(text, 20);
  view.setUint32(20 + textSize, size, true);
  view.setUint32(24 + textSize, BIN_CHUNK, true);
  for (const [at, bytes] of parts) u8.set(bytes, 28 + textSize + at);
  return out;
}
