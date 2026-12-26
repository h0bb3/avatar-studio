/**
 * Spectacles fitted to the head: rims, bridge, nose pads and temples.
 *
 * Everything is measured on the identity shape without expressions, so the
 * frame keeps its place while the face moves. It follows the head rigidly.
 */
import * as THREE from 'three';
import { EYEWEAR_STYLES } from '../api/eyewearStyles.js';

const TILT = 0.10; // lenses lean in at the bottom
const CLEARANCE = 0.0025;

export function createEyewear(gnmModel) {
  const group = new THREE.Group();
  group.name = 'eyewear';
  group.matrixAutoUpdate = false;
  group.visible = false;
  const frame = new THREE.MeshPhysicalMaterial({ name: 'eyewearFrame', roughness: 0.32, metalness: 1 });
  const lens = new THREE.MeshPhysicalMaterial({
    name: 'eyewearLens', transparent: true, roughness: 0.03, metalness: 0, depthWrite: false, side: THREE.DoubleSide, specularIntensity: 0.6,
  });
  const data = gnmModel.getPhotoFitData();
  const skin = [...new Set(data.skinRenderToOrig)];
  const eyes = ['left', 'right'].map((s) => new THREE.Vector3(...gnmModel.anchors.eyeCenters[s].center));
  let shapeKey = null;
  let styleKey = '';
  let shape = null;
  let shadows = false; // a thin wire so near the skin only leaves scraps of a shadow

  function identityShape(z) {
    const pos = Float32Array.from(data.basePos);
    for (let k = 0; k < z.length; k++) {
      const w = (z[k] * data.idScales[k]) / 32767;
      if (w) for (let i = 0, o = k * pos.length; i < pos.length; i++) pos[i] += w * data.idQ[o + i];
    }
    return pos;
  }

  /** Surface height towards the camera in a box around (x, y). */
  function frontOf(pos, x, y, rx, ry) {
    let best = -Infinity;
    for (const v of skin) {
      if (Math.abs(pos[v * 3] - x) < rx && Math.abs(pos[v * 3 + 1] - y) < ry) best = Math.max(best, pos[v * 3 + 2]);
    }
    return best;
  }

  /** Half width of the head beside a temple, without the outer ear. */
  function sideAt(pos, y, z, sign) {
    let best = 0;
    for (const v of skin) {
      if (Math.abs(pos[v * 3 + 1] - y) < 0.004 && Math.abs(pos[v * 3 + 2] - z) < 0.005) best = Math.max(best, sign * pos[v * 3]);
    }
    return best;
  }

  function clear() {
    for (const m of [...group.children]) {
      m.geometry.dispose();
      group.remove(m);
    }
  }

  function add(geometry, material, name) {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = name;
    mesh.castShadow = shadows && material === frame;
    mesh.receiveShadow = material === frame;
    if (material === lens) mesh.renderOrder = 6;
    group.add(mesh);
  }
  const tube = (points, radius, closed = false, segments = 40) =>
    add(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points, closed, 'centripetal'), segments, radius, 10, closed), frame, 'eyewear_frame');
  const ball = (p, radius) => add(new THREE.SphereGeometry(radius, 14, 10).translate(p.x, p.y, p.z), frame, 'eyewear_frame');

  function build(state) {
    clear();
    const style = EYEWEAR_STYLES[state.style];
    const pos = shape;
    const at = (v) => new THREE.Vector3(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]);
    // The eye joints move with the skin around them.
    const near = eyes.map((e) => {
      let sum = 0;
      const shift = new THREE.Vector3();
      for (const v of skin) {
        const d2 = (data.basePos[v * 3] - e.x) ** 2 + (data.basePos[v * 3 + 1] - e.y) ** 2;
        if (d2 > 0.0004 || data.basePos[v * 3 + 2] < 0.08) continue;
        const w = Math.exp(-d2 / 0.0001);
        sum += w;
        for (const [q, a] of ['x', 'y', 'z'].entries()) shift[a] += w * (pos[v * 3 + q] - data.basePos[v * 3 + q]);
      }
      return e.clone().addScaledVector(shift, 1 / Math.max(sum, 1e-9));
    });
    const half = (near[0].x - near[1].x) / 2;
    const middle = (near[0].x + near[1].x) / 2;
    const scale = state.size * (half / 0.0309);
    const rx = style.rx * scale;
    const ry = style.ry * scale * state.lensHeight;
    const wire = style.wire * state.thickness;
    shadows = wire >= 0.0016;
    const y = (near[0].y + near[1].y) / 2 - 0.001 + state.height * 0.01;
    // Keep room for the bridge between large lenses.
    const cx = Math.max(half + 0.0005, rx + 0.0065);
    let z = -Infinity;
    for (const s of [1, -1]) z = Math.max(z, frontOf(pos, middle + s * cx, y, rx * 0.75, ry * 0.75));
    z += CLEARANCE + wire;
    const lean = (p) => new THREE.Vector3(p.x, p.y, z + (p.y - y) * TILT - (Math.abs(p.x - middle) - cx) * 0.06);

    const outline = (sign, inset = 0, count = 56) => Array.from({ length: count }, (_, i) => {
      const a = (i / count) * 2 * Math.PI;
      const c = Math.cos(a);
      const s = Math.sin(a);
      const e = 2 / style.power;
      // Aviators and classic frames narrow towards the nose at the bottom.
      const drop = 1 - (style.drop || 0) * Math.max(0, -s) * Math.max(0, -c);
      return lean(new THREE.Vector3(
        middle + sign * (cx + (rx - inset) * Math.sign(c) * Math.abs(c) ** e * drop),
        y + (ry - inset) * Math.sign(s) * Math.abs(s) ** e,
        0,
      ));
    });

    for (const sign of [1, -1]) {
      tube(outline(sign), wire, true, 96);
      const rim = outline(sign, wire * 0.4);
      const centre = lean(new THREE.Vector3(middle + sign * cx, y, 0));
      const vertices = [centre.x, centre.y, centre.z + 0.0008];
      for (const p of rim) vertices.push(p.x, p.y, p.z);
      const index = [];
      for (let i = 0; i < rim.length; i++) {
        const a = i + 1;
        const b = ((i + 1) % rim.length) + 1;
        index.push(0, ...(sign > 0 ? [a, b] : [b, a]));
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
      g.setIndex(index);
      g.computeVertexNormals();
      add(g, lens, 'eyewear_lens');

      // Hinge, temple over the ear and the bend behind it.
      const ear = at(gnmModel.anchors.landmarks[sign > 0 ? 'earLeft' : 'earRight']);
      const root = lean(new THREE.Vector3(middle + sign * (cx + rx), y + ry * 0.12, 0));
      const hinge = new THREE.Vector3(Math.max(sign * root.x + 0.005, sideAt(pos, y, z - 0.03, sign) + 0.004) * sign, root.y, root.z - 0.004);
      tube([root, new THREE.Vector3((root.x + hinge.x) / 2, root.y, root.z + 0.0004), hinge], wire * 1.1, false, 12);
      ball(root, wire * 1.7);
      ball(hinge, wire * 1.8);
      let top = ear.y;
      for (const v of skin) {
        if (sign * pos[v * 3] > sign * ear.x - 0.012 && Math.abs(pos[v * 3 + 2] - ear.z) < 0.02 && Math.abs(pos[v * 3 + 1] - ear.y) < 0.045) top = Math.max(top, pos[v * 3 + 1]);
      }
      const rest = new THREE.Vector3(0, top - 0.010, ear.z + 0.002);
      // The head widens towards the ear. The ear itself sticks out, so the
      // last stretch keeps the width measured just in front of it.
      const path = [hinge];
      let width = sign * hinge.x;
      for (const f of [0.2, 0.4, 0.6, 0.8, 1]) {
        const py = hinge.y + (rest.y - hinge.y) * f;
        const pz = hinge.z + (rest.z - hinge.z) * f;
        const side = sideAt(pos, py, Math.max(pz, ear.z + 0.022), sign) + wire * 1.15 + 0.001;
        width = Math.max(side, width - 0.0015);
        path.push(new THREE.Vector3(sign * width, py, pz));
      }
      const last = path.at(-1);
      path.push(new THREE.Vector3(last.x - sign * 0.002, last.y - 0.006, last.z - 0.012));
      path.push(new THREE.Vector3(last.x - sign * 0.005, last.y - 0.024, last.z - 0.022));
      tube(path, wire * 1.15, false, 70);

      // Nose pad on its arm.
      const inner = lean(new THREE.Vector3(middle + sign * (cx - rx), y - ry * 0.25, 0));
      if (wire < 0.0016) {
        const px = Math.max(0.0065, sign * (inner.x - middle) - 0.003);
        const pad = new THREE.Vector3(middle + sign * px, inner.y - 0.002, Math.max(frontOf(pos, middle + sign * px, inner.y - 0.002, 0.0025, 0.003), z - 0.016) + 0.0012);
        tube([inner, new THREE.Vector3((inner.x + pad.x) / 2, inner.y + 0.001, Math.min(inner.z, pad.z) - 0.002), pad], wire * 0.7, false, 14);
        const g = new THREE.SphereGeometry(1, 14, 10).scale(0.0009, 0.0038, 0.0019).rotateY(sign * 0.7).translate(pad.x, pad.y, pad.z);
        add(g, frame, 'eyewear_frame');
      }
    }

    // The bridge arches over the nose without touching it.
    const by = y + ry * 0.22;
    const gap = cx - rx;
    const nose = frontOf(pos, middle, by + 0.003, 0.004, 0.005) + 0.0015 + wire;
    const side = (s) => lean(new THREE.Vector3(middle + s * gap, by, 0));
    const crown = new THREE.Vector3(middle, by + Math.min(0.0045, gap * 0.4), Math.max(z + 0.001, nose));
    const shoulder = (s) => new THREE.Vector3(middle + s * gap * 0.5, by + Math.min(0.0032, gap * 0.3), Math.max(z + 0.0008, nose - 0.002));
    tube([side(-1), shoulder(-1), crown, shoulder(1), side(1)], wire * 1.15, false, 32);
  }

  function update(state) {
    group.visible = Boolean(EYEWEAR_STYLES[state.style]?.rx);
    if (!group.visible) return;
    group.matrix.copy(gnmModel.getHeadMatrix());
    group.matrixWorldNeedsUpdate = true;
    const z = gnmModel.getRawIdentity();
    const moved = !shapeKey || shapeKey.some((v, i) => v !== z[i]);
    if (moved) {
      shapeKey = Float32Array.from(z);
      shape = identityShape(z);
    }
    const key = [state.style, state.size, state.lensHeight, state.thickness, state.height].join();
    if (moved || key !== styleKey) {
      styleKey = key;
      build(state);
    }
    frame.color.set(state.color);
    frame.metalness = state.metalness;
    frame.roughness = 0.42 - 0.12 * state.metalness;
    lens.color.set(state.lensColor);
    lens.opacity = state.lensOpacity;
  }

  /** Points on the frame at rest, for leaving it out of the skin read from photos. */
  function framePoints() {
    if (!group.visible) return null;
    return group.children.filter((m) => m.material === frame).flatMap((m) => Array.from(m.geometry.attributes.position.array));
  }

  function dispose() {
    clear();
    frame.dispose();
    lens.dispose();
  }

  return { group, update, framePoints, dispose };
}
