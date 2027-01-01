/**
 * Spectacles fitted to the head, the way an optician does it: the front stands clear of the eyes, brows and cheeks, the
 * pads lie flat against the sides of the nose, and the temples rest where the ears grow out of the head.
 *
 * Everything is measured on the head at rest, so the frame keeps its place while the face moves. It follows the head rigidly.
 */
import * as THREE from 'three';
import { EYEWEAR_STYLES } from '../api/eyewearStyles.js';
import { castAt, linesAlong, trianglesNear } from './skinCast.js';

const TILT = 0.10; // the lenses lean in at the bottom
const WRAP = 0.06; // and follow the face round
const CORNEA = 0.0146; // from the middle of the eye to the front of it
const VERTEX = 0.0125; // from there to the lens: room for the lashes
const CLEARANCE = 0.0014; // between the front and the skin
const PAD = { wide: 0.0034, high: 0.0062, thick: 0.0019 }; // half sizes, and how thick the silicone is

const V = (x, y, z) => new THREE.Vector3(x, y, z);
const UP = V(0, 1, 0);
const FORWARD = V(0, 0, 1);
const bend = (v, power) => Math.sign(v) * Math.abs(v) ** power;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const through = (points, count, closed = false) => {
  const out = new THREE.CatmullRomCurve3(points, closed, 'centripetal').getSpacedPoints(count);
  return closed ? out.slice(0, -1) : out;
};
const bezier = (a, b, c, d, count) => new THREE.CubicBezierCurve3(a, b, c, d).getPoints(count);

/** A surface through rings of equally many points. */
function skinOver(rings, closed = false) {
  const n = rings[0].length;
  const index = [];
  for (let r = 0; r < rings.length - (closed ? 0 : 1); r++) {
    const [a, b] = [r * n, ((r + 1) % rings.length) * n];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      index.push(a + i, a + j, b + i, a + j, b + j, b + i);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(rings.flat().flatMap((p) => [p.x, p.y, p.z]), 3));
  g.setIndex(index);
  g.computeVertexNormals();
  return g;
}

/**
 * A rod along `points` with round ends. Its section is `deep` (half) towards `facing` and `wide` across; `square` is 2 for
 * an oval and more for a slab with rounded edges. `grow(0 to 1)` scales `wide`, and `deep` with it, but a slab gets a little thinner where it is wider.
 */
function rod(points, { wide, deep = wide, square = 2, facing = FORWARD, closed = false, sides = 14, grow = () => 1 }) {
  const last = points.length - 1;
  const ends = [[0, 1], [0.5, 0.87], [0.87, 0.5]];
  const stops = points.map((_, i) => [i, 1, 0]);
  if (!closed) {
    stops.unshift(...ends.map(([size, out]) => [0, size, -out]));
    stops.push(...ends.map(([size, out]) => [last, size, out]).reverse());
  }
  return skinOver(stops.map(([i, size, out]) => {
    const t = (closed ? points[(i + 1) % points.length] : points[Math.min(last, i + 1)]).clone()
      .sub(closed ? points[(i + last) % points.length] : points[Math.max(0, i - 1)]).normalize();
    const v = facing.clone().addScaledVector(t, -facing.dot(t)).normalize();
    const u = v.clone().cross(t);
    const k = grow(i / last);
    const [w, d] = [size * wide * k, size * deep * (square > 2 ? k ** -0.25 : k)];
    return Array.from({ length: sides }, (_, j) => {
      const a = (j / sides) * 2 * Math.PI;
      return points[i].clone().addScaledVector(t, out * Math.min(wide, deep) * (closed ? 0 : 0.9))
        .addScaledVector(u, w * bend(Math.cos(a), 2 / square)).addScaledVector(v, d * bend(Math.sin(a), 2 / square));
    });
  }), closed);
}

export function createEyewear(gnmModel) {
  const group = new THREE.Group();
  group.name = 'eyewear';
  group.matrixAutoUpdate = false;
  group.visible = false;
  const frame = new THREE.MeshPhysicalMaterial({ name: 'eyewearFrame', roughness: 0.32, metalness: 1 });
  const lens = new THREE.MeshPhysicalMaterial({
    name: 'eyewearLens', transparent: true, roughness: 0.03, metalness: 0, depthWrite: false, side: THREE.DoubleSide, specularIntensity: 0.6,
  });
  const silicone = new THREE.MeshPhysicalMaterial({ name: 'eyewearPad', color: '#f0e9df', transparent: true, opacity: 0.34, roughness: 0.16, metalness: 0 });
  // Clear silicone shows at its edge and by what it mirrors, more than by its colour
  silicone.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `
      float edge = 1.0 - abs( dot( normalize( normal ), normalize( vViewPosition ) ) );
      diffuseColor.a = clamp( diffuseColor.a * mix( 0.65, 2.1, edge * edge ) + dot( totalSpecular, vec3( 0.5 ) ), 0.0, 1.0 );
      #include <opaque_fragment>`);
  };
  const data = gnmModel.getPhotoFitData();
  const triangles = Array.from(data.skinIndices, (i) => data.skinRenderToOrig[i]);
  const skin = [...new Set(data.skinRenderToOrig)];
  const eyes = ['left', 'right'].map((s) => V(...gnmModel.anchors.eyeCenters[s].center));
  const ears = ['earLeft', 'earRight'].map((e) => gnmModel.anchors.landmarks[e]);
  // The skin a frame can come near, with room for what identities do to it
  const region = (keep) => trianglesNear(data.basePos, triangles, keep);
  const parts = {
    // without the edges of the lids, thousands of small triangles that no rim and no pad comes near
    front: region((x, y, z) => z > 0.045 && y > 0.235 && y < 0.37 && Math.abs(x) < 0.075
      && (Math.abs(x) < 0.02 || eyes.every((e) => ((x - e.x) / 0.014) ** 2 + ((y - e.y) / 0.005) ** 2 > 1))),
    nose: region((x, y, z) => z > 0.085 && y > 0.275 && y < 0.335 && Math.abs(x) < 0.03),
    sides: [1, -1].map((s) => region((x, y, z) => s * x > 0.045 && y > 0.235 && y < 0.35 && z > -0.06 && z < 0.11)),
    ears: [1, -1].map((s) => region((x, y, z) => s * x > 0.06 && y > 0.25 && y < 0.34 && z > -0.02 && z < 0.06)),
  };
  // and the skin around each eye, which its joint moves with
  const lids = eyes.map((e) => skin.flatMap((v) => {
    const d2 = (data.basePos[v * 3] - e.x) ** 2 + (data.basePos[v * 3 + 1] - e.y) ** 2;
    return d2 > 0.0004 || data.basePos[v * 3 + 2] < 0.08 ? [] : [[v, Math.exp(-d2 / 0.0001)]];
  }));
  let shapeVersion = -1;
  let styleKey = '';
  let head = null;
  let shadows = false; // a thin wire so near the skin only leaves scraps of a shadow

  /** What the frame is fitted to: where the eyes are, the face seen from the front and the sides of the head. */
  function measure(pos) {
    const forward = linesAlong(2, pos, parts.front);
    const sideways = parts.sides.map((list) => linesAlong(0, pos, list));
    const upwards = parts.ears.map((list) => linesAlong(1, pos, list));
    const eyesAt = eyes.map((e, k) => {
      const sum = lids[k].reduce((all, [, w]) => all + w, 0);
      return V(...['x', 'y', 'z'].map((a, q) => e[a] + lids[k].reduce((all, [v, w]) => all + w * (pos[v * 3 + q] - data.basePos[v * 3 + q]), 0) / sum));
    });
    const earsAt = ears.map((v) => V(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]));
    const reach = (x, y) => forward(x, y)[0]?.at ?? -Infinity;
    return {
      eyes: eyesAt,
      ears: earsAt,
      /** How far forward the face reaches. */
      front: reach,
      /** How much further forward a point must be to stand `gap` from the face, square to it. */
      push: (p, gap) => {
        const e = 0.0008;
        const slope = Math.hypot((reach(p.x + e, p.y) - reach(p.x - e, p.y)) / (2 * e), (reach(p.x, p.y + e) - reach(p.x, p.y - e)) / (2 * e));
        return reach(p.x, p.y) + gap * Math.hypot(1, Number.isFinite(slope) ? slope : 0) - p.z;
      },
      nose: (at) => trianglesNear(pos, parts.nose, (x, y, z) => Math.hypot(x - at.x, y - at.y, z - at.z) < 0.0095),
      cast: (list, o, d) => castAt(pos, list, o.toArray(), d.toArray()),
      /** Half width of the head itself at a height and depth. The ear stands outside it. */
      side: (k, y, z) => {
        const s = k ? -1 : 1;
        const hits = sideways[k](y, z).filter((h) => h.out * s > 0).map((h) => h.at * s).filter((x) => x > 0.04);
        return hits.length ? (z < earsAt[k].z + 0.03 ? Math.min : Math.max)(...hits) : 0;
      },
      /** How wide the gap between the head and the ear is there. */
      slot: (k, y, z) => {
        const s = k ? -1 : 1;
        const hits = sideways[k](y, z).map((h) => ({ x: h.at * s, out: h.out * s > 0 })).filter((h) => h.x > 0.04).sort((a, b) => a.x - b.x);
        const head = hits.findIndex((h) => h.out);
        const ear = hits.find((h, i) => i > head && !h.out);
        return head >= 0 && ear ? ear.x - hits[head].x : Infinity;
      },
      /** The first skin below a point beside the head that something can rest on. The side of the head is too steep. */
      floor: (k, x, y, z) => upwards[k](k ? -x : x, z).find((h) => h.at < y && h.out > 0.35)?.at ?? -Infinity,
    };
  }

  function clear() {
    for (const m of [...group.children]) {
      m.geometry.dispose();
      group.remove(m);
    }
  }

  function add(part, geometry, material = frame) {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = material === lens ? 'eyewear_lens' : material === silicone ? 'eyewear_pad' : 'eyewear_frame';
    mesh.userData.part = part;
    mesh.castShadow = shadows && material === frame;
    mesh.receiveShadow = material === frame;
    if (material !== frame) mesh.renderOrder = material === lens ? 6 : 5;
    group.add(mesh);
  }

  /**
   * The place for a pad on one side of the nose: near the height `y` and the depth `z`, and not too far from 9 mm beside
   * the ridge. `c` is its middle on the skin, `n` points out from it, `v` up along the nose and `u` across. `skinAt` tells
   * how high the skin stands over that plane.
   */
  function seat(sign, y, z) {
    const middle = (head.eyes[0].x + head.eyes[1].x) / 2;
    const ridge = (h) => {
      let [sum, x, top] = [0, 0, -Infinity];
      for (let d = -0.007; d <= 0.007; d += 0.0005) top = Math.max(top, head.front(middle + d, h));
      for (let d = -0.007; d <= 0.007; d += 0.0005) {
        const w = Math.exp((head.front(middle + d, h) - top) / 0.0007);
        sum += w;
        x += w * (middle + d);
      }
      return V(x / sum, h, top);
    };
    const r = ridge(y);
    let best = null;
    for (let d = 0.0055; d <= 0.0145; d += 0.0002) {
      const at = head.front(r.x + sign * d, y);
      const cost = ((at - z) / 0.003) ** 2 + ((d - 0.0092) / 0.002) ** 2;
      if (!best || cost < best.cost) best = { cost, c: V(r.x + sign * d, y, at) };
    }
    const along = ridge(y + 0.005).sub(ridge(y - 0.005)).normalize().add(UP).normalize();
    const c = best.c;
    const nearby = head.nose(c);
    const e = 0.0015;
    const n = V(head.front(c.x - e, y) - head.front(c.x + e, y), head.front(c.x, y - e) - head.front(c.x, y + e), 2 * e).normalize();
    const [u, v] = [V(0, 0, 0), V(0, 0, 0)];
    const skinAt = (a, b) => {
      const o = c.clone().addScaledVector(u, a).addScaledVector(v, b).addScaledVector(n, 0.012);
      const h = 0.012 - head.cast(nearby, o, n.clone().negate());
      return Math.abs(h) < 0.008 ? h : 0;
    };
    const turn = () => {
      v.copy(along).addScaledVector(n, -along.dot(n)).normalize();
      u.copy(v).cross(n);
    };
    turn();
    for (let round = 0; round < 4; round++) {
      let [lift, across, up, count, aa, bb] = [0, 0, 0, 0, 0, 0];
      for (let i = -2; i <= 2; i++) {
        for (let j = -3; j <= 3; j++) {
          const [a, b] = [(i / 2) * PAD.wide * 0.8, (j / 3) * PAD.high * 0.8];
          const h = skinAt(a, b);
          lift += h;
          across += h * a;
          up += h * b;
          aa += a * a;
          bb += b * b;
          count++;
        }
      }
      c.addScaledVector(n, lift / count);
      n.addScaledVector(u, -across / aa).addScaledVector(v, -up / bb).normalize();
      turn();
    }
    return { c, n, u, v, skinAt };
  }

  /** A cushion on a seat: its underside follows the skin, or lies `low` above it. It is `thick` and rounded at the edge. */
  function cushion({ c, n, u, v, skinAt }, { wide, high, thick, low }) {
    const corners = Array.from({ length: 28 }, (_, k) => [wide * bend(Math.cos((k / 14) * Math.PI), 0.85), high * bend(Math.sin((k / 14) * Math.PI), 0.85)]);
    const ring = (size) => corners.map(([a, b]) => ({ a: size * a, b: size * b, base: low ?? clamp(skinAt(size * a, size * b), -0.002, 0.0017) + 0.00002 }));
    const [middle, third, most, near, edge] = [0, 0.35, 0.7, 0.92, 1].map(ring);
    return skinOver([[middle, 0], [third, 0], [most, 0], [near, 0], [edge, 0.25], [edge, 0.6], [near, 0.88], [most, 1], [third, 1.02], [middle, 1.02]].map(([points, up]) => points
      .map(({ a, b, base }) => c.clone().addScaledVector(u, a).addScaledVector(v, b).addScaledVector(n, base + up * ((low || 0) + thick - base)))));
  }

  function build(state) {
    clear();
    const style = EYEWEAR_STYLES[state.style];
    const { side, slot, floor } = head;
    const half = (head.eyes[0].x - head.eyes[1].x) / 2;
    const middle = (head.eyes[0].x + head.eyes[1].x) / 2;
    const scale = state.size * (half / 0.0309);
    const rx = style.rx * scale;
    const ry = style.ry * scale * state.lensHeight;
    const wire = style.wire * state.thickness;
    const slab = Boolean(style.acetate);
    const rim = slab ? { wide: wire * 1.1, deep: wire * 0.95, square: 3.6, sides: 20 } : { wide: wire, deep: wire };
    shadows = wire >= 0.0016;
    const y = (head.eyes[0].y + head.eyes[1].y) / 2 - 0.001 + state.height * 0.01;
    let cx = Math.max(half + 0.0005, rx + 0.0075 + (slab ? wire * 0.6 : 0));
    let z = 0;

    const lean = (p) => V(p.x, p.y, z + (p.y - y) * TILT - (Math.abs(p.x - middle) - cx) * WRAP);
    const around = (sign, a, inset = 0) => {
      const [c, s, e] = [Math.cos(a), Math.sin(a), 2 / style.power];
      // Aviators and classic frames narrow towards the nose at the bottom
      const drop = 1 - (style.drop || 0) * Math.max(0, -s) * Math.max(0, -c);
      return lean(V(middle + sign * (cx + (rx - inset) * bend(c, e) * drop), y + (ry - inset) * bend(s, e), 0));
    };
    const outline = (sign, inset = 0, count = 96) => through(Array.from({ length: count }, (_, i) => around(sign, (i / count) * 2 * Math.PI, inset)), count, true);
    /** The rim at a height (-1 to 1 of the lens), on the side of the nose (-1) or of the temple (1). */
    const rimAt = (sign, to, h) => {
      const s = bend(clamp(h, -0.96, 0.96), style.power / 2);
      return around(sign, to < 0 ? Math.PI - Math.asin(s) : Math.asin(s));
    };

    // Room for the eyes, the brows and the cheeks. Beside a broad nose the bridge gets wider before the frame moves forward.
    const back = (nasal) => [1, -1].flatMap((sign) => [-0.75, 0, 0.75].flatMap((k) => Array.from({ length: 64 }, (_, i) => around(sign, (i / 64) * 2 * Math.PI, k * rim.wide).add(V(0, 0, -rim.deep * (k ? 0.75 : 1))))))
      .filter((p) => Math.abs(p.x - middle) < 0.02 === nasal);
    const push = (nasal) => Math.max(...back(nasal).map((p) => head.push(p, CLEARANCE * (nasal ? 0.6 : 0.9))));
    z = Math.max(head.eyes[0].z, head.eyes[1].z) + CORNEA + VERTEX;
    z += Math.max(0, push(false));
    if (push(true) > 0) {
      const narrow = cx;
      for (let step = 0.002; step > 0.0001; step /= 2) {
        cx += step;
        if (push(true) <= 0) cx -= step;
      }
      cx = Math.min(cx + 0.00013, narrow + 0.004);
      z += Math.max(0, push(true));
    }

    for (const sign of [1, -1]) {
      add('rim', rod(outline(sign), { ...rim, closed: true }));
      const edge = outline(sign, wire * 0.4, 56);
      const centre = lean(V(middle + sign * cx, y, 0));
      add('lens', skinOver([1, 0.8, 0.6, 0.4, 0.2, 0].map((r) => edge.map((p) => centre.clone().lerp(p, r).add(V(0, 0, 0.0011 * (1 - r * r)))))), lens);

      // The pad: of silicone on an arm, or part of an acetate frame
      const py = y - 0.0045;
      const place = seat(sign, py, lean(V(middle + sign * 0.009, py, 0)).z - (slab ? 0.0055 : 0.0075));
      if (slab) {
        // It grows out of the back of the rim and ends on the skin
        const corners = Array.from({ length: 28 }, (_, i) => (i / 28) * 2 * Math.PI);
        const foot = (t, size) => {
          const [a, b] = [size * PAD.wide * 0.9 * Math.cos(t), size * PAD.high * Math.sin(t)];
          return place.c.clone().addScaledVector(place.u, a).addScaledVector(place.v, b)
            .addScaledVector(place.n, clamp(place.skinAt(a, b), -0.002, 0.002) + 0.00002 + (size === 1 ? 0.0002 : 0));
        };
        const walls = corners.map((t) => {
          const from = foot(t, 1);
          const on = rimAt(sign, -1, (py + 0.001 - y + Math.sin(t) * Math.min(PAD.high * 1.5, ry * 0.5)) / ry);
          on.x += Math.cos(t) * rim.wide * 0.7;
          const reach = from.distanceTo(on) * 0.45;
          return bezier(from, from.clone().addScaledVector(place.n, reach), on.clone().add(V(0, 0, -reach)), on, 8);
        });
        add('pad', skinOver([...[0, 0.5, 0.88].map((size) => corners.map((t) => foot(t, size))), ...walls[0].map((_, way) => walls.map((wall) => wall[way]))]));
      } else {
        add('pad', cushion(place, PAD), silicone);
        add('plate', cushion(place, { wide: 0.0011, high: 0.0024, thick: 0.0011, low: PAD.thick * 0.7 }));
        const from = rimAt(sign, -1, (py + 0.0042 - y) / ry);
        const to = place.c.clone().addScaledVector(place.n, PAD.thick + 0.0008);
        const reach = from.distanceTo(to);
        add('arm', rod(bezier(from, from.clone().add(V(0, -0.0006, -reach * 0.8)), to.clone().addScaledVector(place.n, reach * 0.55).add(V(0, 0.0006, 0)), to, 14), { wide: clamp(wire * 0.6, 0.0004, 0.0007), sides: 9 }));
      }

      temple(sign);
    }

    /** From the rim out to the hinge, back over the ear and down behind it. */
    function temple(sign) {
      const k = sign > 0 ? 0 : 1;
      const arm = slab ? { wide: wire * 0.75, deep: wire * 1.2, square: 3, facing: UP } : { wide: wire * 1.1, facing: UP, sides: 10 };
      const r = arm.wide;
      const ear = head.ears[k];
      const root = rimAt(sign, 1, slab ? 0.45 : 0.25);
      const hx = Math.max(sign * root.x + 0.004, side(k, root.y, root.z - 0.03) + 0.004);
      const hinge = V(sign * hx, root.y, root.z - 0.0065);
      const corner = Math.min(0.006, (hx - sign * root.x) * 0.9);
      add('endpiece', rod([root, ...bezier(V(sign * (hx - corner), root.y, root.z), V(sign * (hx - corner * 0.35), root.y, root.z), V(sign * hx, root.y, root.z - 0.0005), hinge, 10)], { ...arm, wide: slab ? arm.wide : wire * 1.15 }));
      const turn = V(sign * (hx - r * 0.9), hinge.y, hinge.z);
      const barrel = V(0, slab ? wire * 0.5 : wire * 1.9, 0);
      add('hinge', rod([turn.clone().sub(barrel), turn.clone().add(barrel)], { wide: wire * (slab ? 0.7 : 1.05) }));

      // Where the ear grows out of the head it makes a shelf, highest at the front. What slides down along the head lands on it
      const feel = Math.max(r, 0.0008);
      let shelf = V(0, -Infinity, ear.z);
      for (let z = ear.z + 0.03; z >= ear.z - 0.005; z -= 0.0015) {
        for (let h = ear.y + 0.046; h > Math.max(ear.y, shelf.y); h -= 0.002) {
          const x = side(k, h, z);
          const below = Math.max(floor(k, x + feel, h, z), floor(k, x + 2 * feel, h, z));
          if (below < h - 0.002) continue;
          if (below > shelf.y) shelf = V(0, below, z);
          break;
        }
      }
      const tall = arm.deep || r;
      const square = arm.square || 2;
      shelf.y = tall + (Number.isFinite(shelf.y) ? shelf.y : ear.y + 0.03);
      /** Half width of the head beside the temple, over its whole height but where the ear grows out below it. */
      const beside = (p, down = p.z > ear.z + 0.03) => Math.max(...[0, 0.8, ...(down ? [-0.8] : [])].map((h) => side(k, p.y + h * tall, p.z)));
      // The head leans, so what it rests on is looked up again where it came to lie
      for (let round = 0; round < 3; round++) {
        shelf.x = beside(shelf) + r + 0.0003;
        const y = Math.max(...[-0.8, -0.4, 0, 0.4, 0.8].map((a) => floor(k, shelf.x + a * r, shelf.y + 0.002, shelf.z) + tall * (1 - Math.abs(a) ** square) ** (1 / square)));
        if (Math.abs(shelf.y - y) < 0.004) shelf.y = y;
      }
      shelf.x = beside(shelf) + r + 0.0003;
      // Straight to the ear, pushed out only where the head is in the way
      const need = Array.from({ length: 25 }, (_, i) => {
        const p = V(0, 0, 0).lerpVectors(hinge, shelf, i / 24);
        p.x = i === 0 ? hx : i === 24 ? shelf.x : beside(p) + r + 0.0006;
        return p;
      });
      const hull = [0];
      for (let i = 1; i < need.length; i++) {
        while (hull.length > 1) {
          const [a, b] = [need[hull.at(-2)], need[hull.at(-1)]];
          if ((b.x - a.x) * (need[i].z - a.z) < (need[i].x - a.x) * (b.z - a.z)) break;
          hull.pop();
        }
        hull.push(i);
      }
      const path = [];
      for (let j = 1; j < hull.length; j++) {
        const [a, b] = [hull[j - 1], hull[j]];
        for (let i = a; i < b; i++) path.push(need[a].clone().lerp(need[b], (i - a) / (b - a)));
      }
      path.push(shelf.clone());
      // The end bends down behind the ear and lies against the head: as near the ear and as steep as there is room for
      const start = Math.atan2(hinge.y - shelf.y, hinge.z - shelf.z);
      const slim = (i) => (slab ? 1 - 0.35 * Math.min(1, i / 5) : 1);
      const tip = (steep, late) => {
        const [p, points] = [shelf.clone(), []];
        for (let i = 1; i <= 15 + late; i++) {
          const angle = start + (steep - start) * clamp((i - late) / 4, 0, 1);
          p.z -= Math.cos(angle) * 0.002;
          p.y -= Math.sin(angle) * 0.002;
          // Until it bends it rests on the ear's root, so its underside has skin against it there
          const places = (i > late ? [0, 0.8, -0.8] : [0, 0.8]).map((h) => [p.y + h * tall * Math.cos(angle), p.z - h * tall * Math.sin(angle)]);
          const wide = places.map(([y, z]) => side(k, y, z));
          points.push({ p: p.clone(), r: r * slim(i), head: Math.max(...wide), rough: Math.max(...wide) - wide[0], ear: Math.min(...places.map(([y, z], j) => wide[j] + slot(k, y, z))) });
        }
        // Skin has bumps and folds there, a temple has none
        const near = (list, i) => list.slice(Math.max(0, i - 2), i + 3);
        const inner = points.map((_, i) => Math.max(...near(points, i).map((q) => q.head)));
        const fitted = points.map((q, i) => V(near(inner, i).reduce((sum, x) => sum + x, 0) / near(inner, i).length + q.r + 0.0003, q.p.y, q.p.z));
        // What is left to the back of the ear. Where the head suddenly is much wider, that is the ear itself
        const room = Math.min(...points.map((q, i) => (q.rough > 0.002 || (i && q.head - points[i - 1].head > 0.002) ? -0.01 : q.ear - fitted[i].x - q.r)));
        return { room, fitted };
      };
      let end = null;
      for (const steep of [1.05, 0.9, 0.75, 0.6]) {
        for (let late = 0; late <= 7 && !(end?.room > 0.0002); late++) {
          const next = tip(steep, late);
          if (!end || next.room > end.room) end = next;
        }
      }
      const length = (list) => list.reduce((sum, q, i) => sum + (i ? q.distanceTo(list[i - 1]) : 0), 0);
      const straight = length(path);
      path.push(...end.fitted);
      const whole = length(path);
      for (const q of path) q.x *= sign;
      add('temple', rod(through(path, 70), { ...arm, grow: (f) => slim(Math.max(0, f * whole - straight) / 0.002) }));
    }

    // The bridge: one arch from rim to rim, clear of the nose
    const ends = [-1, 1].map((s) => rimAt(s, -1, slab ? 0.38 : 0.28));
    const rise = slab ? 0.0012 : Math.min(0.0042, ends[1].distanceTo(ends[0]) * 0.22);
    // It grows out of an acetate front, and its ends are soldered inside the line of a wire one
    const body = slab
      ? { wide: wire * 1.15, deep: wire * 0.88, square: 3.2, sides: 20, grow: (f) => 1 + 1.1 * Math.abs(2 * f - 1) ** 6 }
      : { wide: wire * 1.15, grow: (f) => 1 - 0.35 * Math.abs(2 * f - 1) ** 10 };
    const arch = Array.from({ length: 33 }, (_, i) => {
      const t = i / 16 - 1;
      const q = ends[0].clone().lerp(ends[1], i / 32);
      q.y += rise * (1 - Math.abs(t) ** 2.2);
      return [t, q];
    });
    let out = 0.0006;
    for (const [t, q] of arch) {
      const face = Math.max(...[-1, 0, 1].map((h) => head.front(q.x, q.y + h * body.wide)));
      if (Math.abs(t) < 0.9) out = Math.max(out, (face + 0.001 + (body.deep || body.wide) - q.z) / (1 - t ** 4));
    }
    add('bridge', rod(arch.map(([t, q]) => q.add(V(0, 0, out * (1 - t ** 4) - (slab ? wire * 0.3 * t ** 8 : 0)))), body));
  }

  function update(state) {
    group.visible = Boolean(EYEWEAR_STYLES[state.style]?.rx);
    if (!group.visible) return;
    const version = gnmModel.getIdentityVersion();
    group.matrix.copy(gnmModel.getHeadMatrix());
    group.matrixWorldNeedsUpdate = true;
    const moved = version !== shapeVersion;
    if (moved) {
      shapeVersion = version;
      head = measure(gnmModel.getIdentityOrigVertices());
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
    return group.children.filter((m) => m.material !== lens).flatMap((m) => Array.from(m.geometry.attributes.position.array));
  }

  /** The pieces with their names and points, for the checks. */
  const pieces = () => (group.visible ? group.children : []).map((m) => ({ part: m.userData.part, points: m.geometry.attributes.position.array }));

  function dispose() {
    clear();
    frame.dispose();
    lens.dispose();
    silicone.dispose();
  }

  return { group, update, framePoints, pieces, dispose };
}
