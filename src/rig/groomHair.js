/**
 * Avatar Studio — scalp hair.
 *
 * Renders the grooms of scripts/build_hair_grooms.py: thousands of narrow alpha cards
 * (locks of hairs) that grow from the GNM scalp. Everything per frame happens on the
 * GPU: the cards follow the head matrix, and hair that hangs below the jaw stays with the
 * shoulders. The CPU moves the cards only when the shape of the head changes (identity
 * sliders), never for expressions or lip-sync.
 *
 * Anti-aliased by alpha-to-coverage, so no sorting and no hard cutout edges. Shaded as
 * hair fibres (a white and a tinted highlight, light through the hair from behind) with
 * the studio's own three lights and self-shadow baked in six directions.
 */
import * as THREE from 'three';
import { createStrands } from './strandHair.js';

const TILES = 8;
const ATLAS_W = 1024;
const ATLAS_H = 512;
const CAGE_K = 7;

/** How much of the hair this computer can draw: less when the pictures come slowly. Shared by hair and beard. */
const pace = {
  share: typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches ? 0.4 : 1,
  last: 0, slow: 0,
  tick() {
    const now = performance.now(), gap = now - this.last;
    if (gap < 4) return;
    this.last = now;
    if (gap > 400) return; // a hidden tab or a new avatar, not a slow one
    this.slow = this.slow * 0.96 + (gap > 32 ? 0.04 : 0);
    if (this.slow > 0.7 && this.share > 0.25) { this.share = Math.max(0.25, this.share * 0.7); this.slow = 0; }
  },
};

function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const mix = (a, b, t) => a + (b - a) * t;

// ---------------------------------------------------------------------------
// Atlas: 8 locks drawn hair by hair. R = brightness (used by the GLB export),
// G = random per hair, B = depth inside the lock, A = coverage. v: 0 root, 1 tip.
// Tiles 0-2 dense, 3-5 airy, 6 wisps, 7 separate short hairs (buzz cut).
// ---------------------------------------------------------------------------
export function drawHairAtlas() {
  const W = ATLAS_W, H = ATLAS_H, tw = W / TILES;
  const px = new Uint8Array(W * H * 4);
  for (let i = 0; i < W * H; i++) {
    px[i * 4] = 150; px[i * 4 + 1] = 128; px[i * 4 + 2] = 90; px[i * 4 + 3] = 0;
  }
  const specs = [
    { locks: 5, hairs: 92 }, { locks: 6, hairs: 100 }, { locks: 4, hairs: 84 },
    { locks: 4, hairs: 40 }, { locks: 3, hairs: 34 }, { locks: 5, hairs: 44 },
    { locks: 4, hairs: 13 }, { locks: 0, hairs: 74 },
  ];
  specs.forEach((sp, tile) => {
    const rng = mulberry32(900 + tile * 17);
    const locks = [];
    for (let l = 0; l < sp.locks; l++) {
      locks.push({
        c: (l + 0.5 + (rng() - 0.5) * 0.5) / sp.locks,
        ph: rng() * 6.28, amp: 0.02 + rng() * 0.035, fr: 2 + rng() * 3,
        end: mix(0.86, 1.0, rng()), half: (0.62 + rng() * 0.3) / sp.locks,
      });
    }
    for (let h = 0; h < sp.hairs; h++) {
      const z = (h + 0.5) / sp.hairs;
      const id = Math.round(rng() * 255);
      const lum = Math.round(mix(105, 235, rng() * 0.6 + z * 0.4));
      const dep = Math.round(mix(40, 255, z));
      const buzz = sp.locks === 0;
      const lk = buzz ? null : locks[Math.floor(rng() * sp.locks)];
      const off = (rng() + rng() - 1);
      const stray = !buzz && rng() < 0.10 ? (rng() - 0.5) * 0.3 : 0;
      const v0 = buzz ? rng() * 0.42 : sp.hairs < 60 ? 0.10 * rng() * rng() : 0.05 * rng();
      const v1 = buzz ? v0 + mix(0.38, 0.56, rng()) : Math.min(0.995, lk.end - rng() * rng() * 0.34);
      const w0 = buzz ? 1.7 : mix(1.5, 2.7, rng());
      const bx = rng(), slant = (rng() - 0.5) * 0.16;
      const ph = rng() * 6.28, wob = rng() * 0.012;
      for (let y = Math.floor(v0 * H); y < Math.min(H, v1 * H); y++) {
        const v = y / H;
        const t = (v - v0) / (v1 - v0);
        let x;
        if (buzz) x = 0.06 + 0.88 * bx + slant * t;
        else {
          const conv = 1 - 0.72 * Math.pow(t, 1.5);
          x = lk.c + lk.amp * Math.sin(lk.ph + lk.fr * v) + off * lk.half * conv
            + stray * t * t + wob * Math.sin(ph + v * 11);
        }
        x = Math.min(0.965, Math.max(0.035, x)) * tw;
        const hw = 0.5 * w0 * (1 - 0.72 * t * t * t) * (buzz ? 1 - 0.55 * t : 1);
        const rootA = clamp01((v - v0) * (buzz ? 14 : 45) + 0.25);
        const tipA = clamp01((v1 - v) * (buzz ? 9 : 14));
        for (let ix = Math.floor(x - hw - 1); ix <= x + hw + 1; ix++) {
          if (ix < 1 || ix > tw - 2) continue;
          const cov = clamp01(hw + 0.5 - Math.abs(ix + 0.5 - x)) * rootA * tipA;
          if (cov <= 0.02) continue;
          const o = (y * W + tile * tw + ix) * 4;
          const a = px[o + 3] / 255;
          const k = a < 0.05 ? 1 : cov;
          // Round hair: darker towards its edges
          const round = 1 - 0.35 * Math.min(1, Math.abs(ix + 0.5 - x) / (hw + 0.3));
          px[o] = mix(px[o], lum * round, k);
          px[o + 1] = mix(px[o + 1], id, k);
          px[o + 2] = mix(px[o + 2], dep, k);
          px[o + 3] = Math.round((a + cov * (1 - a)) * 255);
        }
      }
    }
  });
  const tex = new THREE.DataTexture(px, W, H, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.NoColorSpace;
  tex.flipY = false;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------
const ROOT_W = 64;
const PLACE = /* glsl */ `
  #define ROOT_W ${ROOT_W}
  attribute vec4 aSide;   // xyz, w = which edge of the card (-1, 1)
  attribute vec4 aVisB;   // +z, -z, width, unused
  uniform mat4 uHeadMat;
  uniform float uWidth;   // widest card in metres * density
  uniform vec3 uHeadBase; // jaw height: below it the hair rests on the body
  attribute vec4 aTan;    // xyz, w = how much of its root's own movement the point follows
  attribute vec2 aRoot;   // x = row in uRoots
  uniform highp sampler2D uRoots; // where expressions and the neck have moved each root's skin

  vec3 hairPoint() {
    int r = int(aRoot.x + 0.5);
    return position + texelFetch(uRoots, ivec2(r % ROOT_W, r / ROOT_W), 0).xyz * max(aTan.w, 0.0);
  }

  mat4 hairMatrix() {
    float body = 1.0 - smoothstep(uHeadBase.x, uHeadBase.y, position.y);
    return uHeadMat * (1.0 - body) + mat4(1.0) * body;
  }
`;

const DEPTH_VERT = /* glsl */ `
  ${PLACE}
  varying vec2 vUv;
  void main() {
    vec4 c = hairMatrix() * vec4(hairPoint(), 1.0);
    vec3 S = normalize(mat3(uHeadMat) * aSide.xyz);
    c.xyz += S * (aSide.w * 0.5 * aVisB.z * uWidth);
    vUv = uv;
    gl_Position = projectionMatrix * viewMatrix * c;
  }
`;

const DEPTH_FRAG = /* glsl */ `
  #include <common>
  #include <packing>
  uniform sampler2D uAtlas;
  uniform float uCover;
  varying vec2 vUv;
  void main() {
    if (texture2D(uAtlas, vUv).a * uCover < 0.42) discard;
    gl_FragColor = packDepthToRGBA(gl_FragCoord.z);
  }
`;

// ---------------------------------------------------------------------------
// AGR1: header, then arrays per point (positions, sides, normals, widths, visibility)
// AGH1: the single hairs of a hairline. All but the positions is given once for each hair
// ---------------------------------------------------------------------------
function octDecode(src, o, out, w) {
  let x = src[o] / 127, y = src[o + 1] / 127;
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0) {
    const ox = x;
    x = (1 - Math.abs(y)) * (ox >= 0 ? 1 : -1);
    y = (1 - Math.abs(ox)) * (y >= 0 ? 1 : -1);
  }
  const l = Math.hypot(x, y, z) || 1;
  out[w] = (x / l) * 127; out[w + 1] = (y / l) * 127; out[w + 2] = (z / l) * 127;
}

const ROOT_REACH = 0.025; // metres of hair over which a root's own movement dies out

function readGroom(buf, kind) {
  const dv = new DataView(buf);
  const n = dv.getUint32(4, true), k = dv.getUint32(8, true), m = n * k;
  const bytes = 40 + m * 6 + n * 2 + (kind === 'AGR1' ? m * 11 + n : n * 11);
  if (String.fromCharCode(...new Uint8Array(buf, 0, 4)) !== kind || n < 1 || k < 2 || k > 64 || buf.byteLength !== bytes) throw new Error(`Not a whole ${kind} file`);
  const f = Array.from({ length: 7 }, (_, i) => dv.getFloat32(12 + i * 4, true));
  let off = 40;
  const take = (C, count) => { const a = new C(buf, off, count); off += a.byteLength; return a; };
  const q = take(Uint16Array, m * 3);
  const rootVert = take(Uint16Array, n);
  const perPoint = (C, size) => {
    if (kind === 'AGR1') return take(C, m * size);
    const one = take(C, n * size), all = new C(m * size);
    for (let c = 0; c < n; c++) for (let j = 0; j < k; j++) for (let a = 0; a < size; a++) all[(c * k + j) * size + a] = one[c * size + a];
    return all;
  };
  const side = perPoint(Int8Array, 2), nrm = perPoint(Int8Array, 2);
  const width = perPoint(Uint8Array, 1), vis = perPoint(Uint8Array, 6);
  const tile = kind === 'AGR1' ? take(Uint8Array, n) : new Uint8Array(n).fill(7);

  const centers = new Float32Array(m * 3);
  for (let i = 0; i < m; i++) {
    for (let a = 0; a < 3; a++) centers[i * 3 + a] = f[a] + (q[i * 3 + a] / 65535) * (f[3 + a] - f[a]);
  }
  return { centers, rootVert, roots: [...new Set(rootVert)], side, nrm, width, vis, tile, n, k, maxWidth: f[6] };
}

/** The locks as flat cards. */
function cardGeometry({ centers, rootVert, roots, side, nrm, width, vis, tile, n, k }, reach) {
  const V = n * k * 2;
  const pos = new Float32Array(V * 3), uv = new Uint16Array(V * 2);
  const aSide = new Int8Array(V * 4), aNrm = new Int8Array(V * 4), aTan = new Int8Array(V * 4), aRoot = new Uint16Array(V * 2);
  const row = new Map(roots.map((r, i) => [r, i]));
  const aVisA = new Uint8Array(V * 4), aVisB = new Uint8Array(V * 4);
  const index = new Uint32Array(n * (k - 1) * 6);
  const rng = mulberry32(31);
  const s3 = [0, 0, 0], n3 = [0, 0, 0];
  let w = 0;
  for (let c = 0; c < n; c++) {
    const rnd = Math.round((rng() * 2 - 1) * 127);
    const flip = rng() < 0.5;
    let s = 0;
    for (let j = 0; j < k; j++) {
      const i = c * k + j;
      const h = i * 3;
      if (j) s += Math.hypot(centers[h] - centers[h - 3], centers[h + 1] - centers[h - 2], centers[h + 2] - centers[h - 1]);
      octDecode(side, i * 2, s3, 0);
      octDecode(nrm, i * 2, n3, 0);
      const a = Math.max(j - 1, 0) + c * k, b = Math.min(j + 1, k - 1) + c * k;
      let tx = centers[b * 3] - centers[a * 3], ty = centers[b * 3 + 1] - centers[a * 3 + 1], tz = centers[b * 3 + 2] - centers[a * 3 + 2];
      const tl = 127 / (Math.hypot(tx, ty, tz) || 1);
      for (let e = 0; e < 2; e++) {
        const o = i * 2 + e, o4 = o * 4;
        aSide[o4] = s3[0]; aSide[o4 + 1] = s3[1]; aSide[o4 + 2] = s3[2]; aSide[o4 + 3] = e ? 127 : -127;
        aNrm[o4] = n3[0]; aNrm[o4 + 1] = n3[1]; aNrm[o4 + 2] = n3[2]; aNrm[o4 + 3] = rnd;
        aTan[o4] = tx * tl; aTan[o4 + 1] = ty * tl; aTan[o4 + 2] = tz * tl; aTan[o4 + 3] = 127 * Math.exp(-s / reach);
        aRoot[o * 2] = row.get(rootVert[c]);
        for (let d = 0; d < 4; d++) aVisA[o4 + d] = vis[i * 6 + d];
        aVisB[o4] = vis[i * 6 + 4]; aVisB[o4 + 1] = vis[i * 6 + 5]; aVisB[o4 + 2] = width[i];
        uv[o * 2] = Math.round(((tile[c] + ((e === 1) !== flip ? 0.995 : 0.005)) / TILES) * 65535);
        uv[o * 2 + 1] = Math.round((j / (k - 1)) * 65535);
      }
      if (j < k - 1) {
        const o = i * 2;
        index[w++] = o; index[w++] = o + 1; index[w++] = o + 2;
        index[w++] = o + 1; index[w++] = o + 3; index[w++] = o + 2;
      }
    }
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uv, 2, true));
  geom.setAttribute('aSide', new THREE.BufferAttribute(aSide, 4, true));
  geom.setAttribute('aNrm', new THREE.BufferAttribute(aNrm, 4, true));
  geom.setAttribute('aTan', new THREE.BufferAttribute(aTan, 4, true));
  geom.setAttribute('aRoot', new THREE.BufferAttribute(aRoot, 2));
  geom.setAttribute('aVisA', new THREE.BufferAttribute(aVisA, 4, true));
  geom.setAttribute('aVisB', new THREE.BufferAttribute(aVisB, 4, true));
  geom.setIndex(new THREE.BufferAttribute(index, 1));
  geom.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.27, 0), 0.4);
  return geom;
}

// ---------------------------------------------------------------------------
// Following the head's shape: a cage of skin vertices carries every point of the hair
// (smooth, so locks never tear), and the root sticks exactly to its own spot of skin.
// ---------------------------------------------------------------------------
function bindToCage(centers, cage, base) {
  const m = centers.length / 3, N = cage.length;
  const cx = new Float32Array(N), cy = new Float32Array(N), cz = new Float32Array(N);
  for (let i = 0; i < N; i++) { cx[i] = base[cage[i] * 3]; cy[i] = base[cage[i] * 3 + 1]; cz[i] = base[cage[i] * 3 + 2]; }
  const idx = new Uint16Array(m * CAGE_K), wgt = new Float32Array(m * CAGE_K);
  const bd = new Float64Array(CAGE_K + 1), bi = new Int32Array(CAGE_K + 1);
  for (let p = 0; p < m; p++) {
    const x = centers[p * 3], y = centers[p * 3 + 1], z = centers[p * 3 + 2];
    bd.fill(1e9);
    for (let i = 0; i < N; i++) {
      const dx = cx[i] - x, dy = cy[i] - y, dz = cz[i] - z;
      const d = dx * dx + dy * dy + dz * dz;
      if (d >= bd[CAGE_K]) continue;
      let j = CAGE_K;
      while (j > 0 && bd[j - 1] > d) { bd[j] = bd[j - 1]; bi[j] = bi[j - 1]; j--; }
      bd[j] = d; bi[j] = i;
    }
    // Shepard weights that reach zero at the first neighbour left out: no jumps between points
    const R = Math.sqrt(bd[CAGE_K]);
    let sum = 0;
    for (let j = 0; j < CAGE_K; j++) {
      const r = Math.sqrt(bd[j]) + 1e-5;
      const w = ((R - r) / (R * r)) ** 2 + 1e-9;
      idx[p * CAGE_K + j] = bi[j]; wgt[p * CAGE_K + j] = w; sum += w;
    }
    for (let j = 0; j < CAGE_K; j++) wgt[p * CAGE_K + j] /= sum;
  }
  return { idx, wgt };
}

/** beard: hair that grows from the face. It follows the skin all the way out, and the head all the way down. */
export function createGroomHair({ beard = false } = {}) {
  const reach = beard ? Infinity : ROOT_REACH;
  const group = new THREE.Group();
  group.name = beard ? 'beard' : 'scalpHair';
  const atlas = drawHairAtlas();
  const records = new Map();
  const entries = new Map();
  let cage = null;
  let wanted = null;
  let shown = null;
  let prefetching = false;
  let gone = false;
  let asked = 0; // counts the changes of style
  const waiting = new Set(); // for a style to load, or for another one to be asked for

  const shared = {
    uAtlas: { value: atlas },
    uHeadMat: { value: new THREE.Matrix4() },
    uHeadBase: { value: new THREE.Vector3(...(beard ? [-2, -1, 0] : [0.105, 0.205, 0])) },
    uColor: { value: new THREE.Color('#4a382c') },
    uGray: { value: 0 },
    uCover: { value: 1 },
    uEnv: { value: 0.85 },
    uTrim: { value: 0 },
    uLightHead: { value: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()] },
    uLightDir: { value: [new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, -1)] },
    uLightCol: { value: [new THREE.Color(2, 2, 2), new THREE.Color(1, 1, 1), new THREE.Color(1, 1, 1)] },
  };

  /** What a style needs to be drawn. `rim`: the hairs of its hairline, which are only ever drawn one by one. */
  function makeRecord(entry, g, shade, rim, rimOf) {
    const { n, k, centers, rootVert, roots, maxWidth } = g;
    const rows = Math.ceil(roots.length / ROOT_W);
    const rootTex = new THREE.DataTexture(new Float32Array(ROOT_W * rows * 4), ROOT_W, rows, THREE.RGBAFormat, THREE.FloatType);
    rootTex.needsUpdate = true;
    const own = { uRoots: { value: rootTex }, uWidth: { value: maxWidth } };
    const strands = createStrands(g, shared, own, { beard, buzz: entry.id === 'buzz', single: entry.id === 'stubble' || rimOf, rim: rimOf, fine: !!rim, hairs: entry.hairs });
    const rec = { id: entry.id, n, k, centers, rootVert, roots, maxWidth, shade, strands, own, at: null, bind: null, version: -1, pose: -1 };
    if (rimOf) {
      rec.mesh = new THREE.Group();
    } else {
      // The locks as flat cards: never seen, but they cast the shadow and go into a GLB
      rec.geom = cardGeometry(g, reach);
      rec.mesh = new THREE.Mesh(rec.geom, new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, depthTest: false }));
      rec.mesh.name = beard ? 'beardCardsCore' : 'hairCardsCore';
      rec.mesh.castShadow = true;
      rec.mesh.customDepthMaterial = new THREE.ShaderMaterial({
        uniforms: { ...shared, ...own }, vertexShader: DEPTH_VERT, fragmentShader: DEPTH_FRAG, side: THREE.DoubleSide,
      });
      rec.mesh.userData = { assetId: entry.id, bakeExport: () => ({ geometry: bakeGeometry(rec), atlas: atlas.image }) };
    }
    rec.mesh.visible = false;
    rec.mesh.add(...strands.meshes);
    if (rim) rec.rim = makeRecord(entry, rim, null, null, true);
    return rec;
  }

  function release(rec) {
    if (rec.rim) release(rec.rim);
    group.remove(rec.mesh);
    rec.strands.dispose();
    rec.own.uRoots.value.dispose();
    for (const part of [rec.geom, rec.mesh.material, rec.mesh.customDepthMaterial, rec.shade]) part?.dispose();
  }

  function load(id) {
    const entry = entries.get(id);
    if (!entry || gone) return Promise.resolve(null);
    if (!records.has(id)) {
      const load = async (file) => {
        const r = await fetch(`./assets/hair/${file}`);
        if (!r.ok) throw new Error(`HTTP ${r.status} for ${file}`);
        return r.arrayBuffer();
      };
      const shade = entry.shade ? new THREE.TextureLoader().loadAsync(`./assets/hair/${entry.shade}`) : null;
      records.set(id, Promise.all([load(entry.bin), shade, entry.rim && load(entry.rim)])
        .then(([buf, map, rimBuf]) => {
          if (gone) { map?.dispose(); return null; }
          const rec = makeRecord(entry, readGroom(buf, 'AGR1'), map, rimBuf && readGroom(rimBuf, 'AGH1'));
          // Not before both are made: a broken file must leave nothing behind
          for (const r of [rec, rec.rim]) if (r) group.add(r.mesh);
          records.set(id, rec);
          return rec;
        })
        .catch((err) => {
          console.error('[Hair] Could not load', id, err);
          setTimeout(() => records.delete(id), 5000); // then it may be tried again
          return null;
        }));
    }
    return Promise.resolve(records.get(id));
  }

  function fit(rec, model) {
    const base = model.getBaseOrigVertices(), now = model.getIdentityOrigVertices();
    if (!rec.bind) rec.bind = bindToCage(rec.centers, cage, base);
    const { idx, wgt } = rec.bind;
    const { centers, n, k, rootVert } = rec;
    const N = cage.length;
    const d = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) for (let a = 0; a < 3; a++) d[i * 3 + a] = now[cage[i] * 3 + a] - base[cage[i] * 3 + a];
    const pos = rec.geom?.attributes.position.array;
    rec.at ??= new Float32Array(centers.length);
    const way = new Float32Array(k * 3); // how far each point of one lock moves
    for (let c = 0; c < n; c++) {
      for (let j = 0; j < k; j++) {
        let x = 0, y = 0, z = 0;
        for (let q = (c * k + j) * CAGE_K, e = q + CAGE_K; q < e; q++) {
          const o = idx[q] * 3, w = wgt[q];
          x += d[o] * w; y += d[o + 1] * w; z += d[o + 2] * w;
        }
        way[j * 3] = x; way[j * 3 + 1] = y; way[j * 3 + 2] = z;
      }
      // Where the nearest points of the cage change from one to the next the hair would get a kink
      for (let r = 0; r < 3; r++) for (let a = 0; a < 3; a++) {
        let last = way[a];
        for (let o = a + 3; o < k * 3 - 3; o += 3) { const own = way[o]; way[o] = (last + 2 * own + way[o + 3]) / 4; last = own; }
      }
      const r = rootVert[c] * 3;
      let s = 0;
      for (let j = 0; j < k; j++) {
        const p3 = (c * k + j) * 3, o = p3 * 2;
        if (j) s += Math.hypot(centers[p3] - centers[p3 - 3], centers[p3 + 1] - centers[p3 - 2], centers[p3 + 2] - centers[p3 - 1]);
        const f = Math.exp(-s / reach);
        for (let a = 0; a < 3; a++) {
          const at = centers[p3 + a] + way[j * 3 + a] + (now[r + a] - base[r + a] - way[a]) * f;
          rec.at[p3 + a] = at;
          if (pos) pos[o + a] = pos[o + 3 + a] = at;
        }
      }
    }
    if (pos) rec.geom.attributes.position.needsUpdate = true;
    rec.strands.move(rec.at);
  }

  /** Roots stay on the skin when an expression or the neck moves it: a few hundred points, on the GPU after that. */
  function followSkin(rec, model) {
    const skin = model.getDeformedOrigVertices(), rest = model.getIdentityOrigVertices();
    const e = inv.copy(model.getHeadMatrix()).invert().elements, out = rec.own.uRoots.value.image.data;
    rec.roots.forEach((r, i) => {
      const x = skin[r * 3], y = skin[r * 3 + 1], z = skin[r * 3 + 2];
      for (let a = 0; a < 3; a++) out[i * 4 + a] = e[a] * x + e[4 + a] * y + e[8 + a] * z + e[12 + a] - rest[r * 3 + a];
    });
    rec.own.uRoots.value.needsUpdate = true;
  }

  function show(rec, model) {
    const ver = model.getIdentityVersion();
    if (rec && rec.version !== ver) { fit(rec, model); if (rec.rim) fit(rec.rim, model); rec.version = ver; }
    const pose = model.getDeformVersion();
    if (rec && rec.pose !== pose) { followSkin(rec, model); if (rec.rim) followSkin(rec.rim, model); rec.pose = pose; }
    if (shown === rec) return;
    for (const r of [shown, shown?.rim]) if (r) r.mesh.visible = false;
    for (const r of [rec, rec?.rim]) if (r) r.mesh.visible = true;
    shown = rec;
  }

  let last = null;
  const inv = new THREE.Matrix4();

  function update(hair, model, lights) {
    if (gone) return;
    const { style, color, gray, density, trim = 0 } = hair; // trim: cut to this length, for stubble
    last = [hair, model, lights];
    shared.uHeadMat.value.copy(model.getHeadMatrix());
    shared.uColor.value.set(color);
    shared.uGray.value = gray;
    if (lights) {
      [lights.key, lights.fill, lights.rim].forEach((l, i) => {
        shared.uLightDir.value[i].copy(l.position).sub(l.target.position).normalize();
        shared.uLightCol.value[i].copy(l.color).multiplyScalar(l.intensity);
      });
      shared.uEnv.value = lights.envIntensity;
    }
    inv.copy(shared.uHeadMat.value).invert();
    shared.uLightHead.value.forEach((v, i) => v.copy(shared.uLightDir.value[i]).transformDirection(inv));
    if (wanted !== style) { wanted = style; asked++; waiting.forEach((done) => done()); }
    if (!cage) return;
    if (!entries.has(style)) { show(null, model); return; }
    const rec = records.get(style);
    if (!rec) load(style);
    if (!rec || rec instanceof Promise) { show(shown, model); return; } // the previous style stays, and follows the face, until the new one is here
    show(rec, model);
    if (!prefetching) { // the style in use first, then the others in the background
      prefetching = true;
      (async () => { for (const id of entries.keys()) await load(id); })();
    }
    shared.uTrim.value = trim;
    // Stubble is too short for the flat cards. In a GLB it is painted on the skin.
    rec.mesh.castShadow = !trim;
    rec.mesh.userData.exportSkip = Boolean(trim);
    if (trim) {
      rec.strands.setDensity(Math.round(rec.n * density), 1);
      rec.strands.setShare(1);
      shared.uCover.value = 1;
      return;
    }
    // Density: fewer and thinner locks, or more and broader. The undercoat comes first in the index.
    const thin = clamp01((1 - density) / 0.6), thick = clamp01((density - 1) / 0.4);
    const cards = Math.round(rec.n * (0.87 - 0.52 * thin + 0.13 * thick));
    rec.geom.setDrawRange(0, cards * (rec.k - 1) * 6);
    const widen = 1 - 0.38 * thin + 0.16 * thick;
    rec.own.uWidth.value = rec.maxWidth * widen;
    rec.strands.setDensity(cards, widen);
    pace.tick();
    rec.strands.setShare(pace.share);
    if (rec.rim) { rec.rim.strands.setDensity(Math.round(rec.rim.n * (1 - 0.5 * thin)), 1); rec.rim.strands.setShare(1); }
    shared.uCover.value = 1 - 0.25 * thin + 0.10 * thick;
  }

  /** Static geometry for the GLB: cards spread on the CPU, posed like the shader does. */
  function bakeGeometry({ geom: g, n, k, own }) {
    const { position, aSide, aNrm, aVisB, uv, aVisA, aTan, aRoot } = g.attributes;
    // A beard is so dense that every other lock, half as wide again, looks the same
    const step = beard ? 2 : 1, wider = beard ? 1.5 : 1;
    const cards = Math.ceil(Math.min(n, g.drawRange.count / ((k - 1) * 6)) / step);
    // Only the cards in use, and every other point of the long ones: a GLB must stay easy to send
    const rows = Array.from({ length: k }, (_, j) => j).filter((j) => (k < 9 && !beard) || j % 2 === 0 || j === k - 1);
    // A hair shorter than 3 cm, as along the hairline, is as smooth with five points
    const few = k < 9 ? rows : Array.from({ length: 5 }, (_, j) => Math.round((j * (k - 1)) / 4));
    const from = new THREE.Vector3(), to = new THREE.Vector3();
    const rowsOf = Array.from({ length: cards }, (_, c) => {
      let length = 0;
      for (let j = 1; j < few.length; j++) length += from.fromBufferAttribute(position, (c * step * k + few[j - 1]) * 2).distanceTo(to.fromBufferAttribute(position, (c * step * k + few[j]) * 2));
      return length < 0.03 && !beard ? few : rows;
    });
    const V = rowsOf.reduce((sum, own) => sum + own.length * 2, 0);
    const outP = new Float32Array(V * 3), outN = new Float32Array(V * 3), outC = new Uint8Array(V * 4), outUv = new Uint16Array(V * 2);
    const H = shared.uHeadMat.value, b = shared.uHeadBase.value, width = own.uWidth.value, move = own.uRoots.value.image.data;
    const p = new THREE.Vector3(), q = new THREE.Vector3(), nn = new THREE.Vector3();
    let w = 0;
    for (let c = 0; c < cards; c++) {
      for (const j of rowsOf[c]) {
        for (let e = 0; e < 2; e++, w++) {
          const i = (c * step * k + j) * 2 + e;
          p.fromBufferAttribute(position, i);
          const t = clamp01((p.y - b.x) / (b.y - b.x)), head = t * t * (3 - 2 * t);
          p.addScaledVector(q.fromArray(move, aRoot.getX(i) * 4), Math.max(0, aTan.getW(i)));
          p.add(q.fromBufferAttribute(aSide, i).normalize().multiplyScalar(aSide.getW(i) * 0.5 * aVisB.getZ(i) * width * wider));
          q.copy(p).applyMatrix4(H);
          p.lerp(q, head).toArray(outP, w * 3);
          nn.fromBufferAttribute(aNrm, i).normalize();
          nn.lerp(q.copy(nn).transformDirection(H), head).normalize().toArray(outN, w * 3);
          // Self-shadow as vertex colour
          const vis = (aVisA.getX(i) + aVisA.getY(i) + aVisA.getZ(i) + aVisB.getX(i) + aVisB.getY(i)) / 5;
          outC.fill(Math.round(255 * mix(0.30, 1, clamp01(vis * 2.2))), w * 4, w * 4 + 3);
          outC[w * 4 + 3] = 255;
          outUv[w * 2] = uv.array[i * 2]; outUv[w * 2 + 1] = uv.array[i * 2 + 1];
        }
      }
    }
    // Every triangle once from each side: a two-sided material would turn the normal, and black out hair seen from behind
    const idx = [];
    let o = 0;
    for (const { length } of rowsOf) {
      for (let j = 0; j < length - 1; j++, o += 2) idx.push(o, o + 1, o + 2, o + 1, o + 3, o + 2, o, o + 2, o + 1, o + 1, o + 2, o + 3);
      o += 2; // the next lock begins
    }
    const out = new THREE.BufferGeometry();
    out.setAttribute('position', new THREE.BufferAttribute(outP, 3));
    out.setAttribute('normal', new THREE.BufferAttribute(outN, 3));
    out.setAttribute('uv', new THREE.BufferAttribute(outUv, 2, true));
    out.setAttribute('color', new THREE.BufferAttribute(outC, 4, true));
    out.setIndex(idx);
    return out;
  }

  return {
    group,
    update,
    /** Called with the manifest. */
    start(manifest) {
      cage = Uint16Array.from(manifest.cage);
      for (const e of beard ? manifest.beards : manifest.hair) entries.set(e.id, e);
    },
    /**
     * How dark the scalp is under the hair that the next update shows: this style, or the one before while it loads.
     * A texture from `write_shade` in scripts/build_hair_grooms.py. Null when bald.
     */
    getShade(style) {
      if (!entries.has(style)) return null;
      const rec = records.get(style);
      return (rec && !(rec instanceof Promise) ? rec : shown)?.shade ?? null;
    },
    /** Waits until the style last asked for is loaded, or could not be. Then `refresh`, and see `getMissing`. */
    async ready() {
      let change, stop;
      do {
        change = asked;
        // A style nobody wants any more is not waited for
        await new Promise((done) => { stop = done; waiting.add(done); load(wanted).then(done); });
        waiting.delete(stop);
      } while (change !== asked);
    },
    /** Shows what has been loaded since the last update. */
    refresh: () => { if (last) update(...last); },
    /** Goes up each time another style is asked for. */
    getAsked: () => asked,
    /** The style asked for, when it is not the one that shows. */
    getMissing: () => (entries.has(wanted) && shown?.id !== wanted ? wanted : null),
    dispose() {
      gone = true;
      for (const rec of records.values()) if (!(rec instanceof Promise)) release(rec);
      records.clear();
      shown = null;
      waiting.forEach((done) => done());
      atlas.dispose();
    },
  };
}
