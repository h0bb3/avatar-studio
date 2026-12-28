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

const TILES = 8;
const ATLAS_W = 1024;
const ATLAS_H = 512;
const CAGE_K = 7;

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

const VERT = /* glsl */ `
  ${PLACE}
  attribute vec4 aNrm;    // xyz, w = random per card
  attribute vec4 aVisA;   // +x, -x, +y, -y

  varying vec2 vUv;
  varying vec3 vPos;
  varying vec3 vNrm;
  varying vec3 vTan;
  varying vec3 vVisP;
  varying vec3 vVisN;
  varying vec2 vRnd;      // random per card, position across the card

  void main() {
    mat4 M = hairMatrix();
    mat3 R = mat3(M);
    vec3 c = (M * vec4(hairPoint(), 1.0)).xyz;
    vec3 T = normalize(R * aTan.xyz);
    vec3 S = normalize(R * aSide.xyz);
    vec3 N = normalize(R * aNrm.xyz);
    vec3 V = normalize(cameraPosition - c);
    // Turn cards seen edge-on a little towards the camera
    vec3 F = cross(T, V);
    F /= max(length(F), 1e-3);
    float turn = dot(F, S);
    S = normalize(mix(S, F * (turn / sqrt(turn * turn + 0.04)), 0.45)); // no jump where the sign changes
    float w = aVisB.z * uWidth;
    vec3 p = c + S * (aSide.w * 0.5 * w);
    vUv = uv;
    vPos = p;
    // Round the lock: normals fan out towards the card's edges
    vNrm = normalize(N + S * aSide.w * 0.55);
    vTan = T;
    vVisP = vec3(aVisA.x, aVisA.z, aVisB.x);
    vVisN = vec3(aVisA.y, aVisA.w, aVisB.y);
    vRnd = vec2(aNrm.w * 0.5 + 0.5, aSide.w);
    gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);
  }
`;

const FRAG = /* glsl */ `
  uniform sampler2D uAtlas;
  uniform vec3 uColor;
  uniform float uGray;
  uniform float uCover;
  uniform float uBuzz;
  uniform float uCut;     // no multisampling: a hard edge at half coverage
  uniform vec3 uLightDir[3];
  uniform vec3 uLightHead[3]; // the same, seen from the turned head: the baked shadow follows it
  uniform vec3 uLightCol[3];
  uniform float uEnv;

  varying vec2 vUv;
  varying vec3 vPos;
  varying vec3 vNrm;
  varying vec3 vTan;
  varying vec3 vVisP;
  varying vec3 vVisN;
  varying vec2 vRnd;

  float lobe(float x, float s) { x /= s; return exp(-0.5 * x * x) / s; }

  float visible(vec3 d) {
    vec3 q = d * d;
    return 0.11 + 0.89 * dot(q, mix(vVisN, vVisP, step(0.0, d)));
  }

  void main() {
    vec4 tex = texture2D(uAtlas, vUv);
    float a = clamp((tex.a - 0.42) * 1.9 + 0.5, 0.0, 1.0);
    a = mix(a, min(1.0, tex.a * 1.5), step(0.9, uBuzz)) * uCover;
    if (a < uCut) discard;

    float v = vUv.y;
    float id = tex.g;
    float hairRnd = clamp(0.5 + (id - 0.5) * 0.92 + (vRnd.x - 0.5) * 0.22, 0.0, 1.0);

    // --- Colour of the fibre: every hair a little different, roots darker, tips lighter
    vec3 base = uColor * mix(0.80, 1.22, hairRnd) * mix(0.94, 1.06, vRnd.x);
    base *= mix(0.72, 1.10, smoothstep(0.0, 0.75, v));
    base = mix(base, base * vec3(1.10, 1.0, 0.90), (vRnd.x - 0.5) * 0.4);
    // Graying turns whole hairs white, more of them the further the slider goes
    float turned = smoothstep(hairRnd * 0.80, hairRnd * 0.80 + 0.25, uGray);
    turned = mix(uGray * sqrt(uGray), turned, 0.35) * smoothstep(0.0, 0.05, uGray);
    vec3 white = vec3(0.40, 0.395, 0.39) * mix(0.80, 1.14, id);
    base = mix(base, white, turned * 0.96);
    // Light bounces between fibres: pale hair scatters more and looks less saturated than one hair
    float lum = dot(base, vec3(0.30, 0.59, 0.11));
    base = mix(base, vec3(lum) * vec3(1.06, 1.0, 0.92), 0.12 + 0.55 * smoothstep(0.03, 0.40, lum));
    vec3 body = base * (1.0 - 0.45 * lum);

    vec3 N = normalize(vNrm);
    vec3 V = normalize(cameraPosition - vPos);
    vec3 T = normalize(vTan);
    float jitter = (id - 0.5) * 0.30 + (vRnd.x - 0.5) * 0.10;
    float deep = mix(0.50, 1.0, smoothstep(0.10, 0.95, tex.b));

    float sinV = dot(T, V);
    // Single hairs on the skin have no lock to glow with
    float open = dot(vVisP + vVisN, vec3(1.0 / 6.0));
    float gloss = mix(1.0, 0.10, max(uBuzz * 0.8, smoothstep(0.34, 0.56, open)));
    vec3 col = vec3(0.0);
    for (int i = 0; i < 3; i++) {
      vec3 L = uLightDir[i];
      float vis = visible(uLightHead[i]);
      float sinL = dot(T, L);
      float cosL = sqrt(max(0.0, 1.0 - sinL * sinL));
      float wrap = clamp((dot(N, L) + 0.35) / 1.35, 0.0, 1.0);
      vec3 E = uLightCol[i] * vis;

      vec3 diff = body * mix(wrap, cosL * (0.35 + 0.65 * wrap), 0.45) * 0.3183 * 1.25;

      float h = (sinL + sinV) * 0.5 + jitter * 0.5;
      float phi = 0.5 + 0.5 * dot(normalize(L - T * sinL + 1e-4), normalize(V - T * sinV + 1e-4));
      float front = smoothstep(-0.15, 0.45, dot(N, L));
      float r = lobe(h + 0.045, 0.125) * front * (0.35 + 0.65 * phi);
      float trt = lobe(h - 0.075, 0.17) * front * phi;
      float tt = lobe(h - 0.02, 0.22) * pow(1.0 - phi, 2.0);
      vec3 spec = vec3(0.011) * r + base * (0.045 * trt) + pow(max(base, vec3(0.004)), vec3(0.75)) * (0.045 * tt);
      col += E * (diff + spec * cosL * gloss);
    }

    // Studio room: soft boxes above, in front and to the left, dark floor
    vec3 up = vec3(0.60, 0.64, 0.72) * vVisP.y * (0.55 + 0.45 * N.y);
    vec3 fr = vec3(0.62, 0.60, 0.58) * vVisP.z * (0.50 + 0.50 * N.z);
    vec3 lf = vec3(0.42, 0.47, 0.56) * vVisN.x * (0.50 - 0.50 * N.x);
    vec3 rt = vec3(0.44, 0.41, 0.38) * vVisP.x * (0.50 + 0.50 * N.x);
    vec3 bk = vec3(0.36, 0.38, 0.42) * vVisN.z * (0.50 - 0.50 * N.z);
    vec3 amb = (up + fr + lf + rt + bk) * uEnv;
    float shine = pow(1.0 - abs(sinV), 3.0);
    col += amb * (body * 0.62 + vec3(0.012) * shine);

    col *= deep;
    gl_FragColor = vec4(col, a);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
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

function parseGroom(buf, reach) {
  const dv = new DataView(buf);
  if (String.fromCharCode(...new Uint8Array(buf, 0, 4)) !== 'AGR1') throw new Error('Not a hair groom');
  const n = dv.getUint32(4, true), k = dv.getUint32(8, true), m = n * k;
  const f = Array.from({ length: 7 }, (_, i) => dv.getFloat32(12 + i * 4, true));
  let off = 40;
  const take = (C, count) => { const a = new C(buf, off, count); off += a.byteLength; return a; };
  const q = take(Uint16Array, m * 3);
  const rootVert = take(Uint16Array, n);
  const side = take(Int8Array, m * 2), nrm = take(Int8Array, m * 2);
  const width = take(Uint8Array, m), vis = take(Uint8Array, m * 6), tile = take(Uint8Array, n);

  const centers = new Float32Array(m * 3);
  for (let i = 0; i < m; i++) {
    for (let a = 0; a < 3; a++) centers[i * 3 + a] = f[a] + (q[i * 3 + a] / 65535) * (f[3 + a] - f[a]);
  }

  const V = m * 2;
  const pos = new Float32Array(V * 3), uv = new Uint16Array(V * 2);
  const aSide = new Int8Array(V * 4), aNrm = new Int8Array(V * 4), aTan = new Int8Array(V * 4), aRoot = new Uint16Array(V * 2);
  const roots = [...new Set(rootVert)], row = new Map(roots.map((r, i) => [r, i]));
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
  return { geom, centers, rootVert, roots, n, k, maxWidth: f[6] };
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
  let screenSamples = -1;
  let prefetching = false;

  const shared = {
    uAtlas: { value: atlas },
    uHeadMat: { value: new THREE.Matrix4() },
    uHeadBase: { value: new THREE.Vector3(...(beard ? [-2, -1, 0] : [0.105, 0.205, 0])) },
    uColor: { value: new THREE.Color('#4a382c') },
    uGray: { value: 0 },
    uCover: { value: 1 },
    uEnv: { value: 0.85 },
    uCut: { value: 0.06 },
    uLightHead: { value: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()] },
    uLightDir: { value: [new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, -1)] },
    uLightCol: { value: [new THREE.Color(2, 2, 2), new THREE.Color(1, 1, 1), new THREE.Color(1, 1, 1)] },
  };

  function makeRecord(entry, buf) {
    const g = parseGroom(buf, reach);
    const rows = Math.ceil(g.roots.length / ROOT_W);
    const rootTex = new THREE.DataTexture(new Float32Array(ROOT_W * rows * 4), ROOT_W, rows, THREE.RGBAFormat, THREE.FloatType);
    rootTex.needsUpdate = true;
    const own = { uRoots: { value: rootTex }, uWidth: { value: g.maxWidth }, uBuzz: { value: entry.id === 'buzz' ? 1 : beard ? 0.8 : 0 } };
    const uniforms = { ...shared, ...own };
    const mat = new THREE.ShaderMaterial({
      name: 'hairGroom', uniforms, vertexShader: VERT, fragmentShader: FRAG,
      side: THREE.DoubleSide, alphaToCoverage: true,
      // Alpha only picks samples: written to the canvas it would let the page shine through thin hair
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.ZeroFactor,
      blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
    });
    const mesh = new THREE.Mesh(g.geom, mat);
    mesh.name = beard ? 'beardCardsCore' : 'hairCardsCore';
    mesh.renderOrder = 2;
    mesh.castShadow = true;
    mesh.visible = false;
    mesh.customDepthMaterial = new THREE.ShaderMaterial({
      uniforms, vertexShader: DEPTH_VERT, fragmentShader: DEPTH_FRAG, side: THREE.DoubleSide,
    });
    mesh.onBeforeRender = (renderer) => {
      const rt = renderer.getRenderTarget(), gl = renderer.getContext();
      if (!rt && screenSamples < 0) screenSamples = gl.getParameter(gl.SAMPLES);
      const cut = (rt ? rt.samples : screenSamples) > 1 ? 0.06 : 0.5;
      if (cut !== shared.uCut.value) { shared.uCut.value = cut; mat.uniformsNeedUpdate = true; }
    };
    mesh.userData = { assetId: entry.id, bakeExport: () => ({ geometry: bakeGeometry(rec), atlas: atlas.image }) };
    group.add(mesh);
    const rec = { id: entry.id, ...g, mesh, mat, own, bind: null, version: -1, pose: -1 };
    return rec;
  }

  function load(id) {
    const entry = entries.get(id);
    if (!entry) return Promise.resolve(null);
    if (!records.has(id)) {
      records.set(id, fetch(`./assets/hair/${entry.bin}`)
        .then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status} for ${entry.bin}`); return r.arrayBuffer(); })
        .then((buf) => { const rec = makeRecord(entry, buf); records.set(id, rec); return rec; })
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
    const pos = rec.geom.attributes.position.array;
    for (let c = 0; c < n; c++) {
      let rx = 0, ry = 0, rz = 0, s = 0;
      for (let j = 0; j < k; j++) {
        const p = c * k + j, p3 = p * 3;
        let x = 0, y = 0, z = 0;
        for (let q = p * CAGE_K, e = q + CAGE_K; q < e; q++) {
          const o = idx[q] * 3, w = wgt[q];
          x += d[o] * w; y += d[o + 1] * w; z += d[o + 2] * w;
        }
        if (j === 0) {
          const r = rootVert[c] * 3;
          rx = now[r] - base[r] - x; ry = now[r + 1] - base[r + 1] - y; rz = now[r + 2] - base[r + 2] - z;
        } else {
          s += Math.hypot(centers[p3] - centers[p3 - 3], centers[p3 + 1] - centers[p3 - 2], centers[p3 + 2] - centers[p3 - 1]);
        }
        const f = Math.exp(-s / reach);
        x += centers[p3] + rx * f; y += centers[p3 + 1] + ry * f; z += centers[p3 + 2] + rz * f;
        const o = p * 6;
        pos[o] = pos[o + 3] = x; pos[o + 1] = pos[o + 4] = y; pos[o + 2] = pos[o + 5] = z;
      }
    }
    rec.geom.attributes.position.needsUpdate = true;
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
    if (rec && rec.version !== ver) { fit(rec, model); rec.version = ver; }
    const pose = model.getDeformVersion();
    if (rec && rec.pose !== pose) { followSkin(rec, model); rec.pose = pose; }
    if (shown === rec) return;
    if (shown) shown.mesh.visible = false;
    if (rec) rec.mesh.visible = true;
    shown = rec;
  }

  let last = null;
  const inv = new THREE.Matrix4();

  function update(hair, model, lights) {
    const { style, color, gray, density } = hair;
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
    wanted = style;
    if (!cage) return;
    if (!entries.has(style)) { show(null, model); return; }
    const rec = records.get(style);
    if (!rec) { load(style); return; } // keeps the previous style until the new one is here
    if (rec instanceof Promise) return;
    show(rec, model);
    if (!prefetching) { // the style in use first, then the others in the background
      prefetching = true;
      (async () => { for (const id of entries.keys()) await load(id); })();
    }
    // Density: fewer and thinner locks, or more and broader. The undercoat comes first in the index.
    const thin = clamp01((1 - density) / 0.6), thick = clamp01((density - 1) / 0.4);
    const cards = Math.round(rec.n * (0.87 - 0.52 * thin + 0.13 * thick));
    rec.geom.setDrawRange(0, cards * (rec.k - 1) * 6);
    rec.own.uWidth.value = rec.maxWidth * (1 - 0.38 * thin + 0.16 * thick);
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
    const R = rows.length, V = cards * R * 2;
    const outP = new Float32Array(V * 3), outN = new Float32Array(V * 3), outC = new Uint8Array(V * 4), outUv = new Uint16Array(V * 2);
    const H = shared.uHeadMat.value, b = shared.uHeadBase.value, width = own.uWidth.value, move = own.uRoots.value.image.data;
    const p = new THREE.Vector3(), q = new THREE.Vector3(), nn = new THREE.Vector3();
    let w = 0;
    for (let c = 0; c < cards; c++) {
      for (const j of rows) {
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
    for (let c = 0; c < cards; c++) {
      for (let j = 0; j < R - 1; j++) {
        const o = (c * R + j) * 2;
        idx.push(o, o + 1, o + 2, o + 1, o + 3, o + 2, o, o + 2, o + 1, o + 1, o + 2, o + 3);
      }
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
    /** Waits until the style last asked for is loaded and shown. False: it could not be loaded, the one before is still on. */
    async ready() {
      let id, rec;
      do { id = wanted; rec = await load(id); } while (id !== wanted);
      if (last) update(...last);
      return Boolean(rec) || (cage !== null && !entries.has(id));
    },
    dispose() {
      for (const rec of records.values()) {
        if (rec instanceof Promise) continue;
        rec.geom.dispose(); rec.mat.dispose(); rec.own.uRoots.value.dispose(); rec.mesh.customDepthMaterial.dispose();
      }
      atlas.dispose();
    },
  };
}
