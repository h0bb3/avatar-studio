/**
 * Avatar Studio — hair drawn strand by strand.
 *
 * A groom is a few thousand locks. Here every lock becomes a handful of single hairs, grown on
 * the GPU from the lock's points: they start spread over the skin around its root, gather
 * towards its tip, and each has its own length, waviness and shade. No textures are painted.
 *
 * Two draws of the same hairs. The first is solid and as thin as real hair, and gives depth. The
 * second is soft and never thinner than a pixel, with less opacity instead, so that single hairs
 * neither break into dashes nor grow thick at a distance.
 */
import * as THREE from 'three';

const TEX_W = 2048;

const VERT = /* glsl */ `
  uniform highp sampler2D uPoints; // xyz, width of the lock in metres
  uniform sampler2D uDirs;         // side and normal of the lock, octahedral
  uniform sampler2D uVisA;         // light reaching the point from +x, -x, +y, -y
  uniform sampler2D uVisB;         // from +z, -z
  uniform highp sampler2D uLocks;  // row in uRoots, length in metres, kind of lock, random
  uniform highp sampler2D uRoots;  // where expressions and the neck have moved each root's skin
  uniform mat4 uHeadMat;
  uniform vec3 uHeadBase;
  uniform float uReach;
  uniform float uWiden;
  uniform int uK;
  uniform int uN;
  uniform int uShown;      // locks in use (density)
  uniform int uHairs;      // hairs in a full lock
  uniform float uThick;    // of one hair, metres
  uniform float uPixel;    // size of a pixel one metre away, metres
  uniform float uSoft;
  uniform float uCover;
  uniform float uBeard;
  uniform float uBuzz;
  uniform float uSteps;    // straight pieces a hair is drawn in
  uniform float uBent;
  uniform float uRim;      // the hairs of the hairline: each has its own way and thickness, and no lock
  uniform float uFew;      // how many of them each one drawn stands for
  uniform float uFine;     // the hairline has hairs of its own, so these need not hide it
  uniform float uTrim;     // stubble is cut to this length in metres, 0 for uncut
  uniform vec3 uColor;
  uniform float uGray;
  uniform vec3 uLightDir[3];
  uniform vec3 uLightHead[3];
  uniform vec3 uLightCol[3];
  uniform float uEnv;

  varying vec3 vCol;
  varying vec2 vEdge;      // across the hair, opacity

  ivec2 cell(int lock, int j) {
    int per = ${TEX_W} / uK;
    return ivec2((lock % per) * uK + j, lock / per);
  }
  vec4 rnd(uint n) {
    uvec4 q = uvec4(n, n ^ 0x9e3779b9u, n * 0x85ebca6bu, n + 0x6c50b47cu);
    q = q * 1664525u + 1013904223u;
    q.x += q.y * q.w; q.y += q.z * q.x; q.z += q.x * q.y; q.w += q.y * q.z;
    q ^= q >> 16u;
    q.x += q.y * q.w; q.y += q.z * q.x; q.z += q.x * q.y; q.w += q.y * q.z;
    return vec4(q >> 8u) / 16777216.0;
  }
  vec3 oct(vec2 e) {
    e = (e * 255.0 - 128.0) / 127.0;
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return normalize(v);
  }
  float lobe(float x, float s) { x /= s; return exp(-0.5 * x * x) / s; }

  void main() {
    int lock = gl_InstanceID % uN, hair = gl_InstanceID / uN;
    vec4 own = texelFetch(uLocks, ivec2(lock % ${TEX_W}, lock / ${TEX_W}), 0);
    vec4 r = rnd(uint(gl_InstanceID) + 77u), q = rnd(uint(gl_InstanceID) * 3u + 990017u);
    // Airy locks and single wisps hold fewer hairs
    // Those that begin at the hairline, which the groom draws out to a point
    float edge = (1.0 - uBeard) * (1.0 - smoothstep(0.38, 0.66, texelFetch(uPoints, cell(lock, 0), 0).w / texelFetch(uPoints, cell(lock, 1), 0).w));
    float share = own.z < 2.5 ? 1.0 : own.z < 5.5 ? 0.55 : own.z < 6.5 ? 0.22 : 1.0;
    if (lock >= uShown || float(hair) >= max(1.0, float(uHairs) * share)) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    // Long hair bends most where it leaves the head: shorter steps there
    float t = pow(min(position.x / uSteps, 1.0), uBent);
    float len = own.y;
    float stub = step(1e-5, uTrim);
    float lone = step(5.5, own.z) * step(own.z, 6.5); // single hairs along the hairline
    float shorn = (1.0 - uBeard) * max(uBuzz, 1.0 - smoothstep(0.020, 0.050, len)); // short hair stands evenly, not in tufts
    float wild = step(0.90, q.w) * (q.w - 0.90) * 10.0;
    // Thickness: the single hairs along the hairline are the finest
    float real = uThick * mix(0.70, 1.25, r.w) * mix(1.0, 0.62, max(max(lone, 0.8 * edge), stub));
    // One distance for the whole hair, or it would be torn where the choice below changes
    float px = uPixel * distance(cameraPosition, (uHeadMat * vec4(0.0, 0.30, 0.04, 1.0)).xyz);
    // Too thin for the screen: fewer solid hairs of a visible width, not all of them in pieces
    if (uSoft < 0.5 && (lone > 0.5 || wild > 0.0 || q.w * 1.12 > real / max(real, px * 0.9) * mix(mix(1.25, 2.4, shorn), mix(0.10, 0.30, stub), max(stub, edge)))) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    float cut = mix(0.62, 1.0, sqrt(r.x));
    cut = mix(cut, min(1.0, uTrim * mix(0.4, 1.0, r.x) / len), stub);
    // Long hair does not start on one line: each hair has its root somewhere in the first millimetres
    float start = (1.0 - uBeard) * smoothstep(0.03, 0.08, len) * r.y * r.y * 0.009 / len;
    start = mix(start, r.y * min(0.010, 0.22 * len) / len, edge);
    start *= 1.0 - uRim; cut = mix(cut, 1.0, uRim);
    float v = mix(start, cut, t);
    float at = v * float(uK - 1);
    int i1 = min(int(at), uK - 2);
    float f = at - float(i1);
    ivec2 c1 = cell(lock, i1), c2 = c1 + ivec2(1, 0);
    vec4 p1 = texelFetch(uPoints, c1, 0), p2 = texelFetch(uPoints, c2, 0);
    vec3 p0 = i1 > 0 ? texelFetch(uPoints, c1 - ivec2(1, 0), 0).xyz : 2.0 * p1.xyz - p2.xyz;
    vec3 p3 = i1 < uK - 2 ? texelFetch(uPoints, c2 + ivec2(1, 0), 0).xyz : 2.0 * p2.xyz - p1.xyz;
    // A smooth curve through the points of the lock
    vec3 a = 0.5 * (p2.xyz - p0), b = 0.5 * (p3 - p1.xyz), d = p1.xyz - p2.xyz;
    vec3 C = p1.xyz + f * (a + f * ((-3.0 * d - 2.0 * a - b) + f * (2.0 * d + a + b)));
    vec3 T = normalize(a + f * (2.0 * (-3.0 * d - 2.0 * a - b) + 3.0 * f * (2.0 * d + a + b)) + 1e-9);
    // Unpacked before they are mixed: a side that jumps half way between two points bends every hair there like a twig
    vec4 e1 = texelFetch(uDirs, c1, 0), e2 = texelFetch(uDirs, c2, 0);
    vec3 S = mix(oct(e1.xy), oct(e2.xy), f), N = mix(oct(e1.zw), oct(e2.zw), f);
    S = normalize(S - T * dot(S, T)); N = normalize(N - T * dot(N, T));

    // Its place in the lock: its own at the root, nearer to its neighbours towards the tip
    float w = mix(p1.w, p2.w, f) * uWiden * (1.0 + 0.9 * shorn);
    w = mix(w, max(w, 0.0056), max(lone * 0.6, edge) * (1.0 - uFine));
    vec4 g = rnd(uint(lock) * 5u + uint(hair % 4) + 5000011u);
    vec2 me = r.yz * 2.0 - 1.0, us = (g.xy * 2.0 - 1.0) * 0.72;
    float gather = mix(0.05, mix(0.72, 0.48, uBeard), g.z) * smoothstep(0.05, 0.85, v) * (1.0 - 0.75 * max(max(lone, edge), shorn));
    vec2 o = mix(me, us, gather);
    float rise = smoothstep(0.0, 0.30, v);
    // Roots of neighbouring locks mix, so that the skin does not show in between
    // Short hairs keep their distance: drawn together over a few millimetres each would start with a bend
    vec3 off = S * (o.x * mix(1.05, mix(0.5, 0.95, shorn), rise) * w);
    // (so clipped hair keeps its place from root to tip: the change is a hook on a hair of six millimetres)
    off += mix(T * ((o.y * 0.6 - 0.22) * 0.45 * w), N * ((o.y * 0.5 + 0.35) * 0.55 * w), rise * (1.0 - uBuzz * (1.0 - uBeard)));
    // No hair is quite straight, and some go their own way
    float s = v * len;
    float wob = 0.00045 * smoothstep(0.0, 0.012, s) * (0.4 + 1.2 * q.x) * (1.0 - 0.4 * uBuzz) * (1.0 - 0.7 * shorn);
    off += S * (wob * sin(s * mix(120.0, 330.0, q.y) + q.z * 6.28)) + N * (wob * sin(s * mix(140.0, 300.0, q.z) + q.x * 6.28));
    off += S * ((g.w + r.z - 1.0) * 0.16 * s * exp(-s / 0.02) * (1.0 - 0.5 * uBeard)); // short hairs fan out
    off += (S * (g.w - 0.5) * 1.6 + S * (r.w - 0.5) + N * (0.35 + 0.65 * r.y)) * (wild * len * 0.12 * t * t);
    C += off * (1.0 - uRim) + texelFetch(uRoots, ivec2(int(own.x + 0.5) % 64, int(own.x + 0.5) / 64), 0).xyz * exp(-s / uReach);

    float body = 1.0 - smoothstep(uHeadBase.x, uHeadBase.y, C.y);
    mat4 M = uHeadMat * (1.0 - body) + mat4(1.0) * body;
    mat3 R = mat3(M);
    vec3 P = (M * vec4(C, 1.0)).xyz;
    T = normalize(R * T);
    N = normalize(R * normalize(N + S * o.x * 0.75));
    vec3 toEye = cameraPosition - P;
    float dist = length(toEye);
    vec3 V = toEye / dist;

    // Where a hair of the hairline begins it is no thicker for standing for several, and the soft ones end in a point
    real *= mix(1.0, mix(0.00006 / uThick, 1.0, smoothstep(0.004, 0.032, s)), edge * uFine) * (1.0 - 0.80 * t * t * uSoft);
    real = mix(real, p1.w * uFew * (1.0 - 0.75 * t * t), uRim);
    float wide = max(real * mix(1.0, 1.2, uSoft), px * mix(0.9, 2.0, uSoft));
    // Hairs the eye cannot tell apart blend into one shade
    float apart = clamp(1.7 * real / px, 0.40, 1.0);
    float alpha = uSoft > 0.5 ? min(1.0, real / wide * 2.0) * uCover * smoothstep(0.0, 0.08, t) * (1.0 - 0.6 * smoothstep(0.7, 1.0, t)) : 1.0;
    vec3 across = cross(T, V);
    // A root is no blunt end
    float root = mix(1.0, smoothstep(0.0, 0.005, s), uFine * (1.0 - uBuzz) * (1.0 - uSoft));
    P += across / max(length(across), 1e-4) * (position.y * 0.5 * wide * root);
    // Down is paler than hair, and the last of it is hardly seen
    alpha *= mix(1.0, (1.0 - smoothstep(0.55, 1.0, t)) * smoothstep(0.000008, 0.000042, p1.w), uRim);
    vEdge = vec2(position.y, alpha);

    // --- Shade of this hair
    float tone = clamp(0.5 + (r.w - 0.5) * 0.95 * apart + (own.w - 0.5) * 0.35, 0.0, 1.0);
    vec3 base = uColor * mix(0.70, 1.34, tone);
    // At the hairline light reaches the very roots
    base *= mix(mix(0.74, 1.05, edge), 1.12, smoothstep(0.0, 0.75, v));
    base = mix(base, base * vec3(1.14, 1.0, 0.86), (q.y - 0.5) * 0.7);
    // So near the skin they take its warm light
    base *= mix(vec3(1.0), mix(vec3(1.06, 1.0, 0.92), vec3(0.98, 1.0, 1.04), smoothstep(0.02, 0.16, dot(base, vec3(0.30, 0.59, 0.11)))), uRim);
    float turned = smoothstep(tone * 0.80, tone * 0.80 + 0.12, uGray);
    // The finest have hardly any pigment: against pale skin they are brown where the hair is black
    base = mix(base, max(base, vec3(0.085, 0.050, 0.030)), uRim * (1.0 - smoothstep(0.000024, 0.000052, p1.w)));
    turned = mix(uGray * sqrt(uGray), turned, mix(0.70 * apart, 0.9, uRim)) * smoothstep(0.0, 0.05, uGray);
    // (the single ones along the hairline from dark to white, or they fade into the skin)
    base = mix(base, vec3(0.40, 0.395, 0.385) * mix(mix(0.72, 0.22, uRim), 1.20, q.x), turned * 0.96);
    float lum = dot(base, vec3(0.30, 0.59, 0.11));
    base = mix(base, vec3(lum) * vec3(1.06, 1.0, 0.92), 0.10 + 0.50 * smoothstep(0.03, 0.40, lum));
    vec3 bodyCol = base * (1.0 - 0.45 * lum);

    vec4 va = mix(texelFetch(uVisA, c1, 0), texelFetch(uVisA, c2, 0), f);
    vec4 vb = mix(texelFetch(uVisB, c1, 0), texelFetch(uVisB, c2, 0), f);
    vec3 visP = vec3(va.x, va.z, vb.x), visN = vec3(va.y, va.w, vb.y);
    // Hairs deep in the lock lie in the shade of the others
    float deep = mix(mix(0.62, 0.42, apart), 1.0, smoothstep(-0.9, 0.7, o.y)) * mix(0.62, 1.0, smoothstep(0.0, 0.30, v));
    deep = mix(deep, 1.0, max(max(stub, 0.85 * edge), 0.45 * uBuzz));
    // A step darker inwards, where they lead over to the hair of the style, whose roots lie in its shade
    deep = mix(deep, mix(1.0, 0.52, (1.0 - uBuzz) * smoothstep(0.000034, 0.000066, texelFetch(uPoints, cell(lock, 0), 0).w) * smoothstep(-0.4, 1.0, t)), uRim);
    float open = dot(visP + visN, vec3(1.0 / 6.0));
    float gloss = mix(1.0, 0.25, max(uBuzz * 0.7, smoothstep(0.34, 0.56, open)));
    gloss *= mix(1.0, 0.45, uRim);
    float sinV = dot(T, V);
    float jitter = (q.z - 0.5) * 0.34 * apart + (own.w - 0.5) * 0.10;
    vec3 col = vec3(0.0);
    for (int i = 0; i < 3; i++) {
      vec3 L = uLightDir[i], h2 = uLightHead[i] * uLightHead[i];
      float vis = 0.09 + 0.91 * dot(h2, mix(visN, visP, step(0.0, uLightHead[i])));
      float sinL = dot(T, L), cosL = sqrt(max(0.0, 1.0 - sinL * sinL));
      float wrap = clamp((dot(N, L) + 0.35) / 1.35, 0.0, 1.0);
      vec3 diff = bodyCol * mix(wrap, cosL * (0.35 + 0.65 * wrap), 0.55) * 0.398;
      float h = (sinL + sinV) * 0.5 + jitter * 0.5;
      float phi = 0.5 + 0.5 * dot(normalize(L - T * sinL + 1e-4), normalize(V - T * sinV + 1e-4));
      float front = smoothstep(-0.15, 0.45, dot(N, L));
      float shineR = lobe(h + 0.045, 0.10) * front * (0.35 + 0.65 * phi);
      float trt = lobe(h - 0.075, 0.13) * front * phi;
      float tt = lobe(h - 0.02, 0.20) * pow(1.0 - phi, 2.0);
      vec3 spec = vec3(0.010) * shineR + base * (0.050 * trt) + pow(max(base, vec3(0.004)), vec3(0.75)) * (0.045 * tt);
      col += uLightCol[i] * vis * (diff + spec * cosL * gloss);
    }
    vec3 amb = vec3(0.60, 0.64, 0.72) * visP.y * (0.55 + 0.45 * N.y)
      + vec3(0.62, 0.60, 0.58) * visP.z * (0.50 + 0.50 * N.z)
      + vec3(0.42, 0.47, 0.56) * visN.x * (0.50 - 0.50 * N.x)
      + vec3(0.44, 0.41, 0.38) * visP.x * (0.50 + 0.50 * N.x)
      + vec3(0.36, 0.38, 0.42) * visN.z * (0.50 - 0.50 * N.z);
    amb = mix(amb, dot(amb, vec3(1.0 / 3.0)) * vec3(1.05, 1.0, 0.94), uRim);
    col += amb * uEnv * (bodyCol * 0.62 + vec3(0.010) * pow(1.0 - abs(sinV), 3.0));
    vCol = col * deep;

    gl_Position = projectionMatrix * viewMatrix * vec4(P, 1.0);
    // The soft hair lies just in front of its solid twin
    if (uSoft > 0.5) gl_Position.z -= 0.00012 * gl_Position.w;
  }
`;

const FRAG = /* glsl */ `
  uniform float uSoft;
  varying vec3 vCol;
  varying vec2 vEdge;
  void main() {
    float x = vEdge.x * vEdge.x;
    gl_FragColor = vec4(vCol * (1.0 - 0.22 * x), mix(1.0, vEdge.y * (1.0 - x), uSoft));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const texture = (data, w, h, type, filter = THREE.NearestFilter) => {
  const t = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, type);
  t.minFilter = t.magFilter = filter;
  t.colorSpace = THREE.NoColorSpace;
  t.needsUpdate = true;
  return t;
};

/**
 * @param g the groom as parsed: n locks of k points
 * @param shared uniforms of all styles, `own` those of this one
 */
export function createStrands(g, shared, own, { beard, buzz, single, hairs, rim, fine }) {
  const { n, k } = g;
  const per = Math.floor(TEX_W / k), rows = Math.ceil(n / per), cells = TEX_W * rows;
  const points = new Float32Array(cells * 4), dirs = new Uint8Array(cells * 4);
  const visA = new Uint8Array(cells * 4), visB = new Uint8Array(cells * 4);
  const lockRows = Math.ceil(n / TEX_W), locks = new Float32Array(TEX_W * lockRows * 4);
  const cellOf = (c, j) => Math.floor(c / per) * TEX_W + (c % per) * k + j;
  const row = new Map(g.roots.map((r, i) => [r, i]));
  for (let c = 0; c < n; c++) {
    let len = 0;
    for (let j = 0; j < k; j++) {
      const i = c * k + j, o = cellOf(c, j) * 4;
      if (j) len += Math.hypot(...[0, 1, 2].map((a) => g.centers[i * 3 + a] - g.centers[i * 3 - 3 + a]));
      for (let a = 0; a < 3; a++) points[o + a] = g.centers[i * 3 + a];
      points[o + 3] = (g.width[i] / 255) * g.maxWidth;
      for (let a = 0; a < 2; a++) { dirs[o + a] = g.side[i * 2 + a] + 128; dirs[o + 2 + a] = g.nrm[i * 2 + a] + 128; }
      for (let a = 0; a < 4; a++) visA[o + a] = g.vis[i * 6 + a];
      visB[o] = g.vis[i * 6 + 4]; visB[o + 1] = g.vis[i * 6 + 5];
    }
    locks.set([row.get(g.rootVert[c]), len, g.tile[c], (Math.sin(c * 12.9898 + 4.1) * 43758.5453) % 1 * 0.5 + 0.5], c * 4);
  }
  const pointTex = texture(points, TEX_W, rows, THREE.FloatType);

  const full = single ? 1 : hairs ?? Math.max(4, Math.round(120000 / n)); // of a lock; the groom says it for scalp hair
  // Straight pieces a hair is drawn in, from afar and close up
  const [few, many] = rim ? (k > 5 ? [8, 13] : [4, 5]) : beard || buzz ? [5, 5] : k > 25 ? [19, 48] : k > 11 ? [17, 44] : [9, 18];
  const geom = new THREE.InstancedBufferGeometry();
  const pos = [], index = [];
  for (let j = 0; j <= many; j++) {
    pos.push(j, -1, 0, j, 1, 0);
    if (j) index.push(2 * j - 2, 2 * j - 1, 2 * j, 2 * j - 1, 2 * j + 1, 2 * j);
  }
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setIndex(index);
  geom.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.27, 0), 0.4);

  const uniforms = {
    ...shared, uRoots: own.uRoots,
    uPoints: { value: pointTex }, uDirs: { value: texture(dirs, TEX_W, rows, THREE.UnsignedByteType) },
    uVisA: { value: texture(visA, TEX_W, rows, THREE.UnsignedByteType) }, uVisB: { value: texture(visB, TEX_W, rows, THREE.UnsignedByteType) },
    uLocks: { value: texture(locks, TEX_W, lockRows, THREE.FloatType) },
    uK: { value: k }, uN: { value: n }, uShown: { value: n }, uHairs: { value: full }, uWiden: { value: 1 },
    uReach: { value: beard ? 1e6 : 0.025 }, uPixel: { value: 0.0005 },
    uThick: { value: 0.00008 },
    uBeard: { value: beard ? 1 : 0 }, uBuzz: { value: buzz ? 1 : beard ? 0.8 : 0 }, uRim: { value: rim ? 1 : 0 }, uFew: { value: 1 },
    uSteps: { value: many }, uBent: { value: k > 11 && k <= 25 ? 1.5 : 1 }, uFine: { value: fine ? 1 : 0 },
  };
  let share = 1;
  const make = (soft) => {
    const mat = new THREE.ShaderMaterial({
      name: soft ? 'hairSoft' : 'hairSolid', uniforms: { ...uniforms, uSoft: { value: soft ? 1 : 0 } },
      vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide,
      depthWrite: !soft, transparent: soft,
      // The canvas keeps its own alpha, or the page would shine through thin hair
      ...(soft && {
        blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
        blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
      }),
    });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.name = `${beard ? 'beard' : 'hair'}${soft ? 'Soft' : 'Solid'}`;
    mesh.renderOrder = soft ? 3 : 2;
    mesh.frustumCulled = false;
    mesh.userData.exportSkip = true;
    const size = new THREE.Vector2(), middle = new THREE.Vector3();
    mesh.onBeforeRender = (renderer, scene, camera) => {
      const rt = renderer.getRenderTarget();
      const height = rt ? rt.height : renderer.getDrawingBufferSize(size).y;
      uniforms.uPixel.value = 2 / (camera.projectionMatrix.elements[5] * height);
      const pixel = uniforms.uPixel.value * camera.position.distanceTo(middle.set(0, 0.30, 0.04).applyMatrix4(shared.uHeadMat.value));
      // Close up the bends of a hair show. Where few hairs are drawn, the machine is slow
      const most = few + (many - few) * share;
      uniforms.uSteps.value = Math.round(Math.min(most, Math.max(few, few * 0.00019 / pixel)));
      geom.setDrawRange(0, 6 * uniforms.uSteps.value);
      if (!rim) return;
      // From afar many of these fine hairs share each pixel: fewer, each covering more, look the same
      const part = Math.min(1, Math.max(0.35, 0.00012 / pixel));
      geom.instanceCount = Math.round(uniforms.uShown.value * part);
      uniforms.uFew.value = 1 / part;
    };
    return mesh;
  };
  const meshes = rim ? [make(true)] : [make(false), make(true)];

  return {
    meshes,
    /** The points of the locks, after the head has changed shape. */
    move(at) {
      for (let c = 0; c < n; c++) {
        for (let j = 0; j < k; j++) {
          const i = (c * k + j) * 3, o = cellOf(c, j) * 4;
          points[o] = at[i]; points[o + 1] = at[i + 1]; points[o + 2] = at[i + 2];
        }
      }
      pointTex.needsUpdate = true;
    },
    /** Part of the hairs to draw, 0 to 1. Fewer hairs are thicker. */
    setShare(part) {
      share = part;
      const hairs = Math.max(Math.min(2, full), Math.round(full * part));
      if (rim || geom.instanceCount === n * hairs) return;
      geom.instanceCount = n * hairs;
      uniforms.uHairs.value = hairs;
      uniforms.uThick.value = (beard ? 0.000095 : 0.000080) * Math.sqrt(full / hairs);
    },
    setDensity(cards, widen) { uniforms.uShown.value = cards; uniforms.uWiden.value = widen; },
    dispose() {
      geom.dispose();
      meshes.forEach((m) => m.material.dispose());
      for (const u of ['uPoints', 'uDirs', 'uVisA', 'uVisB', 'uLocks']) uniforms[u].value.dispose();
    },
  };
}
