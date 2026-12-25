import * as THREE from 'three';

export const HAIR_STYLES = [
  { id: 'bald', label: 'Bald' },
  { id: 'buzz', label: 'Buzz Cut' },
  { id: 'shortTextured', label: 'Short Textured' },
  { id: 'sweptBack', label: 'Swept Back' },
  { id: 'sidePart', label: 'Side Part' },
  { id: 'mediumWavy', label: 'Medium Wavy' },
  { id: 'classicBob', label: 'Classic Bob' },
  { id: 'longLayered', label: 'Long Layered' },
  { id: 'highBun', label: 'High Bun' },
];

export const HAIR_COLORS = [
  { id: 'ravenBlack', label: 'Raven Black', hex: '#181617' },
  { id: 'darkEspresso', label: 'Dark Espresso', hex: '#281d18' },
  { id: 'richChestnut', label: 'Rich Chestnut', hex: '#4a2e1e' },
  { id: 'ashBrown', label: 'Ash Brown', hex: '#5f5246' },
  { id: 'warmAuburn', label: 'Warm Auburn', hex: '#7c3820' },
  { id: 'honeyBlonde', label: 'Honey Blonde', hex: '#b6905c' },
  { id: 'platinum', label: 'Platinum', hex: '#cdc5b4' },
  { id: 'silverSlate', label: 'Silver', hex: '#9ca0a6' },
];

export const BROW_STYLES = [
  { id: 'natural', label: 'Natural' },
  { id: 'arched', label: 'Arched' },
  { id: 'thick', label: 'Thick' },
  { id: 'thin', label: 'Thin' },
];

export const BEARD_STYLES = [
  { id: 'none', label: 'None' },
  { id: 'stubble', label: 'Stubble' },
  { id: 'shortBoxed', label: 'Short Boxed' },
  { id: 'goatee', label: 'Goatee' },
  { id: 'fullBeard', label: 'Full Beard' },
  { id: 'mustache', label: 'Mustache' },
];

// Dense top band of column 0 of hair_strand_atlas.png — used strictly for GLB export UVs
// so gnmModel.js exportGLB() (alphaTest: 0.35) preserves solid visible exported strands.
const EXPORT_UV_U0 = 0.04;
const EXPORT_UV_U1 = 0.20;
const EXPORT_UV_V0 = 0.78;
const EXPORT_UV_V1 = 0.98;

const GUIDE_STEPS = 8;

const BROW_SEGMENTS = 3;
const BROW_VERTS = (BROW_SEGMENTS + 1) * 2;
const BROW_COUNT_PER_SIDE = 260;

const LASH_SEGMENTS = 4;
const LASH_VERTS = (LASH_SEGMENTS + 1) * 2;
const UPPER_LASH_COUNT = 90;
const LOWER_LASH_COUNT = 48;

const BEARD_SEGMENTS = 3;
const BEARD_VERTS = (BEARD_SEGMENTS + 1) * 2;

const HEAD_CENTER = new THREE.Vector3(0, 0.3194, 0.0256);
const HEAD_RX = 0.0838;
const HEAD_RY = 0.0932;
const HEAD_RZ = 0.1019;
const BUN_CENTER = new THREE.Vector3(0, 0.378, -0.064);

// Fallback canonical eyeball spheres (used only if neither anchors.eyeCenters nor live eye meshes exist)
const FALLBACK_EYE_LEFT = new THREE.Vector3(0.03085, 0.30314, 0.1055);
const FALLBACK_EYE_RIGHT = new THREE.Vector3(-0.03085, 0.30314, 0.1055);
const FALLBACK_EYE_RADIUS = 0.0132;
// Live eye_left_inner/eye_right_inner joint-centered radius covering sclera (0.0146) cleanly
const LIVE_EYE_CLAMP_BASE_RADIUS = 0.0142;
const EYE_CLEARANCE_PAD = 0.0020; // Hard 2.0 mm minimum clearance outside eyeball sphere

const _vpSize = new THREE.Vector2();

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function mixNum(a, b, t) {
  return a + (b - a) * t;
}

// Deterministic seeded PRNG for consistent silhouettes across frames & presets
function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Physically-based Marschner dual-lobe + TT transmission camera-facing cylindrical strand shader.
// Renders silky micro-ribbons with screen-space pixel-width clamping (zero shimmer, zero flat cards).
function makeStrandMaterial(opts = {}) {
  const blendPass = opts.blendPass ?? 'cutout'; // 'cutout' | 'soft'
  const isSoft = blendPass === 'soft';
  const alphaTest = opts.alphaTest ?? (isSoft ? 0.01 : 0.28);
  const opacity = opts.opacity ?? (isSoft ? 0.82 : 1.0);
  const rootDarken = opts.rootDarken ?? 0.36;
  const rootFade = opts.rootFade ?? 0.0;
  const tipFadeStart = opts.tipFadeStart ?? 0.72;
  const tipFadeStrength = opts.tipFadeStrength ?? 0.78;
  const sheen = opts.sheen ?? 0.42;
  const trtGain = opts.trtGain ?? 0.46;
  const ttGain = opts.ttGain ?? 0.36;
  const betaR = opts.betaR ?? 0.115;
  const betaTRT = opts.betaTRT ?? 0.23;
  const cuticleShift = opts.cuticleShift ?? -0.06;
  const minPxWidth = opts.minPxWidth ?? 1.05;
  const minCovScale = opts.minCovScale ?? 0.26;
  const diffuseGain = opts.diffuseGain ?? 0.86;
  const ambientGain = opts.ambientGain ?? 0.90;
  const colorJitter = opts.colorJitter ?? 0.24;
  const isBeard = opts.isBeard ?? false;
  const isLash = opts.isLash ?? false;
  const initVP = typeof window !== 'undefined'
    ? Math.max(240, (window.innerHeight || 720) * Math.min(window.devicePixelRatio || 1, 2))
    : 900;

  const mat = new THREE.ShaderMaterial({
    name: opts.name ?? `strand_${blendPass}`,
    side: THREE.DoubleSide,
    transparent: isSoft,
    depthWrite: opts.depthWrite !== undefined ? opts.depthWrite : !isSoft,
    polygonOffset: Boolean(opts.polygonOffset),
    polygonOffsetFactor: opts.polygonOffset ? -1 : 0,
    polygonOffsetUnits: opts.polygonOffset ? -1 : 0,
    uniforms: {
      uColor: { value: new THREE.Color('#281d18') },
      uGray: { value: 0.0 },
      uKeyDir: { value: new THREE.Vector3(0.55, 0.52, 0.65).normalize() },
      uViewportHeight: { value: initVP },
      uMinPxWidth: { value: minPxWidth },
      uMinCovScale: { value: minCovScale },
      uAlphaTest: { value: alphaTest },
      uOpacity: { value: opacity },
      uIsSoft: { value: isSoft ? 1.0 : 0.0 },
      uRootDarken: { value: rootDarken },
      uRootFade: { value: rootFade },
      uTipFadeStart: { value: tipFadeStart },
      uTipFadeStrength: { value: tipFadeStrength },
      uSheen: { value: sheen },
      uTRTGain: { value: trtGain },
      uTTGain: { value: ttGain },
      uBetaR: { value: betaR },
      uBetaTRT: { value: betaTRT },
      uCuticleShift: { value: cuticleShift },
      uDiffuseGain: { value: diffuseGain },
      uAmbientGain: { value: ambientGain },
      uColorJitter: { value: colorJitter },
      uIsBeard: { value: isBeard ? 1.0 : 0.0 },
      uIsLash: { value: isLash ? 1.0 : 0.0 },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aCenter;
      attribute vec3 aTangent;
      attribute float aWidth;
      attribute float aRootToTip;
      attribute float aSideSign;
      attribute float aStrandRand;
      attribute float aTipAO;

      uniform float uViewportHeight;
      uniform float uMinPxWidth;
      uniform float uMinCovScale;

      varying vec3 vWorldPos;
      varying vec3 vMacroNorm;
      varying vec3 vTangentW;
      varying float vAcross;
      varying float vT;
      varying float vStrandRand;
      varying float vTipAO;
      varying float vCovScale;

      void main() {
        vec3 T = aTangent;
        float tLen = length(T);
        T = tLen > 1e-5 ? (T / tLen) : vec3(0.0, -1.0, 0.0);

        vec3 toCam = cameraPosition - aCenter;
        float camDist = max(length(toCam), 1e-4);
        vec3 viewDir = toCam / camDist;

        // Camera-facing ribbon axis orthogonal to strand tangent and view vector
        vec3 rightDir = cross(T, viewDir);
        float rLen = length(rightDir);
        if (rLen < 1e-4) {
          rightDir = cross(T, abs(T.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0));
          rLen = max(length(rightDir), 1e-5);
        }
        rightDir /= rLen;

        // Screen-space minimum pixel-width clamp (energy-conserving coverage anti-aliasing)
        vec4 clipCenter = projectionMatrix * viewMatrix * vec4(aCenter, 1.0);
        float projY = max(abs(projectionMatrix[1][1]), 1e-4);
        float worldPerPx = (2.0 * max(clipCenter.w, 1e-4)) / (projY * max(uViewportHeight, 120.0));
        float minW = worldPerPx * uMinPxWidth;
        float effW = max(aWidth, minW);
        vCovScale = clamp(aWidth / max(effW, 1e-6), uMinCovScale, 1.0);

        vec3 worldPos = aCenter + rightDir * (aSideSign * effW * 0.5);
        vWorldPos = worldPos;

        float nLen = length(normal);
        vMacroNorm = nLen > 1e-5 ? (normal / nLen) : vec3(0.0, 1.0, 0.0);
        vTangentW = T;
        vAcross = aSideSign;
        vT = aRootToTip;
        vStrandRand = aStrandRand;
        vTipAO = aTipAO;

        gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uGray;
      uniform vec3 uKeyDir;
      uniform float uAlphaTest;
      uniform float uOpacity;
      uniform float uIsSoft;
      uniform float uRootDarken;
      uniform float uRootFade;
      uniform float uTipFadeStart;
      uniform float uTipFadeStrength;
      uniform float uSheen;
      uniform float uTRTGain;
      uniform float uTTGain;
      uniform float uBetaR;
      uniform float uBetaTRT;
      uniform float uCuticleShift;
      uniform float uDiffuseGain;
      uniform float uAmbientGain;
      uniform float uColorJitter;
      uniform float uIsBeard;
      uniform float uIsLash;

      varying vec3 vWorldPos;
      varying vec3 vMacroNorm;
      varying vec3 vTangentW;
      varying float vAcross;
      varying float vT;
      varying float vStrandRand;
      varying float vTipAO;
      varying float vCovScale;

      float gauss(float x, float sigma) {
        float s = max(sigma, 0.02);
        float z = x / s;
        return exp(-0.5 * z * z);
      }

      void main() {
        float absA = abs(vAcross);
        // Smooth cylindrical cross-strand edge coverage (zero flat paper borders!)
        float edgeAlpha = 1.0 - smoothstep(0.56, 1.0, absA);
        float tipAlpha = 1.0 - smoothstep(uTipFadeStart, 1.0, vT) * uTipFadeStrength;
        float rootAlpha = uRootFade > 0.001 ? smoothstep(0.0, uRootFade, vT) : 1.0;

        float geomAlpha = edgeAlpha * tipAlpha * rootAlpha;
        if (uIsSoft > 0.5) {
          float softA = clamp(geomAlpha * uOpacity * vCovScale, 0.0, 1.0);
          if (softA < uAlphaTest) discard;
          // Out alpha applied below
        } else {
          if (geomAlpha < uAlphaTest) discard;
        }

        // Per-strand melanin/pheomelanin variation (prevents dark hair from reading as a flat blob!)
        float h1 = fract(vStrandRand * 13.713 + 0.17);
        float h2 = fract(vStrandRand * 29.431 + 0.61);
        float lumJitter = mix(1.0 - uColorJitter * 0.85, 1.0 + uColorJitter * 0.78, h1);
        float warmShift = (h2 - 0.5) * uColorJitter * 0.42;
        vec3 melaninTint = vec3(1.0 + warmShift * 0.90, 1.0 + warmShift * 0.15, 1.0 - warmShift * 0.85);
        float sunTip = 1.0 + smoothstep(0.42, 1.0, vT) * (uIsBeard > 0.5 ? 0.04 : 0.14) * (1.0 - uIsLash);

        // Deep root AO near scalp/skin + inner-volume strand AO
        float rootAO = mix(uRootDarken, 1.0, smoothstep(0.0, 0.52, vT));
        float volAO = mix(0.68, 1.04, clamp(vTipAO, 0.0, 1.0));
        vec3 baseCol = uColor * melaninTint * lumJitter * sunTip * rootAO * volAO;

        // Per-strand salt-and-pepper graying (exact 0 when uGray < 0.01)
        float graySeed = fract(vStrandRand * 19.37 + h2 * 0.23);
        float graySoft = smoothstep(uGray + 0.04, uGray - 0.05, graySeed);
        float grayAmt = uGray < 0.01 ? 0.0 : clamp(mix(graySoft, 1.0, smoothstep(0.72, 1.0, uGray) * 0.85) * smoothstep(0.0, 0.10, uGray), 0.0, 0.96);
        float silverLum = mix(0.36, 0.62, h1) * mix(0.72, 1.04, vT) * volAO;
        vec3 silverCol = vec3(silverLum * 0.98, silverLum * 0.99, silverLum * 1.03);
        vec3 albedo = mix(baseCol, silverCol, grayAmt);

        // Cylindrical fiber normal blended with macro scalp/face normal for seamless head volume
        vec3 T = normalize(vTangentW);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uKeyDir);
        vec3 rimL = normalize(vec3(-L.x * 0.85, 0.45, -0.78));

        vec3 R_axis = cross(T, V);
        float rLen = length(R_axis);
        R_axis = rLen > 1e-4 ? (R_axis / rLen) : vec3(1.0, 0.0, 0.0);
        vec3 N_face = normalize(cross(R_axis, T));
        float zCyl = sqrt(max(0.0, 1.0 - min(vAcross * vAcross, 1.0)));
        vec3 N_cyl = normalize(N_face * zCyl + R_axis * vAcross);
        vec3 N_macro = normalize(vMacroNorm);
        // Cylindrical curvature gives crisp individual strands; macro normal unifies silhouette shading
        vec3 N_lit = normalize(mix(N_macro, N_cyl, 0.36));

        // Marschner longitudinal angles (sin(theta) = dot(T, dir))
        float sinTL = clamp(dot(T, L), -1.0, 1.0);
        float sinTV = clamp(dot(T, V), -1.0, 1.0);
        float sinTH = sinTL + sinTV;

        // Azimuthal plane perpendicular to strand tangent
        vec3 Lp = L - T * sinTL;
        vec3 Vp = V - T * sinTV;
        float lpLen = length(Lp);
        float vpLen = length(Vp);
        float cosPhi = (lpLen > 1e-4 && vpLen > 1e-4) ? clamp(dot(Lp / lpLen, Vp / vpLen), -1.0, 1.0) : 0.0;

        float NdotL = dot(N_macro, L);
        float wrapMacro = clamp((NdotL + 0.55) / 1.55, 0.0, 1.0);
        float cylWrap = clamp((dot(N_cyl, L) + 0.65) / 1.65, 0.0, 1.0);
        float wrap = mix(wrapMacro, wrapMacro * cylWrap + wrapMacro * 0.28, 0.42);
        float hemi = 0.5 + 0.5 * N_lit.y;

        // Subtle shadow gate on side/temple areas and near roots so dark hair/beards never flash grey
        float specRootGate = smoothstep(0.06, 0.38, vT);
        float cylCenterHighlight = mix(0.68, 1.08, zCyl);
        float crownGate = uIsBeard > 0.5 ? 0.58 : (0.38 + 0.62 * smoothstep(-0.22, 0.72, N_macro.y));

        // 1) Primary R cuticle reflection lobe (shifted slightly toward root: alphaR = uCuticleShift)
        float longR = gauss(sinTH - 2.0 * uCuticleShift, uBetaR);
        float azimR = 0.32 + 0.68 * max(0.0, 0.5 + 0.5 * cosPhi);
        float fresR = 0.38 + 0.62 * pow(1.0 - max(0.0, dot(N_cyl, V)), 2.2);
        // Dark hair keeps tighter, slightly warmer R glint; never turns raven black into chalky silver
        float specR = longR * azimR * fresR * uSheen * (0.28 + 0.72 * wrapMacro) * crownGate * specRootGate * cylCenterHighlight;
        vec3 colR = mix(vec3(0.95, 0.92, 0.89), albedo * 1.65 + vec3(0.05), uIsBeard > 0.5 ? 0.48 : 0.30);

        // 2) Secondary TRT internal-reflection lobe (shifted toward tip, deeply melanin-saturated)
        float alphaTRT = -uCuticleShift * 1.5;
        float longTRT = gauss(sinTH - 2.0 * alphaTRT, uBetaTRT);
        float azimTRT = 0.25 + 0.75 * max(0.0, cosPhi);
        float specTRT = longTRT * azimTRT * uTRTGain * (0.24 + 0.76 * wrapMacro) * crownGate * specRootGate;
        vec3 satTint = pow(max(albedo, vec3(0.012)), vec3(0.85));
        vec3 colTRT = clamp(satTint * mix(vec3(1.18, 0.98, 0.86), vec3(1.65, 1.38, 1.12), uIsBeard > 0.5 ? 0.25 : 0.65), vec3(0.0), vec3(1.6));

        // 3) Forward-scattering TT transmission / backlight lobe (warm rim halo!)
        float backAlignKey = pow(clamp(-dot(L, V), 0.0, 1.0), 2.4);
        float backAlignRim = pow(clamp(-dot(rimL, V), 0.0, 1.0), 1.8) * max(0.0, 0.55 - N_macro.z * 0.45);
        float longTT = gauss(sinTH, 0.34);
        float fresRim = pow(1.0 - max(0.0, dot(N_macro, V)), 2.5);
        float lobeTT = (backAlignKey * longTT * 0.85 + backAlignRim * 0.55 + fresRim * 0.28) * uTTGain * (0.35 + 0.65 * vT);
        vec3 colTT = pow(max(albedo, vec3(0.015)), vec3(0.68)) * vec3(1.15, 0.98, 0.84);

        // Ambient + wrapped diffuse calibrated for faithful swatch darkness (especially dark beards!)
        vec3 ambCol = mix(vec3(0.095, 0.090, 0.105), vec3(0.24, 0.23, 0.25), hemi) * uAmbientGain;
        vec3 ambient = albedo * ambCol;
        vec3 diffuse = albedo * wrap * vec3(1.03, 1.00, 0.96) * uDiffuseGain;

        // Slight self-shadowing across cylinder edges adds micro-strand contrast
        float strandEdgeShade = mix(0.76, 1.06, zCyl);
        vec3 color = (ambient + diffuse) * strandEdgeShade;
        color += colR * specR * (uIsBeard > 0.5 ? 0.24 : 0.36);
        color += colTRT * specTRT * (uIsBeard > 0.5 ? 0.22 : 0.34);
        color += colTT * lobeTT * (uIsLash > 0.5 ? 0.08 : (uIsBeard > 0.5 ? 0.14 : 0.24));

        // Subtle soft rolloff matching scene exposure
        color = color / (1.0 + color * 0.18);

        float outAlpha = uIsSoft > 0.5 ? clamp(geomAlpha * uOpacity * vCovScale, 0.0, 1.0) : 1.0;
        gl_FragColor = vec4(color, outAlpha);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });

  // Automatically sync exact drawing buffer height for accurate screen-space min pixel clamping
  mat.onBeforeRender = (renderer) => {
    if (renderer?.getDrawingBufferSize) {
      renderer.getDrawingBufferSize(_vpSize);
      if (_vpSize.y > 0) mat.uniforms.uViewportHeight.value = _vpSize.y;
    }
  };

  return mat;
}

function dedupeSequential(indices) {
  const out = [];
  for (let i = 0; i < indices.length; i++) {
    if (out.length === 0 || out[out.length - 1] !== indices[i]) {
      out.push(indices[i]);
    }
  }
  return out;
}

function buildTriPool(tris, restPos) {
  if (!tris || tris.length === 0) return [];
  const items = [];
  for (let i = 0; i < tris.length; i++) {
    const [a, b, c] = tris[i];
    const ax = restPos[a * 3], ay = restPos[a * 3 + 1], az = restPos[a * 3 + 2];
    const bx = restPos[b * 3], by = restPos[b * 3 + 1], bz = restPos[b * 3 + 2];
    const cx = restPos[c * 3], cy = restPos[c * 3 + 1], cz = restPos[c * 3 + 2];
    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    const area = Math.hypot(nx, ny, nz) * 0.5;
    if (area < 1e-8) continue;
    const inv2A = 1 / (area * 2);
    items.push({
      v: [a, b, c],
      mx: (ax + bx + cx) / 3,
      my: (ay + by + cy) / 3,
      mz: (az + bz + cz) / 3,
      nx: nx * inv2A,
      ny: ny * inv2A,
      nz: nz * inv2A,
      area,
    });
  }
  return items;
}

// Grid-hashed Poisson-disc (blue-noise) area-weighted sampler for uniform coverage with zero holes
function sampleTriPoolPoisson(triPool, targetCount, minDist, seed, filterFn, zoneTag, origPos) {
  const rng = mulberry32(seed);
  const pool = filterFn ? triPool.filter((t) => filterFn(t.mx, t.my, t.mz, t)) : triPool;
  if (pool.length === 0 || targetCount <= 0) return [];
  let totalArea = 0;
  const cdf = new Float32Array(pool.length);
  for (let i = 0; i < pool.length; i++) {
    totalArea += pool[i].area;
    cdf[i] = totalArea;
  }

  const out = [];
  const curMinDist = Math.max(0.0010, minDist || 0.005);
  const passes = [1.0, 0.72, 0.48, 0.26, 0.0];

  for (let pass = 0; pass < passes.length && out.length < targetCount; pass++) {
    const md = curMinDist * passes[pass];
    const mdSq = md * md;
    const cellSize = Math.max(md, 0.0025);
    const grid = new Map();

    const insertPoint = (px, py, pz) => {
      const ix = Math.floor(px / cellSize);
      const iy = Math.floor(py / cellSize);
      const iz = Math.floor(pz / cellSize);
      const k = `${ix},${iy},${iz}`;
      let bucket = grid.get(k);
      if (!bucket) { bucket = []; grid.set(k, bucket); }
      bucket.push(px, py, pz);
    };

    if (md > 0) {
      for (let i = 0; i < out.length; i++) {
        insertPoint(out[i].px, out[i].py, out[i].pz);
      }
    }

    const maxAttempts = pass === passes.length - 1
      ? (targetCount - out.length) * 3
      : Math.max(targetCount * 7, 1000);

    for (let att = 0; att < maxAttempts && out.length < targetCount; att++) {
      const target = rng() * totalArea;
      let lo = 0;
      let hi = pool.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (cdf[mid] < target) lo = mid + 1;
        else hi = mid;
      }
      const t = pool[lo];
      const r1 = Math.sqrt(rng());
      const r2 = rng();
      const b0 = 1 - r1;
      const b1 = r1 * (1 - r2);
      const b2 = r1 * r2;
      let px = t.mx, py = t.my, pz = t.mz;
      if (origPos) {
        const a = t.v[0] * 3, c = t.v[1] * 3, d = t.v[2] * 3;
        px = origPos[a] * b0 + origPos[c] * b1 + origPos[d] * b2;
        py = origPos[a + 1] * b0 + origPos[c + 1] * b1 + origPos[d + 1] * b2;
        pz = origPos[a + 2] * b0 + origPos[c + 2] * b1 + origPos[d + 2] * b2;
      }

      if (md > 0) {
        const ix = Math.floor(px / cellSize);
        const iy = Math.floor(py / cellSize);
        const iz = Math.floor(pz / cellSize);
        let tooClose = false;
        for (let dx = -1; dx <= 1 && !tooClose; dx++) {
          for (let dy = -1; dy <= 1 && !tooClose; dy++) {
            for (let dz = -1; dz <= 1 && !tooClose; dz++) {
              const bucket = grid.get(`${ix + dx},${iy + dy},${iz + dz}`);
              if (!bucket) continue;
              for (let j = 0; j < bucket.length; j += 3) {
                const ex = bucket[j] - px, ey = bucket[j + 1] - py, ez = bucket[j + 2] - pz;
                if (ex * ex + ey * ey + ez * ez < mdSq) {
                  tooClose = true;
                  break;
                }
              }
            }
          }
        }
        if (tooClose) continue;
        insertPoint(px, py, pz);
      }

      out.push({
        v: t.v,
        b: [b0, b1, b2],
        mx: t.mx,
        my: t.my,
        mz: t.mz,
        px,
        py,
        pz,
        rand1: rng(),
        rand2: rng(),
        rand3: rng(),
        rand4: rng(),
        zone: zoneTag,
      });
    }
  }
  return out;
}

// Allocate GPU-friendly camera-facing micro-ribbon BufferGeometry
function createStrandGeometry(numStrands, segments) {
  const vertsPerStrand = (segments + 1) * 2;
  const idxPerStrand = segments * 6;
  const totalVerts = numStrands * vertsPerStrand;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const centers = new Float32Array(totalVerts * 3);
  const tangents = new Float32Array(totalVerts * 3);
  const widths = new Float32Array(totalVerts);
  const uvs = new Float32Array(totalVerts * 2);
  const rootToTip = new Float32Array(totalVerts);
  const sideSigns = new Float32Array(totalVerts);
  const strandRands = new Float32Array(totalVerts);
  const tipAOs = new Float32Array(totalVerts);
  const indices = new Uint32Array(numStrands * idxPerStrand);

  for (let c = 0; c < numStrands; c++) {
    const vBase = c * vertsPerStrand;
    const iBase = c * idxPerStrand;
    for (let s = 0; s < segments; s++) {
      const r0 = vBase + s * 2;
      const r1 = r0 + 2;
      const idx = iBase + s * 6;
      indices[idx] = r0;
      indices[idx + 1] = r0 + 1;
      indices[idx + 2] = r1;
      indices[idx + 3] = r0 + 1;
      indices[idx + 4] = r1 + 1;
      indices[idx + 5] = r1;
    }
    for (let s = 0; s <= segments; s++) {
      const t = s / segments;
      const r = vBase + s * 2;
      rootToTip[r] = t;
      rootToTip[r + 1] = t;
      sideSigns[r] = -1.0;
      sideSigns[r + 1] = 1.0;
      // Map into dense opaque band of hair_strand_atlas.png column 0 for GLB export compatibility
      const vExport = mixNum(EXPORT_UV_V1, EXPORT_UV_V0, t);
      uvs[r * 2] = EXPORT_UV_U0;
      uvs[r * 2 + 1] = vExport;
      uvs[(r + 1) * 2] = EXPORT_UV_U1;
      uvs[(r + 1) * 2 + 1] = vExport;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geom.setAttribute('aCenter', new THREE.BufferAttribute(centers, 3));
  geom.setAttribute('aTangent', new THREE.BufferAttribute(tangents, 3));
  geom.setAttribute('aWidth', new THREE.BufferAttribute(widths, 1));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setAttribute('aRootToTip', new THREE.BufferAttribute(rootToTip, 1));
  geom.setAttribute('aSideSign', new THREE.BufferAttribute(sideSigns, 1));
  geom.setAttribute('aStrandRand', new THREE.BufferAttribute(strandRands, 1));
  geom.setAttribute('aTipAO', new THREE.BufferAttribute(tipAOs, 1));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  return geom;
}

function setStrandMeta(geom, idx, segments, randVal, tipAO) {
  const vpc = (segments + 1) * 2;
  const vBase = idx * vpc;
  const randArr = geom.attributes.aStrandRand.array;
  const aoArr = geom.attributes.aTipAO.array;
  for (let s = 0; s <= segments; s++) {
    const r = vBase + s * 2;
    randArr[r] = randVal;
    randArr[r + 1] = randVal;
    aoArr[r] = tipAO;
    aoArr[r + 1] = tipAO;
  }
}

function evalAnchor(v, b, origPos, origNorm, outP, outN) {
  const a = v[0] * 3, c = v[1] * 3, d = v[2] * 3;
  const b0 = b[0], b1 = b[1], b2 = b[2];
  outP.set(
    origPos[a] * b0 + origPos[c] * b1 + origPos[d] * b2,
    origPos[a + 1] * b0 + origPos[c + 1] * b1 + origPos[d + 1] * b2,
    origPos[a + 2] * b0 + origPos[c + 2] * b1 + origPos[d + 2] * b2
  );
  outN.set(
    origNorm[a] * b0 + origNorm[c] * b1 + origNorm[d] * b2,
    origNorm[a + 1] * b0 + origNorm[c + 1] * b1 + origNorm[d + 1] * b2,
    origNorm[a + 2] * b0 + origNorm[c + 2] * b1 + origNorm[d + 2] * b2
  );
  if (outN.lengthSq() > 1e-10) outN.normalize();
  else outN.set(0, 1, 0);
}

// Smooth head/neck/shoulder envelope normal & collision pushout (in head-local space)
function computeHeadEnvNormal(p, outN, rx = HEAD_RX, ry = HEAD_RY, rz = HEAD_RZ) {
  outN.set(
    p.x / (rx * rx),
    (p.y - HEAD_CENTER.y) / (ry * ry),
    (p.z - HEAD_CENTER.z) / (rz * rz)
  );
  if (outN.lengthSq() > 1e-10) outN.normalize();
  else outN.set(0, 1, 0);
  return outN;
}

function pushOutsideHeadLocal(p, rx = HEAD_RX, ry = HEAD_RY, rz = HEAD_RZ, minPad = 0.0038) {
  const prx = rx + minPad;
  const pry = ry + minPad;
  const prz = rz + minPad;
  const ex = p.x / prx;
  const ey = (p.y - HEAD_CENTER.y) / pry;
  const ez = (p.z - HEAD_CENTER.z) / prz;
  const d = Math.hypot(ex, ey, ez);
  if (d < 1.0 && d > 1e-6) {
    const s = 1.0 / d;
    p.x = ex * s * prx;
    p.y = HEAD_CENTER.y + ey * s * pry;
    p.z = HEAD_CENTER.z + ez * s * prz;
  }
  // Continuous smooth skull-to-neck-to-shoulder capsule starting seamlessly from y < 0.30
  if (p.y < 0.30) {
    const neckT = smoothstep(0.30, 0.23, p.y);
    const shoulderT = smoothstep(0.22, 0.075, p.y);
    const neckRx = 0.056 + shoulderT * 0.072;
    const neckRz = 0.056 + shoulderT * 0.042;
    const nx = p.x / neckRx;
    const nz = (p.z + 0.008) / neckRz;
    const nd = Math.hypot(nx, nz);
    if (nd < 1.0 && nd > 1e-6) {
      const push = (1.0 / nd - 1.0) * neckT;
      p.x += nx * neckRx * push;
      p.z += nz * neckRz * push;
    }
  }
}

// Smooth Catmull-Rom spline evaluator through an array of THREE.Vector3 points
function sampleSplinePolyline(pts, norms, u, outP, outN, outT) {
  const n = pts.length;
  if (n === 0) return;
  if (n === 1) {
    outP.copy(pts[0]);
    outN.copy(norms[0]);
    outT.set(1, 0, 0);
    return;
  }
  const f = clamp(u, 0, 1) * (n - 1);
  const i1 = Math.min(Math.floor(f), n - 2);
  const t = f - i1;
  const i0 = Math.max(0, i1 - 1);
  const i2 = i1 + 1;
  const i3 = Math.min(n - 1, i1 + 2);

  const t2 = t * t;
  const t3 = t2 * t;
  const p0 = pts[i0], p1 = pts[i1], p2 = pts[i2], p3 = pts[i3];

  outP.set(
    0.5 * ((2 * p1.x) + (-p0.x + p2.x) * t + (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2 + (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3),
    0.5 * ((2 * p1.y) + (-p0.y + p2.y) * t + (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2 + (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3),
    0.5 * ((2 * p1.z) + (-p0.z + p2.z) * t + (2 * p0.z - 5 * p1.z + 4 * p2.z - p3.z) * t2 + (-p0.z + 3 * p1.z - 3 * p2.z + p3.z) * t3)
  );
  outT.set(
    0.5 * ((-p0.x + p2.x) + 2 * (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t + 3 * (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t2),
    0.5 * ((-p0.y + p2.y) + 2 * (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t + 3 * (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t2),
    0.5 * ((-p0.z + p2.z) + 2 * (2 * p0.z - 5 * p1.z + 4 * p2.z - p3.z) * t + 3 * (-p0.z + 3 * p1.z - 3 * p2.z + p3.z) * t2)
  );
  if (outT.lengthSq() > 1e-10) outT.normalize();
  else outT.set(1, 0, 0);

  outN.copy(norms[i1]).lerp(norms[i2], t);
  if (outN.lengthSq() > 1e-10) outN.normalize();
  else outN.set(0, 1, 0);
}

// Style presets for hierarchical guide-curve + child-strand scalp hair
const SCALP_STYLE_CONFIG = {
  shortTextured: { guides: 500, whorlGuides: 55, childrenPerGuide: 18, segments: 4, babyHairs: 480, flyawayRate: 0.048, bunStrands: 0, widthMin: 0.00046, widthMax: 0.00090, clumpSpreadRoot: 0.0068, clumpTight: 0.62, frizzAmp: 0.0022 },
  sweptBack:     { guides: 485, whorlGuides: 35, childrenPerGuide: 18, segments: 4, babyHairs: 480, flyawayRate: 0.044, bunStrands: 0, widthMin: 0.00044, widthMax: 0.00086, clumpSpreadRoot: 0.0064, clumpTight: 0.72, frizzAmp: 0.0018 },
  sidePart:      { guides: 485, whorlGuides: 35, childrenPerGuide: 18, segments: 4, babyHairs: 480, flyawayRate: 0.045, bunStrands: 0, widthMin: 0.00044, widthMax: 0.00086, clumpSpreadRoot: 0.0064, clumpTight: 0.70, frizzAmp: 0.0019 },
  mediumWavy:    { guides: 560, whorlGuides: 0,  childrenPerGuide: 19, segments: 5, babyHairs: 440, flyawayRate: 0.048, bunStrands: 0, widthMin: 0.00044, widthMax: 0.00088, clumpSpreadRoot: 0.0066, clumpTight: 0.68, frizzAmp: 0.0028 },
  classicBob:    { guides: 580, whorlGuides: 0,  childrenPerGuide: 19, segments: 5, babyHairs: 440, flyawayRate: 0.046, bunStrands: 0, widthMin: 0.00044, widthMax: 0.00088, clumpSpreadRoot: 0.0064, clumpTight: 0.74, frizzAmp: 0.0022 },
  longLayered:   { guides: 610, whorlGuides: 0,  childrenPerGuide: 19, segments: 5, babyHairs: 440, flyawayRate: 0.050, bunStrands: 0, widthMin: 0.00042, widthMax: 0.00086, clumpSpreadRoot: 0.0066, clumpTight: 0.70, frizzAmp: 0.0032 },
  highBun:       { guides: 460, whorlGuides: 0,  childrenPerGuide: 18, segments: 4, babyHairs: 480, flyawayRate: 0.042, bunStrands: 1200, widthMin: 0.00042, widthMax: 0.00082, clumpSpreadRoot: 0.0062, clumpTight: 0.80, frizzAmp: 0.0016 },
};

// Strand counts per beard style (at density = 1.0)
const BEARD_STYLE_CONFIG = {
  mustache:   { mustache: 1600, chin: 0,    jaw: 0,    softFrac: 0.15 },
  goatee:     { mustache: 850,  chin: 1550, jaw: 0,    softFrac: 0.15 },
  shortBoxed: { mustache: 700,  chin: 850,  jaw: 3450, softFrac: 0.15 },
  fullBeard:  { mustache: 900,  chin: 1250, jaw: 5350, softFrac: 0.15 },
};

function writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, vIdx, pCenter, pSide, hw, fullW, surfNorm, tangent) {
  const p3 = vIdx * 3;
  const cx = pCenter.x, cy = pCenter.y, cz = pCenter.z;
  const sx = pSide.x * hw, sy = pSide.y * hw, sz = pSide.z * hw;
  // Static world-space ribbon width (used by exportGLB())
  posArr[p3] = cx - sx;
  posArr[p3 + 1] = cy - sy;
  posArr[p3 + 2] = cz - sz;
  posArr[p3 + 3] = cx + sx;
  posArr[p3 + 4] = cy + sy;
  posArr[p3 + 5] = cz + sz;
  // Center spine for camera-facing vertex shader expansion
  ctrArr[p3] = cx; ctrArr[p3 + 1] = cy; ctrArr[p3 + 2] = cz;
  ctrArr[p3 + 3] = cx; ctrArr[p3 + 4] = cy; ctrArr[p3 + 5] = cz;
  // Macro surface normal
  normArr[p3] = surfNorm.x; normArr[p3 + 1] = surfNorm.y; normArr[p3 + 2] = surfNorm.z;
  normArr[p3 + 3] = surfNorm.x; normArr[p3 + 4] = surfNorm.y; normArr[p3 + 5] = surfNorm.z;
  // Strand tangent
  tanArr[p3] = tangent.x; tanArr[p3 + 1] = tangent.y; tanArr[p3 + 2] = tangent.z;
  tanArr[p3 + 3] = tangent.x; tanArr[p3 + 4] = tangent.y; tanArr[p3 + 5] = tangent.z;
  // Exact full physical strand width (for screen-space pixel clamp + energy-conserving coverage!)
  widArr[vIdx] = fullW;
  widArr[vIdx + 1] = fullW;
}

export function createHairSystem(argA, argB) {
  // Support both createHairSystem(textures, modelOrAnchors) and createHairSystem(modelOrAnchors, textures)
  const aIsModel = Boolean(argA && (argA.anchors || argA.scalp));
  const anchorsOrModel = aIsModel ? argA : argB;
  const anchors = anchorsOrModel?.anchors ?? anchorsOrModel;

  const group = new THREE.Group();
  group.name = 'hairSystem';

  // Core dense scalp strands: solid depthWrite cutout for rock-solid sorting from every angle
  const hairMat = makeStrandMaterial({
    name: 'hairCardsCore',
    blendPass: 'cutout',
    alphaTest: 0.28,
    rootDarken: 0.30,
    tipFadeStart: 0.78,
    tipFadeStrength: 0.62,
    sheen: 0.48,
    trtGain: 0.50,
    ttGain: 0.42,
    betaR: 0.11,
    betaTRT: 0.22,
    cuticleShift: -0.06,
    minPxWidth: 1.20,
    diffuseGain: 0.84,
    ambientGain: 0.88,
    colorJitter: 0.17,
  });

  // Secondary wispy flyaways & ultra-fine hairline baby hairs (skipped by GLB export)
  const hairMatSoft = makeStrandMaterial({
    name: 'hairCardsSoft',
    blendPass: 'soft',
    alphaTest: 0.015,
    opacity: 0.78,
    rootDarken: 0.34,
    rootFade: 0.08,
    tipFadeStart: 0.62,
    tipFadeStrength: 0.88,
    sheen: 0.56,
    trtGain: 0.58,
    ttGain: 0.56,
    betaR: 0.105,
    betaTRT: 0.22,
    cuticleShift: -0.06,
    minPxWidth: 0.95,
    diffuseGain: 0.86,
    ambientGain: 0.90,
    colorJitter: 0.20,
  });

  // Ultra-fine feathered eyebrow micro-strands
  const browMat = makeStrandMaterial({
    name: 'browStrandsSoft',
    blendPass: 'soft',
    alphaTest: 0.01,
    opacity: 0.86,
    rootDarken: 0.68,
    rootFade: 0.10,
    tipFadeStart: 0.55,
    tipFadeStrength: 0.92,
    sheen: 0.18,
    trtGain: 0.22,
    ttGain: 0.12,
    betaR: 0.14,
    betaTRT: 0.26,
    cuticleShift: -0.05,
    minPxWidth: 0.92,
    minCovScale: 0.56,
    diffuseGain: 0.84,
    ambientGain: 0.84,
    colorJitter: 0.24,
    polygonOffset: true,
  });

  // Delicate curved zero-penetration eyelash micro-strands
  const lashMat = makeStrandMaterial({
    name: 'lashStrandsSoft',
    blendPass: 'soft',
    alphaTest: 0.01,
    opacity: 0.96,
    rootDarken: 0.85,
    rootFade: 0.04,
    tipFadeStart: 0.58,
    tipFadeStrength: 0.86,
    sheen: 0.20,
    trtGain: 0.14,
    ttGain: 0.08,
    betaR: 0.13,
    betaTRT: 0.24,
    cuticleShift: -0.05,
    minPxWidth: 1.00,
    minCovScale: 0.72,
    diffuseGain: 0.72,
    ambientGain: 0.68,
    colorJitter: 0.14,
    isLash: true,
    polygonOffset: true,
  });

  // Dense jaw-hugging beard whiskers — true color match to beardColor (no washed-out specular flash!)
  const beardMat = makeStrandMaterial({
    name: 'beardCardsCore',
    blendPass: 'cutout',
    alphaTest: 0.26,
    rootDarken: 0.44,
    rootFade: 0.08,
    tipFadeStart: 0.74,
    tipFadeStrength: 0.70,
    sheen: 0.18,
    trtGain: 0.22,
    ttGain: 0.18,
    betaR: 0.15,
    betaTRT: 0.28,
    cuticleShift: -0.05,
    minPxWidth: 1.05,
    diffuseGain: 0.88,
    ambientGain: 0.76,
    colorJitter: 0.24,
    isBeard: true,
    polygonOffset: true,
  });

  // Soft cheek-edge feathering & stray beard whiskers (skipped by GLB export)
  const beardMatSoft = makeStrandMaterial({
    name: 'beardCardsSoft',
    blendPass: 'soft',
    alphaTest: 0.015,
    opacity: 0.74,
    rootDarken: 0.46,
    rootFade: 0.14,
    tipFadeStart: 0.58,
    tipFadeStrength: 0.88,
    sheen: 0.20,
    trtGain: 0.24,
    ttGain: 0.22,
    betaR: 0.14,
    betaTRT: 0.28,
    cuticleShift: -0.05,
    minPxWidth: 0.88,
    diffuseGain: 0.88,
    ambientGain: 0.76,
    colorJitter: 0.17,
    isBeard: true,
    polygonOffset: true,
  });

  // Scalp hair state
  let hairMeshCore = null;
  let hairMeshSoft = null;
  let scalpGuides = [];
  let hairCoreStrands = [];
  let hairSoftStrands = [];
  let hairBunStrands = [];
  let hairSegments = 4;
  let currentStyle = null;
  let currentHairDensity = -1;

  // Eyebrows state
  let browMesh = null;
  const browStrokes = [];

  // Eyelashes state
  let lashMesh = null;
  const lashStrokes = [];

  // Beard state
  let beardMeshCore = null;
  let beardMeshSoft = null;
  let beardCoreStrands = [];
  let beardSoftStrands = [];
  let currentBeardKey = '';
  let currentBrowKey = '';

  let scalpTriPool = null;
  const beardTriPools = { full: null, mustache: null, goatee: null };
  let lastDeformVersion = -1;

  // Scratch vectors & matrices (zero per-frame heap allocation)
  const pRoot = new THREE.Vector3();
  const nRoot = new THREE.Vector3();
  const pCur = new THREE.Vector3();
  const pPrev = new THREE.Vector3();
  const pNode = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const arcTan = new THREE.Vector3();
  const side = new THREE.Vector3();
  const sideG = new THREE.Vector3();
  const normG = new THREE.Vector3();
  const surfNorm = new THREE.Vector3();
  const envNorm = new THREE.Vector3();
  const gravityLocal = new THREE.Vector3(0, -1, 0);
  const headMatInv = new THREE.Matrix4();
  const headMatCur = new THREE.Matrix4();
  const headQuat = new THREE.Quaternion();
  const headQuatInv = new THREE.Quaternion();
  const flowDir = new THREE.Vector3();
  const stepDir = new THREE.Vector3();
  const localPos = new THREE.Vector3();
  const rootLocalNorm = new THREE.Vector3();
  const rightVec = new THREE.Vector3(1, 0, 0);
  const fwdVec = new THREE.Vector3(0, 0, 1);
  const upVec = new THREE.Vector3(0, 1, 0);
  const upDir = new THREE.Vector3();
  const downDir = new THREE.Vector3();
  const fwdDir = new THREE.Vector3();
  const rightDir = new THREE.Vector3();
  const tmpA = new THREE.Vector3();
  const tmpB = new THREE.Vector3();
  const tmpC = new THREE.Vector3();
  const tmpBunWorld = new THREE.Vector3();
  const tmpKeyDir = new THREE.Vector3();
  const tmpLashBase = new THREE.Color('#080707');
  const tmpEyeL1 = new THREE.Vector3();
  const tmpEyeR1 = new THREE.Vector3();
  const tmpEyeL2 = new THREE.Vector3();
  const tmpEyeR2 = new THREE.Vector3();

  // Precomputed guide-curve local node buffer (reused every update!)
  const guideStride = (GUIDE_STEPS + 1) * 3;
  let guidePosBuf = new Float32Array(0);
  let guideNormBuf = new Float32Array(0);
  let guideTanBuf = new Float32Array(0);
  let guideSideBuf = new Float32Array(0);

  function ensureScalpPool(origPos) {
    if (!scalpTriPool) {
      scalpTriPool = buildTriPool(anchors?.scalpTris || [], origPos);
    }
  }

  function ensureBeardPools(origPos) {
    if (!beardTriPools.full) {
      beardTriPools.full = buildTriPool(anchors?.beardTris?.full || [], origPos);
      beardTriPools.mustache = buildTriPool(anchors?.beardTris?.mustache || [], origPos);
      beardTriPools.goatee = buildTriPool(anchors?.beardTris?.goatee || [], origPos);
    }
  }

  function clearHairMeshes() {
    if (hairMeshCore) {
      hairMeshCore.geometry.dispose();
      group.remove(hairMeshCore);
      hairMeshCore = null;
    }
    if (hairMeshSoft) {
      hairMeshSoft.geometry.dispose();
      group.remove(hairMeshSoft);
      hairMeshSoft = null;
    }
    scalpGuides = [];
    hairCoreStrands = [];
    hairSoftStrands = [];
    hairBunStrands = [];
  }

  function rebuildHairStrands(style, density, origPos) {
    clearHairMeshes();
    currentStyle = style;
    currentHairDensity = density;

    // Bald and Buzz Cut emit zero 3D hair strands (Buzz Cut rendered 100% by skinShader.js!)
    if (!style || style === 'bald' || style === 'buzz') return;
    const cfg = SCALP_STYLE_CONFIG[style] || SCALP_STYLE_CONFIG.shortTextured;

    ensureScalpPool(origPos);
    const dMul = clamp(density ?? 1.0, 0.35, 1.5);
    hairSegments = cfg.segments;

    const mainGuideTarget = Math.round(cfg.guides * dMul);
    const whorlGuideTarget = Math.round(cfg.whorlGuides * dMul);
    const babyTarget = Math.round(cfg.babyHairs * dMul);
    const bunTarget = Math.round(cfg.bunStrands * dMul);

    // 1) Poisson-disc guide roots across entire scalp (crown, temples, sides, back)
    const scalpFilter = (mx, my, mz) => my > 0.246 && mz < 0.124;
    const mainGuides = sampleTriPoolPoisson(scalpTriPool, mainGuideTarget, 0.0115, 1103, scalpFilter, 'main', origPos);

    // Explicit crown whorl seal guides (eliminates star-shaped bare scalp gap on shortTextured!)
    const whorlFilter = (mx, my, mz) => my > 0.355 && Math.abs(mx) < 0.062 && mz > -0.064 && mz < 0.060;
    const whorlGuides = whorlGuideTarget > 0
      ? sampleTriPoolPoisson(scalpTriPool, whorlGuideTarget, 0.0085, 2207, whorlFilter, 'whorl', origPos)
      : [];

    scalpGuides = [...mainGuides, ...whorlGuides];

    // Allocate reusable guide trajectory buffers
    const totalGuides = scalpGuides.length;
    if (guidePosBuf.length < totalGuides * guideStride) {
      guidePosBuf = new Float32Array(totalGuides * guideStride);
      guideNormBuf = new Float32Array(totalGuides * guideStride);
      guideTanBuf = new Float32Array(totalGuides * guideStride);
      guideSideBuf = new Float32Array(totalGuides * guideStride);
    }

    // 2) Hierarchical child strands interpolated around guides with clumping + flyaways
    const rng = mulberry32(5519 + style.length * 97);
    const cpgBase = Math.max(8, Math.round(cfg.childrenPerGuide * mixNum(0.85, 1.15, clamp((dMul - 0.5) / 1.0, 0, 1))));

    for (let gi = 0; gi < totalGuides; gi++) {
      const g = scalpGuides[gi];
      const count = g.zone === 'whorl' ? Math.max(8, cpgBase - 3) : cpgBase;
      const guideClumpPhase = rng() * Math.PI * 2;
      for (let k = 0; k < count; k++) {
        const angle = rng() * Math.PI * 2;
        const rad = Math.sqrt(rng()); // uniform disc distribution around guide
        const isFlyaway = rng() < cfg.flyawayRate;
        const width = isFlyaway
          ? mixNum(0.00028, 0.00048, rng())
          : mixNum(cfg.widthMin, cfg.widthMax, Math.pow(rng(), 0.78));
        const lenScale = isFlyaway
          ? mixNum(0.84, 1.16, rng())
          : mixNum(0.82, 1.10, rng());
        const clumpTight = isFlyaway
          ? clamp(cfg.clumpTight * 0.25 + (rng() - 0.5) * 0.16, 0.05, 0.45)
          : clamp(cfg.clumpTight + (rng() - 0.5) * 0.28, 0.28, 0.94);
        const strandRand = rng();
        // Inner disc fibers sit slightly deeper with darker AO; outer strands catch light cleanly
        const tipAO = isFlyaway ? 1.0 : mixNum(0.66, 1.02, Math.min(1, rad * 0.85 + rng() * 0.35));

        const rec = {
          kind: 'child',
          gi,
          ox: Math.cos(angle) * rad * cfg.clumpSpreadRoot,
          oz: Math.sin(angle) * rad * cfg.clumpSpreadRoot,
          lenScale,
          width,
          clumpTight,
          frizzAmp: isFlyaway ? cfg.frizzAmp * 2.1 : cfg.frizzAmp * (0.55 + rng() * 0.95),
          frizzPhase: rng() * Math.PI * 2,
          wavePhase: guideClumpPhase + (rng() - 0.5) * (isFlyaway ? 2.4 : 0.85),
          twist: (rng() - 0.5) * (isFlyaway ? 0.006 : 0.0028),
          liftExtra: isFlyaway ? mixNum(0.0025, 0.0075, rng()) : mixNum(-0.0006, 0.0018, rng()),
          rand: strandRand,
          tipAO,
        };
        if (isFlyaway) hairSoftStrands.push(rec);
        else hairCoreStrands.push(rec);
      }
    }

    // 3) Dedicated ultra-fine hairline baby hairs (0.25–0.45 mm) blending softly out of forehead/temples
    const hlFilter = (mx, my, mz) => {
      const ax = Math.abs(mx);
      const hlFront = 0.354 - 0.022 * smoothstep(0.018, 0.066, ax);
      const isFrontBand = mz > 0.046 && my >= hlFront - 0.014 && my <= hlFront + 0.022;
      const isTempleBand = mz > 0.002 && mz <= 0.068 && ax > 0.050 && my >= 0.282 && my <= 0.338;
      return isFrontBand || isTempleBand;
    };
    const hlSampled = babyTarget > 0
      ? sampleTriPoolPoisson(scalpTriPool, babyTarget, 0.0028, 3313, hlFilter, 'hairline', origPos)
      : [];

    for (let i = 0; i < hlSampled.length; i++) {
      const s = hlSampled[i];
      hairSoftStrands.push({
        kind: 'baby',
        v: s.v,
        b: s.b,
        length: 0.013 + s.rand3 * 0.022,
        width: mixNum(0.00025, 0.00045, s.rand4),
        jitterX: (s.rand1 - 0.5) * 0.005,
        jitterY: (s.rand2 - 0.5) * 0.0035,
        sway: (s.rand1 - 0.5) * 0.45,
        rand: s.rand2 * 0.8 + s.rand4 * 0.2,
        tipAO: mixNum(0.82, 1.0, s.rand3),
      });
    }

    // 4) Sculpted highBun knot strands (wrapped cleanly around BUN_CENTER via applyQuaternion!)
    if (bunTarget > 0) {
      const brng = mulberry32(7789);
      for (let i = 0; i < bunTarget; i++) {
        const r1 = brng(), r2 = brng(), r3 = brng(), r4 = brng();
        const isSoftBun = r4 > 0.90;
        const rec = {
          kind: 'bun',
          idx: i,
          total: bunTarget,
          r1,
          r2,
          r3,
          r4,
          width: isSoftBun ? mixNum(0.00030, 0.00048, r2) : mixNum(0.00046, 0.00084, r2),
          rand: r1,
          tipAO: mixNum(0.62, 1.02, r3),
        };
        if (isSoftBun) hairSoftStrands.push(rec);
        else hairCoreStrands.push(rec);
        hairBunStrands.push(rec);
      }
    }

    // Build GPU geometries (1 draw call core + 1 draw call soft wisps/baby hairs)
    const coreGeom = createStrandGeometry(hairCoreStrands.length, hairSegments);
    for (let i = 0; i < hairCoreStrands.length; i++) {
      setStrandMeta(coreGeom, i, hairSegments, hairCoreStrands[i].rand, hairCoreStrands[i].tipAO);
    }
    hairMeshCore = new THREE.Mesh(coreGeom, hairMat);
    hairMeshCore.name = 'hairCardsCore';
    hairMeshCore.castShadow = false;
    hairMeshCore.receiveShadow = true;
    hairMeshCore.renderOrder = 2;
    group.add(hairMeshCore);

    if (hairSoftStrands.length > 0) {
      const softGeom = createStrandGeometry(hairSoftStrands.length, hairSegments);
      for (let i = 0; i < hairSoftStrands.length; i++) {
        setStrandMeta(softGeom, i, hairSegments, hairSoftStrands[i].rand, hairSoftStrands[i].tipAO);
      }
      hairMeshSoft = new THREE.Mesh(softGeom, hairMatSoft);
      hairMeshSoft.name = 'hairCardsSoft';
      hairMeshSoft.castShadow = false;
      hairMeshSoft.receiveShadow = false;
      hairMeshSoft.renderOrder = 4;
      hairMeshSoft.userData.exportSkip = true;
      group.add(hairMeshSoft);
    }
  }

  function integrateGuideCurves(origPos, origNorm, style) {
    const numGuides = scalpGuides.length;
    for (let gi = 0; gi < numGuides; gi++) {
      const g = scalpGuides[gi];
      evalAnchor(g.v, g.b, origPos, origNorm, pRoot, nRoot);

      localPos.copy(pRoot).applyMatrix4(headMatInv);
      const lx = localPos.x;
      const ly = localPos.y;
      const lz = localPos.z;
      const absX = Math.abs(lx);
      const isTop = smoothstep(0.328, 0.392, ly);
      const isFront = smoothstep(0.015, 0.095, lz);
      const isBack = smoothstep(0.02, -0.055, lz);
      const isSide = smoothstep(0.032, 0.072, absX) * (1 - isTop * 0.65);

      let length = 0.08;
      let rootOffset = 0.0014;
      let gravWeight = 0.45;
      let hugStrength = 0.78;
      let minPad = 0.0032;
      let waveAmp = 0.0;
      let waveFreq = 1.0;
      let curlIn = 0.0;
      let loft = 0.004;
      const spreadX = g.rand1 - 0.5;
      const spreadY = g.rand2 - 0.5;
      let partX = null;
      let partSideSign = 1;
      // Close nape split on back of head so parted long/bob/wavy styles drape smoothly down the nape
      const backNoPart = smoothstep(0.005, -0.045, lz);
      const partWeight = 1.0 - backNoPart * 0.94;

      if (style === 'shortTextured') {
        const whorlBack = smoothstep(-0.028, -0.062, lz);
        const isFringe = smoothstep(0.055, 0.095, lz) * smoothstep(0.325, 0.348, ly);
        length = (mixNum(0.040, 0.060, isTop) + g.rand3 * 0.014 - isSide * 0.005 - whorlBack * 0.004) * (1.0 - isFringe * 0.34);
        rootOffset = 0.0018;
        gravWeight = 0.28 + isSide * 0.36 + whorlBack * 0.40 - isFringe * 0.12;
        hugStrength = 0.82;
        minPad = 0.0034;
        loft = mixNum(0.002, 0.0065, isTop) + g.rand2 * 0.0022;
        // Coherent forward-and-down crown sweep (zero star-shaped whorl gap, fringe stays above brows!)
        flowDir.set(
          lx * 0.65 + isTop * 0.28 + spreadX * 0.20,
          isTop * 0.08 + isFringe * 0.12 - whorlBack * 0.72 - isSide * 0.64 + spreadY * 0.08,
          isTop * 0.62 + isFront * 0.22 - whorlBack * 0.78
        );
      } else if (style === 'sweptBack') {
        length = mixNum(0.058, 0.098, isTop) + g.rand3 * 0.020 - isSide * 0.010;
        rootOffset = 0.0020;
        gravWeight = 0.22 + isBack * 0.38;
        hugStrength = 0.86;
        minPad = 0.0036;
        loft = mixNum(0.003, 0.0085, isTop);
        flowDir.set(
          lx * 0.88 + spreadX * 0.14,
          isTop * 0.16 + isFront * 0.14 - isBack * 0.64,
          -0.96 - isFront * 0.18
        );
      } else if (style === 'sidePart') {
        partX = 0.028;
        partSideSign = lx >= partX ? 1 : -1;
        length = mixNum(0.054, 0.094, isTop) + g.rand3 * 0.020 - isSide * 0.010;
        rootOffset = 0.0020;
        gravWeight = 0.24 + isSide * 0.32;
        hugStrength = 0.86;
        minPad = 0.0036;
        loft = mixNum(0.003, 0.009, isTop) * (1 - Math.exp(-Math.pow((lx - partX) * 28, 2)) * 0.45);
        flowDir.set(
          partSideSign * partWeight * (0.64 + isTop * 0.52) + spreadX * 0.14,
          isFront * 0.10 - isBack * 0.62 - isSide * 0.42,
          isFront * (partSideSign < 0 ? 0.24 : -0.18) - 0.62 - isBack * 0.38
        );
      } else if (style === 'mediumWavy') {
        partX = -0.004;
        partSideSign = lx >= partX ? 1 : -1;
        length = mixNum(0.148, 0.218, smoothstep(0.275, 0.40, ly)) + g.rand3 * 0.036;
        rootOffset = 0.0022;
        gravWeight = 0.82;
        hugStrength = 0.88;
        minPad = 0.0040;
        loft = mixNum(0.003, 0.009, isTop);
        waveAmp = 0.010 + g.rand2 * 0.006;
        waveFreq = 1.65 + g.rand1 * 0.55;
        flowDir.set(
          partSideSign * partWeight * (0.58 + isFront * 0.44),
          -0.46 - isBack * 0.54,
          -0.30 - isBack * 0.16
        );
      } else if (style === 'classicBob') {
        partX = 0.0;
        partSideSign = lx >= partX ? 1 : -1;
        length = mixNum(0.118, 0.172, smoothstep(0.27, 0.40, ly)) + g.rand3 * 0.034 - isFront * 0.014;
        rootOffset = 0.0022;
        gravWeight = 0.86;
        hugStrength = 0.88;
        minPad = 0.0040;
        loft = mixNum(0.003, 0.009, isTop);
        curlIn = 0.019;
        const partPush = isFront * (1.15 - Math.min(absX * 6.5, 0.35));
        flowDir.set(
          partSideSign * partWeight * (0.64 + partPush),
          -0.60 - isBack * 0.42,
          -0.32 - isBack * 0.14
        );
      } else if (style === 'longLayered') {
        partX = 0.003;
        partSideSign = lx >= partX ? 1 : -1;
        length = mixNum(0.228, 0.332, smoothstep(0.27, 0.40, ly)) + g.rand3 * 0.052;
        rootOffset = 0.0022;
        gravWeight = 0.88;
        hugStrength = 0.88;
        minPad = 0.0040;
        loft = mixNum(0.003, 0.009, isTop);
        waveAmp = 0.009 + g.rand2 * 0.006;
        waveFreq = 1.50 + g.rand1 * 0.50;
        flowDir.set(
          partSideSign * partWeight * (0.52 + isFront * 0.38),
          -0.56 - isBack * 0.46,
          -0.30 - isBack * 0.14
        );
      } else if (style === 'highBun') {
        tmpA.copy(BUN_CENTER).sub(localPos);
        length = clamp(tmpA.length() * 1.04, 0.035, 0.18);
        rootOffset = 0.0018;
        gravWeight = 0.0;
        hugStrength = 0.94;
        minPad = 0.0034;
        loft = 0.002;
        flowDir.copy(tmpA);
      }

      if (flowDir.lengthSq() < 1e-6) flowDir.set(0, -1, -0.3);
      flowDir.normalize();

      rootLocalNorm.copy(nRoot).applyQuaternion(headQuatInv).normalize();
      pCur.copy(localPos).addScaledVector(rootLocalNorm, rootOffset);

      if (style === 'shortTextured' && ly > 0.365) {
        pCur.addScaledVector(flowDir, -0.006);
      }

      // Interleave left/right root rows snugly across the part line (eliminates bald V-part!)
      if (partX !== null) {
        const distToPart = Math.abs(lx - partX);
        if (distToPart < 0.026) {
          pCur.x -= partSideSign * (0.0045 + g.rand2 * 0.0045) * (1.0 - distToPart / 0.026);
        }
      }

      // Auto-expand collision pad if identity sliders inflate the skull beyond canonical
      const rootD = Math.hypot(
        localPos.x / HEAD_RX,
        (localPos.y - HEAD_CENTER.y) / HEAD_RY,
        (localPos.z - HEAD_CENTER.z) / HEAD_RZ
      );
      const effMinPad = minPad + Math.max(0, rootD - 1.0) * 0.095;

      const faceClear = smoothstep(0.048, 0.115, lz) * smoothstep(0.335, 0.268, ly) * smoothstep(0.060, 0.015, absX);
      if (style !== 'shortTextured' && style !== 'highBun' && faceClear > 0.05) {
        pCur.x += (lx >= 0 ? 1 : -1) * faceClear * 0.020;
      }

      const stepLen = length / GUIDE_STEPS;
      sideG.crossVectors(flowDir, rootLocalNorm);
      if (sideG.lengthSq() < 1e-6) sideG.set(1, 0, 0);
      sideG.normalize();

      const gBase = gi * guideStride;

      for (let s = 0; s <= GUIDE_STEPS; s++) {
        const t = s / GUIDE_STEPS;
        if (s > 0) {
          pPrev.copy(pCur);
          if (style === 'highBun') {
            stepDir.copy(BUN_CENTER).sub(pCur);
            if (stepDir.lengthSq() > 1e-6) stepDir.normalize();
            else stepDir.copy(flowDir);
          } else {
            stepDir.copy(flowDir);
            if (gravWeight > 0) {
              stepDir.lerp(gravityLocal, gravWeight * smoothstep(0.02, 0.58, t)).normalize();
            }
            const rootArch = Math.sin(t * Math.PI) * (1 - t) * loft;
            stepDir.addScaledVector(rootLocalNorm, (rootArch / Math.max(length, 0.015)) * 0.55).normalize();
          }

          const hugFade = style === 'highBun' ? 1.0 : smoothstep(0.265, 0.315, pCur.y);
          if (hugFade > 0.01) {
            computeHeadEnvNormal(pCur, envNorm);
            const outComp = stepDir.dot(envNorm);
            if (outComp > 0) {
              stepDir.addScaledVector(envNorm, -outComp * hugStrength * hugFade);
              if (stepDir.lengthSq() > 1e-6) stepDir.normalize();
            }
          }

          pCur.addScaledVector(stepDir, stepLen);

          // 3D coherent wave/curl oscillation for mediumWavy / longLayered
          if (waveAmp > 0) {
            const wEnv = smoothstep(0.18, 0.88, t);
            const phase = t * Math.PI * 2 * waveFreq + g.rand3 * Math.PI * 2;
            pCur.addScaledVector(sideG, Math.sin(phase) * waveAmp * wEnv * (2.0 / GUIDE_STEPS));
            pCur.addScaledVector(rootLocalNorm, Math.cos(phase * 0.9) * waveAmp * 0.38 * wEnv * (2.0 / GUIDE_STEPS));
          }

          // Gentle inward tip tuck for classicBob below jaw
          if (curlIn > 0 && t > 0.55) {
            const ct = smoothstep(0.55, 1.0, t);
            tmpB.set(-pCur.x, 0, 0.01 - pCur.z);
            if (tmpB.lengthSq() > 1e-6) {
              tmpB.normalize();
              pCur.addScaledVector(tmpB, curlIn * ct * (1.4 / GUIDE_STEPS));
            }
          }

          // Keep front of face unobstructed along classicBob / mediumWavy / longLayered drape
          if (style === 'classicBob' || style === 'mediumWavy' || style === 'longLayered') {
            const fc = smoothstep(0.052, 0.114, pCur.z) * smoothstep(0.344, 0.255, pCur.y) * smoothstep(0.064, 0.012, Math.abs(pCur.x));
            if (fc > 0.01) {
              pCur.x += (pCur.x >= 0 ? 1 : -1) * fc * 0.018;
              pCur.z -= fc * 0.008;
            }
          }

          // Continuous skull-to-neck-to-shoulder capsule collision
          pushOutsideHeadLocal(pCur, HEAD_RX, HEAD_RY, HEAD_RZ, effMinPad);

          tangent.subVectors(pCur, pPrev);
          if (tangent.lengthSq() > 1e-8) tangent.normalize();
          else tangent.copy(stepDir);
        } else {
          tangent.copy(flowDir);
        }

        normG.copy(pCur).sub(HEAD_CENTER);
        if (normG.lengthSq() < 1e-6) normG.copy(rootLocalNorm);
        else normG.normalize();
        normG.lerp(rootLocalNorm, 0.38 * (1 - t)).normalize();

        sideG.crossVectors(tangent, normG);
        if (sideG.lengthSq() < 1e-6) sideG.set(1, 0, 0);
        else sideG.normalize();
        normG.crossVectors(sideG, tangent).normalize();

        const o = gBase + s * 3;
        guidePosBuf[o] = pCur.x; guidePosBuf[o + 1] = pCur.y; guidePosBuf[o + 2] = pCur.z;
        guideNormBuf[o] = normG.x; guideNormBuf[o + 1] = normG.y; guideNormBuf[o + 2] = normG.z;
        guideTanBuf[o] = tangent.x; guideTanBuf[o + 1] = tangent.y; guideTanBuf[o + 2] = tangent.z;
        guideSideBuf[o] = sideG.x; guideSideBuf[o + 1] = sideG.y; guideSideBuf[o + 2] = sideG.z;
      }
    }
  }

  function fillHairMeshBuffer(mesh, strands, origPos, origNorm, style) {
    if (!mesh || strands.length === 0) return;
    const geom = mesh.geometry;
    const posArr = geom.attributes.position.array;
    const ctrArr = geom.attributes.aCenter.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;
    const widArr = geom.attributes.aWidth.array;
    const segs = hairSegments;
    const vpc = (segs + 1) * 2;
    const isShort = style === 'shortTextured' || style === 'sweptBack' || style === 'sidePart';
    const isWavy = style === 'mediumWavy' || style === 'longLayered';

    for (let c = 0; c < strands.length; c++) {
      const st = strands[c];
      const vBase = c * vpc;

      if (st.kind === 'bun') {
        // Sculpted compact highBun knot rotated via headQuat.applyQuaternion (preserves meter scale!)
        const angle = (st.idx / Math.max(1, st.total)) * Math.PI * 2 + st.r1 * 0.65;
        const elev = (st.r2 - 0.5) * 1.30;
        const bunRad = 0.020 + st.r3 * 0.009;
        const wrapDir = st.r4 > 0.35 ? 1 : -1;
        const baseW = st.width;

        for (let s = 0; s <= segs; s++) {
          const t = s / segs;
          const a = angle + wrapDir * t * 2.45;
          const arch = 0.80 + 0.28 * Math.sin(t * Math.PI);
          const r = bunRad * arch;
          localPos.set(
            Math.cos(a) * r,
            Math.sin(elev + t * 0.6) * bunRad * 0.78,
            Math.sin(a) * r * 0.88
          );
          tmpA.copy(localPos).applyQuaternion(headQuat);
          pCur.copy(tmpBunWorld).add(tmpA);

          tangent.set(-Math.sin(a) * wrapDir, 0.22 * (st.r2 - 0.5), Math.cos(a) * wrapDir * 0.88)
            .normalize()
            .applyQuaternion(headQuat);
          surfNorm.copy(localPos);
          if (surfNorm.lengthSq() < 1e-8) surfNorm.set(0, 1, 0);
          else surfNorm.normalize();
          surfNorm.applyQuaternion(headQuat);

          side.crossVectors(tangent, surfNorm);
          if (side.lengthSq() < 1e-8) side.set(1, 0, 0);
          else side.normalize();

          const fullW = baseW * mixNum(0.82, 1.0, Math.sin(Math.pow(t, 0.6) * Math.PI * 0.90 + 0.14)) * (1.0 - smoothstep(0.65, 1.0, t) * 0.55);
          writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, vBase + s * 2, pCur, side, fullW * 0.5, fullW, surfNorm, tangent);
        }
        continue;
      }

      if (st.kind === 'baby') {
        // Ultra-fine tapered hairline baby hair blending smoothly out of forehead/temple skin
        evalAnchor(st.v, st.b, origPos, origNorm, pRoot, nRoot);
        localPos.copy(pRoot).applyMatrix4(headMatInv);
        rootLocalNorm.copy(nRoot).applyQuaternion(headQuatInv).normalize();
        const sideSign = localPos.x >= 0 ? 1 : -1;

        if (style === 'highBun') {
          flowDir.copy(BUN_CENTER).sub(localPos);
        } else if (style === 'sweptBack') {
          flowDir.set(localPos.x * 0.9 + st.sway * 0.3, 0.12, -0.96);
        } else if (style === 'shortTextured') {
          flowDir.set(localPos.x * 0.45 + st.sway * 0.45, -0.58, 0.65);
        } else {
          flowDir.set(sideSign * 0.68 + st.sway * 0.35, -0.68, -0.18);
        }
        if (flowDir.lengthSq() < 1e-6) flowDir.set(0, -1, 0);
        flowDir.normalize();

        pCur.copy(localPos).addScaledVector(rootLocalNorm, 0.0009);
        pCur.x += st.jitterX;
        pCur.y += st.jitterY;
        const stepLen = st.length / segs;

        for (let s = 0; s <= segs; s++) {
          const t = s / segs;
          if (s > 0) {
            pPrev.copy(pCur);
            stepDir.copy(flowDir);
            computeHeadEnvNormal(pCur, envNorm);
            const oc = stepDir.dot(envNorm);
            if (oc > 0) stepDir.addScaledVector(envNorm, -oc * 0.90);
            if (stepDir.lengthSq() > 1e-6) stepDir.normalize();
            pCur.addScaledVector(stepDir, stepLen);
            pushOutsideHeadLocal(pCur, HEAD_RX, HEAD_RY, HEAD_RZ, 0.0018);
            tangent.subVectors(pCur, pPrev);
            if (tangent.lengthSq() > 1e-8) tangent.normalize();
            else tangent.copy(stepDir);
          } else {
            tangent.copy(flowDir);
          }
          side.crossVectors(tangent, rootLocalNorm);
          if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
          else side.normalize();

          tmpA.copy(pCur).applyMatrix4(headMatCur);
          tmpB.copy(side).applyQuaternion(headQuat).normalize();
          tmpC.copy(tangent).applyQuaternion(headQuat).normalize();
          surfNorm.copy(rootLocalNorm).applyQuaternion(headQuat).normalize();

          const fullW = st.width * mixNum(0.85, 0.16, Math.pow(t, 0.85));
          writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, vBase + s * 2, tmpA, tmpB, fullW * 0.5, fullW, surfNorm, tmpC);
        }
        continue;
      }

      // Hierarchical child strand interpolated smoothly along its parent guide curve
      const gBase = st.gi * guideStride;
      const effLenScale = st.lenScale;

      for (let s = 0; s <= segs; s++) {
        const t = s / segs;
        const gu = clamp(t * effLenScale, 0, 1) * GUIDE_STEPS;
        const i0 = Math.min(Math.floor(gu), GUIDE_STEPS - 1);
        const f = gu - i0;
        const o0 = gBase + i0 * 3;
        const o1 = o0 + 3;

        // Interpolate guide spine position, normal, tangent, and side axis in head-local space
        pNode.set(
          mixNum(guidePosBuf[o0], guidePosBuf[o1], f),
          mixNum(guidePosBuf[o0 + 1], guidePosBuf[o1 + 1], f),
          mixNum(guidePosBuf[o0 + 2], guidePosBuf[o1 + 2], f)
        );
        normG.set(
          mixNum(guideNormBuf[o0], guideNormBuf[o1], f),
          mixNum(guideNormBuf[o0 + 1], guideNormBuf[o1 + 1], f),
          mixNum(guideNormBuf[o0 + 2], guideNormBuf[o1 + 2], f)
        ).normalize();
        tangent.set(
          mixNum(guideTanBuf[o0], guideTanBuf[o1], f),
          mixNum(guideTanBuf[o0 + 1], guideTanBuf[o1 + 1], f),
          mixNum(guideTanBuf[o0 + 2], guideTanBuf[o1 + 2], f)
        ).normalize();
        sideG.set(
          mixNum(guideSideBuf[o0], guideSideBuf[o1], f),
          mixNum(guideSideBuf[o0 + 1], guideSideBuf[o1 + 1], f),
          mixNum(guideSideBuf[o0 + 2], guideSideBuf[o1 + 2], f)
        ).normalize();

        // Hierarchical clumping: full root spread seals scalp -> tightens into lock -> flares slightly at tip
        const pull = st.clumpTight * smoothstep(0.0, 0.48, t) * (1.0 - smoothstep(0.72, 1.0, t) * 0.34);
        const spreadMul = 1.0 - pull * 0.72;
        const twistAngle = t * st.twist * 42.0;
        const cosTw = Math.cos(twistAngle), sinTw = Math.sin(twistAngle);
        const rx = st.ox * cosTw - st.oz * sinTw;
        const rz = st.ox * sinTw + st.oz * cosTw;

        pNode.addScaledVector(sideG, rx * spreadMul);
        pNode.addScaledVector(normG, rz * spreadMul * 0.55 + st.liftExtra * smoothstep(0.0, 0.5, t));

        // Coherent frizz + micro-wave break-up
        const frizzEnv = smoothstep(0.12, 0.85, t);
        const fPhase = st.frizzPhase + t * (isWavy ? 9.5 : 6.2);
        const microWave = isWavy ? Math.sin(t * 7.8 + st.wavePhase) * 0.0028 * frizzEnv : 0.0;
        pNode.addScaledVector(sideG, Math.sin(fPhase) * st.frizzAmp * frizzEnv + microWave);
        pNode.addScaledVector(normG, Math.cos(fPhase * 1.13) * st.frizzAmp * 0.48 * frizzEnv);

        // Keep child strand strictly outside continuous skull-to-neck capsule
        if (s > 0 || !isShort) {
          pushOutsideHeadLocal(pNode, HEAD_RX, HEAD_RY, HEAD_RZ, 0.0018);
        }

        // Transform center/tangent/normal/side to world space
        tmpA.copy(pNode).applyMatrix4(headMatCur);
        tmpB.copy(sideG).applyQuaternion(headQuat).normalize();
        tmpC.copy(tangent).applyQuaternion(headQuat).normalize();
        surfNorm.copy(normG).applyQuaternion(headQuat).normalize();

        // Taper smoothly toward tip (real hair fibers never end in square cards!)
        const fullW = st.width * mixNum(1.0, 0.30, smoothstep(0.32, 1.0, t));
        writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, vBase + s * 2, tmpA, tmpB, fullW * 0.5, fullW, surfNorm, tmpC);
      }
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.aCenter.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.attributes.aWidth.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  function updateHairGeometry(origPos, origNorm, style, headMatrix) {
    if (!hairMeshCore || scalpGuides.length === 0) return;
    headMatCur.copy(headMatrix);
    headMatInv.copy(headMatrix).invert();
    headQuat.setFromRotationMatrix(headMatCur);
    headQuatInv.copy(headQuat).invert();

    gravityLocal.set(0, -1, 0).applyQuaternion(headQuatInv);
    tmpBunWorld.copy(BUN_CENTER).applyMatrix4(headMatCur);

    integrateGuideCurves(origPos, origNorm, style);
    fillHairMeshBuffer(hairMeshCore, hairCoreStrands, origPos, origNorm, style);
    if (hairMeshSoft) {
      fillHairMeshBuffer(hairMeshSoft, hairSoftStrands, origPos, origNorm, style);
    }
  }

  // ---------------------------------------------------------------------------
  // SOTA Strand Eyebrows (~520 tapered camera-facing strands, natural ridge spine!)
  // ---------------------------------------------------------------------------
  const browVertsL = dedupeSequential(anchors?.brows?.left || []);
  const browVertsR = dedupeSequential(anchors?.brows?.right || []);
  const browPtsL = browVertsL.map(() => new THREE.Vector3());
  const browNormsL = browVertsL.map(() => new THREE.Vector3());
  const browPtsR = browVertsR.map(() => new THREE.Vector3());
  const browNormsR = browVertsR.map(() => new THREE.Vector3());

  function initBrows() {
    if (browVertsL.length < 2 && browVertsR.length < 2) return;
    const rng = mulberry32(4242);
    for (const [sideIdx, len] of [[0, browVertsL.length], [1, browVertsR.length]]) {
      if (len < 2) continue;
      for (let i = 0; i < BROW_COUNT_PER_SIDE; i++) {
        // Sparser inner head, dense overlapping mid-body, gracefully tapering outer tail
        const r = rng();
        const u = clamp(Math.pow((i + r * 0.85) / BROW_COUNT_PER_SIDE, 1.05), 0.0, 0.99);
        const vRaw = (rng() + rng()) - 1.0; // softly peaked triangular distribution around spine
        const vJitter = clamp(vRaw * 1.15, -1.0, 1.0);
        const rLen = 0.78 + rng() * 0.46;
        const width = mixNum(0.00018, 0.00032, rng()); // 0.18 - 0.32 mm realistic brow hairs
        const rTilt = (rng() - 0.5) * 0.18;
        const rand = rng();
        const tipAO = mixNum(0.76, 1.0, Math.abs(vJitter) * 0.35 + rng() * 0.65);
        browStrokes.push({ sideIdx, u, vJitter, rLen, width, rTilt, rand, tipAO });
      }
    }
    const geom = createStrandGeometry(browStrokes.length, BROW_SEGMENTS);
    for (let i = 0; i < browStrokes.length; i++) {
      setStrandMeta(geom, i, BROW_SEGMENTS, browStrokes[i].rand, browStrokes[i].tipAO);
    }
    browMesh = new THREE.Mesh(geom, browMat);
    browMesh.name = 'eyebrows';
    browMesh.castShadow = false;
    browMesh.receiveShadow = false;
    browMesh.renderOrder = 3;
    group.add(browMesh);
  }
  initBrows();

  function updateBrows(origPos, origNorm, style, thickness, headMatrix) {
    if (!browMesh || browStrokes.length === 0) return;
    headQuat.setFromRotationMatrix(headMatrix);
    upDir.copy(upVec).applyQuaternion(headQuat).normalize();

    for (let i = 0; i < browVertsL.length; i++) {
      const o3 = browVertsL[i] * 3;
      browPtsL[i].set(origPos[o3], origPos[o3 + 1], origPos[o3 + 2]);
      browNormsL[i].set(origNorm[o3], origNorm[o3 + 1], origNorm[o3 + 2]).normalize();
    }
    for (let i = 0; i < browVertsR.length; i++) {
      const o3 = browVertsR[i] * 3;
      browPtsR[i].set(origPos[o3], origPos[o3 + 1], origPos[o3 + 2]);
      browNormsR[i].set(origNorm[o3], origNorm[o3 + 1], origNorm[o3 + 2]).normalize();
    }

    // 4× endpoint-preserving Laplacian smoothing (silky brow arch, zero outer fishtail kink)
    const smoothBrowArc = (pts) => {
      const n = pts.length;
      if (n < 3) return;
      for (let iter = 0; iter < 4; iter++) {
        for (let i = 1; i < n - 1; i++) {
          pts[i].set(
            0.25 * pts[i - 1].x + 0.5 * pts[i].x + 0.25 * pts[i + 1].x,
            0.25 * pts[i - 1].y + 0.5 * pts[i].y + 0.25 * pts[i + 1].y,
            0.25 * pts[i - 1].z + 0.5 * pts[i].z + 0.25 * pts[i + 1].z
          );
        }
      }
    };
    smoothBrowArc(browPtsL);
    smoothBrowArc(browPtsR);

    const styleHeight = style === 'thick' ? 1.38 : style === 'thin' ? 0.58 : style === 'arched' ? 0.96 : 1.0;
    const thickMul = clamp(thickness ?? 1.0, 0.5, 1.6) * styleHeight;

    const geom = browMesh.geometry;
    const posArr = geom.attributes.position.array;
    const ctrArr = geom.attributes.aCenter.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;
    const widArr = geom.attributes.aWidth.array;

    for (let c = 0; c < browStrokes.length; c++) {
      const st = browStrokes[c];
      const pts = st.sideIdx === 0 ? browPtsL : browPtsR;
      const norms = st.sideIdx === 0 ? browNormsL : browNormsR;
      const u = st.u;

      sampleSplinePolyline(pts, norms, u, pRoot, nRoot, arcTan);

      // Feathered brow envelope: delicate inner head, full mid-body, sleek tapering tail
      const bandEnv = smoothstep(0.0, 0.16, u) * (1.0 - smoothstep(0.46, 1.0, u) * 0.80);
      const halfBand = (0.0029 * thickMul) * Math.max(0.20, bandEnv);
      const archLift = style === 'arched' ? Math.sin(u * Math.PI) * 0.0034 * smoothstep(0.10, 0.88, u) : 0.0;

      // Vertical tangent-plane axis perpendicular to brow arc
      tmpA.crossVectors(nRoot, arcTan);
      if (tmpA.lengthSq() < 1e-6) tmpA.copy(upDir);
      else tmpA.normalize();
      if (tmpA.dot(upDir) < 0) tmpA.negate();

      // Root hugs brow skin closely (+0.85 mm)
      pRoot.addScaledVector(nRoot, 0.00085);
      pRoot.addScaledVector(tmpA, st.vJitter * halfBand);
      pRoot.addScaledVector(upDir, archLift);

      // Realistic feathered growth pattern meeting along a natural center ridge spine:
      // - Inner head: upward-angled shorter hairs
      // - Lower mid-body: angled outward & upward
      // - Upper mid-body: angled outward & downward
      // - Tail: sleekly swept outward & slightly down
      const innerHead = 1.0 - smoothstep(0.0, 0.24, u);
      const lowerEdge = clamp(-st.vJitter, 0.0, 1.0);
      const upperEdge = clamp(st.vJitter, 0.0, 1.0);
      const upWeight =
        innerHead * 0.92 +
        (1.0 - innerHead) * (lowerEdge * 0.44 - upperEdge * 0.36 - smoothstep(0.55, 1.0, u) * 0.12) +
        st.rTilt;
      const outWeight = mixNum(0.32, 1.0, smoothstep(0.0, 0.28, u));

      flowDir.copy(arcTan).multiplyScalar(outWeight)
        .addScaledVector(tmpA, upWeight)
        .normalize();

      const innerShorten = mixNum(0.68, 1.0, smoothstep(0.0, 0.22, u));
      const tailTaper = 1.0 - smoothstep(0.62, 1.0, u) * 0.28;
      const strokeLen = 0.0056 * innerShorten * tailTaper * st.rLen * (style === 'thick' ? 1.16 : 1.0);
      const vBase = c * BROW_VERTS;

      for (let s = 0; s <= BROW_SEGMENTS; s++) {
        const t = s / BROW_SEGMENTS;
        tangent.copy(flowDir).lerp(arcTan, t * mixNum(0.28, 0.56, smoothstep(0.0, 0.4, u))).normalize();
        pCur.copy(pRoot).addScaledVector(tangent, t * strokeLen);
        pCur.addScaledVector(nRoot, Math.sin(t * Math.PI) * 0.00028);

        side.crossVectors(tangent, nRoot);
        if (side.lengthSq() < 1e-6) side.copy(upDir);
        else side.normalize();

        const fullW = st.width * mixNum(0.95, 0.20, Math.pow(t, 0.9));
        writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, vBase + s * 2, pCur, side, fullW * 0.5, fullW, nRoot, tangent);
      }
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.aCenter.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.attributes.aWidth.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  // ---------------------------------------------------------------------------
  // Zero-Penetration Strand Eyelashes (~90 upper + ~48 lower per eye!)
  // ---------------------------------------------------------------------------
  const lashLoops = [
    { key: 'upper_left', upper: true, signX: 1, count: UPPER_LASH_COUNT },
    { key: 'lower_left', upper: false, signX: 1, count: LOWER_LASH_COUNT },
    { key: 'upper_right', upper: true, signX: -1, count: UPPER_LASH_COUNT },
    { key: 'lower_right', upper: false, signX: -1, count: LOWER_LASH_COUNT },
  ].map((g) => {
    const verts = dedupeSequential(anchors?.lashes?.[g.key] || []);
    return {
      ...g,
      verts,
      pts: verts.map(() => new THREE.Vector3()),
      norms: verts.map(() => new THREE.Vector3()),
    };
  });

  function initLashes() {
    const rng = mulberry32(9011);
    for (let gi = 0; gi < lashLoops.length; gi++) {
      const g = lashLoops[gi];
      if (g.verts.length < 2) continue;
      const numClumps = g.upper ? 14 : 9;
      for (let i = 0; i < g.count; i++) {
        // Shift lash span past inner tear-duct caruncle so no dark lash cluster builds up at the eye corner
        const uStart = g.upper ? 0.15 : 0.19;
        const uEnd = g.upper ? 0.95 : 0.93;
        const uBase = uStart + (i / Math.max(1, g.count - 1)) * (uEnd - uStart);
        const u = clamp(uBase + (rng() - 0.5) * 0.010, uStart - 0.01, uEnd + 0.01);
        // Subtle natural micro-clumping toward nearest lash tip group
        const clumpPos = u * numClumps;
        const clumpBias = (Math.floor(clumpPos) + 0.5 - clumpPos) * 0.14;
        lashStrokes.push({
          gi,
          u,
          upper: g.upper,
          signX: g.signX,
          rLen: 0.84 + rng() * 0.32,
          rSweep: (rng() - 0.5) * 0.10 + clumpBias,
          rCurl: 0.84 + rng() * 0.34,
          width: g.upper ? mixNum(0.00012, 0.00020, rng()) : mixNum(0.00010, 0.00016, rng()),
          rand: rng(),
          tipAO: mixNum(0.88, 1.0, rng()),
        });
      }
    }
    if (lashStrokes.length === 0) return;

    const geom = createStrandGeometry(lashStrokes.length, LASH_SEGMENTS);
    for (let i = 0; i < lashStrokes.length; i++) {
      setStrandMeta(geom, i, LASH_SEGMENTS, lashStrokes[i].rand, lashStrokes[i].tipAO);
    }
    lashMesh = new THREE.Mesh(geom, lashMat);
    lashMesh.name = 'eyelashes';
    lashMesh.castShadow = false;
    lashMesh.receiveShadow = false;
    lashMesh.renderOrder = 4;
    group.add(lashMesh);
  }
  initLashes();

  function clampPointOutsideSphere(p, center, minRadius) {
    const dx = p.x - center.x;
    const dy = p.y - center.y;
    const dz = p.z - center.z;
    const dSq = dx * dx + dy * dy + dz * dz;
    if (dSq < minRadius * minRadius && dSq > 1e-10) {
      const s = minRadius / Math.sqrt(dSq);
      p.set(center.x + dx * s, center.y + dy * s, center.z + dz * s);
    }
  }

  function updateLashes(origPos, origNorm, headMatrix, exprDict, gnmModel) {
    if (!lashMesh || lashStrokes.length === 0) return;
    headQuat.setFromRotationMatrix(headMatrix);
    fwdDir.copy(fwdVec).applyQuaternion(headQuat).normalize();
    upDir.copy(upVec).applyQuaternion(headQuat).normalize();
    rightDir.copy(rightVec).applyQuaternion(headQuat).normalize();

    const blinkL = clamp(exprDict?.eyes_closed_l || 0, 0, 1);
    const blinkR = clamp(exprDict?.eyes_closed_r || 0, 0, 1);

    // Resolve hard eyeball collision spheres:
    // Primary: anchors.eyeCenters (if provided by build script/Worker A) + 2.0 mm clearance.
    // Secondary: live deformed eye_left_inner / eye_right_inner joint position (covers sclera/cornea!).
    // Fallback: canonical [±0.03085, 0.30314, 0.1055], radius 0.0132 + 2.0 mm.
    let hasAnchorSphere = false;
    let anchorMinR = FALLBACK_EYE_RADIUS + EYE_CLEARANCE_PAD;
    if (anchors?.eyeCenters?.left && anchors?.eyeCenters?.right) {
      hasAnchorSphere = true;
      const al = anchors.eyeCenters.left;
      const ar = anchors.eyeCenters.right;
      const lc = al.center || al;
      const rc = ar.center || ar;
      tmpEyeL1.set(lc[0], lc[1], lc[2]).applyMatrix4(headMatrix);
      tmpEyeR1.set(rc[0], rc[1], rc[2]).applyMatrix4(headMatrix);
      const lr = Number.isFinite(al.radius) ? al.radius : (anchors.eyeCenters.radius ?? FALLBACK_EYE_RADIUS);
      anchorMinR = lr + EYE_CLEARANCE_PAD;
    }

    let hasLiveSphere = false;
    const liveMinR = LIVE_EYE_CLAMP_BASE_RADIUS + EYE_CLEARANCE_PAD; // 0.0162 m outside live joint!
    if (gnmModel?.group) {
      const eL = gnmModel.group.getObjectByName('eye_left_inner');
      const eR = gnmModel.group.getObjectByName('eye_right_inner');
      if (eL && eR) {
        hasLiveSphere = true;
        tmpEyeL2.copy(eL.position).applyMatrix4(gnmModel.group.matrixWorld);
        tmpEyeR2.copy(eR.position).applyMatrix4(gnmModel.group.matrixWorld);
      }
    }

    if (!hasAnchorSphere && !hasLiveSphere) {
      hasAnchorSphere = true;
      tmpEyeL1.copy(FALLBACK_EYE_LEFT).applyMatrix4(headMatrix);
      tmpEyeR1.copy(FALLBACK_EYE_RIGHT).applyMatrix4(headMatrix);
      anchorMinR = FALLBACK_EYE_RADIUS + EYE_CLEARANCE_PAD;
    }

    for (const g of lashLoops) {
      for (let i = 0; i < g.verts.length; i++) {
        const o3 = g.verts[i] * 3;
        g.pts[i].set(origPos[o3], origPos[o3 + 1], origPos[o3 + 2]);
        g.norms[i].set(origNorm[o3], origNorm[o3 + 1], origNorm[o3 + 2]).normalize();
      }
      // Subtle 1-pass interior smoothing so lash arc flows cleanly across eyelid
      const n = g.pts.length;
      for (let i = 1; i < n - 1; i++) {
        g.pts[i].set(
          0.2 * g.pts[i - 1].x + 0.6 * g.pts[i].x + 0.2 * g.pts[i + 1].x,
          0.2 * g.pts[i - 1].y + 0.6 * g.pts[i].y + 0.2 * g.pts[i + 1].y,
          0.2 * g.pts[i - 1].z + 0.6 * g.pts[i].z + 0.2 * g.pts[i + 1].z
        );
      }
    }

    const geom = lashMesh.geometry;
    const posArr = geom.attributes.position.array;
    const ctrArr = geom.attributes.aCenter.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;
    const widArr = geom.attributes.aWidth.array;

    for (let c = 0; c < lashStrokes.length; c++) {
      const ls = lashStrokes[c];
      const g = lashLoops[ls.gi];
      const isLeft = ls.signX > 0;
      sampleSplinePolyline(g.pts, g.norms, ls.u, pRoot, nRoot, arcTan);

      const blink = isLeft ? blinkL : blinkR;
      const lenShape = ls.upper
        ? 0.0040 + Math.sin(ls.u * Math.PI * 0.90) * 0.0028 + ls.u * 0.0018
        : 0.0022 + Math.sin(ls.u * Math.PI) * 0.0014;
      const totalLen = lenShape * ls.rLen;
      const stepLen = totalLen / LASH_SEGMENTS;
      const outSweep = ls.signX * (mixNum(-0.16, 0.72, ls.u) + ls.rSweep);
      const vBase = c * LASH_VERTS;

      // Anchor root on OUTER eyelid margin (+1.2 mm forward / along lid normal; extra lift on upper lid so 0 cornea overlap!)
      tmpA.copy(fwdDir).lerp(nRoot, 0.35).normalize();
      pCur.copy(pRoot).addScaledVector(tmpA, ls.upper ? 0.0015 : 0.0012);
      if (ls.upper) pCur.addScaledVector(upDir, 0.0005);

      for (let s = 0; s <= LASH_SEGMENTS; s++) {
        const t = s / LASH_SEGMENTS;
        if (s > 0) {
          const baseUp = ls.upper ? mixNum(0.28, -0.52, blink) : -0.34;
          const curlUp = ls.upper ? (1.0 - blink) * (t * t * 0.92 * ls.rCurl) : -(t * 0.34);
          tangent.copy(fwdDir)
            .addScaledVector(upDir, baseUp + curlUp)
            .addScaledVector(rightDir, outSweep * (0.62 + 0.38 * t))
            .normalize();
          pCur.addScaledVector(tangent, stepLen);
        } else {
          tangent.copy(fwdDir)
            .addScaledVector(upDir, ls.upper ? mixNum(0.28, -0.52, blink) : -0.34)
            .addScaledVector(rightDir, outSweep * 0.62)
            .normalize();
        }

        // HARD EYEBALL SPHERE COLLISION CLAMP on EVERY vertex (0.000 mm penetration guarantee!)
        if (hasAnchorSphere) {
          clampPointOutsideSphere(pCur, isLeft ? tmpEyeL1 : tmpEyeR1, anchorMinR);
        }
        if (hasLiveSphere) {
          clampPointOutsideSphere(pCur, isLeft ? tmpEyeL2 : tmpEyeR2, liveMinR);
        }

        side.crossVectors(tangent, upDir);
        if (side.lengthSq() < 1e-6) side.copy(rightDir);
        else side.normalize();
        surfNorm.crossVectors(side, tangent).normalize();

        // Delicate taper: 0.10–0.20 mm at root down to razor-fine 0.03–0.05 mm at tip
        const fullW = ls.width * mixNum(1.0, 0.24, Math.pow(t, 0.82));
        writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, vBase + s * 2, pCur, side, fullW * 0.5, fullW, surfNorm, tangent);
      }
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.aCenter.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.attributes.aWidth.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  // ---------------------------------------------------------------------------
  // SOTA Strand Beards (mustache 1600, goatee 2400, shortBoxed 5000, fullBeard 7500)
  // ---------------------------------------------------------------------------
  function isBareLipRegion(mx, my, mz) {
    return Math.abs(mx) < 0.032 && my > 0.221 && my < 0.240 && mz > 0.112;
  }

  function clearBeardMeshes() {
    if (beardMeshCore) {
      beardMeshCore.geometry.dispose();
      group.remove(beardMeshCore);
      beardMeshCore = null;
    }
    if (beardMeshSoft) {
      beardMeshSoft.geometry.dispose();
      group.remove(beardMeshSoft);
      beardMeshSoft = null;
    }
    beardCoreStrands = [];
    beardSoftStrands = [];
  }

  function rebuildBeard(style, density, origPos) {
    clearBeardMeshes();
    currentBeardKey = `${style}_${(density ?? 1).toFixed(2)}`;

    // 'none' and 'stubble' emit zero 3D beard strands (skinShader.js renders fine follicle stubble!)
    if (!style || style === 'none' || style === 'stubble') return;
    const cfg = BEARD_STYLE_CONFIG[style];
    if (!cfg) return;

    ensureBeardPools(origPos);
    const dMul = clamp(density ?? 1.0, 0.35, 1.5);
    const safeFilter = (mx, my, mz) => !isBareLipRegion(mx, my, mz);
    const list = [];

    if (cfg.jaw > 0) {
      list.push(...sampleTriPoolPoisson(beardTriPools.full, Math.round(cfg.jaw * dMul), 0.0014, 3401, safeFilter, 'jaw', origPos));
    }
    if (cfg.chin > 0) {
      list.push(...sampleTriPoolPoisson(beardTriPools.goatee, Math.round(cfg.chin * dMul), 0.0013, 3301, safeFilter, 'chin', origPos));
    }
    if (cfg.mustache > 0) {
      list.push(...sampleTriPoolPoisson(beardTriPools.mustache, Math.round(cfg.mustache * dMul), 0.0011, 3201, safeFilter, 'mustache', origPos));
    }

    if (list.length === 0) return;

    // Route upper-cheek feathering wisps + ~15% soft stray hairs into beardCardsSoft for velvety edge blending
    for (let i = 0; i < list.length; i++) {
      const s = list[i];
      const upperCheek = s.zone === 'jaw' && s.my > 0.246;
      const toSoft = upperCheek ? s.rand4 > 0.35 : s.rand4 > (1.0 - cfg.softFrac);
      const isStray = s.rand4 > 0.94;
      const rec = {
        ...s,
        width: isStray
          ? mixNum(0.00020, 0.00032, s.rand3)
          : mixNum(0.00022, 0.00040, s.rand3),
        rand: s.rand1 * 0.7 + s.rand4 * 0.3,
        tipAO: upperCheek ? mixNum(0.86, 1.0, s.rand2) : mixNum(0.70, 1.0, s.rand2),
      };
      if (toSoft) beardSoftStrands.push(rec);
      else beardCoreStrands.push(rec);
    }

    if (beardCoreStrands.length > 0) {
      const coreGeom = createStrandGeometry(beardCoreStrands.length, BEARD_SEGMENTS);
      for (let i = 0; i < beardCoreStrands.length; i++) {
        setStrandMeta(coreGeom, i, BEARD_SEGMENTS, beardCoreStrands[i].rand, beardCoreStrands[i].tipAO);
      }
      beardMeshCore = new THREE.Mesh(coreGeom, beardMat);
      beardMeshCore.name = 'beardCardsCore';
      beardMeshCore.castShadow = false;
      beardMeshCore.receiveShadow = true;
      beardMeshCore.renderOrder = 3;
      group.add(beardMeshCore);
    }

    if (beardSoftStrands.length > 0) {
      const softGeom = createStrandGeometry(beardSoftStrands.length, BEARD_SEGMENTS);
      for (let i = 0; i < beardSoftStrands.length; i++) {
        setStrandMeta(softGeom, i, BEARD_SEGMENTS, beardSoftStrands[i].rand, beardSoftStrands[i].tipAO);
      }
      beardMeshSoft = new THREE.Mesh(softGeom, beardMatSoft);
      beardMeshSoft.name = 'beardCardsSoft';
      beardMeshSoft.castShadow = false;
      beardMeshSoft.receiveShadow = false;
      beardMeshSoft.renderOrder = 4;
      beardMeshSoft.userData.exportSkip = true;
      group.add(beardMeshSoft);
    }
  }

  function fillBeardMeshBuffer(mesh, strands, origPos, origNorm, style) {
    if (!mesh || strands.length === 0) return;
    const geom = mesh.geometry;
    const posArr = geom.attributes.position.array;
    const ctrArr = geom.attributes.aCenter.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;
    const widArr = geom.attributes.aWidth.array;

    for (let c = 0; c < strands.length; c++) {
      const bc = strands[c];
      evalAnchor(bc.v, bc.b, origPos, origNorm, pRoot, nRoot);
      const isStache = bc.zone === 'mustache';
      const isChin = bc.zone === 'chin';

      const rootOff = 0.00025;
      let len = 0.012;
      let outLift = 0.025;
      let curlAmp = 0.0008;

      if (style === 'mustache') {
        len = 0.0075 + bc.rand3 * 0.0042;
        outLift = 0.025;
        curlAmp = 0.0006;
      } else if (style === 'goatee') {
        len = isStache ? 0.0075 + bc.rand3 * 0.0038 : 0.0135 + bc.rand3 * 0.0070;
        outLift = 0.030;
        curlAmp = isStache ? 0.0006 : 0.0011;
      } else if (style === 'shortBoxed') {
        len = isStache ? 0.0074 + bc.rand3 * 0.0036 : (isChin ? 0.0120 : 0.0096) + bc.rand3 * 0.0045;
        outLift = 0.022;
        curlAmp = 0.0007;
      } else if (style === 'fullBeard') {
        len = isStache ? 0.0102 + bc.rand3 * 0.0044 : (isChin ? 0.026 : 0.0175) + bc.rand3 * 0.0095;
        outLift = 0.048;
        curlAmp = isStache ? 0.0009 : 0.0018;
      }

      // Soft cheek-edge feathering so beard blends seamlessly into upper cheek skin & stubble
      if (!isStache && !isChin) {
        const cheekFade = mixNum(0.32, 1.0, smoothstep(0.270, 0.234, bc.my));
        len *= cheekFade;
        curlAmp *= cheekFade;
      }

      const sideSign = bc.mx >= 0 ? 1 : -1;
      // Coherent spatial curl/sway so neighboring whiskers form organic tufts
      const coh = Math.sin(bc.mx * 195.0 + bc.my * 140.0) * 0.16;
      const sway = (bc.rand1 - 0.5) * 0.26 + coh;
      flowDir.copy(downDir).addScaledVector(nRoot, outLift);
      if (isStache) {
        flowDir.addScaledVector(rightDir, sideSign * (0.40 + Math.abs(bc.mx) * 8.8) + sway * 0.42);
      } else {
        const sideMask = smoothstep(0.024, 0.056, Math.abs(bc.mx));
        flowDir.addScaledVector(fwdDir, isChin ? 0.08 : -0.32 * sideMask + 0.03 * (1 - sideMask));
        flowDir.addScaledVector(rightDir, sway + sideSign * (isChin ? 0.04 : 0.14));
        // Project onto local jaw tangent plane so whiskers hug the mandible smoothly
        const outProj = flowDir.dot(nRoot);
        if (outProj > 0 || !isChin) {
          flowDir.addScaledVector(nRoot, -outProj * (style === 'fullBeard' ? 0.72 : 0.88));
        }
      }
      if (flowDir.lengthSq() < 1e-6) flowDir.copy(downDir);
      else flowDir.normalize();

      pCur.copy(pRoot).addScaledVector(nRoot, rootOff);
      side.crossVectors(flowDir, nRoot);
      if (side.lengthSq() < 1e-6) side.copy(rightDir);
      else side.normalize();

      const stepLen = len / BEARD_SEGMENTS;
      const vBase = c * BEARD_VERTS;

      for (let s = 0; s <= BEARD_SEGMENTS; s++) {
        const t = s / BEARD_SEGMENTS;
        if (s > 0) {
          tangent.copy(flowDir).lerp(downDir, t * (isStache ? 0.30 : 0.42));
          if (!isStache) {
            const tp = tangent.dot(nRoot);
            tangent.addScaledVector(nRoot, -tp * (style === 'fullBeard' ? 0.52 : 0.82));
          }
          if (tangent.lengthSq() < 1e-6) tangent.copy(downDir);
          else tangent.normalize();
          pCur.addScaledVector(tangent, stepLen);
          // Subtle organic curl along whiskers
          const cPhase = bc.rand2 * Math.PI * 2 + t * 3.8;
          pCur.addScaledVector(side, Math.sin(cPhase) * curlAmp * t);
          if (style === 'fullBeard' && !isStache) {
            pCur.addScaledVector(nRoot, Math.sin(t * Math.PI) * 0.00055);
          }
        } else {
          tangent.copy(flowDir);
        }

        // Taper BOTH root and tip (zero boxy rectangular tops or flat ends!)
        const rootTaper = mixNum(0.58, 1.0, smoothstep(0.0, 0.25, t));
        const tipTaper = mixNum(1.0, 0.18, smoothstep(0.42, 1.0, t));
        const fullW = bc.width * rootTaper * tipTaper;
        writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, vBase + s * 2, pCur, side, fullW * 0.5, fullW, nRoot, tangent);
      }
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.aCenter.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.attributes.aWidth.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  function updateBeardGeometry(origPos, origNorm, style, headMatrix) {
    if (!beardMeshCore && !beardMeshSoft) return;
    headQuat.setFromRotationMatrix(headMatrix);
    downDir.copy(upVec).negate().applyQuaternion(headQuat).normalize();
    rightDir.copy(rightVec).applyQuaternion(headQuat).normalize();
    fwdDir.copy(fwdVec).applyQuaternion(headQuat).normalize();

    if (beardMeshCore) fillBeardMeshBuffer(beardMeshCore, beardCoreStrands, origPos, origNorm, style);
    if (beardMeshSoft) fillBeardMeshBuffer(beardMeshSoft, beardSoftStrands, origPos, origNorm, style);
  }

  function update(hairState, gnmModel, keyLightDir) {
    if (!gnmModel) return;
    const hs = hairState || {};
    const style = hs.style || 'shortTextured';
    const density = hs.density ?? 1.0;
    const hairColorHex = hs.color || '#281d18';
    const gray = clamp(hs.gray ?? 0, 0, 1);
    const browStyle = hs.browStyle || 'natural';
    const browThickness = clamp(hs.browThickness ?? 1.0, 0.5, 1.6);
    const browColorHex = hs.browColor || hairColorHex;
    const beardStyle = hs.beardStyle || 'none';
    const beardDensity = hs.beardDensity ?? 1.0;
    const beardColorHex = hs.beardColor || hairColorHex;

    // Expose active styles for GLB baking
    group.userData.hairStyle = style;
    group.userData.beardStyle = beardStyle;

    // Fast per-frame uniform updates
    hairMat.uniforms.uColor.value.set(hairColorHex);
    hairMat.uniforms.uGray.value = gray;
    hairMatSoft.uniforms.uColor.value.set(hairColorHex);
    hairMatSoft.uniforms.uGray.value = gray;
    browMat.uniforms.uColor.value.set(browColorHex).multiplyScalar(0.84);
    browMat.uniforms.uGray.value = gray * 0.72;
    lashMat.uniforms.uColor.value.set(hairColorHex).lerp(tmpLashBase, 0.76);
    lashMat.uniforms.uGray.value = 0.0;
    // Accurate true color match to beardColor (no darkening/washout distortion!)
    beardMat.uniforms.uColor.value.set(beardColorHex);
    beardMat.uniforms.uGray.value = Math.min(1, gray * 1.08);
    beardMatSoft.uniforms.uColor.value.set(beardColorHex);
    beardMatSoft.uniforms.uGray.value = Math.min(1, gray * 1.08);

    if (keyLightDir) {
      if (Array.isArray(keyLightDir)) {
        tmpKeyDir.set(keyLightDir[0], keyLightDir[1], keyLightDir[2]);
      } else {
        tmpKeyDir.copy(keyLightDir);
      }
      if (tmpKeyDir.lengthSq() > 1e-8) {
        tmpKeyDir.normalize();
        for (const m of [hairMat, hairMatSoft, browMat, lashMat, beardMat, beardMatSoft]) {
          m.uniforms.uKeyDir.value.copy(tmpKeyDir);
        }
      }
    }

    const origPos = gnmModel.getDeformedOrigVertices();
    const origNorm = gnmModel.getDeformedOrigNormals();
    const headMatrix = gnmModel.getHeadMatrix();
    const deformVersion = gnmModel.getDeformVersion ? gnmModel.getDeformVersion() : -1;

    const hairKeyChanged = style !== currentStyle || Math.abs(density - currentHairDensity) > 0.02;
    const nextBrowKey = `${browStyle}_${browThickness.toFixed(2)}`;
    const browKeyChanged = nextBrowKey !== currentBrowKey;
    const beardKeyChanged = `${beardStyle}_${beardDensity.toFixed(2)}` !== currentBeardKey;
    const meshDeformed = deformVersion !== lastDeformVersion;

    if (hairKeyChanged) rebuildHairStrands(style, density, origPos);
    if (beardKeyChanged) rebuildBeard(beardStyle, beardDensity, origPos);

    if (meshDeformed || hairKeyChanged) {
      updateHairGeometry(origPos, origNorm, style, headMatrix);
    }
    if (meshDeformed || browKeyChanged) {
      updateBrows(origPos, origNorm, browStyle, browThickness, headMatrix);
      currentBrowKey = nextBrowKey;
    }
    if (meshDeformed) {
      updateLashes(origPos, origNorm, headMatrix, gnmModel.getExpressions?.(), gnmModel);
    }
    if (meshDeformed || beardKeyChanged) {
      updateBeardGeometry(origPos, origNorm, beardStyle, headMatrix);
    }

    lastDeformVersion = deformVersion;
  }

  function dispose() {
    clearHairMeshes();
    clearBeardMeshes();
    if (browMesh) browMesh.geometry.dispose();
    if (lashMesh) lashMesh.geometry.dispose();
    hairMat.dispose();
    hairMatSoft.dispose();
    browMat.dispose();
    lashMat.dispose();
    beardMat.dispose();
    beardMatSoft.dispose();
  }

  return {
    group,
    update,
    dispose,
  };
}
