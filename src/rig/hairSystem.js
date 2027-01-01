/**
 * Avatar Studio — hair, beard, brows and lashes.
 *
 * Scalp hair: grown locks on the GPU (./groomHair.js).
 * Beards: the same, grown from the face and following its skin.
 * Brows and lashes: camera-facing strands, rebuilt when the face deforms.
 */
import * as THREE from 'three';
import { createGroomHair } from './groomHair.js';
import { LASH_ROW, LID_ROWS } from './lids.js';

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
  { id: 'softWaves', label: 'Soft Waves' },
  { id: 'lowBun', label: 'Low Bun' },
  { id: 'curls', label: 'Natural Curls' },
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
  { id: 'soft', label: 'Soft Arch' },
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

const EXPORT_UV_U0 = 0.04;
const EXPORT_UV_U1 = 0.20;
const EXPORT_UV_V0 = 0.78;
const EXPORT_UV_V1 = 0.98;

const BROW_SEGMENTS = 5;
const BROW_VERTS = (BROW_SEGMENTS + 1) * 2;
const BROW_COUNT_PER_SIDE = 1300;

const LASH_SEGMENTS = 9;
const LASH_VERTS = (LASH_SEGMENTS + 1) * 2;
const UPPER_LASH_COUNT = 200;
const LOWER_LASH_COUNT = 118;
const LASH_SHADE = 0.44;            // how dark the shadow of a lower lash is on the skin, times the key light's share of the light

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

function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Kept: Camera-facing cylindrical strand shader for EYEBROWS & EYELASHES only
// ---------------------------------------------------------------------------
function makeStrandMaterial(opts = {}) {
  const alphaTest = opts.alphaTest ?? 0.002;
  const opacity = opts.opacity ?? 0.86;
  const rootDarken = opts.rootDarken ?? 0.68;
  const rootFade = opts.rootFade ?? 0.10;
  const tipFadeStart = opts.tipFadeStart ?? 0.55;
  const tipFadeStrength = opts.tipFadeStrength ?? 0.92;
  const sheen = opts.sheen ?? 0.18;
  const trtGain = opts.trtGain ?? 0.22;
  const ttGain = opts.ttGain ?? 0.12;
  const minPxWidth = opts.minPxWidth ?? 0.95;
  const minCovScale = opts.minCovScale ?? 0.56;
  const diffuseGain = opts.diffuseGain ?? 0.84;
  const ambientGain = opts.ambientGain ?? 0.84;
  const colorJitter = opts.colorJitter ?? 0.24;
  const isLash = Boolean(opts.isLash);
  const tipLight = opts.tipLight ?? 0;
  const initVP = typeof window !== 'undefined'
    ? Math.max(240, (window.innerHeight || 720) * Math.min(window.devicePixelRatio || 1, 2))
    : 900;

  const mat = new THREE.ShaderMaterial({
    name: opts.name ?? 'strand_soft',
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
    uniforms: {
      uColor: { value: new THREE.Color('#281d18') },
      uGray: { value: 0.0 },
      uKeyDir: { value: new THREE.Vector3(0.55, 0.52, 0.65).normalize() },
      uViewportHeight: { value: initVP },
      uMinPxWidth: { value: minPxWidth },
      uMinCovScale: { value: minCovScale },
      uAlphaTest: { value: alphaTest },
      uOpacity: { value: opacity },
      uRootDarken: { value: rootDarken },
      uRootFade: { value: rootFade },
      uTipFadeStart: { value: tipFadeStart },
      uTipFadeStrength: { value: tipFadeStrength },
      uSheen: { value: sheen },
      uTRTGain: { value: trtGain },
      uTTGain: { value: ttGain },
      uDiffuseGain: { value: diffuseGain },
      uAmbientGain: { value: ambientGain },
      uColorJitter: { value: colorJitter },
      uIsLash: { value: isLash ? 1.0 : 0.0 },
      uTipLight: { value: tipLight },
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
        vec3 centre = (modelMatrix * vec4(aCenter, 1.0)).xyz;
        vec3 T = mat3(modelMatrix) * aTangent;
        float tLen = length(T);
        T = tLen > 1e-5 ? (T / tLen) : vec3(0.0, -1.0, 0.0);

        vec3 toCam = cameraPosition - centre;
        vec3 viewDir = toCam / max(length(toCam), 1e-4);
        vec3 rightDir = cross(T, viewDir);
        float rLen = length(rightDir);
        if (rLen < 1e-4) {
          rightDir = cross(T, abs(T.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0));
          rLen = max(length(rightDir), 1e-5);
        }
        rightDir /= rLen;

        vec4 clipCenter = projectionMatrix * viewMatrix * vec4(centre, 1.0);
        float projY = max(abs(projectionMatrix[1][1]), 1e-4);
        float worldPerPx = (2.0 * max(clipCenter.w, 1e-4)) / (projY * max(uViewportHeight, 120.0));
        float minW = worldPerPx * uMinPxWidth;
        float effW = max(aWidth, minW);
        vCovScale = clamp(aWidth / max(effW, 1e-6), uMinCovScale, 1.0);

        vec3 worldPos = centre + rightDir * (aSideSign * effW * 0.5);
        vWorldPos = worldPos;
        vMacroNorm = normalize(length(normal) > 1e-5 ? mat3(modelMatrix) * normal : vec3(0.0, 1.0, 0.0));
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
      uniform float uRootDarken;
      uniform float uRootFade;
      uniform float uTipFadeStart;
      uniform float uTipFadeStrength;
      uniform float uSheen;
      uniform float uTRTGain;
      uniform float uTTGain;
      uniform float uDiffuseGain;
      uniform float uAmbientGain;
      uniform float uColorJitter;
      uniform float uIsLash;
      uniform float uTipLight;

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
        float edgeAlpha = 1.0 - smoothstep(0.25, 1.0, abs(vAcross));
        float tipAlpha = 1.0 - smoothstep(uTipFadeStart, 1.0, vT) * uTipFadeStrength;
        float rootAlpha = uRootFade > 0.001 ? smoothstep(0.0, uRootFade, vT) : 1.0;
        float softA = clamp(edgeAlpha * tipAlpha * rootAlpha * uOpacity * vCovScale, 0.0, 1.0);
        if (softA < uAlphaTest) discard;

        float h1 = fract(vStrandRand * 13.713 + 0.17);
        float h2 = fract(vStrandRand * 29.431 + 0.61);
        float lumJitter = mix(1.0 - uColorJitter * 0.85, 1.0 + uColorJitter * 0.78, h1);
        float rootAO = mix(uRootDarken, 1.0, smoothstep(0.0, 0.52, vT));
        float volAO = mix(0.68, 1.04, clamp(vTipAO, 0.0, 1.0));
        vec3 baseCol = uColor * lumJitter * rootAO * volAO;
        // Light passes through the thin end of a hair: brown, not black
        baseCol += uTipLight * smoothstep(0.25, 1.0, vT) * (baseCol * 0.9 + vec3(0.016, 0.008, 0.005));

        float graySeed = fract(vStrandRand * 19.37 + h2 * 0.23);
        float graySoft = smoothstep(uGray + 0.04, uGray - 0.05, graySeed);
        float grayAmt = uGray < 0.01 ? 0.0 : clamp(graySoft * smoothstep(0.0, 0.10, uGray), 0.0, 0.96);
        vec3 silverCol = vec3(mix(0.36, 0.62, h1)) * volAO;
        vec3 albedo = mix(baseCol, silverCol, grayAmt);

        vec3 T = normalize(vTangentW);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uKeyDir);
        vec3 N = normalize(vMacroNorm);
        float wrap = clamp((dot(N, L) + 0.55) / 1.55, 0.0, 1.0);
        float sinTH = clamp(dot(T, L), -1.0, 1.0) + clamp(dot(T, V), -1.0, 1.0);
        float specR = gauss(sinTH + 0.12, 0.13) * uSheen * (0.3 + 0.7 * wrap);
        float specTRT = gauss(sinTH - 0.16, 0.25) * uTRTGain * wrap;
        float rim = pow(1.0 - max(0.0, dot(N, V)), 2.5) * uTTGain * (1.0 - uIsLash * 0.6);

        vec3 color = albedo * (vec3(0.18) * uAmbientGain + wrap * vec3(1.02, 1.0, 0.96) * uDiffuseGain);
        color += vec3(0.95, 0.92, 0.89) * specR * 0.30 + albedo * specTRT * 0.35 + albedo * rim * 0.18;
        color = color / (1.0 + color * 0.18);

        gl_FragColor = vec4(color, softA);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });

  mat.onBeforeRender = (renderer) => {
    if (renderer?.getDrawingBufferSize) {
      renderer.getDrawingBufferSize(_vpSize);
      if (_vpSize.y > 0) mat.uniforms.uViewportHeight.value = _vpSize.y;
    }
  };
  return mat;
}

function sampleSplinePolyline(pts, norms, u, outP, outN, outT) {
  const n = pts.length;
  if (n === 0) return;
  if (n === 1) { outP.copy(pts[0]); outN.copy(norms[0]); outT.set(1, 0, 0); return; }
  const f = clamp(u, 0, 1) * (n - 1);
  const i1 = Math.min(Math.floor(f), n - 2);
  const t = f - i1;
  const i0 = Math.max(0, i1 - 1);
  const i2 = i1 + 1;
  const i3 = Math.min(n - 1, i1 + 2);
  const t2 = t * t, t3 = t2 * t;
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
  if (outT.lengthSq() > 1e-10) outT.normalize(); else outT.set(1, 0, 0);
  outN.copy(norms[i1]).lerp(norms[i2], t);
  if (outN.lengthSq() > 1e-10) outN.normalize(); else outN.set(0, 1, 0);
}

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
      indices[idx] = r0; indices[idx + 1] = r0 + 1; indices[idx + 2] = r1;
      indices[idx + 3] = r0 + 1; indices[idx + 4] = r1 + 1; indices[idx + 5] = r1;
    }
    for (let s = 0; s <= segments; s++) {
      const t = s / segments;
      const r = vBase + s * 2;
      rootToTip[r] = t; rootToTip[r + 1] = t;
      sideSigns[r] = -1.0; sideSigns[r + 1] = 1.0;
      const vExport = mixNum(EXPORT_UV_V1, EXPORT_UV_V0, t);
      uvs[r * 2] = EXPORT_UV_U0; uvs[r * 2 + 1] = vExport;
      uvs[(r + 1) * 2] = EXPORT_UV_U1; uvs[(r + 1) * 2 + 1] = vExport;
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

function setStrandMeta(geom, strandIdx, segments, randVal, tipAOVal) {
  const vpc = (segments + 1) * 2;
  const base = strandIdx * vpc;
  const rArr = geom.attributes.aStrandRand.array;
  const aoArr = geom.attributes.aTipAO.array;
  for (let i = 0; i < vpc; i++) {
    rArr[base + i] = randVal;
    aoArr[base + i] = tipAOVal;
  }
}

function writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, vIdx, pCenter, pSide, hw, fullW, surfNorm, tangent) {
  const p3 = vIdx * 3;
  const cx = pCenter.x, cy = pCenter.y, cz = pCenter.z;
  const sx = pSide.x * hw, sy = pSide.y * hw, sz = pSide.z * hw;
  posArr[p3] = cx - sx; posArr[p3 + 1] = cy - sy; posArr[p3 + 2] = cz - sz;
  posArr[p3 + 3] = cx + sx; posArr[p3 + 4] = cy + sy; posArr[p3 + 5] = cz + sz;
  ctrArr[p3] = cx; ctrArr[p3 + 1] = cy; ctrArr[p3 + 2] = cz;
  ctrArr[p3 + 3] = cx; ctrArr[p3 + 4] = cy; ctrArr[p3 + 5] = cz;
  normArr[p3] = surfNorm.x; normArr[p3 + 1] = surfNorm.y; normArr[p3 + 2] = surfNorm.z;
  normArr[p3 + 3] = surfNorm.x; normArr[p3 + 4] = surfNorm.y; normArr[p3 + 5] = surfNorm.z;
  tanArr[p3] = tangent.x; tanArr[p3 + 1] = tangent.y; tanArr[p3 + 2] = tangent.z;
  tanArr[p3 + 3] = tangent.x; tanArr[p3 + 4] = tangent.y; tanArr[p3 + 5] = tangent.z;
  widArr[vIdx] = fullW;
  widArr[vIdx + 1] = fullW;
}

/**
 * Eight knots of [x, y, half height] in mm on the resting head, from the nose outwards. The usual brow is the median of
 * 90 scanned people. The soft one is drawn: it starts further out, rises to the arch and ends in a fine tail.
 */
const USUAL_BROW = [[7, 316.6, 4.2], [13.3, 318.0, 4.8], [19.6, 319.2, 5.0], [25.8, 320.1, 5.0], [31.9, 320.7, 4.7], [37.9, 320.7, 4.0], [44, 320.1, 3.2], [50, 318.9, 2.3]];
const SOFT_BROW = [[9.8, 319.9, 2.7], [16.2, 319.9, 3.5], [22.7, 320.5, 3.7], [29, 321, 3.7], [35, 320.9, 3.7], [40.6, 320, 3.0], [46.1, 319.7, 2.0], [50.7, 319.3, 1.5]];
/**
 * The line of the brows of `hair`. `browSpacing` moves their inner ends and leaves the tails: at -1 they reach over the
 * middle and have grown together, at 1 they stand 14 mm further apart than usual.
 */
export function browLineOf({ browStyle, browLine, browSpacing = 0 } = {}) {
  const line = browLine ?? (browStyle === 'soft' ? SOFT_BROW : USUAL_BROW);
  const by = clamp(browSpacing, -1, 1), inwards = by < 0 ? by * (line[0][0] + 4) : by * 7;
  return inwards ? line.map(([x, y, half], k) => [x + inwards * (1 - k / (line.length - 1)) ** 1.5, y, half]) : line;
}

/** How dense a brow is at `u` along it (0 by the nose, 1 at the end of the tail), 1 at most */
const browDensity = (u) => smoothstep(-0.05, 0.22, u) * mixNum(1, 0.16, clamp((u - 0.32) / 0.62, 0, 1));

export function createHairSystem() {
  const group = new THREE.Group();
  group.name = 'hairSystem';

  // Head-attached sub-group driven purely by GPU matrix copy (0 ms CPU per frame!)
  const scalpHair = createGroomHair();
  const beardHair = createGroomHair({ beard: true });
  group.add(scalpHair.group, beardHair.group);

  // Approved strand materials for eyebrows & eyelashes
  const browMat = makeStrandMaterial({
    name: 'browStrandsSoft', opacity: 0.80, rootDarken: 0.85, rootFade: 0.12,
    tipFadeStart: 0.30, tipFadeStrength: 0.95, sheen: 0.10, trtGain: 0.22, ttGain: 0.12,
    minPxWidth: 1.9, minCovScale: 0.10, diffuseGain: 0.84, ambientGain: 0.84, colorJitter: 0.45, tipLight: 0.8,
  });
  const lashMat = makeStrandMaterial({
    name: 'lashStrandsSoft', opacity: 0.80, rootDarken: 0.85, rootFade: 0.10,
    tipFadeStart: 0.30, tipFadeStrength: 0.92, sheen: 0.20, trtGain: 0.14, ttGain: 0.08,
    minPxWidth: 1.9, minCovScale: 0.17, diffuseGain: 0.72, ambientGain: 0.68, colorJitter: 0.14,
    isLash: true, tipLight: 1,
  });

  let lastDeformVersion = -1;
  let currentBrowKey = '';
  let browLine = USUAL_BROW;
  let currentLashLength = null;
  let ready = false;

  // Scratch vectors & matrices
  const pRoot = new THREE.Vector3();
  const nRoot = new THREE.Vector3();
  const pCur = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const arcTan = new THREE.Vector3();
  const side = new THREE.Vector3();
  const surfNorm = new THREE.Vector3();
  const headQuat = new THREE.Quaternion();
  const toHead = new THREE.Matrix4();
  const upVec = new THREE.Vector3(0, 1, 0);
  const upDir = new THREE.Vector3();
  const tmpA = new THREE.Vector3();
  const tmpKeyDir = new THREE.Vector3();
  const tmpLashBase = new THREE.Color('#080707');

  let started = false, gone = false;
  const readyPromise = (async function start() {
    try {
      const resp = await fetch('./assets/hair/manifest.json');
      if (!resp.ok) throw new Error(`manifest HTTP ${resp.status}`);
      const manifest = await resp.json();
      scalpHair.start(manifest);
      beardHair.start(manifest);
      started = true;
    } catch (err) {
      console.error('[HairSystem] Failed to load hair assets:', err);
      setTimeout(() => gone || start(), 5000); // as for a style: it may be tried again
    }
    ready = true;
  })();

  // ---------------------------------------------------------------------------
  // Eyebrows. Where they lie and how dense they are is the median of 90 scanned people (USUAL_BROW):
  // darkest a third of the way out, then thinner and thinner to a tail of single hairs. Low hairs grow up and out,
  // high ones out and down, and they meet along a ridge a little above the middle.
  // ---------------------------------------------------------------------------
  const browMeshRef = { mesh: null };
  const browStrokes = [];
  const browBound = { line: null, at: null };
  const [browPtsL, browPtsR, browNormsL, browNormsR] = [0, 1, 2, 3].map(() => Array.from({ length: 14 }, () => new THREE.Vector3()));

  function initBrows() {
    const rng = mulberry32(4242), either = () => rng() + rng() - 1;      // -1 to 1, mostly near 0
    // Share of the hairs that grow inside each place along the brow
    const grown = [0];
    for (let k = 1; k <= 200; k++) grown.push(grown[k - 1] + browDensity((k - 0.5) / 200));
    for (const sideIdx of [0, 1]) {
      let left = 0, tuft = null, tufts = rng();
      for (let i = 0; i < BROW_COUNT_PER_SIDE; i++) {
        // They stand in tufts of a few hairs that lean the same way
        if (left-- <= 0) {
          left = Math.floor(7 * rng() ** 1.5);
          // (one golden step from the last, not by chance alone, which left bare gaps)
          tufts = (tufts + 0.618034) % 1;
          const want = tufts * grown[200], k = grown.findIndex((g) => g >= want);
          // (a whole tuft outside the brow looks like a speck: only single hairs stray there)
          const off = (rng() + rng() + rng() - 1.5) * 0.95;
          tuft = { u: Math.max(0, k - rng()) / 200, v: off / (1 + (off / 0.85) ** 6) ** (1 / 6), tilt: 0.20 * either(), bend: either() };
        }
        const stray = rng() < 0.10 ? 1 : 0, young = rng() < 0.35 ? 0.35 + 0.45 * rng() : 1;
        const u = clamp(tuft.u + 0.028 * either(), 0, 1), v = tuft.v + 0.22 * either() + stray * 0.8 * either();
        // The angle to the brow's own line: the first hairs stand up, and further out the low ones still rise to meet the high
        const low = mixNum(1.32, mixNum(0.72, 0.12, smoothstep(0.35, 1.0, u)), smoothstep(0.02, 0.30, u));
        const high = mixNum(1.05, -0.10, smoothstep(0.02, 0.34, u));
        const turn = mixNum(low, high, smoothstep(-0.55, 0.75, v)) + tuft.tilt + 0.26 * either() + 0.5 * stray * either();
        const bend = 0.7 * tuft.bend + 0.5 * either();
        browStrokes.push({
          sideIdx, u, v,
          length: 0.0092 * mixNum(0.62, 1, smoothstep(0, 0.25, u)) * (1 - 0.38 * smoothstep(0.62, 1, u)) * (0.66 + 0.40 * rng()) * young * (1 - 0.45 * stray),
          width: mixNum(0.000055, 0.000110, rng()) * (0.6 + 0.4 * young) * (1 - 0.45 * stray),
          // Which way each bit of it goes, along the line and across it: they bow over towards the line, some more than others
          ways: Array.from({ length: BROW_SEGMENTS + 1 }, (_, s) => {
            const t = s / BROW_SEGMENTS, angle = turn * (1 - 0.45 * t) + 0.22 * bend * (t - 0.3);
            return [Math.cos(angle), Math.sin(angle), 0.10 - 0.22 * t, mixNum(1, 0.18, t ** 1.4)];
          }),
          rand: rng(),
          tipAO: mixNum(0.76, 1.0, rng()),
        });
      }
    }
    const geom = createStrandGeometry(browStrokes.length, BROW_SEGMENTS);
    for (let i = 0; i < browStrokes.length; i++) {
      setStrandMeta(geom, i, BROW_SEGMENTS, browStrokes[i].rand, browStrokes[i].tipAO);
    }
    const mesh = new THREE.Mesh(geom, browMat);
    mesh.name = 'eyebrows';
    mesh.matrixAutoUpdate = false;
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.renderOrder = 3;
    // For a file: where the head holds them, and with half of the points along each hair
    mesh.userData.bakeExport = () => {
      const { position, normal } = geom.attributes, rings = [0, 2, BROW_SEGMENTS], out = new THREE.BufferGeometry(), index = [];
      const keep = browStrokes.flatMap((_, c) => rings.flatMap((s) => [0, 1].map((e) => c * BROW_VERTS + s * 2 + e)));
      for (const [name, from] of [['position', position], ['normal', normal]]) {
        out.setAttribute(name, new THREE.BufferAttribute(Float32Array.from({ length: keep.length * 3 }, (_, i) => from.array[keep[Math.floor(i / 3)] * 3 + (i % 3)]), 3));
      }
      for (let c = 0; c < browStrokes.length; c++) for (let s = 0; s < rings.length - 1; s++) {
        const v = (c * rings.length + s) * 2;
        index.push(v, v + 1, v + 2, v + 1, v + 3, v + 2);
      }
      return { geometry: out.setIndex(index).applyMatrix4(mesh.matrix) };
    };
    group.add(mesh);
    browMeshRef.mesh = mesh;
  }
  initBrows();

  function updateBrows(origPos, origNorm, style, thickness, headMatrix, shape = [0, 0, 0], line, bind, anew) {
    const browMesh = browMeshRef.mesh;
    if (!browMesh || browStrokes.length === 0) return;
    // They stand in the axes of the head, so that only a brow that moves on it has to be reckoned again
    browMesh.matrix.copy(headMatrix);
    browMesh.updateMatrixWorld(true);
    toHead.copy(headMatrix).invert();
    upDir.copy(upVec);

    if (browBound.line !== line) {
      browBound.line = line;
      browBound.at = [1, -1].map((side) => browPtsL.map((_, i, { length }) => {
        const f = (i / (length - 1)) * (line.length - 1), k = Math.min(line.length - 2, Math.floor(f));
        const [x, y] = [0, 1].map((q) => 0.001 * mixNum(line[k][q], line[k + 1][q], f - k));
        return bind(side * x, y);
      }));
    }
    for (const [pts, norms, bound] of [[browPtsL, browNormsL, browBound.at[0]], [browPtsR, browNormsR, browBound.at[1]]]) {
      bound.forEach((at, i) => {
        if (!at) return;
        pts[i].set(0, 0, 0);
        norms[i].set(0, 0, 0);
        at.verts.forEach((v, j) => {
          pts[i].addScaledVector(tmpA.fromArray(origPos, v * 3), at.weights[j]);
          norms[i].addScaledVector(tmpA.fromArray(origNorm, v * 3), at.weights[j]);
        });
        pts[i].applyMatrix4(toHead);
        norms[i].transformDirection(toHead);
      });
    }
    const knots = [...browPtsL, ...browPtsR], ways = [...browNormsL, ...browNormsR];
    if (!anew && knots.every((p, i) => p.distanceTo(browBound.knots[i]) < 0.00006 && ways[i].distanceTo(browBound.ways[i]) < 0.01)) return;
    browBound.knots = knots.map((p) => p.clone());
    browBound.ways = ways.map((n) => n.clone());
    // Height of the hair against the head model at the inner, middle and outer brow, in mm
    for (const [pts, norms] of [[browPtsL, browNormsL], [browPtsR, browNormsR]]) {
      pts.forEach((p, i) => {
        const u = (2 * i) / (pts.length - 1);
        const k = u < 1 ? 0 : 1;
        // Along the skin, not straight up through it
        tmpA.copy(upDir).addScaledVector(norms[i], -upDir.dot(norms[i]));
        p.addScaledVector(tmpA, 0.001 * mixNum(shape[k], shape[k + 1], u - k));
      });
    }

    const styleHeight = style === 'thick' ? 1.38 : style === 'thin' ? 0.58 : style === 'arched' ? 0.96 : 1.0;
    const thickMul = clamp(thickness ?? 1.0, 0.5, 1.6) * styleHeight;
    const soft = style === 'soft';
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

      const k = Math.min(line.length - 2, Math.floor(u * (line.length - 1)));
      const halfBand = thickMul * 0.001 * mixNum(line[k][2], line[k + 1][2], u * (line.length - 1) - k);
      const archLift = style === 'arched' ? Math.sin(u * Math.PI) * 0.0034 * smoothstep(0.10, 0.88, u) : 0.0;

      tmpA.crossVectors(nRoot, arcTan);
      if (tmpA.lengthSq() < 1e-6) tmpA.copy(upDir); else tmpA.normalize();
      if (tmpA.dot(upDir) < 0) tmpA.negate();

      pRoot.addScaledVector(nRoot, 0.0003);
      pRoot.addScaledVector(tmpA, st.v * halfBand);
      pRoot.addScaledVector(upDir, archLift);

      const step = (st.length * (style === 'thick' ? 1.16 : 1)) / BROW_SEGMENTS;
      // The first hairs of a soft brow are sparse and fine, so it has no blunt inner edge
      const start = soft ? mixNum(st.rand < 0.45 ? 0 : 0.45, 1, smoothstep(0, 0.17, u + (st.rand - 0.5) * 0.05)) : 1;
      const vBase = c * BROW_VERTS;
      pCur.copy(pRoot);
      for (let s = 0; s <= BROW_SEGMENTS; s++) {
        const [along, across, off, thin] = st.ways[s];
        tangent.copy(arcTan).multiplyScalar(along).addScaledVector(tmpA, across).addScaledVector(nRoot, off).normalize();
        if (s > 0) pCur.addScaledVector(tangent, step);
        side.crossVectors(tangent, nRoot);
        if (side.lengthSq() < 1e-6) side.copy(upDir); else side.normalize();
        const fullW = start * st.width * thin;
        writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, vBase + s * 2, pCur, side, fullW * 0.5, fullW, nRoot, tangent);
      }
    }
    geom.attributes.position.needsUpdate = true;
    geom.attributes.aCenter.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.attributes.aWidth.needsUpdate = true;
  }

  // ---------------------------------------------------------------------------
  // Eyelashes: they grow out of the front corner of each lid (rig/lids.js) and stand in its axes, so they follow it
  // in a blink, on every head
  // ---------------------------------------------------------------------------
  const lashMeshRef = { mesh: null };
  const lashStrokes = [];

  function initLashes() {
    const rng = mulberry32(9011), either = () => rng() + rng() - 1;      // -1 to 1, mostly near 0
    for (const eye of [0, 1]) for (const lid of ['upper', 'lower']) {
      const upper = lid === 'upper', count = upper ? UPPER_LASH_COUNT : LOWER_LASH_COUNT;
      const [from, to] = upper ? [0.12, 0.97] : [0.19, 0.95];
      // They grow in uneven tufts of a few hairs, with gaps of all sizes between them
      const tufts = [], at = [];
      let place = 0;
      while (at.length < count) {
        const size = Math.min(count - at.length, 1 + Math.floor((upper ? 7 : 5) * rng() ** 1.3)), first = place;
        for (let k = 0; k < size; k++) { at.push({ place, tuft: tufts.length }); place += 0.35 + 0.75 * rng(); }
        tufts.push({ middle: (first + at[at.length - 1].place) / 2, gather: 0.4 + 1.1 * rng(), long: 0.66 + 0.42 * rng(), sweep: either(), curl: either(), start: either() });
        place += 0.2 + 1.7 * rng() ** 2;
      }
      const along = (p) => from + (p / at[at.length - 1].place) * (to - from);
      for (const { place: p, tuft } of at) {
        const T = tufts[tuft], s = along(p);
        // About every third is still growing: shorter, thinner and straighter. A few go their own way across the others
        const young = rng() < (upper ? 0.30 : 0.36) ? 0.32 + 0.45 * rng() : 1, stray = rng() < 0.12 ? 1 : 0;
        const long = T.long * (0.86 + 0.24 * rng()) * young, thick = (0.62 + 0.38 * rng()) * (0.45 + 0.55 * young);
        lashStrokes.push({
          eye, lid, upper, s, long,
          lean: (along(T.middle) - s) * (stray ? -0.6 : T.gather) * (upper ? 1 : 0.8),
          row: (upper ? 2.5 : 1.9) * rng() - 1,  // they stand in two or three uneven rows
          sweep: (upper ? 0.22 : 0.12) * T.sweep + (upper ? 0.11 : 0.16) * either() + 0.40 * stray * either(),
          bow: (upper ? 0.16 : 0.42) * either(),      // bent sideways
          curl: (1 + 0.22 * T.curl + 0.28 * either()) * (0.55 + 0.45 * young),
          start: 0.15 * T.start + (upper ? 0.20 : 0.14) * either() + 0.10 * stray * either(),
          width: (upper ? 0.000180 : 0.000072) * thick,
          rand: rng(), tipAO: mixNum(0.88, 1.0, rng()),
        });
      }
    }
    const geom = createStrandGeometry(lashStrokes.length, LASH_SEGMENTS);
    lashStrokes.forEach((ls, i) => setStrandMeta(geom, i, LASH_SEGMENTS, ls.rand, ls.tipAO));
    const mesh = new THREE.Mesh(geom, lashMat);
    mesh.name = 'eyelashes';
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.renderOrder = 4;
    group.add(mesh);
    lashMeshRef.mesh = mesh;
  }
  initLashes();

  const lashE = new THREE.Vector3(), lashU = new THREE.Vector3(), lashL = new THREE.Vector3(), lashNext = new THREE.Vector3();

  function updateLashes(headMatrix, gnmModel, length = 1) {
    const { eyes, points } = gnmModel.getLashLines();
    const geom = lashMeshRef.mesh.geometry;
    const posArr = geom.attributes.position.array;
    const ctrArr = geom.attributes.aCenter.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;
    const widArr = geom.attributes.aWidth.array;
    headQuat.setFromRotationMatrix(headMatrix);

    lashStrokes.forEach((ls, n) => {
      const line = eyes[ls.eye][ls.lid];
      let i = 1;
      while (i < line.length - 1 && line[i].s < ls.s) i++;
      const a = line[i - 1], b = line[i], f = clamp((ls.s - a.s) / (b.s - a.s), 0, 1);
      const at = (k, row, out) => out.fromArray(points, (k.point + row) * 3);
      const row = Math.floor(ls.row), share = ls.row - row;
      const root = (k, out) => at(k, row, out).lerp(at(k, row + 1, tmpA), share);
      root(a, pCur).lerp(root(b, lashNext), f);
      root(b, lashL).sub(root(a, lashNext)).normalize();
      lashE.fromArray(a.e).lerp(tmpA.fromArray(b.e), f).applyQuaternion(headQuat).normalize();
      lashU.fromArray(a.u).lerp(tmpA.fromArray(b.u), f).applyQuaternion(headQuat).normalize();

      const mid = Math.sin(Math.PI * ls.s), outer = smoothstep(0.42, 0.78, ls.s);
      // The last ones by the outer corner spread like a fan, finer and shorter: laid along the lid they were a black wedge
      const last = ls.upper ? smoothstep(0.74, 0.95, ls.s) : 0;
      const long = length * ls.long * (1 - 0.22 * last) * (ls.upper ? 1 : 0.45 + 0.55 * smoothstep(0.2, 0.45, ls.s)) * (ls.upper ? 0.0046 + 0.0036 * mid + 0.0024 * ls.s : 0.0046 + 0.0032 * mid + 0.0024 * ls.s);
      const step = long / LASH_SEGMENTS, down = smoothstep(0.25, 0.85, a.closed + (b.closed - a.closed) * f);      // from a shut lid they hang, and one sees them from above their bow
      const sweep = mixNum(-0.42, 0.62, ls.s) - (ls.upper ? 0.16 * outer + 0.30 * last : 0) + ls.sweep * (1 + 0.8 * outer);
      for (let s = 0; s <= LASH_SEGMENTS; s++) {
        const t = s / LASH_SEGMENTS;
        // From the edge of the lid: first out and a little towards the eye's opening, then in a bow away from it
        const turn = ls.upper ? Math.max(-0.50, -0.14 - 0.06 * outer + 0.16 * last - 0.18 * down + (1 + 0.8 * last) * ls.start) + (0.98 - 0.59 * down) * ls.curl * t ** 1.5 - 0.34 * down : Math.max(-0.26, -0.18 + 0.20 * smoothstep(0.50, 0.92, ls.s) + 1.2 * ls.start) + 0.52 * ls.curl * t ** 1.1;
        tangent.copy(lashE).multiplyScalar(Math.cos(turn)).addScaledVector(lashU, Math.sin(turn))
          .addScaledVector(lashL, sweep * (0.7 + 0.3 * t) + ls.lean * (9 + 8 * down) * t + ls.bow * (2 * t - 1)).normalize();
        if (s > 0) pCur.addScaledVector(tangent, step);
        side.crossVectors(tangent, lashU);
        if (side.lengthSq() < 1e-6) side.copy(lashL); else side.normalize();
        surfNorm.crossVectors(side, tangent).normalize();
        // Thickest a little way out, then thinner and thinner to a point
        const fullW = ls.width * (1 - 0.35 * last) * (0.78 + 0.22 * smoothstep(0, 0.22, t)) * (1 - 0.90 * smoothstep(0.22, 1.05, t));
        writeVertexPair(posArr, ctrArr, normArr, tanArr, widArr, n * LASH_VERTS + s * 2, pCur, side, fullW * 0.5, fullW, surfNorm, tangent);
      }
    });
    geom.attributes.position.needsUpdate = true;
    geom.attributes.aCenter.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.attributes.aWidth.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  // The lower lashes stand out over the skin, and the thin shadows they throw on it are what shows that from the front.
  // The lamps' own shadow maps are far too coarse for a hair, so each lash is followed along the key light down to the
  // skin (the ring of rig/lids.js) and drawn there as a soft streak, wider and fainter the further it falls.
  const lashShade = { strokes: lashStrokes.map((l, n) => ({ ...l, n })).filter((l) => !l.upper), key: new THREE.Vector3(), mesh: null };
  {
    const points = lashShade.strokes.length * (LASH_SEGMENTS + 1) * 3, index = [];
    for (let v = 0; v < points; v += 3) if ((v / 3 + 1) % (LASH_SEGMENTS + 1)) for (const k of [0, 1]) index.push(v + k, v + k + 1, v + k + 3, v + k + 1, v + k + 4, v + k + 3);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(points * 3), 3));
    geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(points * 4), 4));
    geom.setIndex(index);
    const mesh = lashShade.mesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial({
      name: 'lashShadow', vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
    }));
    mesh.name = 'lashShadow';
    mesh.renderOrder = 3;
    mesh.frustumCulled = false;
    mesh.userData.exportSkip = true;
    group.add(mesh);
  }

  function shadeUnderLashes(gnmModel, key, share) {
    const { eyes, points, normals } = gnmModel.getLashLines(), { mesh, strokes } = lashShade;
    const centres = lashMeshRef.mesh.geometry.attributes.aCenter.array, pos = mesh.geometry.attributes.position.array, col = mesh.geometry.attributes.color.array;
    const across = lashL.set(0, 1, 0.001).cross(key).normalize(), down = lashU.crossVectors(across, key).normalize();
    if (down.y > 0) down.negate();
    const at = tmpA, skin = pRoot, normal = nRoot, before = pCur, along = tangent, ROWS = LID_ROWS - LASH_ROW;
    // The strip of skin below each lower lid as the light sees it: how far down and how far along the lid each point lies
    const strips = eyes.map(({ lower: line }) => {
      const low = new Float32Array(line.length * ROWS), aside = new Float32Array(line.length * ROWS);
      line.forEach(({ point }, c) => {
        for (let r = 0; r < ROWS; r++) {
          const p = (point + r) * 3, x = points[p], y = points[p + 1], z = points[p + 2];
          low[c * ROWS + r] = x * down.x + y * down.y + z * down.z;
          aside[c * ROWS + r] = x * across.x + y * across.y + z * across.z;
        }
      });
      return { line, low, aside };
    });
    strokes.forEach((ls, m) => {
      const { line, low, aside } = strips[ls.eye], end = line.length - 1.001;
      // A place on the strip: `u` along the lid, `row` down from its edge, both with decimals
      const mix = (u, row, value) => {
        const c = Math.floor(u), r = Math.floor(row), f = u - c, g = row - r, i = c * ROWS + r;
        return (value[i] * (1 - f) + value[i + ROWS] * f) * (1 - g) + (value[i + 1] * (1 - f) + value[i + ROWS + 1] * f) * g;
      };
      const spot = (u, row, from, out) => {
        const c = Math.floor(u), r = Math.floor(row), p = (line[c].point + r) * 3, q = (line[c + 1].point + r) * 3, f = u - c, g = row - r;
        const x = (k) => (from[p + k] * (1 - f) + from[q + k] * f) * (1 - g) + (from[p + 3 + k] * (1 - f) + from[q + 3 + k] * f) * g;
        return out.set(x(0), x(1), x(2));
      };
      let c = 1, r = 2;
      while (c < line.length - 1 && line[c].s < ls.s) c++;
      let u = clamp(c - 1 + (ls.s - line[c - 1].s) / (line[c].s - line[c - 1].s), 0, end);
      for (let s = 0; s <= LASH_SEGMENTS; s++) {
        at.fromArray(centres, (ls.n * LASH_VERTS + s * 2) * 3);
        const falling = at.dot(down), beside = at.dot(across);
        // Down the skin until it passes the ray of light, then along the lid to where the ray meets it
        let row = r;
        for (let tries = 0; tries < 4; tries++) {
          while (r > 2 && mix(u, r - 1, low) >= falling) r--;
          while (r < ROWS - 2 && mix(u, r, low) < falling) r++;
          const over = mix(u, r, low), under = mix(u, r - 1, low);
          row = clamp(r - clamp((over - falling) / (over - under || 1), 0, 1), 0, ROWS - 1.001);
          const a = Math.max(0, u - 0.5), b = Math.min(end, u + 0.5), way = (mix(b, row, aside) - mix(a, row, aside)) / (b - a);
          const move = clamp((mix(u, row, aside) - beside) / (Math.abs(way) > 1e-6 ? way : 1), -2, 2);
          u = clamp(u - move, 0, end);
          if (Math.abs(move) < 0.02) break;
        }
        spot(u, row, points, skin); spot(u, row, normals, normal).normalize();
        const falls = at.sub(skin).dot(key), t = s / LASH_SEGMENTS, misses = at.addScaledVector(key, -falls).length();
        skin.addScaledVector(normal, 0.00004);
        if (s > 0) along.copy(skin).sub(before); else along.copy(down);
        before.copy(skin);
        side.crossVectors(along, normal).normalize();
        const wide = 0.00010 + 0.16 * Math.max(0, falls);
        // (none where the light only grazes the skin: there it runs far along it or finds no skin to fall on)
        const lit = smoothstep(0.12, 0.55, key.dot(normal)) * (1 - smoothstep(0.0001, 0.0004, misses)) * smoothstep(0, 4, ROWS - 1 - row);
        const dark = LASH_SHADE * share * (ls.width / 0.00007) * (0.00016 / (wide + 0.00006)) * lit * (1 - 0.7 * t * t) * (falls > -0.0002 ? 1 : 0);
        const v = m * (LASH_SEGMENTS + 1) * 3 + s * 3;
        for (let k = 0; k < 3; k++) {
          const o = (k - 1) * wide;
          pos[(v + k) * 3] = skin.x + side.x * o; pos[(v + k) * 3 + 1] = skin.y + side.y * o; pos[(v + k) * 3 + 2] = skin.z + side.z * o;
          col[(v + k) * 4] = 0.050; col[(v + k) * 4 + 1] = 0.016; col[(v + k) * 4 + 2] = 0.010; col[(v + k) * 4 + 3] = k === 1 ? dark : 0;
        }
      }
    });
    mesh.geometry.attributes.position.needsUpdate = true;
    mesh.geometry.attributes.color.needsUpdate = true;
    lashShade.key.copy(key);
    lashShade.share = share;
  }

  // ---------------------------------------------------------------------------
  // Per-frame update
  // ---------------------------------------------------------------------------
  function update(hairState, gnmModel, keyLightDir, lights) {
    if (!gnmModel) return;

    const style = hairState?.style ?? 'shortTextured';
    const hairColorHex = hairState?.color ?? '#4a382c';
    const gray = clamp(hairState?.gray ?? 0, 0, 1);
    const density = clamp(hairState?.density ?? 1.0, 0.35, 1.5);
    const browStyle = hairState?.browStyle ?? 'natural';
    const browThickness = hairState?.browThickness ?? 1.0;
    const browShape = hairState?.browShape ?? [0, 0, 0];
    const browColorHex = hairState?.browColor ?? hairColorHex;
    const beardStyle = hairState?.beardStyle ?? 'none';
    const beardColorHex = hairState?.beardColor ?? hairColorHex;
    const beardDensity = clamp(hairState?.beardDensity ?? 1.0, 0.35, 1.5);

    const headMatrix = gnmModel.getHeadMatrix();

    // Resolve key light direction
    let hasKey = false;
    if (keyLightDir) {
      if (Array.isArray(keyLightDir)) tmpKeyDir.set(keyLightDir[0], keyLightDir[1], keyLightDir[2]);
      else tmpKeyDir.copy(keyLightDir);
      if (tmpKeyDir.lengthSq() > 1e-8) { tmpKeyDir.normalize(); hasKey = true; }
    }

    scalpHair.update({ style, color: hairColorHex, gray, density }, gnmModel, lights);

    const stubble = beardStyle === 'none' || beardStyle === 'stubble' ? hairState?.stubble ?? 0 : 0;
    beardHair.update(stubble > 0.02
      ? { style: 'stubble', color: hairState.stubbleColor, gray, density: 0.3 + 0.7 * stubble, trim: 0.0004 + 0.0016 * stubble }
      : { style: beardStyle, color: beardColorHex, gray: Math.min(1, gray * 1.08), density: beardDensity }, gnmModel, lights);

    // Sync brow & lash materials
    browMat.uniforms.uColor.value.set(browColorHex);
    browMat.uniforms.uGray.value = gray * 0.72;
    lashMat.uniforms.uColor.value.set(hairColorHex).lerp(tmpLashBase, 0.76);
    lashMat.uniforms.uGray.value = gray * 0.4;
    if (hasKey) {
      browMat.uniforms.uKeyDir.value.copy(tmpKeyDir);
      lashMat.uniforms.uKeyDir.value.copy(tmpKeyDir);
    }

    const origPos = gnmModel.getDeformedOrigVertices();
    const origNorm = gnmModel.getDeformedOrigNormals();
    const deformVersion = gnmModel.getDeformVersion ? gnmModel.getDeformVersion() : -1;
    const meshDeformed = deformVersion !== lastDeformVersion;
    const nextBrowKey = `${browStyle}_${browThickness.toFixed(2)}_${browShape.join()}_${hairState?.browSpacing ?? 0}_${hairState?.browLine}`;
    const browKeyChanged = nextBrowKey !== currentBrowKey;

    if (browKeyChanged) browLine = browLineOf(hairState ?? {});
    if (meshDeformed || browKeyChanged) {
      updateBrows(origPos, origNorm, browStyle, browThickness, headMatrix, browShape, browLine, gnmModel.bindSkinPoint, browKeyChanged);
      currentBrowKey = nextBrowKey;
    }
    const lashLength = clamp(hairState?.lashLength ?? 1, 0.2, 1.5);
    if (meshDeformed || lashLength !== currentLashLength) {
      currentLashLength = lashLength;
      updateLashes(headMatrix, gnmModel, lashLength);
      lashShade.key.set(0, 0, 0);
    }
    const keyPower = lights?.key?.intensity ?? 2.4, share = keyPower / (keyPower + (lights?.fill?.intensity ?? 1) + (lights?.envIntensity ?? 0.85) || 1);
    if (hasKey && (share !== lashShade.share || lashShade.key.distanceToSquared(tmpKeyDir) > 1e-6)) shadeUnderLashes(gnmModel, tmpKeyDir, share);

    lastDeformVersion = deformVersion;
  }

  function dispose() {
    gone = true;
    scalpHair.dispose();
    beardHair.dispose();
    browMeshRef.mesh?.geometry.dispose();
    lashMeshRef.mesh?.geometry.dispose();
    lashShade.mesh.geometry.dispose();
    lashShade.mesh.material.dispose();
    browMat.dispose();
    lashMat.dispose();
  }

  return {
    group,
    update,
    dispose,
    // Resolves when the assets in use can be drawn (await it after changing hairstyle)
    waitForReady: async () => {
      await readyPromise;
      let asked;
      do { // another hairstyle may be asked for while the beard loads
        asked = scalpHair.getAsked() + beardHair.getAsked();
        await Promise.all([scalpHair.ready(), beardHair.ready()]);
        scalpHair.refresh();
        beardHair.refresh();
      } while (asked !== scalpHair.getAsked() + beardHair.getAsked());
      // As it is now: one that failed may have come while the other loaded
      return started && !gone && !scalpHair.getMissing() && !beardHair.getMissing();
    },
    /** What could not be loaded, in words, after `waitForReady` has answered false. */
    getMissing: () => [['hairstyle', scalpHair], ['beard', beardHair]].filter(([, h]) => h.getMissing()).map(([what, h]) => `the ${what} "${h.getMissing()}"`).join(' and ') || 'the hair',
    scalpHair,
    getShade: scalpHair.getShade,
    /** Where each lash starts and ends, for the checks. */
    getLashRoots: () => {
      const c = lashMeshRef.mesh.geometry.attributes.aCenter.array;
      return lashStrokes.map((l, n) => ({ eye: l.eye, lid: l.lid, s: l.s, at: [...c.subarray(n * LASH_VERTS * 3, n * LASH_VERTS * 3 + 3)], tip: [...c.subarray((n + 1) * LASH_VERTS * 3 - 3, (n + 1) * LASH_VERTS * 3)] }));
    },
    isReady: () => ready,
  };
}
