/**
 * Avatar Studio — hair, beard, brows and lashes.
 *
 * Scalp hair: grown locks on the GPU (./groomHair.js).
 * Beards: the same, grown from the face and following its skin.
 * Brows and lashes: camera-facing strands, rebuilt when the face deforms.
 */
import * as THREE from 'three';
import { createGroomHair } from './groomHair.js';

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

const EXPORT_UV_U0 = 0.04;
const EXPORT_UV_U1 = 0.20;
const EXPORT_UV_V0 = 0.78;
const EXPORT_UV_V1 = 0.98;

const BROW_SEGMENTS = 3;
const BROW_VERTS = (BROW_SEGMENTS + 1) * 2;
const BROW_COUNT_PER_SIDE = 520;

const LASH_SEGMENTS = 4;
const LASH_VERTS = (LASH_SEGMENTS + 1) * 2;
const UPPER_LASH_COUNT = 165;
const LOWER_LASH_COUNT = 112;

const FALLBACK_EYE_LEFT = new THREE.Vector3(0.03085, 0.30314, 0.1055);
const FALLBACK_EYE_RIGHT = new THREE.Vector3(-0.03085, 0.30314, 0.1055);
const FALLBACK_EYE_RADIUS = 0.0132;
const LIVE_EYE_CLAMP_BASE_RADIUS = 0.0142;
const EYE_CLEARANCE_PAD = 0.0020;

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
        vec3 viewDir = toCam / max(length(toCam), 1e-4);
        vec3 rightDir = cross(T, viewDir);
        float rLen = length(rightDir);
        if (rLen < 1e-4) {
          rightDir = cross(T, abs(T.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0));
          rLen = max(length(rightDir), 1e-5);
        }
        rightDir /= rLen;

        vec4 clipCenter = projectionMatrix * viewMatrix * vec4(aCenter, 1.0);
        float projY = max(abs(projectionMatrix[1][1]), 1e-4);
        float worldPerPx = (2.0 * max(clipCenter.w, 1e-4)) / (projY * max(uViewportHeight, 120.0));
        float minW = worldPerPx * uMinPxWidth;
        float effW = max(aWidth, minW);
        vCovScale = clamp(aWidth / max(effW, 1e-6), uMinCovScale, 1.0);

        vec3 worldPos = aCenter + rightDir * (aSideSign * effW * 0.5);
        vWorldPos = worldPos;
        vMacroNorm = normalize(length(normal) > 1e-5 ? normal : vec3(0.0, 1.0, 0.0));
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

function dedupeSequential(indices) {
  const out = [];
  for (let i = 0; i < indices.length; i++) {
    if (out.length === 0 || out[out.length - 1] !== indices[i]) out.push(indices[i]);
  }
  return out;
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

export function createHairSystem(argA, argB) {
  const aIsModel = Boolean(argA && (argA.anchors || argA.scalp));
  const anchorsOrModel = aIsModel ? argA : argB;
  const anchors = anchorsOrModel?.anchors ?? anchorsOrModel;

  const group = new THREE.Group();
  group.name = 'hairSystem';

  // Head-attached sub-group driven purely by GPU matrix copy (0 ms CPU per frame!)
  const scalpHair = createGroomHair();
  const beardHair = createGroomHair({ beard: true });
  group.add(scalpHair.group, beardHair.group);

  // Approved strand materials for eyebrows & eyelashes
  const browMat = makeStrandMaterial({
    name: 'browStrandsSoft', opacity: 0.74, rootDarken: 0.80, rootFade: 0.10,
    tipFadeStart: 0.55, tipFadeStrength: 0.92, sheen: 0.18, trtGain: 0.22, ttGain: 0.12,
    minPxWidth: 1.9, minCovScale: 0.16, diffuseGain: 0.84, ambientGain: 0.84, colorJitter: 0.24,
  });
  const lashMat = makeStrandMaterial({
    name: 'lashStrandsSoft', opacity: 0.60, rootDarken: 0.85, rootFade: 0.04,
    tipFadeStart: 0.58, tipFadeStrength: 0.86, sheen: 0.20, trtGain: 0.14, ttGain: 0.08,
    minPxWidth: 1.9, minCovScale: 0.17, diffuseGain: 0.72, ambientGain: 0.68, colorJitter: 0.14,
    isLash: true,
  });

  let lastDeformVersion = -1;
  let currentBrowKey = '';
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
  const flowDir = new THREE.Vector3();
  const headQuat = new THREE.Quaternion();
  const upVec = new THREE.Vector3(0, 1, 0);
  const fwdVec = new THREE.Vector3(0, 0, 1);
  const rightVec = new THREE.Vector3(1, 0, 0);
  const upDir = new THREE.Vector3();
  const fwdDir = new THREE.Vector3();
  const rightDir = new THREE.Vector3();
  const tmpA = new THREE.Vector3();
  const tmpKeyDir = new THREE.Vector3();
  const tmpLashBase = new THREE.Color('#080707');
  const tmpEyeL1 = new THREE.Vector3();
  const tmpEyeR1 = new THREE.Vector3();
  const tmpEyeL2 = new THREE.Vector3();
  const tmpEyeR2 = new THREE.Vector3();

  const readyPromise = (async () => {
    try {
      const resp = await fetch('./assets/hair/manifest.json');
      if (!resp.ok) throw new Error(`manifest HTTP ${resp.status}`);
      const manifest = await resp.json();
      scalpHair.start(manifest);
      beardHair.start(manifest);
    } catch (err) {
      console.error('[HairSystem] Failed to load hair assets:', err);
    }
    ready = true;
  })();

  // ---------------------------------------------------------------------------
  // Kept: Approved 520 feathered eyebrow strands
  // ---------------------------------------------------------------------------
  const browMeshRef = { mesh: null };
  const browStrokes = [];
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
        const r = rng();
        const u = 0.93 * clamp(Math.pow((i + r * 0.85) / BROW_COUNT_PER_SIDE, 1.22), 0.0, 1.0); // sparser towards the temple
        const vJitter = clamp((rng() + rng() - 1.0) * 1.15, -1.0, 1.0);
        browStrokes.push({
          sideIdx, u, vJitter,
          rLen: 0.7 + rng() * 0.8,
          width: mixNum(0.00008, 0.00019, rng()),
          rTilt: (rng() + rng() - 1) * 0.42,
          rand: rng(),
          tipAO: mixNum(0.76, 1.0, Math.abs(vJitter) * 0.35 + rng() * 0.65),
        });
      }
    }
    const geom = createStrandGeometry(browStrokes.length, BROW_SEGMENTS);
    for (let i = 0; i < browStrokes.length; i++) {
      setStrandMeta(geom, i, BROW_SEGMENTS, browStrokes[i].rand, browStrokes[i].tipAO);
    }
    const mesh = new THREE.Mesh(geom, browMat);
    mesh.name = 'eyebrows';
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.renderOrder = 3;
    group.add(mesh);
    browMeshRef.mesh = mesh;
  }
  initBrows();

  function updateBrows(origPos, origNorm, style, thickness, headMatrix, shape = [0, 0, 0], line = null, bind = null) {
    const browMesh = browMeshRef.mesh;
    if (!browMesh || browStrokes.length === 0) return;
    if (!browMesh.visible) return;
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
    if (line) {
      // A brow read from photos grows along its own line on the skin
      for (const [pts, norms, side] of [[browPtsL, browNormsL, 1], [browPtsR, browNormsR, -1]]) {
        pts.forEach((p, i) => {
          const f = (i / (pts.length - 1)) * (line.length - 1);
          const k = Math.min(line.length - 2, Math.floor(f));
          const [x, y] = [0, 1].map((q) => 0.001 * mixNum(line[k][q], line[k + 1][q], f - k));
          const at = bind(side * x, y);
          if (!at) return;
          p.set(0, 0, 0);
          norms[i].set(0, 0, 0);
          at.verts.forEach((v, j) => {
            p.addScaledVector(tmpA.fromArray(origPos, v * 3), at.weights[j]);
            norms[i].addScaledVector(tmpA.fromArray(origNorm, v * 3), at.weights[j]);
          });
          norms[i].normalize();
        });
      }
    } else {
      smoothBrowArc(browPtsL);
      smoothBrowArc(browPtsR);
    }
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

      const bandEnv = smoothstep(0.0, 0.16, u) * (1.0 - smoothstep(0.46, 1.0, u) * 0.52);
      const k = line ? Math.min(line.length - 2, Math.floor(u * (line.length - 1))) : 0;
      const halfBand = thickMul * (line
        ? 0.00085 * mixNum(line[k][2], line[k + 1][2], u * (line.length - 1) - k)
        : 0.0036 * Math.max(0.42, bandEnv));
      const archLift = style === 'arched' ? Math.sin(u * Math.PI) * 0.0034 * smoothstep(0.10, 0.88, u) : 0.0;

      tmpA.crossVectors(nRoot, arcTan);
      if (tmpA.lengthSq() < 1e-6) tmpA.copy(upDir); else tmpA.normalize();
      if (tmpA.dot(upDir) < 0) tmpA.negate();

      pRoot.addScaledVector(nRoot, 0.00085);
      pRoot.addScaledVector(tmpA, st.vJitter * halfBand);
      pRoot.addScaledVector(upDir, archLift);

      const innerHead = 1.0 - smoothstep(0.0, 0.24, u);
      const lowerEdge = clamp(-st.vJitter, 0.0, 1.0);
      const upperEdge = clamp(st.vJitter, 0.0, 1.0);
      const upWeight = innerHead * 0.92 + (1.0 - innerHead) * (lowerEdge * 0.44 - upperEdge * 0.36 - smoothstep(0.55, 1.0, u) * 0.12) + st.rTilt;
      const outWeight = mixNum(0.32, 1.0, smoothstep(0.0, 0.28, u));
      flowDir.copy(arcTan).multiplyScalar(outWeight).addScaledVector(tmpA, upWeight).normalize();

      const strokeLen = 0.0066 * mixNum(0.68, 1.0, smoothstep(0.0, 0.22, u)) * (1.0 - smoothstep(0.62, 1.0, u) * 0.28) * st.rLen * (style === 'thick' ? 1.16 : 1.0);
      const vBase = c * BROW_VERTS;

      for (let s = 0; s <= BROW_SEGMENTS; s++) {
        const t = s / BROW_SEGMENTS;
        tangent.copy(flowDir).lerp(arcTan, t * mixNum(0.28, 0.56, smoothstep(0.0, 0.4, u))).normalize();
        pCur.copy(pRoot).addScaledVector(tangent, t * strokeLen);
        pCur.addScaledVector(nRoot, Math.sin(t * Math.PI) * 0.00028);
        side.crossVectors(tangent, nRoot);
        if (side.lengthSq() < 1e-6) side.copy(upDir); else side.normalize();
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
  // Kept: Approved 276 zero-penetration eyelash strands
  // ---------------------------------------------------------------------------
  const lashMeshRef = { mesh: null };
  const lashStrokes = [];
  const lashLoops = [
    { key: 'upper_left', upper: true, signX: 1, count: UPPER_LASH_COUNT },
    { key: 'lower_left', upper: false, signX: 1, count: LOWER_LASH_COUNT },
    { key: 'upper_right', upper: true, signX: -1, count: UPPER_LASH_COUNT },
    { key: 'lower_right', upper: false, signX: -1, count: LOWER_LASH_COUNT },
  ].map((g) => {
    const verts = dedupeSequential(anchors?.lashes?.[g.key] || []);
    return { ...g, verts, pts: verts.map(() => new THREE.Vector3()), norms: verts.map(() => new THREE.Vector3()) };
  });

  function initLashes() {
    const rng = mulberry32(9011);
    for (let gi = 0; gi < lashLoops.length; gi++) {
      const g = lashLoops[gi];
      if (g.verts.length < 2) continue;
      const numClumps = g.upper ? 14 : 9;
      for (let i = 0; i < g.count; i++) {
        const uStart = g.upper ? 0.15 : 0.19;
        const uEnd = g.upper ? 0.95 : 0.93;
        const uBase = uStart + (i / Math.max(1, g.count - 1)) * (uEnd - uStart);
        const u = clamp(uBase + (rng() - 0.5) * (g.upper ? 0.014 : 0.030), uStart - 0.01, uEnd + 0.01);
        const clumpPos = u * numClumps;
        const clumpBias = (Math.floor(clumpPos) + 0.5 - clumpPos) * 0.22;
        lashStrokes.push({
          gi, u, upper: g.upper, signX: g.signX,
          rLen: (g.upper ? 0.62 : 0.40) + rng() * (g.upper ? 0.5 : 0.75),
          rSweep: (rng() - 0.5) * 0.34 + clumpBias * 2.0,
          rCurl: 0.84 + rng() * 0.34,
          width: g.upper ? mixNum(0.00007, 0.00012, rng()) : mixNum(0.00005, 0.00010, rng()),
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
    const mesh = new THREE.Mesh(geom, lashMat);
    mesh.name = 'eyelashes';
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.renderOrder = 4;
    group.add(mesh);
    lashMeshRef.mesh = mesh;
  }
  initLashes();

  function clampPointOutsideSphere(p, center, minRadius) {
    const dx = p.x - center.x, dy = p.y - center.y, dz = p.z - center.z;
    const dSq = dx * dx + dy * dy + dz * dz;
    if (dSq < minRadius * minRadius && dSq > 1e-10) {
      const s = minRadius / Math.sqrt(dSq);
      p.set(center.x + dx * s, center.y + dy * s, center.z + dz * s);
    }
  }

  function updateLashes(origPos, origNorm, headMatrix, exprDict, gnmModel, length = 1) {
    const lashMesh = lashMeshRef.mesh;
    if (!lashMesh || lashStrokes.length === 0) return;
    headQuat.setFromRotationMatrix(headMatrix);
    fwdDir.copy(fwdVec).applyQuaternion(headQuat).normalize();
    upDir.copy(upVec).applyQuaternion(headQuat).normalize();
    rightDir.copy(rightVec).applyQuaternion(headQuat).normalize();

    const blinkL = clamp(exprDict?.eyes_closed_l || 0, 0, 1);
    const blinkR = clamp(exprDict?.eyes_closed_r || 0, 0, 1);

    let hasAnchorSphere = false;
    let anchorMinR = FALLBACK_EYE_RADIUS + EYE_CLEARANCE_PAD;
    if (anchors?.eyeCenters?.left && anchors?.eyeCenters?.right) {
      hasAnchorSphere = true;
      const al = anchors.eyeCenters.left, ar = anchors.eyeCenters.right;
      const lc = al.center || al, rc = ar.center || ar;
      tmpEyeL1.set(lc[0], lc[1], lc[2]).applyMatrix4(headMatrix);
      tmpEyeR1.set(rc[0], rc[1], rc[2]).applyMatrix4(headMatrix);
      const lr = Number.isFinite(al.radius) ? al.radius : (anchors.eyeCenters.radius ?? FALLBACK_EYE_RADIUS);
      anchorMinR = lr + EYE_CLEARANCE_PAD;
    }

    let hasLiveSphere = false;
    const liveMinR = LIVE_EYE_CLAMP_BASE_RADIUS + EYE_CLEARANCE_PAD;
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
    }

    for (const g of lashLoops) {
      for (let i = 0; i < g.verts.length; i++) {
        const o3 = g.verts[i] * 3;
        g.pts[i].set(origPos[o3], origPos[o3 + 1], origPos[o3 + 2]);
        g.norms[i].set(origNorm[o3], origNorm[o3 + 1], origNorm[o3 + 2]).normalize();
      }
      for (let i = 1; i < g.pts.length - 1; i++) {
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
        ? 0.0050 + Math.sin(ls.u * Math.PI * 0.90) * 0.0028 + ls.u * 0.0020
        : 0.0038 + Math.sin(ls.u * Math.PI) * 0.0020 + ls.u * 0.0014;
      const stepLen = (length * lenShape * ls.rLen) / LASH_SEGMENTS;
      const outSweep = ls.signX * (mixNum(-0.16, 0.72, ls.u) + ls.rSweep);
      const vBase = c * LASH_VERTS;

      tmpA.copy(fwdDir).lerp(nRoot, 0.35).normalize();
      pCur.copy(pRoot).addScaledVector(tmpA, ls.upper ? 0.0015 : 0.0006);
      pCur.addScaledVector(upDir, ls.upper ? 0.0005 : 0.0013 + 0.0004 * ls.rand);

      for (let s = 0; s <= LASH_SEGMENTS; s++) {
        const t = s / LASH_SEGMENTS;
        if (s > 0) {
          const baseUp = ls.upper ? mixNum(0.28, -0.52, blink) : -0.34;
          const curlUp = ls.upper ? (1.0 - blink) * (t * t * 0.92 * ls.rCurl) : 0.10 - t * 0.55 + t * t * 0.75;
          tangent.copy(fwdDir).addScaledVector(upDir, baseUp + curlUp).addScaledVector(rightDir, outSweep * (0.62 + 0.38 * t)).normalize();
          pCur.addScaledVector(tangent, stepLen);
        } else {
          tangent.copy(fwdDir).addScaledVector(upDir, ls.upper ? mixNum(0.28, -0.52, blink) : -0.34).addScaledVector(rightDir, outSweep * 0.62).normalize();
        }
        if (hasAnchorSphere) clampPointOutsideSphere(pCur, isLeft ? tmpEyeL1 : tmpEyeR1, anchorMinR);
        if (hasLiveSphere) clampPointOutsideSphere(pCur, isLeft ? tmpEyeL2 : tmpEyeR2, liveMinR);
        side.crossVectors(tangent, upDir);
        if (side.lengthSq() < 1e-6) side.copy(rightDir); else side.normalize();
        surfNorm.crossVectors(side, tangent).normalize();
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
    const browLine = hairState?.browLine ?? null;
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
    lashMat.uniforms.uColor.value.set(hairColorHex).lerp(tmpLashBase, 0.6);
    lashMat.uniforms.uGray.value = 0.0;
    if (hasKey) {
      browMat.uniforms.uKeyDir.value.copy(tmpKeyDir);
      lashMat.uniforms.uKeyDir.value.copy(tmpKeyDir);
    }

    const origPos = gnmModel.getDeformedOrigVertices();
    const origNorm = gnmModel.getDeformedOrigNormals();
    const deformVersion = gnmModel.getDeformVersion ? gnmModel.getDeformVersion() : -1;
    const meshDeformed = deformVersion !== lastDeformVersion;
    const nextBrowKey = `${browStyle}_${browThickness.toFixed(2)}_${browShape.join()}_${browLine}`;
    const browKeyChanged = nextBrowKey !== currentBrowKey;

    if (meshDeformed || browKeyChanged) {
      updateBrows(origPos, origNorm, browStyle, browThickness, headMatrix, browShape, browLine, gnmModel.bindSkinPoint);
      currentBrowKey = nextBrowKey;
    }
    const lashLength = clamp(hairState?.lashLength ?? 1, 0.2, 1.5);
    if (meshDeformed || lashLength !== currentLashLength) {
      currentLashLength = lashLength;
      updateLashes(origPos, origNorm, headMatrix, gnmModel.getExpressions?.(), gnmModel, lashLength);
    }

    lastDeformVersion = deformVersion;
  }

  function dispose() {
    scalpHair.dispose();
    beardHair.dispose();
    browMeshRef.mesh?.geometry.dispose();
    lashMeshRef.mesh?.geometry.dispose();
    browMat.dispose();
    lashMat.dispose();
  }

  return {
    group,
    update,
    dispose,
    // Resolves when the assets in use can be drawn (await it after changing hairstyle)
    waitForReady: () => readyPromise.then(async () => (await Promise.all([scalpHair.ready(), beardHair.ready()])).every(Boolean)),
    scalpHair,
    isReady: () => ready,
  };
}
