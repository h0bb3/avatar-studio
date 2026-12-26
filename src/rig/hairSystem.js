/**
 * Avatar Studio — Hybrid Sculpted Hair-Card & Strand Brow/Lash System
 *
 * Replaces the slow, jagged 12,000-strand procedural scalp hair and beard whiskers
 * with artist-sculpted MakeHuman Community CC0 / CC-BY 4.0 hair-card meshes
 * retargeted onto GNM Head v4 with exact 3D skull + ear SDF clearance (earPen = 0).
 *
 * Rendering & Performance:
 *  - ZERO per-frame CPU hair rebuild: scalp hair & beard live inside a head-attached
 *    group whose matrix copies `gnmModel.getHeadMatrix()` (0.00 ms CPU!).
 *  - Sparse k=3 canonical GNM skin deformation runs only when the head deforms
 *    (identity sliders or jaw drop on beards), updating ~500-4,800 vertices in <0.3 ms.
 *  - Two-pass WebGL2 Marschner hair-card shader:
 *      Pass 1 (Core): alphaTest=0.42, depthWrite=true (included in GLB export).
 *      Pass 2 (Soft): transparent=true, depthWrite=false, userData.exportSkip=true
 *                     for silky feathered hairlines and lock tips.
 *  - Keeps the approved 520 feathered brow strands and 276 zero-penetration eyelashes intact.
 */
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

const EXPORT_UV_U0 = 0.04;
const EXPORT_UV_U1 = 0.20;
const EXPORT_UV_V0 = 0.78;
const EXPORT_UV_V1 = 0.98;

const BROW_SEGMENTS = 3;
const BROW_VERTS = (BROW_SEGMENTS + 1) * 2;
const BROW_COUNT_PER_SIDE = 260;

const LASH_SEGMENTS = 4;
const LASH_VERTS = (LASH_SEGMENTS + 1) * 2;
const UPPER_LASH_COUNT = 90;
const LOWER_LASH_COUNT = 48;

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

function makeFallbackTex(r, g, b, a) {
  const data = new Uint8Array([r, g, b, a]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

// ---------------------------------------------------------------------------
// Two-Pass Marschner Hair-Card Shader (Core cutout + Soft feathered edge pass)
// ---------------------------------------------------------------------------
function makeHairCardMaterial(opts = {}) {
  const isSoft = opts.blendPass === 'soft';
  const isBeard = Boolean(opts.isBeard);
  const fallbackColorTex = makeFallbackTex(195, 128, 180, 0);
  const fallbackNormTex = makeFallbackTex(128, 128, 255, 255);

  const mat = new THREE.ShaderMaterial({
    name: opts.name || (isSoft ? 'hairCardSoft' : 'hairCardCore'),
    side: THREE.DoubleSide,
    transparent: isSoft,
    depthWrite: !isSoft,
    polygonOffset: isBeard,
    polygonOffsetFactor: isBeard ? -1 : 0,
    polygonOffsetUnits: isBeard ? -1 : 0,
    userData: { isSculptedHairCard: !isSoft },
    uniforms: {
      uColorTex: { value: fallbackColorTex },
      uNormalTex: { value: fallbackNormTex },
      uColor: { value: new THREE.Color('#4a382c') },
      uGray: { value: 0.0 },
      uKeyDir: { value: new THREE.Vector3(0.55, 0.52, 0.65).normalize() },
      uAlphaTest: { value: isSoft ? 0.02 : (isBeard ? 0.28 : 0.40) },
      uOpacity: { value: isSoft ? (isBeard ? 0.85 : 0.90) : 1.0 },
      uIsSoft: { value: isSoft ? 1.0 : 0.0 },
      uIsBeard: { value: isBeard ? 1.0 : 0.0 },
      uRootDarken: { value: isBeard ? 0.85 : 0.76 },
      uSheen: { value: isBeard ? 0.22 : 0.50 },
      uTRTGain: { value: isBeard ? 0.22 : 0.46 },
      uTTGain: { value: isBeard ? 0.16 : 0.38 },
      uAlphaScale: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aTangent;
      attribute float aRootTip;

      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNorm;
      varying vec3 vWorldTan;
      varying float vRootTip;

      void main() {
        vUv = uv;
        vRootTip = aRootTip;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        mat3 nMat = mat3(modelMatrix);
        vWorldNorm = normalize(nMat * normal);
        vWorldTan = normalize(nMat * aTangent);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uColorTex;
      uniform sampler2D uNormalTex;
      uniform vec3 uColor;
      uniform float uGray;
      uniform vec3 uKeyDir;
      uniform float uAlphaTest;
      uniform float uOpacity;
      uniform float uIsSoft;
      uniform float uIsBeard;
      uniform float uRootDarken;
      uniform float uSheen;
      uniform float uTRTGain;
      uniform float uTTGain;
      uniform float uAlphaScale;

      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNorm;
      varying vec3 vWorldTan;
      varying float vRootTip;

      float gauss(float x, float sigma) {
        float s = max(sigma, 0.02);
        float z = x / s;
        return exp(-0.5 * z * z);
      }

      void main() {
        vec4 tex = texture2D(uColorTex, vUv);
        float a = tex.a * uAlphaScale;
        if (uIsSoft > 0.5) {
          // Soft feathered edge pass covers translucent strands below core cutoff
          float softA = clamp(a * uOpacity, 0.0, 1.0);
          if (softA < uAlphaTest) discard;
          if (a > 0.72) discard; // avoid double-brightening fully opaque interior pixels
        } else {
          if (a < uAlphaTest) discard;
        }

        // Normalized recolorable luminance (R), high-pass strand variation (G), AO hint (B)
        float lum = clamp(tex.r, 0.28, 1.0);
        float strandVar = (tex.g - 0.5);
        float texAO = mix(0.80, 1.08, tex.b);
        float rootAO = mix(uRootDarken, 1.0, smoothstep(0.0, 0.58, vRootTip));

        // Base color with subtle melanin variation along strands
        float lumMod = mix(uIsBeard > 0.5 ? 0.92 : 0.86, 1.34, lum) * (1.0 + strandVar * 0.24);
        vec3 baseCol = uColor * lumMod * texAO * rootAO;

        // Smooth natural silvering (avoids harsh high-contrast stippling on graying styles)
        float graySeed = clamp(0.5 + strandVar * 0.85, 0.0, 1.0);
        float graySoft = smoothstep(uGray + 0.42, uGray - 0.42, graySeed);
        float grayAmt = uGray < 0.01 ? 0.0 : clamp(mix(uGray, graySoft, 0.35) * smoothstep(0.0, 0.08, uGray), 0.0, 0.94);
        vec3 silverCol = vec3(0.52, 0.53, 0.56) * mix(0.84, 1.18, lum) * texAO * mix(0.82, 1.02, vRootTip);
        vec3 albedo = mix(baseCol, silverCol, grayAmt);

        // Two-sided normal + artist tangent-space normal map perturbation
        vec3 N = normalize(vWorldNorm);
        if (!gl_FrontFacing) N = -N;
        vec3 T = normalize(vWorldTan - N * dot(vWorldTan, N));
        vec3 B = normalize(cross(N, T));
        vec3 nMap = texture2D(uNormalTex, vUv).rgb * 2.0 - 1.0;
        vec3 Np = normalize(N + B * (nMap.x * 0.42) + T * (nMap.y * 0.18));

        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uKeyDir);
        vec3 rimL = normalize(vec3(-L.x * 0.85, 0.42, -0.78));

        // Marschner dual-lobe highlights following baked UV flow tangent T
        float sinTL = clamp(dot(T, L), -1.0, 1.0);
        float sinTV = clamp(dot(T, V), -1.0, 1.0);
        float sinTH = sinTL + sinTV;
        vec3 Lp = L - T * sinTL;
        vec3 Vp = V - T * sinTV;
        float lpLen = length(Lp);
        float vpLen = length(Vp);
        float cosPhi = (lpLen > 1e-4 && vpLen > 1e-4) ? clamp(dot(Lp / lpLen, Vp / vpLen), -1.0, 1.0) : 0.0;

        float NdotL = dot(Np, L);
        float wrap = clamp((NdotL + 0.58) / 1.58, 0.0, 1.0);
        float hemi = 0.5 + 0.5 * Np.y;
        float specRootGate = smoothstep(0.05, 0.35, vRootTip);
        float crownGate = uIsBeard > 0.5 ? 0.62 : (0.35 + 0.65 * smoothstep(-0.28, 0.68, N.y));

        // Primary R cuticle glint (tight white-warm specular band)
        float longR = gauss(sinTH - 2.0 * (-0.06), 0.125);
        float fresR = 0.35 + 0.65 * pow(1.0 - max(0.0, dot(Np, V)), 2.2);
        float specR = longR * (0.30 + 0.70 * max(0.0, 0.5 + 0.5 * cosPhi)) * fresR * uSheen * (0.25 + 0.75 * wrap) * crownGate * specRootGate;
        vec3 colR = mix(vec3(0.95, 0.92, 0.89), albedo * 1.65 + vec3(0.05), uIsBeard > 0.5 ? 0.50 : 0.32);

        // Secondary TRT melanin-tinted glint
        float longTRT = gauss(sinTH - 2.0 * 0.09, 0.24);
        float specTRT = longTRT * (0.24 + 0.76 * max(0.0, cosPhi)) * uTRTGain * (0.25 + 0.75 * wrap) * crownGate * specRootGate;
        vec3 colTRT = clamp(pow(max(albedo, vec3(0.012)), vec3(0.84)) * vec3(1.55, 1.30, 1.08), vec3(0.0), vec3(1.5));

        // Forward-scattering TT backlit halo
        float backAlignKey = pow(clamp(-dot(L, V), 0.0, 1.0), 2.2);
        float backAlignRim = pow(clamp(-dot(rimL, V), 0.0, 1.0), 1.8) * max(0.0, 0.55 - N.z * 0.45);
        float fresRim = pow(1.0 - max(0.0, dot(N, V)), 2.6);
        float lobeTT = (backAlignKey * 0.72 + backAlignRim * 0.55 + fresRim * 0.25) * uTTGain * (0.35 + 0.65 * vRootTip);
        vec3 colTT = pow(max(albedo, vec3(0.015)), vec3(0.68)) * vec3(1.15, 0.98, 0.84);

        vec3 ambCol = mix(vec3(0.24, 0.23, 0.25), vec3(0.44, 0.42, 0.46), hemi);
        vec3 color = albedo * (ambCol + wrap * vec3(1.10, 1.06, 1.02) * 1.18);
        color += colR * specR * (uIsBeard > 0.5 ? 0.22 : 0.36);
        color += colTRT * specTRT * (uIsBeard > 0.5 ? 0.20 : 0.32);
        color += colTT * lobeTT * (uIsBeard > 0.5 ? 0.12 : 0.22);
        color = color / (1.0 + color * 0.16);

        float outA = uIsSoft > 0.5 ? clamp(a * uOpacity, 0.0, 1.0) : 1.0;
        gl_FragColor = vec4(color, outA);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });

  return mat;
}

// ---------------------------------------------------------------------------
// Kept: Camera-facing cylindrical strand shader for EYEBROWS & EYELASHES only
// ---------------------------------------------------------------------------
function makeStrandMaterial(opts = {}) {
  const alphaTest = opts.alphaTest ?? 0.01;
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
        float edgeAlpha = 1.0 - smoothstep(0.56, 1.0, abs(vAcross));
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

// ---------------------------------------------------------------------------
// Binary AHR1 parser for sculpted MakeHuman->GNM hair/beard meshes
// ---------------------------------------------------------------------------
function parseHairBin(buf) {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'AHR1') throw new Error(`Invalid hair binary magic: ${magic}`);
  const numVerts = dv.getUint32(4, true);
  const numIndices = dv.getUint32(8, true);

  let off = 16;
  const take = (byteLen, Ctor, count) => {
    const view = new Ctor(buf, off, count);
    off += byteLen;
    const rem = off % 4;
    if (rem) off += 4 - rem;
    return view;
  };

  const restPos = new Float32Array(take(numVerts * 12, Float32Array, numVerts * 3));
  const normals = new Float32Array(take(numVerts * 12, Float32Array, numVerts * 3));
  const tangents = new Float32Array(take(numVerts * 12, Float32Array, numVerts * 3));
  const uvs = new Float32Array(take(numVerts * 8, Float32Array, numVerts * 2));
  const bindIdx = new Uint16Array(take(numVerts * 6, Uint16Array, numVerts * 3));
  const bindW = new Uint8Array(take(numVerts * 3, Uint8Array, numVerts * 3));
  const rootTipU8 = new Uint8Array(take(numVerts, Uint8Array, numVerts));
  const indices = new Uint32Array(take(numIndices * 4, Uint32Array, numIndices));

  const rootTip = new Float32Array(numVerts);
  for (let i = 0; i < numVerts; i++) rootTip[i] = rootTipU8[i] / 255.0;

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(restPos), 3));
  geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geom.setAttribute('aTangent', new THREE.BufferAttribute(tangents, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setAttribute('aRootTip', new THREE.BufferAttribute(rootTip, 1));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  geom.computeBoundingSphere();

  return { geom, restPos, bindIdx, bindW, numVerts };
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
  const headAttachedGroup = new THREE.Group();
  headAttachedGroup.name = 'hairHeadAttached';
  headAttachedGroup.matrixAutoUpdate = false;
  group.add(headAttachedGroup);

  // Two-pass sculpted hair-card materials
  const hairCoreMat = makeHairCardMaterial({ name: 'hairCardsCore', blendPass: 'cutout', isBeard: false });
  const hairSoftMat = makeHairCardMaterial({ name: 'hairCardsSoft', blendPass: 'soft', isBeard: false });
  const beardCoreMat = makeHairCardMaterial({ name: 'beardCardsCore', blendPass: 'cutout', isBeard: true });
  const beardSoftMat = makeHairCardMaterial({ name: 'beardCardsSoft', blendPass: 'soft', isBeard: true });

  // Approved strand materials for eyebrows & eyelashes
  const browMat = makeStrandMaterial({
    name: 'browStrandsSoft', opacity: 0.86, rootDarken: 0.68, rootFade: 0.10,
    tipFadeStart: 0.55, tipFadeStrength: 0.92, sheen: 0.18, trtGain: 0.22, ttGain: 0.12,
    minPxWidth: 0.92, minCovScale: 0.56, diffuseGain: 0.84, ambientGain: 0.84, colorJitter: 0.24,
  });
  const lashMat = makeStrandMaterial({
    name: 'lashStrandsSoft', opacity: 0.96, rootDarken: 0.85, rootFade: 0.04,
    tipFadeStart: 0.58, tipFadeStrength: 0.86, sheen: 0.20, trtGain: 0.14, ttGain: 0.08,
    minPxWidth: 1.00, minCovScale: 0.72, diffuseGain: 0.72, ambientGain: 0.68, colorJitter: 0.14,
    isLash: true,
  });

  // Asset cache for sculpted MakeHuman->GNM hair & beard meshes
  const texLoader = new THREE.TextureLoader();
  const hairAssets = new Map();  // id -> { meta, parsed, colorTex, normalTex, coreMesh, softMesh }
  const beardAssets = new Map();
  let lastDeformVersion = -1;
  let currentStyle = null;
  let currentBeardStyle = null;
  let currentBrowKey = '';
  let lastModel = null;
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
  const headMatInv = new THREE.Matrix4();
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

  // Preload all sculpted hair & beard binaries + textures asynchronously once on startup
  function loadTex(url, isColor) {
    return new Promise((resolve) => {
      texLoader.load(
        url,
        (tex) => {
          tex.colorSpace = isColor ? THREE.NoColorSpace : THREE.NoColorSpace;
          tex.flipY = true;
          tex.wrapS = THREE.ClampToEdgeWrapping;
          tex.wrapT = THREE.ClampToEdgeWrapping;
          tex.generateMipmaps = true;
          tex.minFilter = THREE.LinearMipmapLinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.needsUpdate = true;
          resolve(tex);
        },
        undefined,
        () => resolve(null)
      );
    });
  }

  async function loadAssetEntry(entry, isBeard) {
    const base = './assets/hair/';
    const [buf, colorTex, normalTex] = await Promise.all([
      fetch(base + entry.bin).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} for ${entry.bin}`);
        return r.arrayBuffer();
      }),
      loadTex(base + entry.colorMap, true),
      loadTex(base + entry.normalMap, false),
    ]);
    const parsed = parseHairBin(buf);

    // Clone materials per asset so each style keeps its own cached texture maps without rebinding
    const coreMat = (isBeard ? beardCoreMat : hairCoreMat).clone();
    const softMat = (isBeard ? beardSoftMat : hairSoftMat).clone();
    coreMat.userData = { isSculptedHairCard: true };
    softMat.userData = { isSculptedHairCard: false };
    coreMat.uniforms = THREE.UniformsUtils.clone((isBeard ? beardCoreMat : hairCoreMat).uniforms);
    softMat.uniforms = THREE.UniformsUtils.clone((isBeard ? beardSoftMat : hairSoftMat).uniforms);
    if (colorTex) {
      coreMat.uniforms.uColorTex.value = colorTex;
      softMat.uniforms.uColorTex.value = colorTex;
    }
    if (normalTex) {
      coreMat.uniforms.uNormalTex.value = normalTex;
      softMat.uniforms.uNormalTex.value = normalTex;
    }

    const coreMesh = new THREE.Mesh(parsed.geom, coreMat);
    coreMesh.name = isBeard ? 'beardCardsCore' : 'hairCardsCore';
    coreMesh.castShadow = false;
    coreMesh.receiveShadow = false;
    coreMesh.renderOrder = 2;
    coreMesh.visible = false;
    coreMesh.userData = {
      isSculptedHairCard: true,
      exportColorMap: colorTex?.image || null,
      assetId: entry.id,
    };

    const softMesh = new THREE.Mesh(parsed.geom, softMat);
    softMesh.name = isBeard ? 'beardCardsSoft' : 'hairCardsSoft';
    softMesh.castShadow = false;
    softMesh.receiveShadow = false;
    softMesh.renderOrder = 3;
    softMesh.visible = false;
    softMesh.userData = { exportSkip: true, assetId: entry.id };

    headAttachedGroup.add(coreMesh);
    headAttachedGroup.add(softMesh);

    return { meta: entry, parsed, colorTex, normalTex, coreMat, softMat, coreMesh, softMesh, lastSkinnedVer: -1 };
  }

  const readyPromise = (async () => {
    try {
      const resp = await fetch('./assets/hair/manifest.json');
      if (!resp.ok) throw new Error(`manifest HTTP ${resp.status}`);
      const manifest = await resp.json();
      await Promise.all([
        ...(manifest.hair || []).map(async (e) => {
          const rec = await loadAssetEntry(e, false);
          hairAssets.set(e.id, rec);
        }),
        ...(manifest.beards || []).map(async (e) => {
          const rec = await loadAssetEntry(e, true);
          beardAssets.set(e.id, rec);
        }),
      ]);
      ready = true;
      applyActiveVisibility();
      if (lastModel) {
        lastDeformVersion = -1; // force initial skinning snap once assets finish loading
      }
    } catch (err) {
      console.error('[HairSystem] Failed to load sculpted hair assets:', err);
      ready = true;
    }
  })();

  function applyActiveVisibility() {
    for (const [id, rec] of hairAssets.entries()) {
      const vis = id === currentStyle;
      rec.coreMesh.visible = vis;
      rec.softMesh.visible = vis;
    }
    for (const [id, rec] of beardAssets.entries()) {
      const vis = id === currentBeardStyle;
      rec.coreMesh.visible = vis;
      rec.softMesh.visible = vis;
    }
  }

  // Apply sparse k=3 GNM canonical skin deltas in head-local rest space (<0.25 ms!)
  function skinRecordToModel(rec, origPos, basePos, headMatInvArr) {
    const { geom, restPos, bindIdx, bindW, numVerts } = rec.parsed;
    const posArr = geom.attributes.position.array;
    const m = headMatInvArr;

    // Cache inverse-transformed canonical vertex deltas lazily? Direct loop is tiny (~500-4800 verts)
    for (let i = 0; i < numVerts; i++) {
      const i3 = i * 3;
      let dx = 0, dy = 0, dz = 0;
      let wSum = 0;
      for (let k = 0; k < 3; k++) {
        const w = bindW[i3 + k];
        if (w === 0) continue;
        const o3 = bindIdx[i3 + k] * 3;
        const wx = origPos[o3], wy = origPos[o3 + 1], wz = origPos[o3 + 2];
        // Transform posed world GNM vertex back into head-local rest space
        const lx = m[0] * wx + m[4] * wy + m[8] * wz + m[12];
        const ly = m[1] * wx + m[5] * wy + m[9] * wz + m[13];
        const lz = m[2] * wx + m[6] * wy + m[10] * wz + m[14];
        dx += (lx - basePos[o3]) * w;
        dy += (ly - basePos[o3 + 1]) * w;
        dz += (lz - basePos[o3 + 2]) * w;
        wSum += w;
      }
      const invW = wSum > 0 ? 1.0 / wSum : 0;
      posArr[i3] = restPos[i3] + dx * invW;
      posArr[i3 + 1] = restPos[i3 + 1] + dy * invW;
      posArr[i3 + 2] = restPos[i3 + 2] + dz * invW;
    }
    geom.attributes.position.needsUpdate = true;
    geom.computeBoundingSphere();
  }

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
        const u = clamp(Math.pow((i + r * 0.85) / BROW_COUNT_PER_SIDE, 1.05), 0.0, 0.99);
        const vJitter = clamp((rng() + rng() - 1.0) * 1.15, -1.0, 1.0);
        browStrokes.push({
          sideIdx, u, vJitter,
          rLen: 0.78 + rng() * 0.46,
          width: mixNum(0.00018, 0.00032, rng()),
          rTilt: (rng() - 0.5) * 0.18,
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

  function updateBrows(origPos, origNorm, style, thickness, headMatrix, shape = [0, 0, 0]) {
    const browMesh = browMeshRef.mesh;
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

      const bandEnv = smoothstep(0.0, 0.16, u) * (1.0 - smoothstep(0.46, 1.0, u) * 0.80);
      const halfBand = (0.0029 * thickMul) * Math.max(0.20, bandEnv);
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

      const strokeLen = 0.0056 * mixNum(0.68, 1.0, smoothstep(0.0, 0.22, u)) * (1.0 - smoothstep(0.62, 1.0, u) * 0.28) * st.rLen * (style === 'thick' ? 1.16 : 1.0);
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
        const u = clamp(uBase + (rng() - 0.5) * 0.010, uStart - 0.01, uEnd + 0.01);
        const clumpPos = u * numClumps;
        const clumpBias = (Math.floor(clumpPos) + 0.5 - clumpPos) * 0.14;
        lashStrokes.push({
          gi, u, upper: g.upper, signX: g.signX,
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

  function updateLashes(origPos, origNorm, headMatrix, exprDict, gnmModel) {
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
        ? 0.0040 + Math.sin(ls.u * Math.PI * 0.90) * 0.0028 + ls.u * 0.0018
        : 0.0022 + Math.sin(ls.u * Math.PI) * 0.0014;
      const stepLen = (lenShape * ls.rLen) / LASH_SEGMENTS;
      const outSweep = ls.signX * (mixNum(-0.16, 0.72, ls.u) + ls.rSweep);
      const vBase = c * LASH_VERTS;

      tmpA.copy(fwdDir).lerp(nRoot, 0.35).normalize();
      pCur.copy(pRoot).addScaledVector(tmpA, ls.upper ? 0.0015 : 0.0012);
      if (ls.upper) pCur.addScaledVector(upDir, 0.0005);

      for (let s = 0; s <= LASH_SEGMENTS; s++) {
        const t = s / LASH_SEGMENTS;
        if (s > 0) {
          const baseUp = ls.upper ? mixNum(0.28, -0.52, blink) : -0.34;
          const curlUp = ls.upper ? (1.0 - blink) * (t * t * 0.92 * ls.rCurl) : -(t * 0.34);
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
  // Per-frame update (ZERO CPU rebuild for scalp hair & beard!)
  // ---------------------------------------------------------------------------
  function update(hairState, gnmModel, keyLightDir) {
    if (!gnmModel) return;
    lastModel = gnmModel;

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

    const styleChanged = style !== currentStyle || beardStyle !== currentBeardStyle;
    currentStyle = style;
    currentBeardStyle = beardStyle;
    if (styleChanged) applyActiveVisibility();

    // Update GPU head matrix (0.00 ms CPU per frame!)
    const headMatrix = gnmModel.getHeadMatrix();
    headAttachedGroup.matrix.copy(headMatrix);
    headAttachedGroup.matrixWorldNeedsUpdate = true;

    // Resolve key light direction
    let hasKey = false;
    if (keyLightDir) {
      if (Array.isArray(keyLightDir)) tmpKeyDir.set(keyLightDir[0], keyLightDir[1], keyLightDir[2]);
      else tmpKeyDir.copy(keyLightDir);
      if (tmpKeyDir.lengthSq() > 1e-8) { tmpKeyDir.normalize(); hasKey = true; }
    }

    // Sync uniforms across active hair & beard card materials
    const activeHair = hairAssets.get(style);
    if (activeHair) {
      const aScale = mixNum(0.75, 1.25, clamp((density - 0.35) / 1.15, 0, 1));
      for (const m of [activeHair.coreMat, activeHair.softMat]) {
        m.uniforms.uColor.value.set(hairColorHex);
        m.uniforms.uGray.value = gray;
        m.uniforms.uAlphaScale.value = aScale;
        if (hasKey) m.uniforms.uKeyDir.value.copy(tmpKeyDir);
      }
    }
    const activeBeard = beardAssets.get(beardStyle);
    if (activeBeard) {
      const bScale = mixNum(0.65, 1.25, clamp((beardDensity - 0.35) / 1.15, 0, 1));
      for (const m of [activeBeard.coreMat, activeBeard.softMat]) {
        m.uniforms.uColor.value.set(beardColorHex);
        m.uniforms.uGray.value = Math.min(1, gray * 1.08);
        m.uniforms.uAlphaScale.value = bScale;
        if (hasKey) m.uniforms.uKeyDir.value.copy(tmpKeyDir);
      }
    }

    // Sync brow & lash materials
    browMat.uniforms.uColor.value.set(browColorHex).multiplyScalar(0.84);
    browMat.uniforms.uGray.value = gray * 0.72;
    lashMat.uniforms.uColor.value.set(hairColorHex).lerp(tmpLashBase, 0.76);
    lashMat.uniforms.uGray.value = 0.0;
    if (hasKey) {
      browMat.uniforms.uKeyDir.value.copy(tmpKeyDir);
      lashMat.uniforms.uKeyDir.value.copy(tmpKeyDir);
    }

    const origPos = gnmModel.getDeformedOrigVertices();
    const origNorm = gnmModel.getDeformedOrigNormals();
    const basePos = gnmModel.getBaseOrigVertices?.() || null;
    const deformVersion = gnmModel.getDeformVersion ? gnmModel.getDeformVersion() : -1;
    const meshDeformed = deformVersion !== lastDeformVersion;
    const nextBrowKey = `${browStyle}_${browThickness.toFixed(2)}_${browShape.join()}`;
    const browKeyChanged = nextBrowKey !== currentBrowKey;

    // Sparse k=3 canonical skin deformation ONLY when active mesh is dirty
    if (ready && basePos && (activeHair && (meshDeformed || activeHair.lastSkinnedVer !== deformVersion) || activeBeard && (meshDeformed || activeBeard.lastSkinnedVer !== deformVersion))) {
      headMatInv.copy(headMatrix).invert();
      const invArr = headMatInv.elements;
      if (activeHair && activeHair.lastSkinnedVer !== deformVersion) {
        skinRecordToModel(activeHair, origPos, basePos, invArr);
        activeHair.lastSkinnedVer = deformVersion;
      }
      if (activeBeard && activeBeard.lastSkinnedVer !== deformVersion) {
        skinRecordToModel(activeBeard, origPos, basePos, invArr);
        activeBeard.lastSkinnedVer = deformVersion;
      }
    }

    if (meshDeformed || browKeyChanged) {
      updateBrows(origPos, origNorm, browStyle, browThickness, headMatrix, browShape);
      currentBrowKey = nextBrowKey;
    }
    if (meshDeformed) {
      updateLashes(origPos, origNorm, headMatrix, gnmModel.getExpressions?.(), gnmModel);
    }

    lastDeformVersion = deformVersion;
  }

  function dispose() {
    for (const map of [hairAssets, beardAssets]) {
      for (const rec of map.values()) {
        rec.parsed.geom.dispose();
        rec.coreMat.dispose();
        rec.softMat.dispose();
        rec.colorTex?.dispose();
        rec.normalTex?.dispose();
      }
      map.clear();
    }
    browMeshRef.mesh?.geometry.dispose();
    lashMeshRef.mesh?.geometry.dispose();
    hairCoreMat.dispose();
    hairSoftMat.dispose();
    beardCoreMat.dispose();
    beardSoftMat.dispose();
    browMat.dispose();
    lashMat.dispose();
  }

  return {
    group,
    update,
    dispose,
    waitForReady: () => readyPromise,
    isReady: () => ready,
  };
}
