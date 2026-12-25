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

const ATLAS_COLS = [
  [0.015, 0.233],
  [0.264, 0.484],
  [0.518, 0.738],
  [0.768, 0.986],
];

const CARD_SEGMENTS = 8;
const CARD_VERTS = (CARD_SEGMENTS + 1) * 2;
const CARD_INDICES = CARD_SEGMENTS * 6;

const BEARD_SEGMENTS = 4;
const BEARD_VERTS = (BEARD_SEGMENTS + 1) * 2;
const BEARD_INDICES = BEARD_SEGMENTS * 6;

const BROW_SEGMENTS = 3;
const BROW_VERTS = (BROW_SEGMENTS + 1) * 2;
const BROW_INDICES = BROW_SEGMENTS * 6;
const BROW_COUNT_PER_SIDE = 155;

const LASH_SEGMENTS = 4;
const LASH_VERTS = (LASH_SEGMENTS + 1) * 2;
const LASH_INDICES = LASH_SEGMENTS * 6;
const UPPER_LASH_COUNT = 36;
const LOWER_LASH_COUNT = 20;

const HEAD_CENTER = new THREE.Vector3(0, 0.3194, 0.0256);
const HEAD_RX = 0.0838;
const HEAD_RY = 0.0932;
const HEAD_RZ = 0.1019;
const BUN_CENTER = new THREE.Vector3(0, 0.378, -0.064);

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

function makeHairCardMaterial(textures, opts = {}) {
  const atlas = textures?.hairAtlas ?? null;
  const normalMap = textures?.hairNormal ?? null;
  const blendPass = opts.blendPass ?? 'cutout'; // 'cutout' | 'soft'
  const isSoft = blendPass === 'soft';
  const alphaTest = opts.alphaTest ?? (isSoft ? 0.02 : 0.32);
  const opacity = opts.opacity ?? (isSoft ? 0.78 : 1.0);
  const rootDarken = opts.rootDarken ?? 0.42;
  const sheen = opts.sheen ?? 0.34;
  const microStrand = opts.microStrand ?? 0.0; // 1.0 = smooth procedural tapered hair fiber (brows/lashes)
  const rootFade = opts.rootFade ?? 0.0; // >0 softens tuft root edge to 0 (eliminates flat beard tops!)

  return new THREE.ShaderMaterial({
    name: opts.name ?? `hairCard_${blendPass}`,
    side: THREE.DoubleSide,
    transparent: isSoft,
    depthWrite: !isSoft,
    polygonOffset: Boolean(opts.polygonOffset),
    polygonOffsetFactor: opts.polygonOffset ? -1 : 0,
    polygonOffsetUnits: opts.polygonOffset ? -1 : 0,
    uniforms: {
      uAtlas: { value: atlas },
      uNormalMap: { value: normalMap },
      uHasAtlas: { value: atlas ? 1.0 : 0.0 },
      uColor: { value: new THREE.Color('#281d18') },
      uGray: { value: 0.0 },
      uKeyDir: { value: new THREE.Vector3(0.55, 0.52, 0.65).normalize() },
      uAlphaTest: { value: alphaTest },
      uOpacity: { value: opacity },
      uIsSoft: { value: isSoft ? 1.0 : 0.0 },
      uRootDarken: { value: rootDarken },
      uSheen: { value: sheen },
      uRoughness: { value: 0.46 },
      uMicroStrand: { value: microStrand },
      uRootFade: { value: rootFade },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aTangent;
      attribute float aTint;
      attribute float aRootToTip;
      attribute float aAcross;
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vTangentW;
      varying vec3 vWorldPos;
      varying float vTint;
      varying float vRootToTip;
      varying float vAcross;

      void main() {
        vUv = uv;
        vTint = aTint;
        vRootToTip = aRootToTip;
        vAcross = aAcross;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPos.xyz;
        mat3 nMat = mat3(modelMatrix);
        vNormalW = normalize(nMat * normal);
        vTangentW = normalize(nMat * aTangent);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uAtlas;
      uniform sampler2D uNormalMap;
      uniform float uHasAtlas;
      uniform vec3 uColor;
      uniform float uGray;
      uniform vec3 uKeyDir;
      uniform float uAlphaTest;
      uniform float uOpacity;
      uniform float uIsSoft;
      uniform float uRootDarken;
      uniform float uSheen;
      uniform float uRoughness;
      uniform float uMicroStrand;
      uniform float uRootFade;

      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vTangentW;
      varying vec3 vWorldPos;
      varying float vTint;
      varying float vRootToTip;
      varying float vAcross;

      float kajiyaSpec(vec3 T, vec3 V, vec3 L, float exponent) {
        vec3 H = normalize(L + V);
        float TdotH = dot(T, H);
        float sinTH = sqrt(max(0.0, 1.0 - TdotH * TdotH));
        return pow(sinTH, exponent);
      }

      void main() {
        vec4 tex = uHasAtlas > 0.5 ? texture2D(uAtlas, vUv) : vec4(0.68, 0.5, vRootToTip, 1.0);

        // Atlas already encodes staggered organic roots & wispy tips (zero flat horizontal erasure!)
        float tipMask = 1.0 - smoothstep(0.76, 1.0, vRootToTip) * 0.55;
        float rSoft = uRootFade > 0.001 ? smoothstep(0.0, uRootFade, vRootToTip) : 1.0;
        float atlasAlpha = tex.a * tipMask * rSoft;

        // Smooth tapered fiber alpha for ultra-fine individual strokes (brows, lashes, whiskers)
        float edgeDist = abs(vAcross * 2.0 - 1.0);
        float fiberEdge = 1.0 - smoothstep(0.18, 1.0, edgeDist);
        float fiberTip = 1.0 - smoothstep(0.58, 1.0, vRootToTip);
        float fiberRoot = smoothstep(0.0, 0.12, vRootToTip);
        float fiberAlpha = fiberEdge * mix(0.55, 1.0, fiberRoot) * mix(0.15, 1.0, fiberTip);

        float alpha = mix(atlasAlpha, fiberAlpha, uMicroStrand);
        if (alpha < uAlphaTest) discard;
        float outAlpha = uIsSoft > 0.5 ? clamp(alpha * uOpacity, 0.0, 1.0) : 1.0;

        float lumRaw = mix(tex.r, 0.55 + 0.45 * (1.0 - edgeDist * 0.55), uMicroStrand * 0.75);
        float lum = mix(0.74, 1.18, lumRaw);
        float strandGrad = mix(uRootDarken, 1.06, smoothstep(0.0, 0.72, vRootToTip));
        vec3 tintMul = mix(vec3(0.88, 0.86, 0.85), vec3(1.10, 1.08, 1.04), vTint);
        vec3 baseCol = uColor * lum * tintMul * strandGrad;

        // Salt-and-pepper graying (negligible when uGray < 0.02)
        float strandGrayNoise = fract(lumRaw * 5.73 + vTint * 11.13);
        float grayMask = smoothstep(1.0 - uGray * 1.15, 1.0 - uGray * 0.35 + 0.08, strandGrayNoise);
        float grayAmt = uGray < 0.02 ? 0.0 : clamp(grayMask * uGray * 1.15 + uGray * uGray * 0.55, 0.0, 0.92);
        vec3 silverCol = vec3(0.50, 0.52, 0.55) * mix(0.72, 1.12, lumRaw) * mix(0.74, 1.04, vRootToTip);
        vec3 albedo = mix(baseCol, silverCol, grayAmt);

        vec3 N = normalize(vNormalW);
        if (!gl_FrontFacing) N = -N;
        vec3 T = normalize(vTangentW);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uKeyDir);
        vec3 rimL = normalize(vec3(-L.x * 0.9, 0.42, -0.72));

        float shift = (tex.g - 0.5) * 0.14 * (1.0 - uMicroStrand * 0.6);
        vec3 T1 = normalize(T + N * (shift - 0.05));
        vec3 T2 = normalize(T + N * (shift + 0.09));

        float NdotL = dot(N, L);
        float wrap = clamp((NdotL + 0.60) / 1.60, 0.0, 1.0);
        float hemi = 0.5 + 0.5 * N.y;

        float exp1 = mix(82.0, 34.0, uRoughness);
        float exp2 = mix(40.0, 18.0, uRoughness);
        // Damp specular on vertical temple/side cards so dark hair never flashes pale silver-grey
        float crownSpecGate = 0.28 + 0.72 * smoothstep(-0.1, 0.75, N.y);
        float spec1 = kajiyaSpec(T1, V, L, exp1) * uSheen * 0.50 * (0.28 + 0.72 * wrap) * crownSpecGate;
        float spec2 = kajiyaSpec(T2, V, L, exp2) * uSheen * 0.28 * (0.24 + 0.76 * wrap) * crownSpecGate;
        vec3 specCol1 = mix(vec3(0.82, 0.78, 0.74), albedo * 1.45, 0.68);
        vec3 specCol2 = mix(albedo * 1.45, vec3(0.82, 0.78, 0.74), 0.18);

        float fres = pow(1.0 - max(0.0, dot(N, V)), 3.0);
        float rimWrap = max(0.0, dot(-N, rimL) * 0.5 + 0.5);
        float rim = fres * (0.18 + 0.42 * rimWrap);

        vec3 ambient = albedo * mix(vec3(0.11, 0.10, 0.12), vec3(0.26, 0.25, 0.28), hemi);
        vec3 diffuse = albedo * wrap * vec3(1.05, 1.01, 0.96) * 0.76;
        vec3 specular = (specCol1 * spec1 + specCol2 * spec2) * smoothstep(0.08, 0.48, vRootToTip);
        vec3 rimLight = mix(albedo, vec3(0.75, 0.78, 0.86), 0.10) * rim * 0.08;

        vec3 color = ambient + diffuse + specular + rimLight;
        color = color / (1.0 + color * 0.26);

        gl_FragColor = vec4(color, outAlpha);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });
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

// Area-weighted triangle pool builder for uniform sampling across scalp & beard regions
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

function sampleTriPool(triPool, count, seed, filterFn, zoneTag) {
  const rng = mulberry32(seed);
  const pool = filterFn ? triPool.filter((t) => filterFn(t.mx, t.my, t.mz, t)) : triPool;
  if (pool.length === 0 || count <= 0) return [];
  let totalArea = 0;
  const cdf = new Float32Array(pool.length);
  for (let i = 0; i < pool.length; i++) {
    totalArea += pool[i].area;
    cdf[i] = totalArea;
  }
  const out = [];
  for (let i = 0; i < count; i++) {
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
    out.push({
      v: t.v,
      b: [b0, b1, b2],
      mx: t.mx,
      my: t.my,
      mz: t.mz,
      rand1: rng(),
      rand2: rng(),
      rand3: rng(),
      rand4: rng(),
      atlasCol: Math.floor(rng() * ATLAS_COLS.length),
      zone: zoneTag,
    });
  }
  return out;
}

// Deterministic grid-hashed Poisson-disc (blue-noise) sampler over triangle pools for uniform
// crown/temple/side/back & beard coverage with zero random clumping holes!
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
  let curMinDist = Math.max(0.0015, minDist || 0.006);
  const passes = [1.0, 0.72, 0.48, 0.25, 0.0];

  for (let pass = 0; pass < passes.length && out.length < targetCount; pass++) {
    const md = curMinDist * passes[pass];
    const mdSq = md * md;
    const cellSize = Math.max(md, 0.003);
    const grid = new Map();
    const cellKey = (ix, iy, iz) => `${ix},${iy},${iz}`;

    const insertPoint = (px, py, pz) => {
      const ix = Math.floor(px / cellSize);
      const iy = Math.floor(py / cellSize);
      const iz = Math.floor(pz / cellSize);
      const k = cellKey(ix, iy, iz);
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
      : Math.max(targetCount * 8, 1200);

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
              const bucket = grid.get(cellKey(ix + dx, iy + dy, iz + dz));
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
        atlasCol: Math.floor(rng() * ATLAS_COLS.length),
        zone: zoneTag,
      });
    }
  }
  return out;
}

function createRibbonGeometry(numCards, segments, flipY = true) {
  const vertsPerCard = (segments + 1) * 2;
  const idxPerCard = segments * 6;
  const positions = new Float32Array(numCards * vertsPerCard * 3);
  const normals = new Float32Array(numCards * vertsPerCard * 3);
  const tangents = new Float32Array(numCards * vertsPerCard * 3);
  const uvs = new Float32Array(numCards * vertsPerCard * 2);
  const tints = new Float32Array(numCards * vertsPerCard);
  const rootToTip = new Float32Array(numCards * vertsPerCard);
  const across = new Float32Array(numCards * vertsPerCard);
  const indices = new Uint32Array(numCards * idxPerCard);

  for (let c = 0; c < numCards; c++) {
    const vBase = c * vertsPerCard;
    const iBase = c * idxPerCard;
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
      const vCoord = flipY ? 1.0 - t : t;
      const r = vBase + s * 2;
      rootToTip[r] = t;
      rootToTip[r + 1] = t;
      across[r] = 0.0;
      across[r + 1] = 1.0;
      uvs[r * 2 + 1] = vCoord;
      uvs[(r + 1) * 2 + 1] = vCoord;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geom.setAttribute('aTangent', new THREE.BufferAttribute(tangents, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setAttribute('aTint', new THREE.BufferAttribute(tints, 1));
  geom.setAttribute('aRootToTip', new THREE.BufferAttribute(rootToTip, 1));
  geom.setAttribute('aAcross', new THREE.BufferAttribute(across, 1));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  return geom;
}

function setRibbonUVAndTint(geom, cardIdx, segments, atlasCol, tint, flipU = false) {
  const vertsPerCard = (segments + 1) * 2;
  const [u0, u1] = ATLAS_COLS[atlasCol % ATLAS_COLS.length];
  const ua = flipU ? u1 : u0;
  const ub = flipU ? u0 : u1;
  const uvs = geom.attributes.uv.array;
  const tints = geom.attributes.aTint.array;
  const vBase = cardIdx * vertsPerCard;
  for (let s = 0; s <= segments; s++) {
    const r = vBase + s * 2;
    uvs[r * 2] = ua;
    uvs[(r + 1) * 2] = ub;
    tints[r] = tint;
    tints[r + 1] = tint;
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
  const ex = p.x / (rx * rx);
  const ey = (p.y - HEAD_CENTER.y) / (ry * ry);
  const ez = (p.z - HEAD_CENTER.z) / (rz * rz);
  outN.set(ex, ey, ez);
  if (outN.lengthSq() > 1e-10) outN.normalize();
  else outN.set(0, 1, 0);
  return outN;
}

function pushOutsideHeadLocal(p, rx = HEAD_RX, ry = HEAD_RY, rz = HEAD_RZ, minPad = 0.004) {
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
  // Continuous smooth neck/shoulder capsule starting seamlessly from y < 0.30 (zero nape cliff!)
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
  else outN.set(0, 0, 1);
}

export function createHairSystem(argA, argB) {
  // Support both createHairSystem(textures, modelOrAnchors) and createHairSystem(modelOrAnchors, textures)
  const aIsModel = Boolean(argA && (argA.anchors || argA.scalp));
  const textures = aIsModel ? argB : argA;
  const anchorsOrModel = aIsModel ? argA : argB;
  const anchors = anchorsOrModel?.anchors ?? anchorsOrModel;

  const group = new THREE.Group();
  group.name = 'hairSystem';

  const flipY = textures?.hairAtlas ? textures.hairAtlas.flipY !== false : true;

  // NOTE: scalpShell has been completely removed (Finding #9).
  // Buzz Cut is rendered 100% by skinShader.js (uBuzzStrength = 1.0), and sculpted
  // styles rely on smooth UV hairline_mask.r root shadow beneath guide-curve ribbons.
  const hairMat = makeHairCardMaterial(textures, {
    name: 'hairCardsCore',
    blendPass: 'cutout',
    alphaTest: 0.28,
    rootDarken: 0.45,
    sheen: 0.32,
  });
  const hairMatSoft = makeHairCardMaterial(textures, {
    name: 'hairCardsSoft',
    blendPass: 'soft',
    alphaTest: 0.02,
    opacity: 0.58,
    rootDarken: 0.45,
    sheen: 0.32,
  });
  const browMat = makeHairCardMaterial(textures, {
    name: 'browStrandsSoft',
    blendPass: 'soft',
    alphaTest: 0.01,
    opacity: 0.76,
    rootDarken: 0.78,
    sheen: 0.12,
    polygonOffset: true,
    microStrand: 1.0,
  });
  const lashMat = makeHairCardMaterial(textures, {
    name: 'lashStrandsSoft',
    blendPass: 'soft',
    alphaTest: 0.01,
    opacity: 0.94,
    rootDarken: 0.88,
    sheen: 0.18,
    polygonOffset: true,
    microStrand: 1.0,
  });
  // Soft alpha-blended airy multi-fiber atlas tufts with root fade (zero flat tops or barcode sticks)
  const beardMat = makeHairCardMaterial(textures, {
    name: 'beardCardsCore',
    blendPass: 'soft',
    alphaTest: 0.01,
    opacity: 0.76,
    rootDarken: 0.52,
    sheen: 0.14,
    polygonOffset: true,
    microStrand: 0.0,
    rootFade: 0.16,
  });

  let hairMesh = null;
  let hairMeshSoft = null;
  let hairCards = [];
  let currentStyle = null;
  let currentHairDensity = -1;

  let browMesh = null;
  const browStrokes = [];

  let lashMesh = null;
  const lashStrokes = [];

  let beardMesh = null;
  let beardCards = [];
  let currentBeardKey = '';

  let scalpTriPool = null;
  const beardTriPools = { full: null, mustache: null, goatee: null };
  let lastDeformVersion = -1;

  // Scratch objects (zero per-frame heap allocation)
  const pRoot = new THREE.Vector3();
  const nRoot = new THREE.Vector3();
  const pCur = new THREE.Vector3();
  const pPrev = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const arcTan = new THREE.Vector3();
  const side = new THREE.Vector3();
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
  const tmpBunWorld = new THREE.Vector3();
  const tmpKeyDir = new THREE.Vector3();
  const tmpLashBase = new THREE.Color('#090808');

  function ensureScalpPool(origPos) {
    if (!scalpTriPool) {
      scalpTriPool = buildTriPool(anchors?.scalpTris || [], origPos);
    }
  }

  function ensureBeardPools(origPos) {
    if (!beardTriPools.full) {
      // Read dense anchors.beardTris directly (never sparse anchors.beard.*)
      beardTriPools.full = buildTriPool(anchors?.beardTris?.full || [], origPos);
      beardTriPools.mustache = buildTriPool(anchors?.beardTris?.mustache || [], origPos);
      beardTriPools.goatee = buildTriPool(anchors?.beardTris?.goatee || [], origPos);
    }
  }

  function rebuildHairCards(style, density, origPos) {
    if (hairMeshSoft) {
      group.remove(hairMeshSoft);
      hairMeshSoft = null;
    }
    if (hairMesh) {
      hairMesh.geometry.dispose();
      group.remove(hairMesh);
      hairMesh = null;
    }
    hairCards = [];
    currentStyle = style;
    currentHairDensity = density;

    // Bald and Buzz Cut emit zero 3D hair ribbons (Buzz Cut rendered 100% by skinShader.js!)
    if (!style || style === 'bald' || style === 'buzz') return;

    ensureScalpPool(origPos);
    const dMul = clamp(density ?? 1.0, 0.35, 1.5);
    const addBun = style === 'highBun';

    // Two-tier layered Poisson-disc scalp ribbons (950-1200 total at density=1.0)
    // ~45% inner volume base layer (strips 0-1) + ~55% outer detail clumped strands (strips 1-3)
    let baseCount = 980;
    let hairlineCount = 0;
    if (style === 'shortTextured') { baseCount = 980; hairlineCount = 160; }
    else if (style === 'sweptBack') { baseCount = 960; hairlineCount = 175; }
    else if (style === 'sidePart') { baseCount = 960; hairlineCount = 160; }
    else if (style === 'mediumWavy') { baseCount = 1040; hairlineCount = 0; }
    else if (style === 'classicBob') { baseCount = 1080; hairlineCount = 0; }
    else if (style === 'longLayered') { baseCount = 1140; hairlineCount = 0; }
    else if (style === 'highBun') { baseCount = 860; hairlineCount = 165; }

    const totalMain = Math.round(baseCount * dMul);
    const volCount = Math.round(totalMain * 0.45);
    const detCount = totalMain - volCount;
    const hlCount = Math.round(hairlineCount * dMul);
    const bunCount = addBun ? Math.round(160 * dMul) : 0;

    // Poisson-disc uniform coverage across entire scalp (crown, temples, sides, back!)
    const scalpFilter = (mx, my, mz) => my > 0.246 && mz < 0.124;
    const volSampled = sampleTriPoolPoisson(scalpTriPool, volCount, 0.0095, 1007, scalpFilter, 'base', origPos);
    const detSampled = sampleTriPoolPoisson(scalpTriPool, detCount, 0.0085, 2029, scalpFilter, 'detail', origPos);

    // Dedicated front/temple baby-hair hairline row (eliminates stepped square hairline blocks!)
    const hlFilter = (mx, my, mz) => {
      const ax = Math.abs(mx);
      const hlFront = 0.354 - 0.022 * smoothstep(0.018, 0.066, ax);
      const isFrontBand = mz > 0.048 && my >= hlFront - 0.012 && my <= hlFront + 0.024;
      const isTempleBand = mz > 0.005 && mz <= 0.065 && ax > 0.052 && my >= 0.285 && my <= 0.335;
      return isFrontBand || isTempleBand;
    };
    const hlSampled = hlCount > 0
      ? sampleTriPoolPoisson(scalpTriPool, hlCount, 0.0050, 3041, hlFilter, 'hairline', origPos)
      : [];

    // Explicit crown whorl seal cluster (eliminates star-shaped bare scalp gap on shortTextured!)
    let whorlTarget = 0;
    if (style === 'shortTextured') whorlTarget = Math.round(200 * dMul);
    else if (style === 'sweptBack' || style === 'sidePart') whorlTarget = Math.round(90 * dMul);
    const whorlFilter = (mx, my, mz) => my > 0.355 && Math.abs(mx) < 0.060 && mz > -0.062 && mz < 0.060;
    const whorlSampled = whorlTarget > 0
      ? sampleTriPoolPoisson(scalpTriPool, whorlTarget, 0.0065, 4057, whorlFilter, 'whorl', origPos)
      : [];

    const totalCards = volSampled.length + detSampled.length + hlSampled.length + whorlSampled.length + bunCount;
    const geom = createRibbonGeometry(totalCards, CARD_SEGMENTS, flipY);
    let cursor = 0;

    for (let i = 0; i < volSampled.length; i++) {
      const s = volSampled[i];
      const col = Math.floor(s.rand4 * 2); // dense strips 0-1 seal scalp
      setRibbonUVAndTint(geom, cursor++, CARD_SEGMENTS, col, 0.10 + s.rand1 * 0.72, s.rand2 > 0.5);
      hairCards.push({ type: 'scalp', tier: 'base', v: s.v, b: s.b, r1: s.rand1, r2: s.rand2, r3: s.rand3, r4: s.rand4 });
    }
    for (let i = 0; i < detSampled.length; i++) {
      const s = detSampled[i];
      const col = 1 + Math.floor(s.rand4 * 3); // clumped/airy strips 1-3 for texture
      setRibbonUVAndTint(geom, cursor++, CARD_SEGMENTS, col, 0.18 + s.rand1 * 0.82, s.rand2 > 0.5);
      hairCards.push({ type: 'scalp', tier: 'detail', v: s.v, b: s.b, r1: s.rand1, r2: s.rand2, r3: s.rand3, r4: s.rand4 });
    }
    for (let i = 0; i < hlSampled.length; i++) {
      const s = hlSampled[i];
      const col = 2 + Math.floor(s.rand4 * 2); // fine airy strips 2-3 for soft baby-hair hairline
      setRibbonUVAndTint(geom, cursor++, CARD_SEGMENTS, col, 0.14 + s.rand1 * 0.76, s.rand2 > 0.5);
      hairCards.push({ type: 'scalp', tier: 'hairline', v: s.v, b: s.b, r1: s.rand1, r2: s.rand2, r3: s.rand3, r4: s.rand4 });
    }
    for (let i = 0; i < whorlSampled.length; i++) {
      const s = whorlSampled[i];
      const col = i % 2 === 0 ? Math.floor(s.rand4 * 2) : 1 + Math.floor(s.rand4 * 2);
      setRibbonUVAndTint(geom, cursor++, CARD_SEGMENTS, col, 0.10 + s.rand1 * 0.70, s.rand2 > 0.5);
      hairCards.push({ type: 'scalp', tier: i % 2 === 0 ? 'base' : 'detail', v: s.v, b: s.b, r1: s.rand1, r2: s.rand2, r3: s.rand3, r4: s.rand4 });
    }

    if (addBun) {
      const rng = mulberry32(7789);
      for (let i = 0; i < bunCount; i++) {
        const r1 = rng(), r2 = rng(), r3 = rng(), r4 = rng();
        const col = Math.floor(rng() * 2);
        setRibbonUVAndTint(geom, cursor++, CARD_SEGMENTS, col, 0.18 + r1 * 0.82, r2 > 0.5);
        hairCards.push({
          type: 'bun',
          r1,
          r2,
          r3,
          r4,
          idx: i,
          total: bunCount,
        });
      }
    }

    hairMesh = new THREE.Mesh(geom, hairMat);
    hairMesh.name = 'hairCardsCore';
    hairMesh.castShadow = false;
    hairMesh.receiveShadow = true;
    hairMesh.renderOrder = 2;
    group.add(hairMesh);

    hairMeshSoft = new THREE.Mesh(geom, hairMatSoft);
    hairMeshSoft.name = 'hairCardsSoft';
    hairMeshSoft.castShadow = false;
    hairMeshSoft.receiveShadow = false;
    hairMeshSoft.renderOrder = 4;
    hairMeshSoft.userData.exportSkip = true;
    group.add(hairMeshSoft);
  }

  function updateHairGeometry(origPos, origNorm, style, headMatrix) {
    if (!hairMesh || hairCards.length === 0) return;
    headMatCur.copy(headMatrix);
    headMatInv.copy(headMatrix).invert();
    headQuat.setFromRotationMatrix(headMatCur);
    headQuatInv.copy(headQuat).invert();

    const geom = hairMesh.geometry;
    const posArr = geom.attributes.position.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;

    // World down rotated into head-local space (preserves unit length cleanly via quaternion!)
    gravityLocal.set(0, -1, 0).applyQuaternion(headQuatInv);
    tmpBunWorld.copy(BUN_CENTER).applyMatrix4(headMatCur);

    for (let c = 0; c < hairCards.length; c++) {
      const card = hairCards[c];
      const vBase = c * CARD_VERTS;

      if (card.type === 'bun') {
        // Finding #5 fix: rotate local bun offset with headQuat (applyQuaternion preserves meter length —
        // NEVER transformDirection, which normalizes to 1.0 m and explodes the bun!)
        const angle = (card.idx / Math.max(1, card.total)) * Math.PI * 2 + card.r1 * 0.55;
        const elev = (card.r2 - 0.5) * 1.15;
        const bunRad = 0.021 + card.r3 * 0.008; // compact sculpted ~0.028 m knot
        const wrapDir = card.r4 > 0.35 ? 1 : -1;
        const width = 0.0055 + card.r2 * 0.0032; // narrow 5.5-8.7 mm ribbons

        for (let s = 0; s <= CARD_SEGMENTS; s++) {
          const t = s / CARD_SEGMENTS;
          const a = angle + wrapDir * t * 2.35;
          const arch = 0.80 + 0.28 * Math.sin(t * Math.PI);
          const r = bunRad * arch;
          localPos.set(
            Math.cos(a) * r,
            Math.sin(elev + t * 0.6) * bunRad * 0.78,
            Math.sin(a) * r * 0.88
          );
          // Apply headQuat directly to preserve exact ~0.028 m radius around BUN_CENTER
          tmpA.copy(localPos).applyQuaternion(headQuat);
          pCur.copy(tmpBunWorld).add(tmpA);

          tangent.set(-Math.sin(a) * wrapDir, 0.22 * (card.r2 - 0.5), Math.cos(a) * wrapDir * 0.88)
            .normalize()
            .applyQuaternion(headQuat);
          surfNorm.copy(localPos);
          if (surfNorm.lengthSq() < 1e-8) surfNorm.set(0, 1, 0);
          else surfNorm.normalize();
          surfNorm.applyQuaternion(headQuat);
          side.crossVectors(tangent, surfNorm);
          if (side.lengthSq() < 1e-8) side.set(1, 0, 0);
          else side.normalize();

          const hw = width * Math.sin(Math.pow(t, 0.6) * Math.PI * 0.90 + 0.16) * 0.5;
          const p3 = (vBase + s * 2) * 3;
          posArr[p3] = pCur.x - side.x * hw;
          posArr[p3 + 1] = pCur.y - side.y * hw;
          posArr[p3 + 2] = pCur.z - side.z * hw;
          posArr[p3 + 3] = pCur.x + side.x * hw;
          posArr[p3 + 4] = pCur.y + side.y * hw;
          posArr[p3 + 5] = pCur.z + side.z * hw;
          normArr[p3] = surfNorm.x; normArr[p3 + 1] = surfNorm.y; normArr[p3 + 2] = surfNorm.z;
          normArr[p3 + 3] = surfNorm.x; normArr[p3 + 4] = surfNorm.y; normArr[p3 + 5] = surfNorm.z;
          tanArr[p3] = tangent.x; tanArr[p3 + 1] = tangent.y; tanArr[p3 + 2] = tangent.z;
          tanArr[p3 + 3] = tangent.x; tanArr[p3 + 4] = tangent.y; tanArr[p3 + 5] = tangent.z;
        }
        continue;
      }

      evalAnchor(card.v, card.b, origPos, origNorm, pRoot, nRoot);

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
      let width = 0.0072; // narrow fine ribbons: 5.5 - 9.5 mm
      let rootOffset = 0.0012;
      let gravWeight = 0.45;
      let hugStrength = 0.72; // projects flow tangentially onto skull envelope to prevent tenting!
      let minPad = 0.0038;
      let waveAmp = 0.0;
      let waveFreq = 1.0;
      let curlIn = 0.0;
      let loft = 0.004;
      const spreadX = card.r1 - 0.5;
      const spreadY = card.r2 - 0.5;

      let partX = null;
      let partSideSign = 1;
      const tier = card.tier || 'base';
      // Close nape split on back of head so parted long/bob/wavy styles flow cleanly down the nape!
      const backNoPart = smoothstep(0.005, -0.045, lz);
      const partWeight = 1.0 - backNoPart * 0.94;

      if (style === 'shortTextured') {
        const whorlBack = smoothstep(-0.028, -0.062, lz);
        length = mixNum(0.038, 0.058, isTop) + card.r3 * 0.016 - isSide * 0.004 - whorlBack * 0.004;
        width = 0.011 + card.r4 * 0.004;
        rootOffset = 0.0022;
        gravWeight = 0.30 + isSide * 0.36 + whorlBack * 0.40;
        hugStrength = 0.78;
        minPad = 0.0042;
        loft = mixNum(0.002, 0.006, isTop) + card.r2 * 0.002;
        // Coherent forward-and-down crown sweep (eliminates star-shaped whorl divergence sink!)
        flowDir.set(
          lx * 0.65 + isTop * 0.28 + spreadX * 0.22,
          isTop * 0.06 - whorlBack * 0.72 - isSide * 0.64 + spreadY * 0.10,
          isTop * 0.62 + isFront * 0.24 - whorlBack * 0.78
        );
      } else if (style === 'sweptBack') {
        length = mixNum(0.056, 0.094, isTop) + card.r3 * 0.018 - isSide * 0.010;
        width = 0.011 + card.r4 * 0.004;
        rootOffset = 0.0024;
        gravWeight = 0.22 + isBack * 0.38;
        hugStrength = 0.86;
        minPad = 0.0046;
        loft = mixNum(0.003, 0.008, isTop);
        flowDir.set(
          lx * 0.90 + spreadX * 0.16,
          isTop * 0.16 + isFront * 0.14 - isBack * 0.64,
          -0.96 - isFront * 0.18
        );
      } else if (style === 'sidePart') {
        partX = 0.028;
        partSideSign = lx >= partX ? 1 : -1;
        const sideSign = partSideSign;
        length = mixNum(0.052, 0.092, isTop) + card.r3 * 0.020 - isSide * 0.010;
        width = 0.011 + card.r4 * 0.004;
        rootOffset = 0.0024;
        gravWeight = 0.24 + isSide * 0.32;
        hugStrength = 0.86;
        minPad = 0.0045;
        loft = mixNum(0.003, 0.009, isTop) * (1 - Math.exp(-Math.pow((lx - partX) * 28, 2)) * 0.45);
        flowDir.set(
          sideSign * partWeight * (0.64 + isTop * 0.52) + spreadX * 0.14,
          isFront * 0.10 - isBack * 0.62 - isSide * 0.42,
          isFront * (sideSign < 0 ? 0.24 : -0.18) - 0.62 - isBack * 0.38
        );
      } else if (style === 'mediumWavy') {
        partX = -0.004;
        partSideSign = lx >= partX ? 1 : -1;
        const sideSign = partSideSign;
        length = mixNum(0.145, 0.215, smoothstep(0.275, 0.40, ly)) + card.r3 * 0.036;
        width = 0.012 + card.r4 * 0.004;
        rootOffset = 0.0026;
        gravWeight = 0.82;
        hugStrength = 0.88;
        minPad = 0.0048;
        loft = mixNum(0.003, 0.009, isTop);
        waveAmp = 0.008 + card.r2 * 0.006;
        waveFreq = 1.6 + card.r1 * 0.5;
        flowDir.set(
          sideSign * partWeight * (0.58 + isFront * 0.44),
          -0.46 - isBack * 0.54,
          -0.30 - isBack * 0.16
        );
      } else if (style === 'classicBob') {
        partX = 0.0;
        partSideSign = lx >= partX ? 1 : -1;
        const sideSign = partSideSign;
        length = mixNum(0.115, 0.168, smoothstep(0.27, 0.40, ly)) + card.r3 * 0.036 - isFront * 0.014;
        width = 0.012 + card.r4 * 0.004;
        rootOffset = 0.0026;
        gravWeight = 0.86;
        hugStrength = 0.88;
        minPad = 0.0048;
        loft = mixNum(0.003, 0.009, isTop);
        curlIn = 0.018;
        // Clean center part sweeping front strands past the outer eye corners (closed at nape!)
        const partPush = isFront * (1.15 - Math.min(absX * 6.5, 0.35));
        flowDir.set(
          sideSign * partWeight * (0.64 + partPush),
          -0.60 - isBack * 0.42,
          -0.32 - isBack * 0.14
        );
      } else if (style === 'longLayered') {
        partX = 0.003;
        partSideSign = lx >= partX ? 1 : -1;
        const sideSign = partSideSign;
        length = mixNum(0.225, 0.325, smoothstep(0.27, 0.40, ly)) + card.r3 * 0.050;
        width = 0.013 + card.r4 * 0.004;
        rootOffset = 0.0026;
        gravWeight = 0.88;
        hugStrength = 0.88;
        minPad = 0.0048;
        loft = mixNum(0.003, 0.009, isTop);
        waveAmp = 0.007 + card.r2 * 0.006;
        waveFreq = 1.45 + card.r1 * 0.45;
        flowDir.set(
          sideSign * partWeight * (0.52 + isFront * 0.38),
          -0.56 - isBack * 0.46,
          -0.30 - isBack * 0.14
        );
      } else if (style === 'highBun') {
        // Pull tightly along skull envelope straight into BUN_CENTER
        tmpA.copy(BUN_CENTER).sub(localPos);
        length = clamp(tmpA.length() * 1.04, 0.035, 0.18);
        width = 0.011 + card.r4 * 0.004;
        rootOffset = 0.0022;
        gravWeight = 0.0;
        hugStrength = 0.94;
        minPad = 0.0042;
        loft = 0.002;
        flowDir.copy(tmpA);
      }

      // Two-tier layered strand width & lift (base seals scalp, detail clumps, hairline softens edge)
      if (tier === 'base') {
        width = 0.010 + card.r4 * 0.003; // 10-13 mm inner volume seal
        rootOffset = Math.max(0.0018, rootOffset - 0.0006);
        minPad = Math.max(0.0032, minPad - 0.0010);
      } else if (tier === 'detail') {
        width = 0.006 + card.r4 * 0.003; // 6-9 mm outer clumped strands
        loft += 0.002;
      } else if (tier === 'hairline') {
        width = 0.0036 + card.r4 * 0.0024; // 3.6-6.0 mm fine feathered baby hairs (zero sawtooth!)
        length = Math.min(length, 0.020 + card.r3 * 0.022);
        rootOffset = 0.0012;
        minPad = 0.0024;
        loft *= 0.25;
      }

      if (flowDir.lengthSq() < 1e-6) flowDir.set(0, -1, -0.3);
      flowDir.normalize();

      const stepLen = length / CARD_SEGMENTS;
      rootLocalNorm.copy(nRoot).applyQuaternion(headQuatInv).normalize();
      pCur.copy(localPos).addScaledVector(rootLocalNorm, rootOffset);

      // Subtle tangent jitter on hairline roots to break up stepped sawtooth alignment
      if (tier === 'hairline') {
        pCur.x += (card.r1 - 0.5) * 0.006;
        pCur.y += (card.r2 - 0.5) * 0.004;
      }
      // Overlap crown whorl roots slightly backward along flowDir so strands interleave across whorl
      if (style === 'shortTextured' && ly > 0.365) {
        pCur.addScaledVector(flowDir, -0.006);
      }

      // Interleave left/right root rows snugly across the part line (eliminates bald V-part!)
      if (partX !== null) {
        const distToPart = Math.abs(lx - partX);
        if (distToPart < 0.026) {
          pCur.x -= partSideSign * (0.0045 + card.r2 * 0.0045) * (1.0 - distToPart / 0.026);
        }
      }

      // Expand collision padding dynamically if identity sliders inflated this skull beyond canonical
      const rootD = Math.hypot(
        localPos.x / HEAD_RX,
        (localPos.y - HEAD_CENTER.y) / HEAD_RY,
        (localPos.z - HEAD_CENTER.z) / HEAD_RZ
      );
      const effMinPad = minPad + Math.max(0, rootD - 1.0) * 0.095;

      // Keep face opening clean strictly below hairline (never pulls crown/forehead strands away!)
      const faceClear = smoothstep(0.048, 0.115, lz) * smoothstep(0.335, 0.268, ly) * smoothstep(0.060, 0.015, absX);
      if (style !== 'shortTextured' && style !== 'highBun' && faceClear > 0.05) {
        pCur.x += (lx >= 0 ? 1 : -1) * faceClear * 0.020;
      }

      side.crossVectors(flowDir, rootLocalNorm);
      if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
      side.normalize();

      for (let s = 0; s <= CARD_SEGMENTS; s++) {
        const t = s / CARD_SEGMENTS;
        if (s > 0) {
          pPrev.copy(pCur);

          if (style === 'highBun') {
            // Re-aim directly toward BUN_CENTER every step so strands converge cleanly
            stepDir.copy(BUN_CENTER).sub(pCur);
            if (stepDir.lengthSq() > 1e-6) stepDir.normalize();
            else stepDir.copy(flowDir);
          } else {
            stepDir.copy(flowDir);
            if (gravWeight > 0) {
              const gMix = gravWeight * smoothstep(0.02, 0.58, t);
              stepDir.lerp(gravityLocal, gMix).normalize();
            }
            // Gentle crown lift near roots only (decays cleanly so ends never tent!)
            const rootArch = Math.sin(t * Math.PI) * (1 - t) * loft;
            stepDir.addScaledVector(rootLocalNorm, (rootArch / Math.max(length, 0.015)) * 0.55).normalize();
          }

          // Project outward radial component only ABOVE the occiput so nape strands hang smoothly downward!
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

          // Subtle coherent wave modulation for wavy & long layered styles
          if (waveAmp > 0) {
            const wEnv = smoothstep(0.20, 0.88, t);
            const phase = t * Math.PI * 2 * waveFreq + card.r3 * Math.PI * 2;
            pCur.addScaledVector(side, Math.sin(phase) * waveAmp * wEnv * (2.0 / CARD_SEGMENTS));
          }

          // Gentle inward tip tuck for classicBob below jaw
          if (curlIn > 0 && t > 0.55) {
            const ct = smoothstep(0.55, 1.0, t);
            tmpB.set(-pCur.x, 0, 0.01 - pCur.z);
            if (tmpB.lengthSq() > 1e-6) {
              tmpB.normalize();
              pCur.addScaledVector(tmpB, curlIn * ct * (1.4 / CARD_SEGMENTS));
            }
          }

          // Keep front of face unobstructed along classicBob/mediumWavy/longLayered drape (below hairline!)
          if (style === 'classicBob' || style === 'mediumWavy' || style === 'longLayered') {
            const fc = smoothstep(0.052, 0.114, pCur.z) * smoothstep(0.344, 0.255, pCur.y) * smoothstep(0.064, 0.012, Math.abs(pCur.x));
            if (fc > 0.01) {
              pCur.x += (pCur.x >= 0 ? 1 : -1) * fc * 0.018;
              pCur.z -= fc * 0.008;
            }
          }

          // Smooth fitted ellipsoid/neck/shoulder collision envelope (auto-expands with identity sliders)
          pushOutsideHeadLocal(pCur, HEAD_RX, HEAD_RY, HEAD_RZ, effMinPad);

          tangent.subVectors(pCur, pPrev);
          if (tangent.lengthSq() > 1e-8) tangent.normalize();
          else tangent.copy(stepDir);
        } else {
          tangent.copy(flowDir);
        }

        // Outward shading normal continuous across cranium
        surfNorm.copy(pCur).sub(HEAD_CENTER);
        if (surfNorm.lengthSq() < 1e-6) surfNorm.copy(rootLocalNorm);
        else surfNorm.normalize();
        surfNorm.lerp(rootLocalNorm, 0.40 * (1 - t)).normalize();

        side.crossVectors(tangent, surfNorm);
        if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
        else side.normalize();
        surfNorm.crossVectors(side, tangent).normalize();

        const taperRoot = (tier === 'hairline' || style === 'sweptBack' || style === 'sidePart' || style === 'highBun') ? 0.38 : 0.78;
        const wProfile = s === 0 ? taperRoot : 1.0 - smoothstep(0.42, 1.0, t) * 0.74;
        const hw = width * wProfile * 0.5;

        // World transform (applyQuaternion preserves exact length!)
        tmpA.copy(pCur).applyMatrix4(headMatCur);
        tmpB.copy(side).applyQuaternion(headQuat).multiplyScalar(hw);

        const p3 = (vBase + s * 2) * 3;
        posArr[p3] = tmpA.x - tmpB.x;
        posArr[p3 + 1] = tmpA.y - tmpB.y;
        posArr[p3 + 2] = tmpA.z - tmpB.z;
        posArr[p3 + 3] = tmpA.x + tmpB.x;
        posArr[p3 + 4] = tmpA.y + tmpB.y;
        posArr[p3 + 5] = tmpA.z + tmpB.z;

        tmpB.copy(surfNorm).applyQuaternion(headQuat).normalize();
        normArr[p3] = tmpB.x; normArr[p3 + 1] = tmpB.y; normArr[p3 + 2] = tmpB.z;
        normArr[p3 + 3] = tmpB.x; normArr[p3 + 4] = tmpB.y; normArr[p3 + 5] = tmpB.z;

        tmpB.copy(tangent).applyQuaternion(headQuat).normalize();
        tanArr[p3] = tmpB.x; tanArr[p3 + 1] = tmpB.y; tanArr[p3 + 2] = tmpB.z;
        tanArr[p3 + 3] = tmpB.x; tanArr[p3 + 4] = tmpB.y; tanArr[p3 + 5] = tmpB.z;
      }
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  // Eyebrows: 110 individual fine curved tapered strokes per brow along spline curves (Finding #11)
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
        // Stratified distribution slightly denser at head/body, tapering cleanly at tail
        const uRaw = (i + rng() * 0.85) / BROW_COUNT_PER_SIDE;
        const u = clamp(Math.pow(uRaw, 1.06), 0.0, 0.99);
        const vJitter = (rng() - 0.5) * 2.0; // [-1, 1] vertical spread across brow thickness
        const rLen = 0.82 + rng() * 0.42;
        const rWid = 0.9 + rng() * 0.5; // 0.9 - 1.4 mm base width
        const rTilt = (rng() - 0.5) * 0.24;
        const tint = 0.22 + rng() * 0.72;
        browStrokes.push({ sideIdx, u, vJitter, rLen, rWid, rTilt, tint, col: Math.floor(rng() * ATLAS_COLS.length) });
      }
    }
    const geom = createRibbonGeometry(browStrokes.length, BROW_SEGMENTS, flipY);
    for (let i = 0; i < browStrokes.length; i++) {
      setRibbonUVAndTint(geom, i, BROW_SEGMENTS, browStrokes[i].col, browStrokes[i].tint, false);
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

    // 4 iterations of endpoint-preserving interior Laplacian smoothing (eliminates outer fishtail kink!)
    const smoothBrowArc = (pts) => {
      const n = pts.length;
      if (n < 3) return;
      for (let iter = 0; iter < 4; iter++) {
        for (let i = 1; i < n - 1; i++) {
          const lx = 0.25 * pts[i - 1].x + 0.5 * pts[i].x + 0.25 * pts[i + 1].x;
          const ly = 0.25 * pts[i - 1].y + 0.5 * pts[i].y + 0.25 * pts[i + 1].y;
          const lz = 0.25 * pts[i - 1].z + 0.5 * pts[i].z + 0.25 * pts[i + 1].z;
          pts[i].set(lx, ly, lz);
        }
      }
    };
    smoothBrowArc(browPtsL);
    smoothBrowArc(browPtsR);

    const styleHeight = style === 'thick' ? 1.38 : style === 'thin' ? 0.60 : style === 'arched' ? 0.96 : 1.0;
    const thickMul = clamp(thickness ?? 1.0, 0.5, 1.6) * styleHeight;

    const geom = browMesh.geometry;
    const posArr = geom.attributes.position.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;

    for (let c = 0; c < browStrokes.length; c++) {
      const st = browStrokes[c];
      const pts = st.sideIdx === 0 ? browPtsL : browPtsR;
      const norms = st.sideIdx === 0 ? browNormsL : browNormsR;
      const u = st.u;

      sampleSplinePolyline(pts, norms, u, pRoot, nRoot, arcTan);

      // Brow silhouette width tapers smoothly from inner head (u=0) through body to tail (u=1)
      const bandEnv = smoothstep(0.0, 0.14, u) * (1.0 - smoothstep(0.50, 1.0, u) * 0.78);
      const halfBand = (0.0028 * thickMul) * Math.max(0.22, bandEnv);
      const archLift = style === 'arched' ? Math.sin(u * Math.PI) * 0.0032 * smoothstep(0.12, 0.88, u) : 0.0;

      // Vertical direction perpendicular to brow arc in tangent plane
      side.crossVectors(nRoot, arcTan);
      if (side.lengthSq() < 1e-6) side.copy(upDir);
      else side.normalize();
      if (side.dot(upDir) < 0) side.negate();

      // Root hugs skin tightly (+0.9 mm)
      pRoot.addScaledVector(nRoot, 0.0009);
      pRoot.addScaledVector(side, st.vJitter * halfBand);
      pRoot.addScaledVector(upDir, archLift);

      // Relaxed natural hair orientation (no vertical worried tuft at inner corner!)
      const upWeight = mixNum(0.38, -0.22, smoothstep(0.06, 0.88, u)) - st.vJitter * 0.18 + st.rTilt;
      flowDir.copy(arcTan).multiplyScalar(mixNum(0.55, 1.0, smoothstep(0.0, 0.35, u)))
        .addScaledVector(side, upWeight)
        .normalize();

      const strokeLen = (0.0052 + (1 - u) * 0.0016) * st.rLen * (style === 'thick' ? 1.18 : 1.0);
      const baseWidth = 0.00115 * st.rWid; // fuller soft individual brow strokes
      const vb = c * BROW_VERTS;

      for (let s = 0; s <= BROW_SEGMENTS; s++) {
        const t = s / BROW_SEGMENTS;
        // Subtle natural curve bending gently along brow arc toward tip
        tangent.copy(flowDir).lerp(arcTan, t * 0.38).normalize();
        pCur.copy(pRoot).addScaledVector(tangent, t * strokeLen);
        pCur.addScaledVector(nRoot, Math.sin(t * Math.PI) * 0.00035);

        side.crossVectors(tangent, nRoot);
        if (side.lengthSq() < 1e-6) side.copy(upDir);
        else side.normalize();

        const hw = baseWidth * (1.0 - t * 0.78) * 0.5;
        const p3 = (vb + s * 2) * 3;
        posArr[p3] = pCur.x - side.x * hw;
        posArr[p3 + 1] = pCur.y - side.y * hw;
        posArr[p3 + 2] = pCur.z - side.z * hw;
        posArr[p3 + 3] = pCur.x + side.x * hw;
        posArr[p3 + 4] = pCur.y + side.y * hw;
        posArr[p3 + 5] = pCur.z + side.z * hw;

        normArr[p3] = nRoot.x; normArr[p3 + 1] = nRoot.y; normArr[p3 + 2] = nRoot.z;
        normArr[p3 + 3] = nRoot.x; normArr[p3 + 4] = nRoot.y; normArr[p3 + 5] = nRoot.z;
        tanArr[p3] = tangent.x; tanArr[p3 + 1] = tangent.y; tanArr[p3 + 2] = tangent.z;
        tanArr[p3 + 3] = tangent.x; tanArr[p3 + 4] = tangent.y; tanArr[p3 + 5] = tangent.z;
      }
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  // Eyelashes: 36 delicate curved upper lashes + 20 short lower lashes per eye (Finding #11)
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
      for (let i = 0; i < g.count; i++) {
        const u = clamp(0.06 + (i / Math.max(1, g.count - 1)) * 0.88 + (rng() - 0.5) * 0.018, 0.04, 0.96);
        lashStrokes.push({
          gi,
          u,
          upper: g.upper,
          signX: g.signX,
          rLen: 0.86 + rng() * 0.28,
          rSweep: (rng() - 0.5) * 0.14,
          rCurl: 0.85 + rng() * 0.30,
          tint: 0.08 + rng() * 0.22,
          col: Math.floor(rng() * ATLAS_COLS.length),
        });
      }
    }
    if (lashStrokes.length === 0) return;

    const geom = createRibbonGeometry(lashStrokes.length, LASH_SEGMENTS, flipY);
    for (let i = 0; i < lashStrokes.length; i++) {
      setRibbonUVAndTint(geom, i, LASH_SEGMENTS, lashStrokes[i].col, lashStrokes[i].tint, false);
    }
    lashMesh = new THREE.Mesh(geom, lashMat);
    lashMesh.name = 'eyelashes';
    lashMesh.castShadow = false;
    lashMesh.receiveShadow = false;
    lashMesh.renderOrder = 3;
    group.add(lashMesh);
  }
  initLashes();

  function updateLashes(origPos, origNorm, headMatrix, exprDict) {
    if (!lashMesh || lashStrokes.length === 0) return;
    headQuat.setFromRotationMatrix(headMatrix);
    fwdDir.copy(fwdVec).applyQuaternion(headQuat).normalize();
    upDir.copy(upVec).applyQuaternion(headQuat).normalize();
    rightDir.copy(rightVec).applyQuaternion(headQuat).normalize();

    const blinkL = clamp(exprDict?.eyes_closed_l || 0, 0, 1);
    const blinkR = clamp(exprDict?.eyes_closed_r || 0, 0, 1);

    for (const g of lashLoops) {
      for (let i = 0; i < g.verts.length; i++) {
        const o3 = g.verts[i] * 3;
        g.pts[i].set(origPos[o3], origPos[o3 + 1], origPos[o3 + 2]);
        g.norms[i].set(origNorm[o3], origNorm[o3 + 1], origNorm[o3 + 2]).normalize();
      }
    }

    const geom = lashMesh.geometry;
    const posArr = geom.attributes.position.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;

    for (let c = 0; c < lashStrokes.length; c++) {
      const ls = lashStrokes[c];
      const g = lashLoops[ls.gi];
      sampleSplinePolyline(g.pts, g.norms, ls.u, pRoot, nRoot, arcTan);

      const blink = ls.signX > 0 ? blinkL : blinkR;
      // Shorter near inner tear duct, graceful peak past center toward outer corner
      const lenShape = ls.upper
        ? 0.0040 + Math.sin(ls.u * Math.PI * 0.92) * 0.0024 + ls.u * 0.0014
        : 0.0020 + Math.sin(ls.u * Math.PI) * 0.0012;
      const totalLen = lenShape * ls.rLen;
      const stepLen = totalLen / LASH_SEGMENTS;
      const outSweep = ls.signX * (mixNum(-0.18, 0.72, ls.u) + ls.rSweep);
      const vBase = c * LASH_VERTS;

      pCur.copy(pRoot).addScaledVector(fwdDir, 0.00025);

      for (let s = 0; s <= LASH_SEGMENTS; s++) {
        const t = s / LASH_SEGMENTS;
        if (s > 0) {
          // Upper lashes curl upward naturally, folding smoothly downward when blinking
          const baseUp = ls.upper ? mixNum(0.08, -0.58, blink) : -0.34;
          const curlUp = ls.upper ? (1.0 - blink) * (t * t * 0.85 * ls.rCurl) : -(t * 0.36);
          tangent.copy(fwdDir)
            .addScaledVector(upDir, baseUp + curlUp)
            .addScaledVector(rightDir, outSweep * (0.65 + 0.35 * t))
            .normalize();
          pCur.addScaledVector(tangent, stepLen);
        } else {
          tangent.copy(fwdDir)
            .addScaledVector(upDir, ls.upper ? mixNum(0.08, -0.58, blink) : -0.34)
            .addScaledVector(rightDir, outSweep * 0.65)
            .normalize();
        }

        side.crossVectors(tangent, upDir);
        if (side.lengthSq() < 1e-6) side.copy(rightDir);
        else side.normalize();
        surfNorm.crossVectors(side, tangent).normalize();

        // Delicate taper: 0.45 mm at root down to 0.08 mm at tip!
        const w = mixNum(0.00045, 0.00008, Math.pow(t, 0.85));
        const hw = w * 0.5;
        const p3 = (vBase + s * 2) * 3;
        posArr[p3] = pCur.x - side.x * hw;
        posArr[p3 + 1] = pCur.y - side.y * hw;
        posArr[p3 + 2] = pCur.z - side.z * hw;
        posArr[p3 + 3] = pCur.x + side.x * hw;
        posArr[p3 + 4] = pCur.y + side.y * hw;
        posArr[p3 + 5] = pCur.z + side.z * hw;

        normArr[p3] = surfNorm.x; normArr[p3 + 1] = surfNorm.y; normArr[p3 + 2] = surfNorm.z;
        normArr[p3 + 3] = surfNorm.x; normArr[p3 + 4] = surfNorm.y; normArr[p3 + 5] = surfNorm.z;
        tanArr[p3] = tangent.x; tanArr[p3 + 1] = tangent.y; tanArr[p3 + 2] = tangent.z;
        tanArr[p3 + 3] = tangent.x; tanArr[p3 + 4] = tangent.y; tanArr[p3 + 5] = tangent.z;
      }
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  // Beard & mustache: dense uniform fine whiskers sampled from anchors.beardTris (Finding #10)
  function isBareLipRegion(mx, my, mz) {
    return Math.abs(mx) < 0.032 && my > 0.221 && my < 0.240 && mz > 0.112;
  }

  function rebuildBeard(style, density, origPos) {
    if (beardMesh) {
      beardMesh.geometry.dispose();
      group.remove(beardMesh);
      beardMesh = null;
    }
    beardCards = [];
    currentBeardKey = `${style}_${(density ?? 1).toFixed(2)}`;

    // 'none' and 'stubble' emit zero 3D beard strands (skinShader.js renders fine follicle stubble!)
    if (!style || style === 'none' || style === 'stubble') return;

    ensureBeardPools(origPos);
    const dMul = clamp(density ?? 1.0, 0.35, 1.5);
    const list = [];
    const safeFilter = (mx, my, mz) => !isBareLipRegion(mx, my, mz);

    if (style === 'mustache') {
      list.push(...sampleTriPoolPoisson(beardTriPools.mustache, Math.round(550 * dMul), 0.0018, 3201, safeFilter, 'mustache', origPos));
    } else if (style === 'goatee') {
      list.push(...sampleTriPoolPoisson(beardTriPools.goatee, Math.round(620 * dMul), 0.0022, 3301, safeFilter, 'chin', origPos));
      list.push(...sampleTriPoolPoisson(beardTriPools.mustache, Math.round(330 * dMul), 0.0020, 3302, safeFilter, 'mustache', origPos));
    } else if (style === 'shortBoxed') {
      list.push(...sampleTriPoolPoisson(beardTriPools.full, Math.round(1550 * dMul), 0.0024, 3401, safeFilter, 'jaw', origPos));
      list.push(...sampleTriPoolPoisson(beardTriPools.goatee, Math.round(340 * dMul), 0.0022, 3402, safeFilter, 'chin', origPos));
      list.push(...sampleTriPoolPoisson(beardTriPools.mustache, Math.round(310 * dMul), 0.0019, 3403, safeFilter, 'mustache', origPos));
    } else if (style === 'fullBeard') {
      list.push(...sampleTriPoolPoisson(beardTriPools.full, Math.round(2000 * dMul), 0.0022, 3501, safeFilter, 'jaw', origPos));
      list.push(...sampleTriPoolPoisson(beardTriPools.goatee, Math.round(440 * dMul), 0.0020, 3502, safeFilter, 'chin', origPos));
      list.push(...sampleTriPoolPoisson(beardTriPools.mustache, Math.round(360 * dMul), 0.0018, 3503, safeFilter, 'mustache', origPos));
    }

    if (list.length === 0) return;

    const geom = createRibbonGeometry(list.length, BEARD_SEGMENTS, flipY);
    for (let i = 0; i < list.length; i++) {
      const s = list[i];
      // Sample ONLY airy wispy strips 2 & 3 for crisp individual facial hairs
      const airyCol = 2 + Math.floor(s.rand4 * 2);
      setRibbonUVAndTint(geom, i, BEARD_SEGMENTS, airyCol, 0.16 + s.rand1 * 0.80, s.rand2 > 0.5);
      beardCards.push(s);
    }

    beardMesh = new THREE.Mesh(geom, beardMat);
    beardMesh.name = 'beardCardsCore';
    beardMesh.castShadow = false;
    beardMesh.receiveShadow = true;
    beardMesh.renderOrder = 3;
    group.add(beardMesh);
  }

  function updateBeardGeometry(origPos, origNorm, style, headMatrix) {
    if (!beardMesh || beardCards.length === 0) return;
    headQuat.setFromRotationMatrix(headMatrix);
    downDir.copy(upVec).negate().applyQuaternion(headQuat).normalize();
    rightDir.copy(rightVec).applyQuaternion(headQuat).normalize();
    fwdDir.copy(fwdVec).applyQuaternion(headQuat).normalize();

    const geom = beardMesh.geometry;
    const posArr = geom.attributes.position.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;

    for (let c = 0; c < beardCards.length; c++) {
      const bc = beardCards[c];
      evalAnchor(bc.v, bc.b, origPos, origNorm, pRoot, nRoot);
      const isStache = bc.zone === 'mustache';
      const isChin = bc.zone === 'chin';

      // Fine tapered multi-fiber wisps (fuller 1.4-2.2 mm on fullBeard/shortBoxed for dense coverage)
      const isDenseBeard = style === 'fullBeard' || style === 'shortBoxed';
      const wid = isDenseBeard ? (0.0014 + bc.rand4 * 0.0008) : (0.0011 + bc.rand4 * 0.0008);
      const rootOff = 0.0003;
      let len = 0.012;
      let outLift = 0.025;

      if (style === 'mustache') {
        len = 0.0080 + bc.rand3 * 0.0036;
        outLift = 0.025;
      } else if (style === 'goatee') {
        len = isStache ? 0.0080 + bc.rand3 * 0.0034 : 0.013 + bc.rand3 * 0.006;
        outLift = 0.025;
      } else if (style === 'shortBoxed') {
        len = isStache ? 0.0078 + bc.rand3 * 0.0032 : (isChin ? 0.012 : 0.0095) + bc.rand3 * 0.0040;
        outLift = 0.020;
      } else if (style === 'fullBeard') {
        len = isStache ? 0.0105 + bc.rand3 * 0.0040 : (isChin ? 0.024 : 0.016) + bc.rand3 * 0.008;
        outLift = 0.040;
      }

      // Feather upper cheek line smoothly into skin instead of ending abruptly
      if (!isStache && !isChin) {
        const cheekFade = mixNum(0.38, 1.0, smoothstep(0.268, 0.236, bc.my));
        len *= cheekFade;
      }

      const sideSign = bc.mx >= 0 ? 1 : -1;
      const sway = (bc.rand1 - 0.5) * 0.28;
      flowDir.copy(downDir).addScaledVector(nRoot, outLift);
      if (isStache) {
        flowDir.addScaledVector(rightDir, sideSign * (0.38 + Math.abs(bc.mx) * 8.5) + sway * 0.45);
      } else {
        const sideMask = smoothstep(0.025, 0.055, Math.abs(bc.mx));
        flowDir.addScaledVector(fwdDir, isChin ? 0.06 : -0.32 * sideMask + 0.02 * (1 - sideMask));
        flowDir.addScaledVector(rightDir, sway + sideSign * (isChin ? 0.04 : 0.14));
        // Project onto local mandible/chin tangent plane so beard hugs jaw instead of hanging as a fringe!
        const outProj = flowDir.dot(nRoot);
        if (outProj > 0 || !isChin) {
          flowDir.addScaledVector(nRoot, -outProj * 0.85);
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
          tangent.copy(flowDir).lerp(downDir, t * (isStache ? 0.30 : 0.38));
          if (!isStache) {
            const tp = tangent.dot(nRoot);
            tangent.addScaledVector(nRoot, -tp * (style === 'fullBeard' ? 0.55 : 0.82));
          }
          if (tangent.lengthSq() < 1e-6) tangent.copy(downDir);
          else tangent.normalize();
          pCur.addScaledVector(tangent, stepLen);
          if (style === 'fullBeard' && !isStache) {
            pCur.addScaledVector(nRoot, Math.sin(t * Math.PI) * 0.0004);
          }
        } else {
          tangent.copy(flowDir);
        }
        // Taper BOTH root and tip (zero flat rectangular tops!)
        const taper = Math.pow(Math.sin(t * Math.PI * 0.94 + 0.03), 0.65);
        const hw = wid * taper * 0.5;
        const p3 = (vBase + s * 2) * 3;
        posArr[p3] = pCur.x - side.x * hw;
        posArr[p3 + 1] = pCur.y - side.y * hw;
        posArr[p3 + 2] = pCur.z - side.z * hw;
        posArr[p3 + 3] = pCur.x + side.x * hw;
        posArr[p3 + 4] = pCur.y + side.y * hw;
        posArr[p3 + 5] = pCur.z + side.z * hw;

        normArr[p3] = nRoot.x; normArr[p3 + 1] = nRoot.y; normArr[p3 + 2] = nRoot.z;
        normArr[p3 + 3] = nRoot.x; normArr[p3 + 4] = nRoot.y; normArr[p3 + 5] = nRoot.z;
        tanArr[p3] = tangent.x; tanArr[p3 + 1] = tangent.y; tanArr[p3 + 2] = tangent.z;
        tanArr[p3 + 3] = tangent.x; tanArr[p3 + 4] = tangent.y; tanArr[p3 + 5] = tangent.z;
      }
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  let currentBrowKey = '';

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

    // Fast uniform updates every frame
    hairMat.uniforms.uColor.value.set(hairColorHex);
    hairMat.uniforms.uGray.value = gray;
    hairMatSoft.uniforms.uColor.value.set(hairColorHex);
    hairMatSoft.uniforms.uGray.value = gray;
    browMat.uniforms.uColor.value.set(browColorHex).multiplyScalar(0.82);
    browMat.uniforms.uGray.value = gray * 0.72;
    lashMat.uniforms.uColor.value.set(hairColorHex).lerp(tmpLashBase, 0.74);
    lashMat.uniforms.uGray.value = 0.0;
    beardMat.uniforms.uColor.value.set(beardColorHex);
    beardMat.uniforms.uGray.value = Math.min(1, gray * 1.1);

    if (keyLightDir) {
      if (Array.isArray(keyLightDir)) {
        tmpKeyDir.set(keyLightDir[0], keyLightDir[1], keyLightDir[2]);
      } else {
        tmpKeyDir.copy(keyLightDir);
      }
      if (tmpKeyDir.lengthSq() > 1e-8) {
        tmpKeyDir.normalize();
        for (const m of [hairMat, hairMatSoft, browMat, lashMat, beardMat]) {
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

    if (hairKeyChanged) rebuildHairCards(style, density, origPos);
    if (beardKeyChanged) rebuildBeard(beardStyle, beardDensity, origPos);

    if (meshDeformed || hairKeyChanged) {
      updateHairGeometry(origPos, origNorm, style, headMatrix);
    }
    if (meshDeformed || browKeyChanged) {
      updateBrows(origPos, origNorm, browStyle, browThickness, headMatrix);
      currentBrowKey = nextBrowKey;
    }
    if (meshDeformed) {
      updateLashes(origPos, origNorm, headMatrix, gnmModel.getExpressions?.());
    }
    if (meshDeformed || beardKeyChanged) {
      updateBeardGeometry(origPos, origNorm, beardStyle, headMatrix);
    }

    lastDeformVersion = deformVersion;
  }

  function dispose() {
    if (hairMesh) hairMesh.geometry.dispose();
    if (browMesh) browMesh.geometry.dispose();
    if (lashMesh) lashMesh.geometry.dispose();
    if (beardMesh) beardMesh.geometry.dispose();
    hairMat.dispose();
    hairMatSoft.dispose();
    browMat.dispose();
    lashMat.dispose();
    beardMat.dispose();
  }

  return {
    group,
    update,
    dispose,
  };
}
