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

const CARD_SEGMENTS = 7;
const CARD_VERTS = (CARD_SEGMENTS + 1) * 2;
const CARD_INDICES = CARD_SEGMENTS * 6;

const HEAD_CENTER = new THREE.Vector3(0, 0.305, 0.013);
const BUN_CENTER = new THREE.Vector3(0, 0.386, -0.052);

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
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
  const alphaTest = opts.alphaTest ?? (isSoft ? 0.02 : 0.48);
  const opacity = opts.opacity ?? (isSoft ? 0.78 : 1.0);
  const rootDarken = opts.rootDarken ?? 0.4;
  const sheen = opts.sheen ?? 0.42;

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
      uFlipY: { value: atlas && atlas.flipY === false ? 0.0 : 1.0 },
      uRoughness: { value: 0.48 },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aTangent;
      attribute float aTint;
      attribute float aRootToTip;
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vTangentW;
      varying vec3 vWorldPos;
      varying float vTint;
      varying float vRootToTip;

      void main() {
        vUv = uv;
        vTint = aTint;
        vRootToTip = aRootToTip;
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
      uniform float uFlipY;
      uniform float uRoughness;

      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vTangentW;
      varying vec3 vWorldPos;
      varying float vTint;
      varying float vRootToTip;

      float kajiyaSpec(vec3 T, vec3 V, vec3 L, float exponent) {
        vec3 H = normalize(L + V);
        float TdotH = dot(T, H);
        float sinTH = sqrt(max(0.0, 1.0 - TdotH * TdotH));
        // Symmetric Kajiya-Kay avoids half-head white/black sign flips across hair parts
        return pow(sinTH, exponent);
      }

      void main() {
        vec4 tex = uHasAtlas > 0.5 ? texture2D(uAtlas, vUv) : vec4(0.65, 0.5, vRootToTip, 1.0);
        // Smooth lateral/root/tip feathering so card edges vanish naturally into wisps
        float tipMask = 1.0 - smoothstep(0.66, 1.0, vRootToTip) * 0.65;
        float rootSoft = smoothstep(0.0, 0.08, vRootToTip);
        float alpha = tex.a * tipMask * mix(0.55, 1.0, rootSoft);
        if (alpha < uAlphaTest) discard;
        float outAlpha = uIsSoft > 0.5 ? clamp(alpha * uOpacity, 0.0, 1.0) : 1.0;

        float lum = mix(0.72, 1.18, tex.r);
        float strandGrad = mix(uRootDarken, 1.06, smoothstep(0.0, 0.72, vRootToTip));
        // Subtle organic variation between cards (never extreme light/dark patches)
        vec3 tintMul = mix(vec3(0.89, 0.87, 0.86), vec3(1.09, 1.07, 1.04), vTint);
        vec3 baseCol = uColor * lum * tintMul * strandGrad;

        // Realistic salt-and-pepper graying (negligible when uGray is small!)
        float strandGrayNoise = fract(tex.r * 5.73 + vTint * 11.13);
        float grayMask = smoothstep(1.0 - uGray * 1.15, 1.0 - uGray * 0.35 + 0.08, strandGrayNoise);
        float grayAmt = uGray < 0.02 ? 0.0 : clamp(grayMask * uGray * 1.15 + uGray * uGray * 0.55, 0.0, 0.92);
        vec3 silverCol = vec3(0.50, 0.52, 0.55) * mix(0.72, 1.12, tex.r) * mix(0.74, 1.04, vRootToTip);
        vec3 albedo = mix(baseCol, silverCol, grayAmt);

        vec3 N = normalize(vNormalW);
        if (!gl_FrontFacing) N = -N;
        vec3 T = normalize(vTangentW);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uKeyDir);
        vec3 rimL = normalize(vec3(-L.x * 0.9, 0.42, -0.72));

        // Subtle tangent shift across strand height for silky anisotropic sheen
        float shift = (tex.g - 0.5) * 0.16;
        vec3 T1 = normalize(T + N * (shift - 0.06));
        vec3 T2 = normalize(T + N * (shift + 0.10));

        float NdotL = dot(N, L);
        float wrap = clamp((NdotL + 0.58) / 1.58, 0.0, 1.0);
        float hemi = 0.5 + 0.5 * N.y;

        // Restrained Marschner-style primary + secondary hair sheen
        float exp1 = mix(78.0, 32.0, uRoughness);
        float exp2 = mix(38.0, 16.0, uRoughness);
        float spec1 = kajiyaSpec(T1, V, L, exp1) * uSheen * 0.58 * (0.28 + 0.72 * wrap);
        float spec2 = kajiyaSpec(T2, V, L, exp2) * uSheen * 0.34 * (0.24 + 0.76 * wrap);
        vec3 specCol1 = mix(vec3(0.92, 0.89, 0.86), albedo * 1.35, 0.38);
        vec3 specCol2 = mix(albedo * 1.45, vec3(0.88, 0.82, 0.76), 0.28);

        // Subtle rim backlight halo along hair edges
        float fres = pow(1.0 - max(0.0, dot(N, V)), 3.0);
        float rimWrap = max(0.0, dot(-N, rimL) * 0.5 + 0.5);
        float rim = fres * (0.18 + 0.42 * rimWrap);

        vec3 ambient = albedo * mix(vec3(0.11, 0.10, 0.12), vec3(0.26, 0.25, 0.28), hemi);
        vec3 diffuse = albedo * wrap * vec3(1.05, 1.01, 0.96) * 0.74;
        vec3 specular = (specCol1 * spec1 + specCol2 * spec2) * smoothstep(0.08, 0.48, vRootToTip);
        vec3 rimLight = mix(albedo, vec3(0.75, 0.78, 0.86), 0.32) * rim * 0.26;

        vec3 color = ambient + diffuse + specular + rimLight;
        // Soft shoulder compression so blonde/silver never blows out
        color = color / (1.0 + color * 0.28);

        gl_FragColor = vec4(color, outAlpha);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });
}

function makeScalpShellMaterial() {
  return new THREE.ShaderMaterial({
    name: 'scalpShellMaterial',
    side: THREE.FrontSide,
    transparent: true,
    depthWrite: true,
    uniforms: {
      uColor: { value: new THREE.Color('#281d18') },
      uGray: { value: 0.0 },
      uKeyDir: { value: new THREE.Vector3(0.55, 0.52, 0.65).normalize() },
      uBuzzMode: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec3 vLocalPos;
      void main() {
        vLocalPos = position;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPos.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uGray;
      uniform vec3 uKeyDir;
      uniform float uBuzzMode;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec3 vLocalPos;

      float hash31(vec3 p) {
        p = fract(p * 0.1031);
        p += dot(p, p.yzx + 33.33);
        return fract((p.x + p.y) * p.z);
      }

      void main() {
        vec3 N = normalize(vNormalW);
        vec3 L = normalize(uKeyDir);
        float wrap = clamp((dot(N, L) + 0.55) / 1.55, 0.0, 1.0);
        float hemi = 0.5 + 0.5 * N.y;

        // Keep full root-base coverage all the way to the hairline, fading only at the very front edge
        float frontFade = smoothstep(0.120, 0.104, vLocalPos.z);
        float alpha = uBuzzMode > 0.5 ? mix(0.45, 0.96, frontFade) : mix(0.0, 0.96, frontFade);
        if (alpha < 0.02) discard;

        vec3 base = mix(uColor, vec3(0.52, 0.54, 0.57), uGray * 0.72);
        if (uBuzzMode > 0.5) {
          float g1 = hash31(floor(vLocalPos * 520.0));
          float g2 = hash31(floor(vLocalPos * 1050.0) + 17.3);
          float grain = mix(0.76, 1.24, g1 * 0.6 + g2 * 0.4);
          base *= grain * 0.90;
        } else {
          // Deep shadowed hair-root base beneath cards
          base *= 0.42;
        }

        vec3 col = base * (mix(0.24, 0.48, hemi) + wrap * 0.64);
        gl_FragColor = vec4(col, alpha);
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

// Compute triangle area & rest centroid for stratified scalp sampling
function buildScalpSampler(anchors, restPos) {
  const tris = anchors?.scalpTris || [];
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
    const mx = (ax + bx + cx) / 3;
    const my = (ay + by + cy) / 3;
    const mz = (az + bz + cz) / 3;
    items.push({ v: [a, b, c], mx, my, mz, nx: nx / (area * 2), ny: ny / (area * 2), nz: nz / (area * 2), area });
  }
  return items;
}

function sampleFromAnchors(anchorList, restPos, count, seed, predicate) {
  const rng = mulberry32(seed);
  const valid = [];
  for (let i = 0; i < anchorList.length; i++) {
    const item = anchorList[i];
    const [a, b, c] = item.v;
    const bw = item.b;
    const mx = bw[0] * restPos[a * 3] + bw[1] * restPos[b * 3] + bw[2] * restPos[c * 3];
    const my = bw[0] * restPos[a * 3 + 1] + bw[1] * restPos[b * 3 + 1] + bw[2] * restPos[c * 3 + 1];
    const mz = bw[0] * restPos[a * 3 + 2] + bw[1] * restPos[b * 3 + 2] + bw[2] * restPos[c * 3 + 2];
    if (!predicate || predicate(mx, my, mz, item)) {
      valid.push({ v: item.v, b: item.b, mx, my, mz });
    }
  }
  if (valid.length === 0) return [];
  const out = [];
  for (let i = 0; i < count; i++) {
    const pick = valid[Math.floor(rng() * valid.length)];
    out.push({
      v: pick.v,
      b: pick.b,
      mx: pick.mx,
      my: pick.my,
      mz: pick.mz,
      rand1: rng(),
      rand2: rng(),
      rand3: rng(),
      rand4: rng(),
      atlasCol: Math.floor(rng() * ATLAS_COLS.length),
    });
  }
  return out;
}

function sampleScalpTris(triPool, count, seed, filterFn) {
  const rng = mulberry32(seed);
  const pool = filterFn ? triPool.filter((t) => filterFn(t.mx, t.my, t.mz, t)) : triPool;
  if (pool.length === 0) return [];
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
    let r1 = Math.sqrt(rng());
    let r2 = rng();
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
    });
  }
  return out;
}

function createCardGeometry(numCards, flipY = true) {
  const positions = new Float32Array(numCards * CARD_VERTS * 3);
  const normals = new Float32Array(numCards * CARD_VERTS * 3);
  const tangents = new Float32Array(numCards * CARD_VERTS * 3);
  const uvs = new Float32Array(numCards * CARD_VERTS * 2);
  const tints = new Float32Array(numCards * CARD_VERTS);
  const rootToTip = new Float32Array(numCards * CARD_VERTS);
  const indices = new Uint32Array(numCards * CARD_INDICES);

  for (let c = 0; c < numCards; c++) {
    const vBase = c * CARD_VERTS;
    const iBase = c * CARD_INDICES;
    for (let s = 0; s < CARD_SEGMENTS; s++) {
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
    for (let s = 0; s <= CARD_SEGMENTS; s++) {
      const t = s / CARD_SEGMENTS;
      const vCoord = flipY ? 1.0 - t : t;
      const r = vBase + s * 2;
      rootToTip[r] = t;
      rootToTip[r + 1] = t;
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
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  return geom;
}

function setCardUVAndTint(geom, cardIdx, atlasCol, tint, flipU = false) {
  const [u0, u1] = ATLAS_COLS[atlasCol % ATLAS_COLS.length];
  const ua = flipU ? u1 : u0;
  const ub = flipU ? u0 : u1;
  const uvs = geom.attributes.uv.array;
  const tints = geom.attributes.aTint.array;
  const vBase = cardIdx * CARD_VERTS;
  for (let s = 0; s <= CARD_SEGMENTS; s++) {
    const r = vBase + s * 2;
    uvs[r * 2] = ua;
    uvs[(r + 1) * 2] = ub;
    tints[r] = tint;
    tints[r + 1] = tint;
  }
}

// Compute triangle barycentric position & unit normal on deformed orig buffers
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

// Head-collision ellipsoid pushout (in head-local frame!)
function pushOutsideHeadLocal(p, rx = 0.088, ry = 0.112, rz = 0.105, minPad = 0.004) {
  const ex = p.x / (rx + minPad);
  const ey = (p.y - 0.308) / (ry + minPad);
  const ez = (p.z - 0.011) / (rz + minPad);
  const d = Math.hypot(ex, ey, ez);
  if (d < 1.0 && d > 1e-6) {
    const s = 1.0 / d;
    p.x = ex * s * (rx + minPad);
    p.y = 0.308 + ey * s * (ry + minPad);
    p.z = 0.011 + ez * s * (rz + minPad);
  }
  // Keep long hair clear of shoulders/bust flare below chin
  if (p.y < 0.21) {
    const shoulderFactor = smoothstep(0.21, 0.08, p.y);
    const neckRx = 0.068 + shoulderFactor * 0.062;
    const neckRz = 0.066 + shoulderFactor * 0.035;
    const nx = p.x / neckRx;
    const nz = (p.z + 0.006) / neckRz;
    const nd = Math.hypot(nx, nz);
    if (nd < 1.0 && nd > 1e-6) {
      const s = 1.0 / nd;
      p.x = nx * s * neckRx;
      p.z = -0.006 + nz * s * neckRz;
    }
  }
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

  const scalpMat = makeScalpShellMaterial();
  const hairMat = makeHairCardMaterial(textures, { name: 'hairCardsCore', blendPass: 'cutout', alphaTest: 0.28, rootDarken: 0.42, sheen: 0.28 });
  const hairMatSoft = makeHairCardMaterial(textures, { name: 'hairCardsSoft', blendPass: 'soft', alphaTest: 0.02, opacity: 0.82, rootDarken: 0.42, sheen: 0.26 });
  const browMat = makeHairCardMaterial(textures, { name: 'browCardsSoft', blendPass: 'soft', alphaTest: 0.02, opacity: 0.72, rootDarken: 0.68, sheen: 0.10, polygonOffset: true });
  const lashMat = makeHairCardMaterial(textures, { name: 'lashCardsSoft', blendPass: 'soft', alphaTest: 0.02, opacity: 0.92, rootDarken: 0.82, sheen: 0.14, polygonOffset: true });
  const beardMat = makeHairCardMaterial(textures, { name: 'beardCardsCore', blendPass: 'cutout', alphaTest: 0.26, rootDarken: 0.46, sheen: 0.16 });
  const beardMatSoft = makeHairCardMaterial(textures, { name: 'beardCardsSoft', blendPass: 'soft', alphaTest: 0.02, opacity: 0.78, rootDarken: 0.46, sheen: 0.16 });

  // Build scalp under-cap mesh directly from anchors.scalpTris
  const scalpTris = anchors?.scalpTris || [];
  const scalpVertMap = new Map();
  const scalpOrigList = [];
  const scalpIndices = new Uint32Array(scalpTris.length * 3);
  for (let i = 0; i < scalpTris.length; i++) {
    for (let j = 0; j < 3; j++) {
      const o = scalpTris[i][j];
      let li = scalpVertMap.get(o);
      if (li === undefined) {
        li = scalpOrigList.length;
        scalpVertMap.set(o, li);
        scalpOrigList.push(o);
      }
      scalpIndices[i * 3 + j] = li;
    }
  }
  const scalpPosArr = new Float32Array(scalpOrigList.length * 3);
  const scalpNormArr = new Float32Array(scalpOrigList.length * 3);
  const scalpGeom = new THREE.BufferGeometry();
  scalpGeom.setAttribute('position', new THREE.BufferAttribute(scalpPosArr, 3));
  scalpGeom.setAttribute('normal', new THREE.BufferAttribute(scalpNormArr, 3));
  scalpGeom.setIndex(new THREE.BufferAttribute(scalpIndices, 1));
  const scalpMesh = new THREE.Mesh(scalpGeom, scalpMat);
  scalpMesh.name = 'scalpShell';
  scalpMesh.castShadow = false;
  scalpMesh.receiveShadow = true;
  scalpMesh.renderOrder = 1;
  group.add(scalpMesh);

  let hairMesh = null;
  let hairMeshSoft = null;
  let hairCards = [];
  let currentStyle = null;
  let currentHairDensity = -1;
  let currentHairSeed = 0;

  let browMesh = null;
  let currentBrowKey = '';

  let lashMesh = null;
  const lashCards = [];

  let beardMesh = null;
  let beardMeshSoft = null;
  let beardCards = [];
  let currentBeardKey = '';

  let scalpTriPool = null;
  let lastDeformVersion = -1;

  // Scratch vectors
  const pRoot = new THREE.Vector3();
  const nRoot = new THREE.Vector3();
  const pCur = new THREE.Vector3();
  const pPrev = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const side = new THREE.Vector3();
  const surfNorm = new THREE.Vector3();
  const gravityLocal = new THREE.Vector3(0, -1, 0);
  const headMatInv = new THREE.Matrix4();
  const headMatCur = new THREE.Matrix4();
  const flowDir = new THREE.Vector3();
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
  const tmpKeyDir = new THREE.Vector3();
  const tmpLashBase = new THREE.Color('#090808');

  // Compute scalp edge feather (so scalp cap tapers neatly near hairline instead of stepping)
  function ensureScalpPool(origPos) {
    if (!scalpTriPool) {
      scalpTriPool = buildScalpSampler(anchors, origPos);
    }
  }

  function updateScalpShell(origPos, origNorm, style) {
    if (style === 'bald' || scalpOrigList.length === 0) {
      scalpMesh.visible = false;
      return;
    }
    scalpMesh.visible = true;
    const isBuzz = style === 'buzz';
    scalpMat.uniforms.uBuzzMode.value = isBuzz ? 1.0 : 0.0;
    const offsetBase = isBuzz ? 0.0014 : 0.0009;
    for (let i = 0; i < scalpOrigList.length; i++) {
      const o3 = scalpOrigList[i] * 3;
      const nx = origNorm[o3];
      const ny = origNorm[o3 + 1];
      const nz = origNorm[o3 + 2];
      // Subtle lift along normal, tapering slightly at the very front forehead edge
      const zVal = origPos[o3 + 2];
      const yVal = origPos[o3 + 1];
      const hairlineFade = smoothstep(0.125, 0.088, zVal) * smoothstep(0.24, 0.285, yVal);
      // Pull scalp shell slightly beneath skin right at the front forehead hairline
      // so no jagged gray under-cap band ever peeks in front of sweptBack hair roots.
      const frontTuck = style === 'sweptBack' ? smoothstep(0.082, 0.105, zVal) * smoothstep(0.37, 0.34, yVal) * 0.0024 : 0.0;
      const lift = offsetBase * (0.35 + 0.65 * hairlineFade) - frontTuck;
      scalpPosArr[i * 3] = origPos[o3] + nx * lift;
      scalpPosArr[i * 3 + 1] = origPos[o3 + 1] + ny * lift;
      scalpPosArr[i * 3 + 2] = origPos[o3 + 2] + nz * lift;
      scalpNormArr[i * 3] = nx;
      scalpNormArr[i * 3 + 1] = ny;
      scalpNormArr[i * 3 + 2] = nz;
    }
    scalpGeom.attributes.position.needsUpdate = true;
    scalpGeom.attributes.normal.needsUpdate = true;
    scalpGeom.computeBoundingSphere();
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
    if (style === 'bald') return;

    ensureScalpPool(origPos);
    const dMul = clamp(density ?? 1.0, 0.35, 1.5);
    const addBun = style === 'highBun';

    // 1.3x denser layering paired with narrower feathered locks
    let baseCount = 320;
    if (style === 'buzz') baseCount = 150;
    else if (style === 'shortTextured') baseCount = 325;
    else if (style === 'sweptBack') baseCount = 350;
    else if (style === 'sidePart') baseCount = 340;
    else if (style === 'mediumWavy') baseCount = 400;
    else if (style === 'classicBob') baseCount = 400;
    else if (style === 'longLayered') baseCount = 440;
    else if (style === 'highBun') baseCount = 285;

    const count = Math.round(baseCount * dMul);
    const bunCount = addBun ? Math.round(85 * dMul) : 0;
    const total = count + bunCount;

    const sampled = sampleScalpTris(
      scalpTriPool,
      count,
      1001 + currentHairSeed,
      (mx, my, mz) => {
        if (style === 'buzz') return my > 0.27 && mz < 0.115;
        if (style === 'shortTextured') return my > 0.258 && mz < 0.124;
        return my > 0.245 && mz < 0.125;
      }
    );

    const geom = createCardGeometry(sampled.length + bunCount, flipY);
    for (let i = 0; i < sampled.length; i++) {
      const s = sampled[i];
      const tint = 0.15 + s.rand1 * 0.85;
      setCardUVAndTint(geom, i, s.atlasCol, tint, s.rand2 > 0.5);
      hairCards.push({
        type: 'scalp',
        v: s.v,
        b: s.b,
        mx: s.mx,
        my: s.my,
        mz: s.mz,
        r1: s.rand1,
        r2: s.rand2,
        r3: s.rand3,
        r4: s.rand4,
      });
    }

    if (addBun && anchors?.scalp?.length) {
      // Pick crown/back anchor for the bun core
      let crownAnchor = anchors.scalp[0];
      let bestDist = Infinity;
      for (const a of anchors.scalp) {
        const px = a.b[0] * origPos[a.v[0] * 3] + a.b[1] * origPos[a.v[1] * 3] + a.b[2] * origPos[a.v[2] * 3];
        const py = a.b[0] * origPos[a.v[0] * 3 + 1] + a.b[1] * origPos[a.v[1] * 3 + 1] + a.b[2] * origPos[a.v[2] * 3 + 1];
        const pz = a.b[0] * origPos[a.v[0] * 3 + 2] + a.b[1] * origPos[a.v[1] * 3 + 2] + a.b[2] * origPos[a.v[2] * 3 + 2];
        const d = Math.hypot(px - BUN_CENTER.x, py - BUN_CENTER.y, pz - BUN_CENTER.z);
        if (d < bestDist) {
          bestDist = d;
          crownAnchor = a;
        }
      }
      const rng = mulberry32(7777);
      for (let i = 0; i < bunCount; i++) {
        const r1 = rng(), r2 = rng(), r3 = rng(), r4 = rng();
        const col = Math.floor(rng() * ATLAS_COLS.length);
        setCardUVAndTint(geom, sampled.length + i, col, 0.2 + r1 * 0.8, r2 > 0.5);
        hairCards.push({
          type: 'bun',
          v: crownAnchor.v,
          b: crownAnchor.b,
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
    group.add(hairMeshSoft);
  }

  function updateHairGeometry(origPos, origNorm, style, headMatrix) {
    if (!hairMesh || hairCards.length === 0) return;
    headMatCur.copy(headMatrix);
    headMatInv.copy(headMatrix).invert();

    const geom = hairMesh.geometry;
    const posArr = geom.attributes.position.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;

    // Slight world-down vector transformed to head space (clamped so turning head stays natural)
    gravityLocal.set(0, -1, 0).transformDirection(headMatInv);

    for (let c = 0; c < hairCards.length; c++) {
      const card = hairCards[c];
      evalAnchor(card.v, card.b, origPos, origNorm, pRoot, nRoot);

      // Compute head-local coordinates for consistent style silhouette even when head turns
      localPos.copy(pRoot).applyMatrix4(headMatInv);
      const lx = localPos.x;
      const ly = localPos.y;
      const lz = localPos.z;
      const absX = Math.abs(lx);
      const isTop = smoothstep(0.325, 0.39, ly);
      const isFront = smoothstep(0.01, 0.095, lz);
      const isBack = smoothstep(0.02, -0.055, lz);
      const isSide = smoothstep(0.035, 0.075, absX) * (1 - isTop * 0.65);

      const vBase = c * CARD_VERTS;

      if (card.type === 'bun') {
        const angle = (card.idx / card.total) * Math.PI * 2 + card.r1 * 0.55;
        const ringElev = (card.r2 - 0.5) * 0.9;
        const bunRad = 0.026 + card.r3 * 0.014;
        const wrapDir = card.r4 > 0.3 ? 1 : -1;
        const width = 0.017 + card.r2 * 0.011;

        for (let s = 0; s <= CARD_SEGMENTS; s++) {
          const t = s / CARD_SEGMENTS;
          const a = angle + wrapDir * t * 2.15;
          const r = bunRad * (0.82 + 0.32 * Math.sin(t * Math.PI));
          localPos.set(
            Math.cos(a) * r,
            Math.sin(ringElev + t * 0.65) * 0.024 + (1 - Math.abs(t - 0.5) * 1.4) * 0.008,
            Math.sin(a) * r
          );
          // Transform relative to bun root on head
          pCur.copy(pRoot).addScaledVector(nRoot, 0.026);
          tmpA.copy(localPos).transformDirection(headMatCur);
          pCur.add(tmpA);

          tangent.set(-Math.sin(a) * wrapDir, 0.22 * (card.r2 - 0.5), Math.cos(a) * wrapDir)
            .normalize()
            .transformDirection(headMatCur);
          surfNorm.copy(localPos).normalize().transformDirection(headMatCur);
          side.crossVectors(tangent, surfNorm).normalize();
          if (side.lengthSq() < 1e-6) side.set(1, 0, 0);

          const w = width * Math.sin(Math.pow(t, 0.65) * Math.PI * 0.92 + 0.14);
          const vi = vBase + s * 2;
          const p3 = vi * 3;
          posArr[p3] = pCur.x - side.x * w * 0.5;
          posArr[p3 + 1] = pCur.y - side.y * w * 0.5;
          posArr[p3 + 2] = pCur.z - side.z * w * 0.5;
          posArr[p3 + 3] = pCur.x + side.x * w * 0.5;
          posArr[p3 + 4] = pCur.y + side.y * w * 0.5;
          posArr[p3 + 5] = pCur.z + side.z * w * 0.5;
          normArr[p3] = surfNorm.x; normArr[p3 + 1] = surfNorm.y; normArr[p3 + 2] = surfNorm.z;
          normArr[p3 + 3] = surfNorm.x; normArr[p3 + 4] = surfNorm.y; normArr[p3 + 5] = surfNorm.z;
          tanArr[p3] = tangent.x; tanArr[p3 + 1] = tangent.y; tanArr[p3 + 2] = tangent.z;
          tanArr[p3 + 3] = tangent.x; tanArr[p3 + 4] = tangent.y; tanArr[p3 + 5] = tangent.z;
        }
        continue;
      }

      // Compute local-space card parameters per hairstyle
      let length = 0.08;
      let width = 0.024;
      let rootOffset = 0.002;
      let gravWeight = 0.45;
      let waveAmp = 0.0;
      let waveFreq = 1.0;
      let curlIn = 0.0;
      let loft = 0.01;
      const spreadX = (card.r1 - 0.5);
      const spreadY = (card.r2 - 0.5);

      if (style === 'buzz') {
        length = 0.009 + card.r3 * 0.006;
        width = 0.014 + card.r4 * 0.006;
        rootOffset = 0.0008;
        gravWeight = 0.05;
        loft = 0.006;
        flowDir.copy(nRoot).transformDirection(headMatInv).multiplyScalar(0.55).addScaledVector(upVec, 0.2).addScaledVector(fwdVec, 0.25);
      } else if (style === 'shortTextured') {
        length = mixNum(0.036, 0.058, isTop) + card.r3 * 0.016 - isSide * 0.014 - isBack * 0.008;
        width = 0.022 + card.r4 * 0.009;
        rootOffset = 0.0030;
        gravWeight = 0.32 + isSide * 0.36 + isBack * 0.34;
        loft = mixNum(0.003, 0.010, isTop) + card.r2 * 0.004;
        flowDir.set(
          lx * 1.35 + spreadX * 0.35 + (isFront > 0.3 ? 0.22 : 0.0),
          isTop * 0.18 - isBack * 0.62 - isSide * 0.55 + spreadY * 0.18,
          isTop * 0.52 + isFront * 0.32 - isBack * 0.72
        );
      } else if (style === 'sweptBack') {
        length = mixNum(0.054, 0.088, isTop) + card.r3 * 0.02 - isSide * 0.014;
        width = 0.022 + card.r4 * 0.008;
        rootOffset = 0.0021;
        gravWeight = 0.28 + isBack * 0.36;
        loft = mixNum(0.005, 0.015, isTop);
        flowDir.set(
          lx * 1.1 + spreadX * 0.18,
          isTop * 0.22 + isFront * 0.18 - isBack * 0.58,
          -0.98 - isFront * 0.18
        );
      } else if (style === 'sidePart') {
        const partX = 0.03;
        const sideSign = lx >= partX ? 1 : -1;
        length = mixNum(0.052, 0.088, isTop) + card.r3 * 0.022 - isSide * 0.015;
        width = 0.016 + card.r4 * 0.007;
        rootOffset = 0.0017;
        gravWeight = 0.25 + isSide * 0.25;
        loft = mixNum(0.006, 0.019, isTop) * (1 - Math.exp(-Math.pow((lx - partX) * 28, 2)) * 0.45);
        flowDir.set(
          sideSign * (0.68 + isTop * 0.55) + spreadX * 0.16,
          isFront * 0.16 - isBack * 0.45 - isSide * 0.35,
          isFront * (sideSign < 0 ? 0.32 : -0.15) - 0.62 - isBack * 0.35
        );
      } else if (style === 'mediumWavy') {
        const sideSign = lx >= -0.006 ? 1 : -1;
        length = mixNum(0.15, 0.22, smoothstep(0.27, 0.40, ly)) + card.r3 * 0.04;
        width = 0.019 + card.r4 * 0.009;
        rootOffset = 0.0022;
        gravWeight = 0.72;
        loft = mixNum(0.012, 0.024, isTop);
        waveAmp = 0.011 + card.r2 * 0.008;
        waveFreq = 1.65 + card.r1 * 0.6;
        flowDir.set(
          sideSign * (0.55 + isFront * 0.42),
          -0.25 - isBack * 0.55,
          -0.38 - isBack * 0.32 + isFront * 0.25
        );
      } else if (style === 'classicBob') {
        const sideSign = lx >= 0.0 ? 1 : -1;
        length = mixNum(0.115, 0.165, smoothstep(0.26, 0.40, ly)) + card.r3 * 0.018;
        width = 0.026 + card.r4 * 0.010;
        rootOffset = 0.0034;
        gravWeight = 0.84;
        loft = mixNum(0.006, 0.014, isTop);
        curlIn = 0.022;
        // Sweep front bangs laterally past temples so eyes stay cleanly framed
        const partPush = isFront * (0.95 - Math.min(absX * 8.0, 0.4));
        flowDir.set(
          sideSign * (0.68 + partPush),
          -0.55 - isBack * 0.35,
          -0.38 - isBack * 0.25
        );
      } else if (style === 'longLayered') {
        const sideSign = lx >= 0.004 ? 1 : -1;
        length = mixNum(0.23, 0.33, smoothstep(0.26, 0.40, ly)) + card.r3 * 0.055;
        width = 0.022 + card.r4 * 0.009;
        rootOffset = 0.0023;
        gravWeight = 0.85;
        loft = mixNum(0.012, 0.024, isTop);
        waveAmp = 0.009 + card.r2 * 0.007;
        waveFreq = 1.45 + card.r1 * 0.45;
        flowDir.set(
          sideSign * (0.48 + isFront * 0.35),
          -0.42 - isBack * 0.48,
          -0.38 - isBack * 0.28
        );
      } else if (style === 'highBun') {
        // Pull every scalp strand smoothly toward the high bun center!
        tmpA.copy(BUN_CENTER).sub(localPos);
        length = clamp(tmpA.length() * 1.06, 0.04, 0.16);
        width = 0.024 + card.r4 * 0.01;
        rootOffset = 0.0014;
        gravWeight = 0.0;
        loft = 0.004;
        flowDir.copy(tmpA);
      }

      if (flowDir.lengthSq() < 1e-6) flowDir.set(0, -1, -0.3);
      flowDir.normalize();

      // Build ribbon vertices in head-local space for clean collision pushout, then transform back to world
      const stepLen = length / CARD_SEGMENTS;
      rootLocalNorm.copy(nRoot).transformDirection(headMatInv).normalize();
      pCur.copy(localPos).addScaledVector(rootLocalNorm, rootOffset);

      // Keep face opening clear for side/front strands
      const frontSideClear = smoothstep(0.05, 0.115, lz) * smoothstep(0.35, 0.27, ly) * smoothstep(0.06, 0.015, absX);
      if (style !== 'shortTextured' && style !== 'buzz' && style !== 'highBun' && frontSideClear > 0.1) {
        pCur.x += (lx >= 0 ? 1 : -1) * frontSideClear * 0.018;
      }

      // Compute card lateral axis from normal × flow
      side.crossVectors(flowDir, rootLocalNorm);
      if (side.lengthSq() < 1e-5) side.set(1, 0, 0);
      side.normalize();

      for (let s = 0; s <= CARD_SEGMENTS; s++) {
        const t = s / CARD_SEGMENTS;
        if (s > 0) {
          pPrev.copy(pCur);
          tangent.copy(flowDir);
          if (gravWeight > 0) {
            const gMix = gravWeight * smoothstep(0.02, 0.65, t);
            tangent.lerp(gravityLocal, gMix).normalize();
          }
          // Subtle volume arch near roots
          const arch = Math.sin(t * Math.PI) * (1 - t * 0.65) * loft;
          tangent.addScaledVector(rootLocalNorm, (arch / Math.max(length, 0.01)) * 0.85).normalize();

          pCur.addScaledVector(tangent, stepLen);

          // Wavy S-curve modulation
          if (waveAmp > 0) {
            const wEnv = smoothstep(0.15, 0.85, t);
            const phase = t * Math.PI * 2 * waveFreq + card.r3 * Math.PI * 2;
            pCur.addScaledVector(side, Math.sin(phase) * waveAmp * wEnv * (1 / CARD_SEGMENTS) * 2.2);
            pCur.addScaledVector(rootLocalNorm, Math.cos(phase) * waveAmp * 0.45 * wEnv * (1 / CARD_SEGMENTS) * 2.0);
          }

          // Classic bob subtle inward curve near chin/jaw tips
          if (curlIn > 0 && t > 0.55) {
            const ct = smoothstep(0.55, 1.0, t);
            tmpB.set(0 - pCur.x, 0, 0.01 - pCur.z).normalize();
            pCur.addScaledVector(tmpB, curlIn * ct * (1 / CARD_SEGMENTS) * 1.45);
          }

          // Keep strands flowing around cranium, cheeks, neck & bust cleanly
          pushOutsideHeadLocal(pCur, 0.089, 0.111, 0.106, style === 'buzz' ? 0.001 : 0.005);

          // Compute real step tangent
          tangent.subVectors(pCur, pPrev).normalize();
        } else {
          tangent.copy(flowDir);
        }

        // Compute outward card normal oriented away from cranium center
        surfNorm.copy(pCur).sub(HEAD_CENTER);
        if (surfNorm.lengthSq() < 1e-6) surfNorm.copy(rootLocalNorm);
        surfNorm.normalize();
        // Blend with root normal near scalp for smooth shading continuity
        surfNorm.lerp(rootLocalNorm, 0.45 * (1 - t)).normalize();
        side.crossVectors(tangent, surfNorm);
        if (side.lengthSq() < 1e-5) side.set(1, 0, 0);
        side.normalize();
        // Re-orthogonalize surfNorm
        surfNorm.crossVectors(side, tangent).normalize();

        // Width taper: wider through middle, delicate at tip
        const wProfile = s === 0 ? 0.88 : 1.0 - smoothstep(0.55, 1.0, t) * 0.52;
        const hw = width * wProfile * 0.5;

        // Transform center, side, normal, tangent to world space
        tmpA.copy(pCur).applyMatrix4(headMatCur);
        tmpB.copy(side).transformDirection(headMatCur).multiplyScalar(hw);

        const vi = vBase + s * 2;
        const p3 = vi * 3;
        posArr[p3] = tmpA.x - tmpB.x;
        posArr[p3 + 1] = tmpA.y - tmpB.y;
        posArr[p3 + 2] = tmpA.z - tmpB.z;
        posArr[p3 + 3] = tmpA.x + tmpB.x;
        posArr[p3 + 4] = tmpA.y + tmpB.y;
        posArr[p3 + 5] = tmpA.z + tmpB.z;

        tmpB.copy(surfNorm).transformDirection(headMatCur).normalize();
        normArr[p3] = tmpB.x; normArr[p3 + 1] = tmpB.y; normArr[p3 + 2] = tmpB.z;
        normArr[p3 + 3] = tmpB.x; normArr[p3 + 4] = tmpB.y; normArr[p3 + 5] = tmpB.z;

        tmpB.copy(tangent).transformDirection(headMatCur).normalize();
        tanArr[p3] = tmpB.x; tanArr[p3 + 1] = tmpB.y; tanArr[p3 + 2] = tmpB.z;
        tanArr[p3 + 3] = tmpB.x; tanArr[p3 + 4] = tmpB.y; tanArr[p3 + 5] = tmpB.z;
      }
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  // Eyebrows: anchored directly to anchors.brows.left / right
  const browVertsL = dedupeSequential(anchors?.brows?.left || []);
  const browVertsR = dedupeSequential(anchors?.brows?.right || []);
  const browSegs = 2; // sleek micro-ribbons (3 rows × 2 cols)
  const browVertsPerCard = (browSegs + 1) * 2;
  const browTrisPerCard = browSegs * 2;

  function buildBrowGeometry(style, thickness) {
    if (browMesh) {
      browMesh.geometry.dispose();
      group.remove(browMesh);
      browMesh = null;
    }
    const countPerSide = Math.max(0, browVertsL.length - 1) * 2;
    const total = countPerSide * 2;
    if (total === 0) return;

    const positions = new Float32Array(total * browVertsPerCard * 3);
    const normals = new Float32Array(total * browVertsPerCard * 3);
    const tangents = new Float32Array(total * browVertsPerCard * 3);
    const uvs = new Float32Array(total * browVertsPerCard * 2);
    const tints = new Float32Array(total * browVertsPerCard);
    const rtt = new Float32Array(total * browVertsPerCard);
    const indices = new Uint32Array(total * browTrisPerCard * 3);
    const rng = mulberry32(4242);

    for (let c = 0; c < total; c++) {
      const vb = c * browVertsPerCard;
      const ib = c * browTrisPerCard * 3;
      const [u0, u1] = ATLAS_COLS[Math.floor(rng() * ATLAS_COLS.length)];
      const tint = 0.25 + rng() * 0.7;
      for (let s = 0; s < browSegs; s++) {
        const r0 = vb + s * 2;
        const r1 = r0 + 2;
        indices[ib + s * 6] = r0;
        indices[ib + s * 6 + 1] = r0 + 1;
        indices[ib + s * 6 + 2] = r1;
        indices[ib + s * 6 + 3] = r0 + 1;
        indices[ib + s * 6 + 4] = r1 + 1;
        indices[ib + s * 6 + 5] = r1;
      }
      for (let s = 0; s <= browSegs; s++) {
        const t = s / browSegs;
        const vCoord = flipY ? 1.0 - t : t;
        const r = vb + s * 2;
        uvs[r * 2] = u0;
        uvs[r * 2 + 1] = vCoord;
        uvs[(r + 1) * 2] = u1;
        uvs[(r + 1) * 2 + 1] = vCoord;
        tints[r] = tint;
        tints[r + 1] = tint;
        rtt[r] = t;
        rtt[r + 1] = t;
      }
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    geom.setAttribute('aTangent', new THREE.BufferAttribute(tangents, 3));
    geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geom.setAttribute('aTint', new THREE.BufferAttribute(tints, 1));
    geom.setAttribute('aRootToTip', new THREE.BufferAttribute(rtt, 1));
    geom.setIndex(new THREE.BufferAttribute(indices, 1));

    browMesh = new THREE.Mesh(geom, browMat);
    browMesh.name = 'eyebrows';
    browMesh.castShadow = false;
    browMesh.receiveShadow = false;
    browMesh.renderOrder = 3;
    group.add(browMesh);
    currentBrowKey = `${style}_${thickness.toFixed(2)}`;
  }

  function updateBrows(origPos, origNorm, style, thickness, headMatrix) {
    if (!browMesh) return;
    const geom = browMesh.geometry;
    const posArr = geom.attributes.position.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;

    const styleHeight = style === 'thick' ? 1.38 : style === 'thin' ? 0.62 : style === 'arched' ? 0.92 : 1.0;
    const thickMul = clamp(thickness ?? 1.0, 0.5, 1.6) * styleHeight;
    upDir.copy(upVec).transformDirection(headMatrix).normalize();

    let cardIdx = 0;
    for (const [sideVerts, signX] of [
      [browVertsL, 1],
      [browVertsR, -1],
    ]) {
      const n = sideVerts.length - 1;
      for (let i = 0; i < n; i++) {
        const u = n > 0 ? i / n : 0;
        const archLift = style === 'arched' ? Math.sin(u * Math.PI) * 0.0028 * smoothstep(0.15, 0.85, u) : 0;
        const taper = 1.0 - smoothstep(0.45, 1.0, u) * 0.62;
        const len = (0.0065 + (1 - u) * 0.0018) * (style === 'thick' ? 1.25 : 1.0);
        const wid = 0.0044 * thickMul * taper;

        const ia = sideVerts[i];
        const ib = sideVerts[i + 1];
        for (let layer = 0; layer < 2; layer++) {
          const blend = layer === 0 ? 0.15 : 0.62;
          pRoot.set(
            origPos[ia * 3] * (1 - blend) + origPos[ib * 3] * blend,
            origPos[ia * 3 + 1] * (1 - blend) + origPos[ib * 3 + 1] * blend,
            origPos[ia * 3 + 2] * (1 - blend) + origPos[ib * 3 + 2] * blend
          );
          nRoot.set(
            origNorm[ia * 3] * (1 - blend) + origNorm[ib * 3] * blend,
            origNorm[ia * 3 + 1] * (1 - blend) + origNorm[ib * 3 + 1] * blend,
            origNorm[ia * 3 + 2] * (1 - blend) + origNorm[ib * 3 + 2] * blend
          ).normalize();

          // Hug the brow ridge tightly with crisp clearance (+1.4 mm)
          pRoot.addScaledVector(nRoot, 0.0014 + layer * 0.0005);
          pRoot.addScaledVector(upDir, archLift + (layer === 1 ? -0.0007 : 0.0007) * thickMul);

          // Direction runs outward along the brow arc with gentle upward inner sweep
          tmpA.set(
            origPos[ib * 3] - origPos[ia * 3],
            origPos[ib * 3 + 1] - origPos[ia * 3 + 1],
            origPos[ib * 3 + 2] - origPos[ia * 3 + 2]
          ).normalize();
          const upTilt = (1 - u) * 0.52 + (layer === 0 ? 0.15 : -0.1);
          tangent.copy(tmpA).addScaledVector(upDir, upTilt).normalize();
          side.crossVectors(tangent, nRoot);
          if (side.lengthSq() < 1e-6) side.copy(upDir);
          side.normalize();

          const vb = cardIdx * browVertsPerCard;
          for (let s = 0; s <= browSegs; s++) {
            const t = s / browSegs;
            pCur.copy(pRoot).addScaledVector(tangent, t * len);
            pCur.addScaledVector(nRoot, Math.sin(t * Math.PI) * 0.0005);
            const hw = wid * (1.0 - t * 0.42) * 0.5;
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
          cardIdx++;
        }
      }
      void signX;
    }

    geom.attributes.position.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.attributes.aTangent.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  // Eyelashes: anchored directly to anchors.lashes.* eyelid rim vertices
  function initLashes() {
    const groups = [
      { key: 'upper_left', upper: true, signX: 1 },
      { key: 'lower_left', upper: false, signX: 1 },
      { key: 'upper_right', upper: true, signX: -1 },
      { key: 'lower_right', upper: false, signX: -1 },
    ];
    for (const g of groups) {
      const verts = dedupeSequential(anchors?.lashes?.[g.key] || []);
      for (let i = 1; i < verts.length - 1; i++) {
        const u = i / Math.max(1, verts.length - 1);
        lashCards.push({ orig: verts[i], u, upper: g.upper, signX: g.signX });
      }
    }
    if (lashCards.length === 0) return;

    const geom = createCardGeometry(lashCards.length, flipY);
    const rng = mulberry32(9001);
    for (let i = 0; i < lashCards.length; i++) {
      setCardUVAndTint(geom, i, Math.floor(rng() * ATLAS_COLS.length), 0.1 + rng() * 0.25, rng() > 0.5);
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
    if (!lashMesh || lashCards.length === 0) return;
    const geom = lashMesh.geometry;
    const posArr = geom.attributes.position.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;

    fwdDir.copy(fwdVec).transformDirection(headMatrix).normalize();
    upDir.copy(upVec).transformDirection(headMatrix).normalize();
    rightDir.copy(rightVec).transformDirection(headMatrix).normalize();
    const blinkL = clamp(exprDict?.eyes_closed_l || 0, 0, 1);
    const blinkR = clamp(exprDict?.eyes_closed_r || 0, 0, 1);

    for (let c = 0; c < lashCards.length; c++) {
      const lc = lashCards[c];
      const o3 = lc.orig * 3;
      pRoot.set(origPos[o3], origPos[o3 + 1], origPos[o3 + 2]);
      nRoot.set(origNorm[o3], origNorm[o3 + 1], origNorm[o3 + 2]).normalize();
      const blink = lc.signX > 0 ? blinkL : blinkR;

      // Upper lashes curl softly outward & slightly upward, overlapping nicely (no barcode spikes!)
      const archLen = lc.upper
        ? 0.0038 + Math.sin(lc.u * Math.PI) * 0.0018 + lc.u * 0.0012
        : 0.0018 + Math.sin(lc.u * Math.PI) * 0.0008;
      const hw = lc.upper ? 0.0022 : 0.0012;
      const outSweep = lc.signX * (0.28 + lc.u * 0.55);
      const vBase = c * CARD_VERTS;

      for (let s = 0; s <= CARD_SEGMENTS; s++) {
        const t = s / CARD_SEGMENTS;
        const upAmt = lc.upper ? mixNum(0.18, -0.58, blink) + t * 0.32 * (1 - blink) : -0.32 - t * 0.22;
        tangent
          .copy(fwdDir)
          .addScaledVector(upDir, upAmt)
          .addScaledVector(rightDir, outSweep)
          .normalize();
        pCur.copy(pRoot).addScaledVector(tangent, t * archLen);
        side.crossVectors(tangent, upDir);
        if (side.lengthSq() < 1e-6) side.copy(rightDir);
        side.normalize();
        surfNorm.crossVectors(side, tangent).normalize();

        const w = hw * (1 - t * 0.65);
        const p3 = (vBase + s * 2) * 3;
        posArr[p3] = pCur.x - side.x * w;
        posArr[p3 + 1] = pCur.y - side.y * w;
        posArr[p3 + 2] = pCur.z - side.z * w;
        posArr[p3 + 3] = pCur.x + side.x * w;
        posArr[p3 + 4] = pCur.y + side.y * w;
        posArr[p3 + 5] = pCur.z + side.z * w;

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

  // Beard & mustache anchored directly to anchors.beard.*
  function rebuildBeard(style, density, origPos) {
    if (beardMeshSoft) {
      group.remove(beardMeshSoft);
      beardMeshSoft = null;
    }
    if (beardMesh) {
      beardMesh.geometry.dispose();
      group.remove(beardMesh);
      beardMesh = null;
    }
    beardCards = [];
    currentBeardKey = `${style}_${(density ?? 1).toFixed(2)}`;
    if (!style || style === 'none' || !anchors?.beard) return;

    const dMul = clamp(density ?? 1.0, 0.35, 1.5);
    const list = [];

    if (style === 'stubble') {
      // Shader-rendered fine follicle stubble is already active on skinShader.js
      return;
    } else if (style === 'mustache') {
      list.push(...sampleFromAnchors(anchors.beard.mustache, origPos, Math.round(98 * dMul), 3201));
    } else if (style === 'goatee') {
      list.push(...sampleFromAnchors(anchors.beard.goatee, origPos, Math.round(120 * dMul), 3301));
      list.push(...sampleFromAnchors(anchors.beard.mustache, origPos, Math.round(70 * dMul), 3302));
    } else if (style === 'shortBoxed') {
      list.push(...sampleFromAnchors(anchors.beard.full, origPos, Math.round(225 * dMul), 3401));
      list.push(...sampleFromAnchors(anchors.beard.goatee, origPos, Math.round(70 * dMul), 3402));
      list.push(...sampleFromAnchors(anchors.beard.mustache, origPos, Math.round(76 * dMul), 3403));
    } else if (style === 'fullBeard') {
      list.push(...sampleFromAnchors(anchors.beard.full, origPos, Math.round(295 * dMul), 3501));
      list.push(...sampleFromAnchors(anchors.beard.goatee, origPos, Math.round(95 * dMul), 3502));
      list.push(...sampleFromAnchors(anchors.beard.mustache, origPos, Math.round(86 * dMul), 3503));
    }

    if (list.length === 0) return;
    const geom = createCardGeometry(list.length, flipY);
    for (let i = 0; i < list.length; i++) {
      const s = list[i];
      setCardUVAndTint(geom, i, s.atlasCol, 0.18 + s.rand1 * 0.78, s.rand2 > 0.5);
      beardCards.push({ ...s, zone: s.my > 0.233 && Math.abs(s.mx) < 0.036 ? 'mustache' : s.my < 0.215 && Math.abs(s.mx) < 0.034 ? 'chin' : 'jaw' });
    }
    beardMesh = new THREE.Mesh(geom, beardMat);
    beardMesh.name = 'beardCardsCore';
    beardMesh.castShadow = false;
    beardMesh.receiveShadow = true;
    beardMesh.renderOrder = 2;
    group.add(beardMesh);

    beardMeshSoft = new THREE.Mesh(geom, beardMatSoft);
    beardMeshSoft.name = 'beardCardsSoft';
    beardMeshSoft.castShadow = false;
    beardMeshSoft.receiveShadow = false;
    beardMeshSoft.renderOrder = 4;
    group.add(beardMeshSoft);
  }

  function updateBeardGeometry(origPos, origNorm, style, headMatrix) {
    if (!beardMesh || beardCards.length === 0) return;
    const geom = beardMesh.geometry;
    const posArr = geom.attributes.position.array;
    const normArr = geom.attributes.normal.array;
    const tanArr = geom.attributes.aTangent.array;

    downDir.copy(upVec).negate().transformDirection(headMatrix).normalize();
    rightDir.copy(rightVec).transformDirection(headMatrix).normalize();
    fwdDir.copy(fwdVec).transformDirection(headMatrix).normalize();

    for (let c = 0; c < beardCards.length; c++) {
      const bc = beardCards[c];
      evalAnchor(bc.v, bc.b, origPos, origNorm, pRoot, nRoot);
      const isStache = bc.zone === 'mustache';
      const isChin = bc.zone === 'chin';

      let len = 0.016;
      let wid = 0.012;
      let rootOff = 0.0014;
      let outLift = 0.28;

      if (style === 'stubble') {
        len = 0.0042 + bc.rand3 * 0.0022;
        wid = 0.0085 + bc.rand4 * 0.004;
        rootOff = 0.0007;
        outLift = 0.16;
      } else if (style === 'mustache') {
        len = 0.010 + bc.rand3 * 0.004;
        wid = 0.0062 + bc.rand4 * 0.0022;
        rootOff = 0.0003;
        outLift = 0.05;
      } else if (style === 'goatee') {
        len = isStache ? 0.010 + bc.rand3 * 0.004 : 0.018 + bc.rand3 * 0.008;
        wid = 0.0066 + bc.rand4 * 0.0025;
        rootOff = 0.0003;
        outLift = 0.05;
      } else if (style === 'shortBoxed') {
        len = isStache ? 0.010 + bc.rand3 * 0.004 : (isChin ? 0.018 : 0.013) + bc.rand3 * 0.005;
        wid = 0.0065 + bc.rand4 * 0.0025;
        rootOff = 0.0003;
        outLift = 0.05;
      } else if (style === 'fullBeard') {
        len = isStache ? 0.014 + bc.rand3 * 0.005 : (isChin ? 0.036 : 0.024) + bc.rand3 * 0.012;
        wid = 0.0074 + bc.rand4 * 0.0026;
        rootOff = 0.0004;
        outLift = 0.07;
      }

      const sideSign = bc.mx >= 0 ? 1 : -1;
      flowDir.copy(downDir).addScaledVector(nRoot, outLift);
      if (isStache) {
        flowDir.addScaledVector(rightDir, sideSign * (0.28 + Math.abs(bc.mx) * 6.5));
      } else {
        flowDir.addScaledVector(fwdDir, isChin ? 0.12 : 0.04);
      }
      flowDir.normalize();

      pCur.copy(pRoot).addScaledVector(nRoot, rootOff);
      side.crossVectors(flowDir, nRoot);
      if (side.lengthSq() < 1e-6) side.copy(rightDir);
      side.normalize();

      const stepLen = len / CARD_SEGMENTS;
      const vBase = c * CARD_VERTS;

      for (let s = 0; s <= CARD_SEGMENTS; s++) {
        const t = s / CARD_SEGMENTS;
        if (s > 0) {
          tangent.copy(flowDir).lerp(downDir, t * (isStache ? 0.35 : 0.7)).normalize();
          pCur.addScaledVector(tangent, stepLen);
          // Slight natural fullness curve on fullBeard
          if (style === 'fullBeard' && !isStache) {
            pCur.addScaledVector(nRoot, Math.sin(t * Math.PI) * 0.0014);
          }
        } else {
          tangent.copy(flowDir);
        }
        const hw = wid * (1 - smoothstep(0.5, 1.0, t) * 0.55) * 0.5;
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

    // Fast uniform updates every frame (zero allocation)
    hairMat.uniforms.uColor.value.set(hairColorHex);
    hairMat.uniforms.uGray.value = gray;
    hairMatSoft.uniforms.uColor.value.set(hairColorHex);
    hairMatSoft.uniforms.uGray.value = gray;
    scalpMat.uniforms.uColor.value.set(hairColorHex);
    scalpMat.uniforms.uGray.value = gray;
    browMat.uniforms.uColor.value.set(browColorHex).multiplyScalar(0.82);
    browMat.uniforms.uGray.value = gray * 0.72;
    lashMat.uniforms.uColor.value.set(hairColorHex).lerp(tmpLashBase, 0.72);
    lashMat.uniforms.uGray.value = 0.0;
    beardMat.uniforms.uColor.value.set(beardColorHex);
    beardMat.uniforms.uGray.value = Math.min(1, gray * 1.1);
    beardMatSoft.uniforms.uColor.value.set(beardColorHex);
    beardMatSoft.uniforms.uGray.value = Math.min(1, gray * 1.1);

    if (keyLightDir) {
      if (Array.isArray(keyLightDir)) {
        tmpKeyDir.set(keyLightDir[0], keyLightDir[1], keyLightDir[2]);
      } else {
        tmpKeyDir.copy(keyLightDir);
      }
      if (tmpKeyDir.lengthSq() > 1e-8) {
        tmpKeyDir.normalize();
        for (const m of [hairMat, hairMatSoft, scalpMat, browMat, lashMat, beardMat, beardMatSoft]) {
          m.uniforms.uKeyDir.value.copy(tmpKeyDir);
        }
      }
    }

    const origPos = gnmModel.getDeformedOrigVertices();
    const origNorm = gnmModel.getDeformedOrigNormals();
    const headMatrix = gnmModel.getHeadMatrix();
    const deformVersion = gnmModel.getDeformVersion ? gnmModel.getDeformVersion() : -1;

    const hairKeyChanged = style !== currentStyle || Math.abs(density - currentHairDensity) > 0.02;
    const browKeyChanged = `${browStyle}_${browThickness.toFixed(2)}` !== currentBrowKey;
    const beardKeyChanged = `${beardStyle}_${beardDensity.toFixed(2)}` !== currentBeardKey;
    const meshDeformed = deformVersion !== lastDeformVersion;

    if (hairKeyChanged) rebuildHairCards(style, density, origPos);
    if (browKeyChanged) buildBrowGeometry(browStyle, browThickness);
    if (beardKeyChanged) rebuildBeard(beardStyle, beardDensity, origPos);

    if (meshDeformed || hairKeyChanged) {
      updateScalpShell(origPos, origNorm, style);
      updateHairGeometry(origPos, origNorm, style, headMatrix);
    }
    if (meshDeformed || browKeyChanged) {
      updateBrows(origPos, origNorm, browStyle, browThickness, headMatrix);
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
    scalpGeom.dispose();
    if (hairMesh) hairMesh.geometry.dispose();
    if (browMesh) browMesh.geometry.dispose();
    if (lashMesh) lashMesh.geometry.dispose();
    if (beardMesh) beardMesh.geometry.dispose();
    scalpMat.dispose();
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

function mixNum(a, b, t) {
  return a + (b - a) * t;
}
