import { bindFrontPoint } from './skinPoint.js';
import * as THREE from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { createSkinMaterial, createBustPedestalMaterial } from '../render/skinShader.js';
import { createEyeInnerMaterial, createEyeOuterMaterial } from '../render/eyeShader.js';
import { createTeethGumsMaterial, createTongueMaterial } from '../render/mouthShader.js';

const ASSET_FILES = [
  { key: 'meta', url: './assets/gnm_meta.json', type: 'json', weight: 0.02 },
  { key: 'sliders', url: './assets/semantic_sliders.json', type: 'json', weight: 0.02 },
  { key: 'anchors', url: './assets/anchors.json', type: 'json', weight: 0.03 },
  { key: 'meshBuf', url: './assets/gnm_mesh.bin', type: 'buffer', weight: 0.14 },
  { key: 'identityBuf', url: './assets/gnm_identity.bin', type: 'buffer', weight: 0.67 },
  { key: 'exprBuf', url: './assets/gnm_expressions.bin', type: 'buffer', weight: 0.12 },
];

const DTYPE_CTORS = {
  float32: Float32Array,
  uint32: Uint32Array,
  uint16: Uint16Array,
  int16: Int16Array,
};

function readTypedSlice(arrayBuffer, info) {
  const Ctor = DTYPE_CTORS[info.dtype];
  if (!Ctor) {
    throw new Error(`Unsupported GNM buffer dtype: ${info.dtype}`);
  }
  const bpe = Ctor.BYTES_PER_ELEMENT;
  if (info.offset % bpe === 0) {
    return new Ctor(arrayBuffer, info.offset, info.count);
  }
  const copy = arrayBuffer.slice(info.offset, info.offset + info.length);
  return new Ctor(copy);
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function toEulerArgs(pitchOrObj, yaw, roll) {
  if (pitchOrObj && typeof pitchOrObj === 'object') {
    return [
      Number(pitchOrObj.pitch) || 0,
      Number(pitchOrObj.yaw) || 0,
      Number(pitchOrObj.roll) || 0,
    ];
  }
  return [Number(pitchOrObj) || 0, Number(yaw) || 0, Number(roll) || 0];
}

function buildRotationMatrix4(quat, px, py, pz, outMat) {
  outMat.makeRotationFromQuaternion(quat);
  const e = outMat.elements;
  // M = T(p) * R * T(-p) => translation = p - R*p
  e[12] = px - (e[0] * px + e[4] * py + e[8] * pz);
  e[13] = py - (e[1] * px + e[5] * py + e[9] * pz);
  e[14] = pz - (e[2] * px + e[6] * py + e[10] * pz);
  return outMat;
}

function sampleSkinToneExport(tone, undertone) {
  const stops = [
    [0.0, new THREE.Color('#f2ddd3')],
    [0.2, new THREE.Color('#e6c0aa')],
    [0.4, new THREE.Color('#d09f80')],
    [0.6, new THREE.Color('#af7a57')],
    [0.8, new THREE.Color('#7a4d34')],
    [1.0, new THREE.Color('#45291c')],
  ];
  const t = clamp(tone ?? 0.36, 0, 1);
  let i = 0;
  while (i < stops.length - 2 && t > stops[i + 1][0]) i++;
  const [t0, c0] = stops[i];
  const [t1, c1] = stops[i + 1];
  const f = clamp((t - t0) / (t1 - t0), 0, 1);
  const out = c0.clone().lerp(c1, f);
  if (undertone === 'warm') {
    out.r *= 1.055; out.g *= 1.01; out.b *= 0.89;
  } else if (undertone === 'cool') {
    out.r *= 1.01; out.g *= 0.965; out.b *= 1.07;
  } else if (undertone === 'olive') {
    out.r *= 0.96; out.g *= 1.035; out.b *= 0.885;
  }
  out.r = clamp(out.r, 0.01, 1.0);
  out.g = clamp(out.g, 0.01, 1.0);
  out.b = clamp(out.b, 0.01, 1.0);
  return out;
}

function linearToSRGBByte(v) {
  const c = clamp(v, 0, 1);
  const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  return clamp(Math.round(s * 255), 0, 255);
}

function srgbByteToLinear(b) {
  const c = clamp(b / 255, 0, 1);
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function asymHash(seed, salt) {
  const s = Math.sin(seed * 12.9898 + salt * 78.233) * 43758.5453;
  return (s - Math.floor(s)) * 2 - 1;
}

function hash21JS(x, y) {
  let px = x * 123.34;
  let py = y * 456.21;
  px -= Math.floor(px);
  py -= Math.floor(py);
  const d = px * (px + 45.32) + py * (py + 45.32);
  px += d;
  py += d;
  const r = px * py;
  return r - Math.floor(r);
}

function valueNoise2JS(x, y) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash21JS(ix, iy);
  const b = hash21JS(ix + 1, iy);
  const c = hash21JS(ix, iy + 1);
  const d = hash21JS(ix + 1, iy + 1);
  return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}

function fbm2JS(x, y) {
  let v = 0;
  let a = 0.5;
  let px = x;
  let py = y;
  for (let i = 0; i < 3; i++) {
    v += a * valueNoise2JS(px, py);
    const nx = (0.8 * px + 0.6 * py) * 2.03;
    const ny = (-0.6 * px + 0.8 * py) * 2.03;
    px = nx;
    py = ny;
    a *= 0.5;
  }
  return v;
}

const BIRTHMARK_TYPES_EXPORT = {
  none: 0,
  cafeAuLait: 1,
  portWine: 2,
  cheekPatch: 3,
  foreheadMark: 4,
};

function loadImageIfNeeded(tex, fallbackUrl) {
  const img = tex?.image;
  if (img && img.width > 0 && img.height > 0) return Promise.resolve(img);
  if (!fallbackUrl || typeof Image === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => resolve(null);
    el.src = fallbackUrl;
  });
}

function readImagePixels(img, w, h) {
  if (!img || typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}

const MAX_EYE_YAW = 0.48;
const MAX_EYE_PITCH = 0.34;

/**
 * Loads Google GNM OpenXR Head v4 binary assets and creates a real-time
 * parametric bust rig with identity PCA, sparse OpenXR blendshapes,
 * 4-joint LBS skinning (rigid spherical eye rotation), and seamless bust cap.
 */
export async function loadGnmModel(textures, onProgress) {
  const progress = new Float32Array(ASSET_FILES.length);
  const emitProgress = (label) => {
    if (!onProgress) return;
    let sum = 0;
    for (let i = 0; i < ASSET_FILES.length; i++) sum += progress[i] * ASSET_FILES[i].weight;
    onProgress(clamp(sum, 0, 1), label);
  };

  emitProgress('Loading avatar assets...');

  const loaded = {};
  await Promise.all(
    ASSET_FILES.map(async (item, idx) => {
      const res = await fetch(item.url);
      if (!res.ok) {
        throw new Error(`Failed to fetch ${item.url}: ${res.status} ${res.statusText}`);
      }
      if (item.type === 'json') {
        loaded[item.key] = await res.json();
      } else {
        loaded[item.key] = await res.arrayBuffer();
      }
      progress[idx] = 1;
      emitProgress(
        item.key === 'identityBuf'
          ? 'Unpacking identity PCA...'
          : item.key === 'exprBuf'
            ? 'Unpacking expressions...'
            : 'Loading avatar geometry...'
      );
    })
  );

  const { meta, sliders: sliderData, anchors, meshBuf, identityBuf, exprBuf } = loaded;
  const numOrig = meta.canonical.numVerts;
  const numModes = meta.numIdentityModes;

  // Canonical rest arrays
  const basePos = readTypedSlice(meshBuf, meta.canonical.positions);
  const skinWeights = readTypedSlice(meshBuf, meta.canonical.skinWeights);
  const mirrorIndices = readTypedSlice(meshBuf, meta.canonical.mirrorIndices);

  const baseJointPos = new Float32Array(12);
  for (let j = 0; j < 4; j++) {
    const p = meta.joints[j].position;
    baseJointPos[j * 3] = p[0];
    baseJointPos[j * 3 + 1] = p[1];
    baseJointPos[j * 3 + 2] = p[2];
  }

  // Identity PCA binary: <uint32 K, uint32 N>, Float32[K] scales, Float32[K*4*3] joint_identity_basis, Int16[K*N*3] id_q
  const idDv = new DataView(identityBuf);
  const idK = idDv.getUint32(0, true);
  const idN = idDv.getUint32(4, true);
  if (idK !== numModes || idN !== numOrig) {
    throw new Error(`Identity buffer mismatch: got K=${idK}, N=${idN}, expected K=${numModes}, N=${numOrig}`);
  }
  const scalesOffset = 8;
  const jointBasisOffset = scalesOffset + idK * 4;
  const idQOffset = jointBasisOffset + idK * 4 * 3 * 4;
  const idScales = new Float32Array(identityBuf, scalesOffset, idK);
  const jointIdBasis = new Float32Array(identityBuf, jointBasisOffset, idK * 12);
  const idQ = new Int16Array(identityBuf, idQOffset, idK * idN * 3);

  // Sparse OpenXR blendshapes: packed 8-byte records (uint16 origIdx, int16 dx, int16 dy, int16 dz)
  const expressions = meta.expressions;
  const numExpr = expressions.length;
  const expressionNames = expressions.map((e) => e.name);
  const exprNameToIdx = new Map();
  for (let i = 0; i < numExpr; i++) exprNameToIdx.set(expressions[i].name, i);

  const totalExprEntries = exprBuf.byteLength / 8;
  const exprIndices = new Uint16Array(totalExprEntries);
  const exprDeltas = new Int16Array(totalExprEntries * 3);
  const exprDv = new DataView(exprBuf);
  for (let i = 0; i < totalExprEntries; i++) {
    const b = i * 8;
    exprIndices[i] = exprDv.getUint16(b, true);
    exprDeltas[i * 3] = exprDv.getInt16(b + 2, true);
    exprDeltas[i * 3 + 1] = exprDv.getInt16(b + 4, true);
    exprDeltas[i * 3 + 2] = exprDv.getInt16(b + 6, true);
  }

  // Semantic slider state & PCA vector lookup
  const sliderDefs = sliderData.sliders || [];
  const sliderVectors = sliderData.vectors || {};
  const semanticValues = {};
  for (const s of sliderDefs) {
    semanticValues[s.id] = s.default ?? 0;
  }

  const rawIdentity = new Float32Array(idK);
  const rawIdentityOverride = new Float32Array(idK);
  let hasRawOverride = false;
  // Shape beyond the semantic sliders (from photo fitting), in the same PCA space.
  const identityDetail = new Float32Array(idK);

  const exprWeights = new Float32Array(numExpr);
  const exprDict = {};
  for (const name of expressionNames) exprDict[name] = 0;

  // Pose state (unified eye gaze convention: x > 0 = avatar LEFT / +X, y > 0 = UP / +Y)
  const neckPose = { pitch: 0, yaw: 0, roll: 0 };
  const headPose = { pitch: 0, yaw: 0, roll: 0 };
  const eyeGaze = { x: 0, y: 0 };
  const asymmetryState = {
    asymmetry: 0.0,
    asymmetrySeed: 1.0,
    eyeHeightAsym: 0.0,
    browAsym: 0.0,
    noseDeviation: 0.0,
    mouthAsym: 0.0,
    jawAsym: 0.0,
  };
  let lastAppearanceState = {};
  let photoAlbedoState = { texture: null, canvas: null, strength: 0.0 };

  // Scratch evaluation buffers
  const canonicalRest = new Float32Array(numOrig * 3);
  const canonicalExpr = new Float32Array(numOrig * 3);
  const deformedOrig = new Float32Array(numOrig * 3);
  const deformedNormals = new Float32Array(numOrig * 3);
  const jointPos = new Float32Array(12);
  canonicalRest.set(basePos);
  canonicalExpr.set(basePos);
  deformedOrig.set(basePos);
  jointPos.set(baseJointPos);

  // Transform scratch objects
  const neckEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  const headEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  const eyeEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  const neckQuat = new THREE.Quaternion();
  const headLocalQuat = new THREE.Quaternion();
  const headWorldQuat = new THREE.Quaternion();
  const eyeGazeQuat = new THREE.Quaternion();
  const eyeWorldQuat = new THREE.Quaternion();
  const neckMat = new THREE.Matrix4();
  const headLocalMat = new THREE.Matrix4();
  const headMat = new THREE.Matrix4();
  const eyeWorldVec = new THREE.Vector3();

  // Create materials via Worker A's exact contract
  const skinMatCtrl = createSkinMaterial(textures, { side: THREE.FrontSide });
  const usualBrowLine = []; // eight [x, y, half height] in metres, from the nose outwards
  {
    // Centre line of the brow at rest, smoothed like the strands in hairSystem.js
    const pts = (anchors?.brows?.left || []).map((v) => [Math.abs(basePos[v * 3]), basePos[v * 3 + 1]]);
    for (let pass = 0; pass < 4; pass++) {
      for (let i = 1; i < pts.length - 1; i++) pts[i] = [0, 1].map((q) => 0.25 * pts[i - 1][q] + 0.5 * pts[i][q] + 0.25 * pts[i + 1][q]);
    }
    if (pts.length > 1) {
      for (let k = 0; k < 8; k++) {
        const u = (k / 7) * (pts.length - 1);
        const i = Math.min(pts.length - 2, Math.floor(u));
        const [x, y] = [0, 1].map((q) => pts[i][q] + (pts[i + 1][q] - pts[i][q]) * (u - i));
        usualBrowLine.push([x, y, 0.0029 * Math.max(0.24, smoothstep(0, 0.16, k / 7) * (1 - smoothstep(0.46, 1, k / 7) * 0.72))]);
      }
    }
  }
  const bustMatCtrl = createBustPedestalMaterial();
  const eyeLeftInnerCtrl = createEyeInnerMaterial(textures, 'left');
  const eyeRightInnerCtrl = createEyeInnerMaterial(textures, 'right');
  const eyeLeftOuterCtrl = createEyeOuterMaterial();
  const eyeRightOuterCtrl = createEyeOuterMaterial();
  const teethMatCtrl = createTeethGumsMaterial();
  const tongueMatCtrl = createTongueMaterial();

  const materials = {
    skin: skinMatCtrl.material,
    bustCap: bustMatCtrl.material,
    eye_left_inner: eyeLeftInnerCtrl.material,
    eye_right_inner: eyeRightInnerCtrl.material,
    eye_left_outer: eyeLeftOuterCtrl.material,
    eye_right_outer: eyeRightOuterCtrl.material,
    teeth: teethMatCtrl.material,
    tongue: tongueMatCtrl.material,
  };

  // Build render parts
  const group = new THREE.Group();
  group.name = 'gnmAvatar';

  const parts = {};
  const partMeta = {};
  const partOrder = [
    'skin',
    'upper_teeth',
    'lower_teeth',
    'tongue',
    'eye_left_inner',
    'eye_right_inner',
    'eye_left_outer',
    'eye_right_outer',
  ];

  const materialMap = {
    skin: skinMatCtrl.material,
    upper_teeth: teethMatCtrl.material,
    lower_teeth: teethMatCtrl.material,
    tongue: tongueMatCtrl.material,
    eye_left_inner: eyeLeftInnerCtrl.material,
    eye_right_inner: eyeRightInnerCtrl.material,
    eye_left_outer: eyeLeftOuterCtrl.material,
    eye_right_outer: eyeRightOuterCtrl.material,
  };

  for (const name of partOrder) {
    const info = meta.parts[name];
    if (!info) continue;
    const renderToOrig = readTypedSlice(meshBuf, info.renderToOrig);
    const uvs = readTypedSlice(meshBuf, info.uvs);
    const indices = readTypedSlice(meshBuf, info.indices);
    const positions = new Float32Array(info.numVerts * 3);
    const normals = new Float32Array(info.numVerts * 3);

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geom.setIndex(new THREE.BufferAttribute(indices, 1));

    // Attach canonical rest position attribute so skin/mouth shaders anchor
    // freckles, blush, makeup, wrinkles, nostril depth, and molars with zero sliding.
    if (name === 'skin' || name === 'upper_teeth' || name === 'lower_teeth' || name === 'tongue') {
      const restPos = new Float32Array(info.numVerts * 3);
      for (let i = 0; i < info.numVerts; i++) {
        const o3 = renderToOrig[i] * 3;
        const i3 = i * 3;
        restPos[i3] = basePos[o3];
        restPos[i3 + 1] = basePos[o3 + 1];
        restPos[i3 + 2] = basePos[o3 + 2];
      }
      geom.setAttribute('aRestPos', new THREE.BufferAttribute(restPos, 3));
    }

    if (info.attrs) {
      for (const [attrName, attrInfo] of Object.entries(info.attrs)) {
        const attrData = readTypedSlice(meshBuf, attrInfo);
        const itemSize = Math.round(attrInfo.count / info.numVerts);
        geom.setAttribute(attrName, new THREE.BufferAttribute(attrData, itemSize));
      }
    }

    const mesh = new THREE.Mesh(geom, materialMap[name]);
    mesh.name = name;
    if (name === 'skin') {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    } else if (name === 'upper_teeth' || name === 'lower_teeth' || name === 'tongue') {
      mesh.castShadow = false;
      mesh.receiveShadow = true;
    } else if (name.endsWith('_inner')) {
      mesh.renderOrder = 1;
      mesh.castShadow = false;
      mesh.receiveShadow = false;
    } else if (name.endsWith('_outer')) {
      mesh.renderOrder = 2;
      mesh.castShadow = false;
      mesh.receiveShadow = false;
    }

    parts[name] = mesh;
    partMeta[name] = { renderToOrig, indices, numVerts: info.numVerts, geom };
    group.add(mesh);
  }

  // Bust pedestal cap anchored smoothly to the skin bottom neck ring
  const bustInfo = meta.bustCap;
  const bustRestPos = readTypedSlice(meshBuf, bustInfo.positions);
  const bustUvs = readTypedSlice(meshBuf, bustInfo.uvs);
  const bustIndices = readTypedSlice(meshBuf, bustInfo.indices);
  const bustAnchorOrig = readTypedSlice(meshBuf, bustInfo.anchorOrig);
  const bustNumVerts = bustInfo.numVerts;

  // Precompute smooth anchor weights so seam vertices (dist == 0) lock 100% to skin
  // while the flat bottom pedestal stays grounded at y ~ 0.023.
  const bustAnchorWeights = new Float32Array(bustNumVerts);
  const bustIsSeam = new Uint8Array(bustNumVerts);
  let bustMinY = Infinity;
  for (let i = 0; i < bustNumVerts; i++) {
    const y = bustRestPos[i * 3 + 1];
    if (y < bustMinY) bustMinY = y;
  }
  for (let i = 0; i < bustNumVerts; i++) {
    const a = bustAnchorOrig[i];
    const dx = bustRestPos[i * 3] - basePos[a * 3];
    const dy = bustRestPos[i * 3 + 1] - basePos[a * 3 + 1];
    const dz = bustRestPos[i * 3 + 2] - basePos[a * 3 + 2];
    const dist = Math.hypot(dx, dy, dz);
    if (dist < 1e-4) {
      bustAnchorWeights[i] = 1.0;
      bustIsSeam[i] = 1;
    } else {
      const distFade = 1.0 - smoothstep(0.0, 0.11, dist);
      const baseFade = smoothstep(bustMinY + 0.002, bustMinY + 0.048, bustRestPos[i * 3 + 1]);
      bustAnchorWeights[i] = distFade * baseFade;
    }
  }

  const bustPosArr = new Float32Array(bustRestPos);
  const bustNormArr = new Float32Array(bustNumVerts * 3);
  const bustGeom = new THREE.BufferGeometry();
  bustGeom.setAttribute('position', new THREE.BufferAttribute(bustPosArr, 3));
  bustGeom.setAttribute('normal', new THREE.BufferAttribute(bustNormArr, 3));
  bustGeom.setAttribute('uv', new THREE.BufferAttribute(bustUvs, 2));
  bustGeom.setIndex(new THREE.BufferAttribute(bustIndices, 1));
  const bustMesh = new THREE.Mesh(bustGeom, bustMatCtrl.material);
  bustMesh.name = 'bustCap';
  bustMesh.castShadow = true;
  bustMesh.receiveShadow = true;
  parts.bustCap = bustMesh;
  group.add(bustMesh);

  // Dirty flags & version tracking
  let identityDirty = true;
  let exprDirty = true;
  let poseDirty = true;
  let deformVersion = 0;
  let identityVersion = 0;
  let lastEyeAppearanceKey = '';

  const nonEyeParts = ['skin', 'upper_teeth', 'lower_teeth', 'tongue'];

  function recomputeRawIdentity() {
    if (hasRawOverride) {
      rawIdentity.set(rawIdentityOverride);
      return;
    }
    rawIdentity.set(identityDetail);
    for (const s of sliderDefs) {
      const val = semanticValues[s.id];
      if (!val) continue;
      const vec = sliderVectors[s.id];
      if (!vec) continue;
      const len = Math.min(idK, vec.length);
      for (let k = 0; k < len; k++) {
        rawIdentity[k] += val * vec[k];
      }
    }
  }

  function updateEyePartGeometry(partName, jointIdx) {
    const pm = partMeta[partName];
    if (!pm) return;
    const { renderToOrig, numVerts, geom } = pm;
    const posAttr = geom.attributes.position;
    const arr = posAttr.array;
    const cx = jointPos[jointIdx * 3];
    const cy = jointPos[jointIdx * 3 + 1];
    const cz = jointPos[jointIdx * 3 + 2];
    for (let i = 0; i < numVerts; i++) {
      const o = renderToOrig[i] * 3;
      arr[i * 3] = canonicalRest[o] - cx;
      arr[i * 3 + 1] = canonicalRest[o + 1] - cy;
      arr[i * 3 + 2] = canonicalRest[o + 2] - cz;
    }
    posAttr.needsUpdate = true;
    geom.computeVertexNormals();
    geom.computeBoundingSphere();
  }

  function computeCanonicalNormals() {
    deformedNormals.fill(0);
    for (const name of nonEyeParts) {
      const pm = partMeta[name];
      if (!pm) continue;
      const { renderToOrig, indices } = pm;
      for (let i = 0; i < indices.length; i += 3) {
        const a = renderToOrig[indices[i]];
        const b = renderToOrig[indices[i + 1]];
        const c = renderToOrig[indices[i + 2]];

        const ax = deformedOrig[a * 3];
        const ay = deformedOrig[a * 3 + 1];
        const az = deformedOrig[a * 3 + 2];
        const e1x = deformedOrig[b * 3] - ax;
        const e1y = deformedOrig[b * 3 + 1] - ay;
        const e1z = deformedOrig[b * 3 + 2] - az;
        const e2x = deformedOrig[c * 3] - ax;
        const e2y = deformedOrig[c * 3 + 1] - ay;
        const e2z = deformedOrig[c * 3 + 2] - az;

        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;

        deformedNormals[a * 3] += nx;
        deformedNormals[a * 3 + 1] += ny;
        deformedNormals[a * 3 + 2] += nz;
        deformedNormals[b * 3] += nx;
        deformedNormals[b * 3 + 1] += ny;
        deformedNormals[b * 3 + 2] += nz;
        deformedNormals[c * 3] += nx;
        deformedNormals[c * 3 + 1] += ny;
        deformedNormals[c * 3 + 2] += nz;
      }
    }

    for (let i = 0; i < numOrig; i++) {
      const ix = i * 3;
      const nx = deformedNormals[ix];
      const ny = deformedNormals[ix + 1];
      const nz = deformedNormals[ix + 2];
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-10) {
        const inv = 1 / len;
        deformedNormals[ix] = nx * inv;
        deformedNormals[ix + 1] = ny * inv;
        deformedNormals[ix + 2] = nz * inv;
      } else {
        deformedNormals[ix] = 0;
        deformedNormals[ix + 1] = 1;
        deformedNormals[ix + 2] = 0;
      }
    }
  }

  function updateBustCap() {
    for (let i = 0; i < bustNumVerts; i++) {
      const w = bustAnchorWeights[i];
      const i3 = i * 3;
      if (w <= 0) {
        bustPosArr[i3] = bustRestPos[i3];
        bustPosArr[i3 + 1] = bustRestPos[i3 + 1];
        bustPosArr[i3 + 2] = bustRestPos[i3 + 2];
      } else {
        const a3 = bustAnchorOrig[i] * 3;
        const dx = deformedOrig[a3] - basePos[a3];
        const dy = deformedOrig[a3 + 1] - basePos[a3 + 1];
        const dz = deformedOrig[a3 + 2] - basePos[a3 + 2];
        bustPosArr[i3] = bustRestPos[i3] + dx * w;
        bustPosArr[i3 + 1] = Math.max(bustMinY, bustRestPos[i3 + 1] + dy * w);
        bustPosArr[i3 + 2] = bustRestPos[i3 + 2] + dz * w;
      }
    }
    bustGeom.attributes.position.needsUpdate = true;
    bustGeom.computeVertexNormals();

    // Match seam normals lightly with canonical skin normals for a crisp seamless collar
    const bNormAttr = bustGeom.attributes.normal;
    const bNorm = bNormAttr.array;
    for (let i = 0; i < bustNumVerts; i++) {
      if (!bustIsSeam[i]) continue;
      const i3 = i * 3;
      const a3 = bustAnchorOrig[i] * 3;
      const nx = bNorm[i3] * 0.45 + deformedNormals[a3] * 0.55;
      const ny = bNorm[i3 + 1] * 0.45 + deformedNormals[a3 + 1] * 0.55;
      const nz = bNorm[i3 + 2] * 0.45 + deformedNormals[a3 + 2] * 0.55;
      const len = Math.hypot(nx, ny, nz) || 1;
      bNorm[i3] = nx / len;
      bNorm[i3 + 1] = ny / len;
      bNorm[i3 + 2] = nz / len;
    }
    bNormAttr.needsUpdate = true;
    bustGeom.computeBoundingSphere();
  }

  function updateEyeTransforms() {
    // Right-handed rotation: +Y yaw tilts +Z toward +X (avatar left);
    // -X pitch tilts +Z toward +Y (up).
    const yawRad = eyeGaze.x * MAX_EYE_YAW;
    const pitchRad = -eyeGaze.y * MAX_EYE_PITCH;
    eyeEuler.set(pitchRad, yawRad, 0, 'YXZ');
    eyeGazeQuat.setFromEuler(eyeEuler);
    eyeWorldQuat.copy(headWorldQuat).multiply(eyeGazeQuat);

    for (const [jointIdx, innerName, outerName] of [
      [2, 'eye_left_inner', 'eye_left_outer'],
      [3, 'eye_right_inner', 'eye_right_outer'],
    ]) {
      eyeWorldVec.set(
        jointPos[jointIdx * 3],
        jointPos[jointIdx * 3 + 1],
        jointPos[jointIdx * 3 + 2]
      );
      eyeWorldVec.applyMatrix4(headMat);
      if (parts[innerName]) {
        parts[innerName].position.copy(eyeWorldVec);
        parts[innerName].quaternion.copy(eyeWorldQuat);
      }
      if (parts[outerName]) {
        parts[outerName].position.copy(eyeWorldVec);
        parts[outerName].quaternion.copy(eyeWorldQuat);
      }
    }
  }

  function applyFacialAsymmetry() {
    const overall = clamp(asymmetryState.asymmetry, 0, 1);
    const seed = Number.isFinite(asymmetryState.asymmetrySeed) ? asymmetryState.asymmetrySeed : 1.0;

    const effEye = clamp(asymmetryState.eyeHeightAsym + overall * asymHash(seed, 11.3) * 0.55, -1, 1);
    const effBrow = clamp(asymmetryState.browAsym + overall * asymHash(seed, 23.7) * 0.65, -1, 1);
    const effNose = clamp(asymmetryState.noseDeviation + overall * asymHash(seed, 37.1) * 0.60, -1, 1);
    const effMouth = clamp(asymmetryState.mouthAsym + overall * asymHash(seed, 51.9) * 0.60, -1, 1);
    const effJaw = clamp(asymmetryState.jawAsym + overall * asymHash(seed, 71.3) * 0.60, -1, 1);

    if (
      Math.abs(effEye) < 1e-5 &&
      Math.abs(effBrow) < 1e-5 &&
      Math.abs(effNose) < 1e-5 &&
      Math.abs(effMouth) < 1e-5 &&
      Math.abs(effJaw) < 1e-5
    ) {
      return;
    }

    // Max displacements kept anatomically subtle (~1.4-2.4 mm at slider=1.0)
    const eyeDy = effEye * 0.0014;
    const browDy = effBrow * 0.0018;
    const noseDx = effNose * 0.0018;
    const mouthDy = effMouth * 0.0016;
    const jawDx = effJaw * 0.0024;

    // Move eye joint centers by exact same vertical offset so eyes stay perfectly seated
    jointPos[2 * 3 + 1] += eyeDy;
    jointPos[3 * 3 + 1] -= eyeDy;

    for (let i = 0; i < numOrig; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      const x = basePos[i3];
      const y = basePos[i3 + 1];
      const z = basePos[i3 + 2];
      const ax = Math.abs(x);
      const side = x >= 0 ? 1.0 : -1.0;

      const wEyeL = skinWeights[i4 + 2];
      const wEyeR = skinWeights[i4 + 3];
      if (wEyeL > 0.5) {
        canonicalRest[i3 + 1] += eyeDy;
        continue;
      }
      if (wEyeR > 0.5) {
        canonicalRest[i3 + 1] -= eyeDy;
        continue;
      }

      let dx = 0;
      let dy = 0;

      // 1. Eye socket vertical micro-offset (tracks eye joints smoothly into orbital bone)
      if (Math.abs(eyeDy) > 1e-6 && z > 0.060 && y > 0.278 && y < 0.326 && ax > 0.006 && ax < 0.066) {
        const em =
          smoothstep(0.060, 0.095, z) *
          smoothstep(0.278, 0.292, y) *
          smoothstep(0.326, 0.312, y) *
          smoothstep(0.006, 0.018, ax) *
          smoothstep(0.066, 0.048, ax);
        dy += side * eyeDy * em;
      }

      // 2. Brow ridge height asymmetry (moves anchored brows & forehead crest smoothly)
      if (Math.abs(browDy) > 1e-6 && z > 0.065 && y > 0.308 && y < 0.354 && ax > 0.005 && ax < 0.068) {
        const bm =
          smoothstep(0.065, 0.100, z) *
          smoothstep(0.308, 0.318, y) *
          smoothstep(0.354, 0.332, y) *
          smoothstep(0.005, 0.016, ax) *
          smoothstep(0.068, 0.048, ax);
        dy += side * browDy * bm;
      }

      // 3. Subtle nasal septum / tip lateral drift
      if (Math.abs(noseDx) > 1e-6 && z > 0.098 && y > 0.244 && y < 0.308 && ax < 0.032) {
        const nm =
          smoothstep(0.098, 0.128, z) *
          smoothstep(0.244, 0.264, y) *
          smoothstep(0.308, 0.285, y) *
          smoothstep(0.032, 0.010, ax);
        dx += noseDx * nm;
      }

      // 4. Gentle mouth corner height tilt (left up / right down or vice versa)
      if (Math.abs(mouthDy) > 1e-6 && z > 0.075 && y > 0.205 && y < 0.258 && ax < 0.056) {
        const mm =
          smoothstep(0.075, 0.112, z) *
          smoothstep(0.205, 0.224, y) *
          smoothstep(0.258, 0.240, y) *
          smoothstep(0.002, 0.022, ax) *
          smoothstep(0.056, 0.030, ax);
        dy += side * mouthDy * mm;
      }

      // 5. Subtle chin / mandible lateral asymmetry (tapers smoothly toward neck)
      if (Math.abs(jawDx) > 1e-6 && z > -0.020 && y > 0.155 && y < 0.246 && ax < 0.082) {
        const jm =
          smoothstep(-0.020, 0.060, z) *
          smoothstep(0.155, 0.186, y) *
          smoothstep(0.246, 0.214, y) *
          smoothstep(0.082, 0.030, ax);
        dx += jawDx * jm;
      }

      canonicalRest[i3] += dx;
      canonicalRest[i3 + 1] += dy;
    }
  }

  function evaluateMesh() {
    const idChanged = identityDirty;
    const exChanged = exprDirty;
    const pChanged = poseDirty;
    if (!idChanged && !exChanged && !pChanged) {
      return { deformed: false, identityChanged: false, exprChanged: false, poseChanged: false };
    }

    if (identityDirty) {
      recomputeRawIdentity();
      canonicalRest.set(basePos);
      jointPos.set(baseJointPos);

      const stride = numOrig * 3;
      for (let k = 0; k < idK; k++) {
        const coeff = rawIdentity[k];
        if (Math.abs(coeff) < 1e-7) continue;

        const w = (coeff * idScales[k]) / 32767;
        const qBase = k * stride;
        for (let i = 0; i < stride; i++) {
          canonicalRest[i] += w * idQ[qBase + i];
        }

        const jBase = k * 12;
        for (let j = 0; j < 12; j++) {
          jointPos[j] += coeff * jointIdBasis[jBase + j];
        }
      }

      // Apply subtle natural facial asymmetry right after PCA, before eyes & blendshapes
      applyFacialAsymmetry();

      identityVersion++;

      // Rebuild centered eye geometries in local eye space
      updateEyePartGeometry('eye_left_inner', 2);
      updateEyePartGeometry('eye_left_outer', 2);
      updateEyePartGeometry('eye_right_inner', 3);
      updateEyePartGeometry('eye_right_outer', 3);

      exprDirty = true;
      poseDirty = true;
      identityDirty = false;
    }

    if (exprDirty) {
      canonicalExpr.set(canonicalRest);
      for (let e = 0; e < numExpr; e++) {
        const weight = exprWeights[e];
        if (Math.abs(weight) < 1e-6) continue;
        const info = expressions[e];
        const s = (weight * info.scale) / 32767;
        const end = info.offset + info.count;
        for (let i = info.offset; i < end; i++) {
          const o3 = exprIndices[i] * 3;
          const d3 = i * 3;
          canonicalExpr[o3] += s * exprDeltas[d3];
          canonicalExpr[o3 + 1] += s * exprDeltas[d3 + 1];
          canonicalExpr[o3 + 2] += s * exprDeltas[d3 + 2];
        }
      }
      poseDirty = true;
      exprDirty = false;
    }

    if (poseDirty) {
      const neckX = jointPos[0];
      const neckY = jointPos[1];
      const neckZ = jointPos[2];
      const headX = jointPos[3];
      const headY = jointPos[4];
      const headZ = jointPos[5];

      neckEuler.set(neckPose.pitch, neckPose.yaw, neckPose.roll, 'YXZ');
      headEuler.set(headPose.pitch, headPose.yaw, headPose.roll, 'YXZ');
      neckQuat.setFromEuler(neckEuler);
      headLocalQuat.setFromEuler(headEuler);
      headWorldQuat.copy(neckQuat).multiply(headLocalQuat);

      buildRotationMatrix4(neckQuat, neckX, neckY, neckZ, neckMat);
      buildRotationMatrix4(headLocalQuat, headX, headY, headZ, headLocalMat);
      headMat.multiplyMatrices(neckMat, headLocalMat);

      const nm = neckMat.elements;
      const hm = headMat.elements;

      // 4-joint LBS skinning (neck + head for non-eye vertices; eyes rotate rigidly)
      for (let i = 0; i < numOrig; i++) {
        const i3 = i * 3;
        const i4 = i * 4;
        const x = canonicalExpr[i3];
        const y = canonicalExpr[i3 + 1];
        const z = canonicalExpr[i3 + 2];
        const wn = skinWeights[i4];
        const wh = skinWeights[i4 + 1];
        const sumNH = wn + wh;

        if (sumNH < 1e-6) {
          // Pure eye vertex: transform by headMat for canonical queries
          deformedOrig[i3] = hm[0] * x + hm[4] * y + hm[8] * z + hm[12];
          deformedOrig[i3 + 1] = hm[1] * x + hm[5] * y + hm[9] * z + hm[13];
          deformedOrig[i3 + 2] = hm[2] * x + hm[6] * y + hm[10] * z + hm[14];
        } else if (wn <= 1e-5) {
          deformedOrig[i3] = hm[0] * x + hm[4] * y + hm[8] * z + hm[12];
          deformedOrig[i3 + 1] = hm[1] * x + hm[5] * y + hm[9] * z + hm[13];
          deformedOrig[i3 + 2] = hm[2] * x + hm[6] * y + hm[10] * z + hm[14];
        } else if (wh <= 1e-5) {
          deformedOrig[i3] = nm[0] * x + nm[4] * y + nm[8] * z + nm[12];
          deformedOrig[i3 + 1] = nm[1] * x + nm[5] * y + nm[9] * z + nm[13];
          deformedOrig[i3 + 2] = nm[2] * x + nm[6] * y + nm[10] * z + nm[14];
        } else {
          const inv = 1 / sumNH;
          const nW = wn * inv;
          const hW = wh * inv;
          const nx = nm[0] * x + nm[4] * y + nm[8] * z + nm[12];
          const ny = nm[1] * x + nm[5] * y + nm[9] * z + nm[13];
          const nz = nm[2] * x + nm[6] * y + nm[10] * z + nm[14];
          const hx = hm[0] * x + hm[4] * y + hm[8] * z + hm[12];
          const hy = hm[1] * x + hm[5] * y + hm[9] * z + hm[13];
          const hz = hm[2] * x + hm[6] * y + hm[10] * z + hm[14];
          deformedOrig[i3] = nx * nW + hx * hW;
          deformedOrig[i3 + 1] = ny * nW + hy * hW;
          deformedOrig[i3 + 2] = nz * nW + hz * hW;
        }
      }

      computeCanonicalNormals();

      // Scatter deformed positions & smooth canonical normals to render meshes
      for (const name of nonEyeParts) {
        const pm = partMeta[name];
        if (!pm) continue;
        const { renderToOrig, numVerts, geom } = pm;
        const posAttr = geom.attributes.position;
        const normAttr = geom.attributes.normal;
        const pArr = posAttr.array;
        const nArr = normAttr.array;
        for (let i = 0; i < numVerts; i++) {
          const o3 = renderToOrig[i] * 3;
          const i3 = i * 3;
          pArr[i3] = deformedOrig[o3];
          pArr[i3 + 1] = deformedOrig[o3 + 1];
          pArr[i3 + 2] = deformedOrig[o3 + 2];
          nArr[i3] = deformedNormals[o3];
          nArr[i3 + 1] = deformedNormals[o3 + 1];
          nArr[i3 + 2] = deformedNormals[o3 + 2];
        }
        posAttr.needsUpdate = true;
        normAttr.needsUpdate = true;
        geom.computeBoundingSphere();
      }

      updateBustCap();
      updateEyeTransforms();

      poseDirty = false;
      deformVersion++;
    }

    return {
      deformed: true,
      identityChanged: idChanged,
      exprChanged: exChanged,
      poseChanged: pChanged,
    };
  }

  // Initial evaluation so buffers & bounding spheres are populated immediately
  evaluateMesh();
  emitProgress('Ready');

  function setSemanticSliders(values = {}) {
    hasRawOverride = false;
    let changed = false;
    for (const s of sliderDefs) {
      if (Object.prototype.hasOwnProperty.call(values, s.id)) {
        const next = clamp(Number(values[s.id]) || 0, s.min ?? -1, s.max ?? 1);
        if (Math.abs(next - semanticValues[s.id]) > 1e-6) {
          semanticValues[s.id] = next;
          changed = true;
        }
      }
    }
    if (changed) identityDirty = true;
  }

  function getSemanticSliders() {
    return { ...semanticValues };
  }

  function setRawIdentity(arr) {
    if (!arr) {
      if (hasRawOverride) {
        hasRawOverride = false;
        identityDirty = true;
      }
      return;
    }
    rawIdentityOverride.fill(0);
    const len = Math.min(idK, arr.length);
    for (let i = 0; i < len; i++) {
      rawIdentityOverride[i] = Number(arr[i]) || 0;
    }
    hasRawOverride = true;
    identityDirty = true;
  }

  /** Set the PCA shape that lies outside the sliders. Null clears it. Sliders add to it. */
  function setIdentityDetail(arr) {
    for (let k = 0; k < idK; k++) {
      const v = Number(arr?.[k]);
      identityDetail[k] = Number.isFinite(v) ? clamp(v, -4, 4) : 0;
    }
    identityDirty = true;
  }

  function getIdentityDetail() {
    return Array.from(identityDetail);
  }

  function getRawIdentity() {
    if (identityDirty) recomputeRawIdentity();
    return new Float32Array(rawIdentity);
  }

  function setAsymmetry(opts = {}) {
    if (!opts || typeof opts !== 'object') return;
    let changed = false;
    const keys = [
      ['asymmetry', 0, 1],
      ['eyeHeightAsym', -1, 1],
      ['browAsym', -1, 1],
      ['noseDeviation', -1, 1],
      ['mouthAsym', -1, 1],
      ['jawAsym', -1, 1],
    ];
    for (const [k, lo, hi] of keys) {
      if (Object.prototype.hasOwnProperty.call(opts, k) && opts[k] !== undefined) {
        const next = clamp(Number(opts[k]) || 0, lo, hi);
        if (Math.abs(next - asymmetryState[k]) > 1e-6) {
          asymmetryState[k] = next;
          changed = true;
        }
      }
    }
    if (Object.prototype.hasOwnProperty.call(opts, 'asymmetrySeed') && opts.asymmetrySeed !== undefined) {
      const nextSeed = Number(opts.asymmetrySeed);
      if (Number.isFinite(nextSeed) && Math.abs(nextSeed - asymmetryState.asymmetrySeed) > 1e-6) {
        asymmetryState.asymmetrySeed = nextSeed;
        changed = true;
      }
    }
    if (changed) identityDirty = true;
  }

  function getAsymmetry() {
    return { ...asymmetryState };
  }

  function setSkinMarks(marks) {
    skinMatCtrl.setSkinMarks(marks);
    if (Array.isArray(marks)) {
      lastAppearanceState = { ...lastAppearanceState, skinMarks: marks.map((m) => ({ ...m })) };
    }
  }

  function getSkinMarks() {
    return skinMatCtrl.getSkinMarks();
  }

  function setExpressions(values = {}) {
    let changed = false;
    for (let i = 0; i < numExpr; i++) {
      const name = expressionNames[i];
      const next = Object.prototype.hasOwnProperty.call(values, name)
        ? clamp(Number(values[name]) || 0, -0.2, 1.5)
        : 0;
      if (Math.abs(next - exprWeights[i]) > 1e-6) {
        exprWeights[i] = next;
        exprDict[name] = next;
        changed = true;
      }
    }
    if (changed) exprDirty = true;
  }

  function getExpressions() {
    return { ...exprDict };
  }

  function setHeadPose(pitchOrObj, yaw, roll) {
    const [p, y, r] = toEulerArgs(pitchOrObj, yaw, roll);
    if (
      Math.abs(p - headPose.pitch) > 1e-6 ||
      Math.abs(y - headPose.yaw) > 1e-6 ||
      Math.abs(r - headPose.roll) > 1e-6
    ) {
      headPose.pitch = p;
      headPose.yaw = y;
      headPose.roll = r;
      poseDirty = true;
    }
  }

  function setNeckTurn(pitchOrObj, yaw, roll) {
    const [p, y, r] = toEulerArgs(pitchOrObj, yaw, roll);
    if (
      Math.abs(p - neckPose.pitch) > 1e-6 ||
      Math.abs(y - neckPose.yaw) > 1e-6 ||
      Math.abs(r - neckPose.roll) > 1e-6
    ) {
      neckPose.pitch = p;
      neckPose.yaw = y;
      neckPose.roll = r;
      poseDirty = true;
    }
  }

  function setEyeGaze(argA, argB) {
    // Unified convention:
    //   gaze.x > 0 => look avatar's LEFT (+X world / viewer's right)
    //   gaze.y > 0 => look UP (+Y world)
    // Accepts normalized { x, y } or (x, y) in [-1, 1], or legacy { yaw, pitch } radians.
    let gx = 0;
    let gy = 0;
    if (argA && typeof argA === 'object') {
      if (Object.prototype.hasOwnProperty.call(argA, 'x') || Object.prototype.hasOwnProperty.call(argA, 'y')) {
        gx = clamp(Number(argA.x) || 0, -1, 1);
        gy = clamp(Number(argA.y) || 0, -1, 1);
      } else {
        gx = clamp((Number(argA.yaw) || 0) / MAX_EYE_YAW, -1, 1);
        gy = clamp(-(Number(argA.pitch) || 0) / MAX_EYE_PITCH, -1, 1);
      }
    } else {
      gx = clamp(Number(argA) || 0, -1, 1);
      gy = clamp(Number(argB) || 0, -1, 1);
    }
    if (Math.abs(gx - eyeGaze.x) > 1e-6 || Math.abs(gy - eyeGaze.y) > 1e-6) {
      eyeGaze.x = gx;
      eyeGaze.y = gy;
      // Fast eye-only rigid transform update; doesn't need full vertex LBS!
      if (!identityDirty && !exprDirty && !poseDirty) {
        updateEyeTransforms();
      } else {
        poseDirty = true;
      }
    }
  }

  function getEyeForwardVectors() {
    if (identityDirty || exprDirty || poseDirty) evaluateMesh();
    const lf = new THREE.Vector3(0, 0, 1);
    const rf = new THREE.Vector3(0, 0, 1);
    if (parts.eye_left_inner) lf.applyQuaternion(parts.eye_left_inner.quaternion).normalize();
    if (parts.eye_right_inner) rf.applyQuaternion(parts.eye_right_inner.quaternion).normalize();
    return {
      left: [lf.x, lf.y, lf.z],
      right: [rf.x, rf.y, rf.z],
    };
  }

  function update(appearanceState, keyLightDir) {
    const status = evaluateMesh();
    const state = appearanceState || {};
    lastAppearanceState = { ...state };
    const blinkL = clamp(exprDict.eyes_closed_l || 0, 0, 1);
    const blinkR = clamp(exprDict.eyes_closed_r || 0, 0, 1);

    skinMatCtrl.update(state, exprDict, keyLightDir);
    bustMatCtrl.update(state.pedestalColor ?? state.bustColor ?? '#1b1f27');
    eyeLeftInnerCtrl.update(state, blinkL, keyLightDir);
    eyeRightInnerCtrl.update(state, blinkR, keyLightDir);
    eyeLeftOuterCtrl.update();
    eyeRightOuterCtrl.update();
    teethMatCtrl.update(exprDict);
    tongueMatCtrl.update();

    lastEyeAppearanceKey = state.skinTone ?? '';
    void lastEyeAppearanceKey;
    return status;
  }

  function getDeformedOrigVertices() {
    return deformedOrig;
  }

  function getDeformedOrigNormals() {
    return deformedNormals;
  }

  function getLandmarksWorld() {
    const out = {};
    if (anchors?.landmarks) {
      for (const [name, idx] of Object.entries(anchors.landmarks)) {
        const i3 = idx * 3;
        out[name] = [deformedOrig[i3], deformedOrig[i3 + 1], deformedOrig[i3 + 2]];
      }
    }
    if (parts.eye_left_inner) {
      const p = parts.eye_left_inner.position;
      out.leftEye = [p.x, p.y, p.z];
    }
    if (parts.eye_right_inner) {
      const p = parts.eye_right_inner.position;
      out.rightEye = [p.x, p.y, p.z];
    }
    return out;
  }

  function getHeadMatrix() {
    return headMat.clone();
  }

  function setPhotoAlbedo(texture, strength = 1.0, canvas = null) {
    if (!texture) {
      clearPhotoAlbedo();
      return;
    }
    const s = clamp(Number(strength) || 0, 0, 1);
    texture.colorSpace = THREE.SRGBColorSpace;
    photoAlbedoState = { texture, canvas: canvas || texture.image || null, strength: s };
    skinMatCtrl.setPhotoAlbedo(texture, s);
  }

  function clearPhotoAlbedo() {
    photoAlbedoState = { texture: null, canvas: null, strength: 0.0 };
    skinMatCtrl.clearPhotoAlbedo();
  }

  function getPhotoAlbedoState() {
    return {
      active: Boolean(photoAlbedoState.texture && photoAlbedoState.strength > 0),
      texture: photoAlbedoState.texture,
      canvas: photoAlbedoState.canvas,
      strength: photoAlbedoState.strength,
    };
  }

  async function exportGLB(extraGroup, appearanceOverride, hairOverride, exportOptions = {}) {
    const includeMorphs = exportOptions?.includeMorphs !== false;
    evaluateMesh();

    const appState = appearanceOverride ? { ...lastAppearanceState, ...appearanceOverride } : lastAppearanceState;
    const hState = hairOverride || {};

    const exportRoot = new THREE.Group();
    exportRoot.name = 'AvatarStudioExport';
    const tempMaterials = [];
    const tempGeometries = [];
    const tempTextures = [];

    // Load source texture pixels for real sRGB CanvasTexture baking
    const [skinMaskImg, beardMaskImg, hairlineMaskImg, eyeIrisImg, hairAtlasImg] = await Promise.all([
      loadImageIfNeeded(textures?.skinMasks || textures?.skin_masks, './assets/textures/skin_masks.png'),
      loadImageIfNeeded(textures?.beardMasks || textures?.beard_masks, './assets/textures/beard_masks.png'),
      loadImageIfNeeded(textures?.hairlineMask || textures?.hairline_mask, './assets/textures/hairline_mask.png'),
      loadImageIfNeeded(textures?.eyeIris || textures?.eye_iris, './assets/textures/eye_iris.png'),
      loadImageIfNeeded(textures?.hairAtlas || textures?.hair_strand_atlas, './assets/textures/hair_strand_atlas.png'),
    ]);

    // Determine active colors/styles (prefer explicit hairOverride, else read live materials in extraGroup)
    let activeHairStyle = hState.style || '';
    let activeBeardStyle = hState.beardStyle || '';
    let activeHairColor = hState.color ? new THREE.Color(hState.color) : null;
    let activeHairGray = clamp(hState.gray ?? 0, 0, 1);
    let activeBrowColor = hState.browColor ? new THREE.Color(hState.browColor) : null;
    let activeBeardColor = hState.beardColor ? new THREE.Color(hState.beardColor) : null;
    if (extraGroup) {
      extraGroup.traverse((o) => {
        if (!o.isMesh || !o.visible || o.userData?.exportSkip) return;
        const u = o.material?.uniforms;
        if (o.name === 'hairCardsCore') {
          if (!activeHairColor && u?.uColor?.value) activeHairColor = u.uColor.value.clone();
          if (hState.gray === undefined && u?.uGray?.value !== undefined) activeHairGray = clamp(u.uGray.value, 0, 1);
        } else if (o.name === 'eyebrows' && !activeBrowColor && u?.uColor?.value) {
          activeBrowColor = u.uColor.value.clone();
        } else if (o.name === 'beardCardsCore' && !activeBeardColor && u?.uColor?.value) {
          activeBeardColor = u.uColor.value.clone();
          if (!activeBeardStyle) activeBeardStyle = 'fullBeard';
        }
      });
    }
    if (!activeHairColor) activeHairColor = new THREE.Color(appState.hairColor || '#281d18');
    if (!activeBrowColor) activeBrowColor = new THREE.Color(appState.browColor || appState.hairColor || '#34251d');
    if (!activeBeardColor) activeBeardColor = new THREE.Color(appState.stubbleColor || activeHairColor);

    const hasStubble = (appState.stubble ?? 0) > 0.02 || activeBeardStyle === 'stubble' || Boolean(activeBeardStyle && activeBeardStyle !== 'none');

    // 1. Bake real 1024x1024 sRGB skin CanvasTexture
    const bakeSkinTexture = () => {
      const W = 1024;
      const H = 1024;
      const canvas = document.createElement('canvas');
      canvas.width = W;
      canvas.height = H;
      const ctx = canvas.getContext('2d');
      const outImg = ctx.createImageData(W, H);
      const out = outImg.data;

      const sPx = readImagePixels(skinMaskImg, W, H);
      const bPx = readImagePixels(beardMaskImg, W, H);
      const hPx = readImagePixels(hairlineMaskImg, W, H);
      const photoActive = Boolean(photoAlbedoState.texture && photoAlbedoState.strength > 0.001);
      const photoSrc = photoActive ? (photoAlbedoState.canvas || photoAlbedoState.texture.image) : null;
      const pPx = photoSrc ? readImagePixels(photoSrc, W, H) : null;
      const photoStrength = photoActive ? clamp(photoAlbedoState.strength, 0, 1) : 0;

      // Rasterize rest-space position (x,y,z) + mouthSock mask onto the 1024x1024 UV canvas
      // so exported skin texture accurately composites redness, under-eye shadow, moles,
      // blemishes, age spots, birthmarks, custom marks, and photo albedo masking.
      const restPosUv = new Float32Array(W * H * 3);
      const restValidUv = new Uint8Array(W * H);
      let mouthSockUv = pPx ? new Float32Array(W * H) : null;
      if (partMeta.skin?.geom?.attributes?.aRestPos && partMeta.skin?.geom?.attributes?.uv) {
        const sGeom = partMeta.skin.geom;
        const uvArr = sGeom.attributes.uv.array;
        const rpArr = sGeom.attributes.aRestPos.array;
        const msArr = sGeom.attributes.mouthSock?.array || null;
        const idxArr = sGeom.index.array;
        for (let t = 0; t < idxArr.length; t += 3) {
          const ia = idxArr[t], ib = idxArr[t + 1], ic = idxArr[t + 2];
          const ax = uvArr[ia * 2] * (W - 1), ay = (1 - uvArr[ia * 2 + 1]) * (H - 1);
          const bx = uvArr[ib * 2] * (W - 1), by = (1 - uvArr[ib * 2 + 1]) * (H - 1);
          const cx = uvArr[ic * 2] * (W - 1), cy = (1 - uvArr[ic * 2 + 1]) * (H - 1);
          const denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
          if (Math.abs(denom) < 1e-6) continue;
          const invD = 1 / denom;
          const minX = Math.max(0, Math.floor(Math.min(ax, bx, cx)));
          const maxX = Math.min(W - 1, Math.ceil(Math.max(ax, bx, cx)));
          const minY = Math.max(0, Math.floor(Math.min(ay, by, cy)));
          const maxY = Math.min(H - 1, Math.ceil(Math.max(ay, by, cy)));
          const rxa = rpArr[ia * 3], rya = rpArr[ia * 3 + 1], rza = rpArr[ia * 3 + 2];
          const rxb = rpArr[ib * 3], ryb = rpArr[ib * 3 + 1], rzb = rpArr[ib * 3 + 2];
          const rxc = rpArr[ic * 3], ryc = rpArr[ic * 3 + 1], rzc = rpArr[ic * 3 + 2];
          for (let y = minY; y <= maxY; y++) {
            const py = y + 0.5;
            for (let x = minX; x <= maxX; x++) {
              const px = x + 0.5;
              const w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * invD;
              const w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * invD;
              const w2 = 1 - w0 - w1;
              if (w0 < -0.002 || w1 < -0.002 || w2 < -0.002) continue;
              const idx = y * W + x;
              restValidUv[idx] = 1;
              restPosUv[idx * 3] = w0 * rxa + w1 * rxb + w2 * rxc;
              restPosUv[idx * 3 + 1] = w0 * rya + w1 * ryb + w2 * ryc;
              restPosUv[idx * 3 + 2] = w0 * rza + w1 * rzb + w2 * rzc;
              if (mouthSockUv && msArr) {
                mouthSockUv[idx] = Math.max(mouthSockUv[idx], w0 * msArr[ia] + w1 * msArr[ib] + w2 * msArr[ic]);
              }
            }
          }
        }
      }

      const skinTone = clamp(appState.skinTone ?? skinMatCtrl.material?.userData?.skinTone ?? 0.36, 0, 1);
      const undertone = appState.skinUndertone ?? appState.undertone ?? 'neutral';
      const baseCol = sampleSkinToneExport(skinTone, undertone);
      const sss = clamp(appState.sss ?? appState.sssStrength ?? 0.62, 0, 1);
      const skinVar = clamp(appState.skinVariation ?? skinMatCtrl.uniforms?.uSkinVariation?.value ?? 0.45, 0, 1);
      const skinRedness = clamp(appState.skinRedness ?? skinMatCtrl.uniforms?.uSkinRedness?.value ?? 0.22, 0, 1);
      const underEyeShadow = clamp(appState.underEyeShadow ?? skinMatCtrl.uniforms?.uUnderEyeShadow?.value ?? 0.20, 0, 1);
      const frecklesAmt = clamp(appState.freckles ?? skinMatCtrl.uniforms?.uFreckles?.value ?? 0.14, 0, 1);
      const molesAmt = clamp(appState.moles ?? skinMatCtrl.uniforms?.uMoles?.value ?? 0.22, 0, 1);
      const blemishesAmt = clamp(appState.blemishes ?? skinMatCtrl.uniforms?.uBlemishes?.value ?? 0.12, 0, 1);
      const ageSpotsAmt = clamp(appState.ageSpots ?? skinMatCtrl.uniforms?.uAgeSpots?.value ?? 0.0, 0, 1);
      const skinSeed = Number.isFinite(Number(appState.skinSeed))
        ? Number(appState.skinSeed)
        : (skinMatCtrl.uniforms?.uSkinSeed?.value ?? 1.0);
      const seedOffX = skinSeed * 1.73;
      const seedOffY = skinSeed * 2.91;
      const birthmarkType = typeof appState.birthmark === 'number'
        ? clamp(Math.round(appState.birthmark), 0, 4)
        : (appState.birthmark !== undefined
          ? (BIRTHMARK_TYPES_EXPORT[appState.birthmark] ?? 0)
          : (skinMatCtrl.uniforms?.uBirthmarkType?.value ?? 0));
      const birthmarkStrength = clamp(
        appState.birthmarkStrength ?? skinMatCtrl.uniforms?.uBirthmarkStrength?.value ?? 0.0,
        0,
        1
      );

      // Precompute procedural moles list (exact match to skinShader.js evalProceduralMoles!)
      const procMoles = [];
      if (molesAmt > 0.005) {
        for (let mi = 0; mi < 7; mi++) {
          const h1 = hash21JS(skinSeed * 3.17 + mi * 13.7, skinSeed * 1.91 + 7.3);
          const h2 = hash21JS(skinSeed * 7.43 + mi * 29.1, skinSeed * 4.29 + 19.7);
          const h3 = hash21JS(skinSeed * 11.1 + mi * 41.3, skinSeed * 2.57 + 31.1);
          const h4 = hash21JS(skinSeed * 5.83 + mi * 53.9, skinSeed * 8.13 + 3.1);
          if (h4 < 1.0 - clamp(molesAmt * 0.92 + 0.06, 0, 1)) continue;
          const side = h1 > 0.48 ? 1 : -1;
          const f1 = (h1 * 2.37) % 1;
          let mx = side * (0.014 + (0.060 - 0.014) * f1);
          let my = 0.195 + (0.348 - 0.195) * h2;
          if (my > 0.290 && my < 0.314 && Math.abs(mx) > 0.016 && Math.abs(mx) < 0.048) my -= 0.028;
          if (my > 0.220 && my < 0.244 && Math.abs(mx) < 0.027) mx += side * 0.016;
          const mz = 0.130 - (mx * mx) * 7.5 - Math.pow((my - 0.275) * 2.2, 2) * 0.018;
          const rad = 0.00085 + (0.00235 - 0.00085) * (h3 * h3);
          const str = 0.68 + (0.96 - 0.68) * ((h3 * 4.7) % 1);
          procMoles.push({ x: mx, y: my, z: mz, rad, str });
        }
      }
      const moleColR = 0.13 + (0.035 - 0.13) * skinTone;
      const moleColG = 0.068 + (0.018 - 0.068) * skinTone;
      const moleColB = 0.038 + (0.012 - 0.038) * skinTone;

      // Birthmark placement (exact match to skinShader.js!)
      const bmSide = hash21JS(skinSeed * 4.3, 19.7) > 0.5 ? 1 : -1;
      let bmCx = bmSide * 0.038, bmCy = 0.266, bmCz = 0.106;
      let bmSx = 0.022, bmSy = 0.018, bmSz = 0.030;
      let bmColR = 0.46 + (0.19 - 0.46) * skinTone;
      let bmColG = 0.30 + (0.11 - 0.30) * skinTone;
      let bmColB = 0.18 + (0.06 - 0.18) * skinTone;
      if (birthmarkType === 2) {
        bmCx = bmSide * 0.044; bmCy = 0.282; bmCz = 0.102;
        bmSx = 0.028; bmSy = 0.034; bmSz = 0.036;
        bmColR = 0.50 + (0.24 - 0.50) * skinTone;
        bmColG = 0.15 + (0.06 - 0.15) * skinTone;
        bmColB = 0.20 + (0.09 - 0.20) * skinTone;
      } else if (birthmarkType === 3) {
        bmCx = bmSide * 0.042; bmCy = 0.262; bmCz = 0.108;
        bmSx = 0.020; bmSy = 0.016; bmSz = 0.028;
        bmColR = 0.38 + (0.15 - 0.38) * skinTone;
        bmColG = 0.22 + (0.08 - 0.22) * skinTone;
        bmColB = 0.12 + (0.045 - 0.12) * skinTone;
      } else if (birthmarkType === 4) {
        bmCx = bmSide * 0.022; bmCy = 0.340; bmCz = 0.118;
        bmSx = 0.018; bmSy = 0.014; bmSz = 0.026;
        bmColR = 0.42 + (0.16 - 0.42) * skinTone;
        bmColG = 0.24 + (0.09 - 0.24) * skinTone;
        bmColB = 0.14 + (0.05 - 0.14) * skinTone;
      }

      // Custom skin marks (either from appearance override or live shader uniforms)
      const customMarks = [];
      const uMarkCount = skinMatCtrl.uniforms?.uSkinMarkCount?.value ?? 0;
      const uMarkPos = skinMatCtrl.uniforms?.uSkinMarkPos?.value || [];
      const uMarkCol = skinMatCtrl.uniforms?.uSkinMarkCol?.value || [];
      if (Array.isArray(appState.skinMarks)) {
        for (const m of appState.skinMarks.slice(0, 8)) {
          if (!m) continue;
          const p = Array.isArray(m.pos) ? m.pos : (Array.isArray(m.position) ? m.position : [m.x ?? 0, m.y ?? 0, m.z ?? 0]);
          const mc = new THREE.Color(m.color || '#2b1810');
          customMarks.push({
            x: Number(p[0]) || 0,
            y: Number(p[1]) || 0,
            z: Number(p[2]) || 0,
            rad: clamp(Number(m.radius ?? m.size ?? 0.0018) || 0.0018, 0.0004, 0.08),
            r: mc.r, g: mc.g, b: mc.b,
            a: clamp(Number(m.opacity ?? 0.85), 0, 1),
          });
        }
      } else {
        for (let mi = 0; mi < uMarkCount; mi++) {
          const mp = uMarkPos[mi];
          const mc = uMarkCol[mi];
          if (!mp || !mc || mc.w <= 0.002) continue;
          customMarks.push({ x: mp.x, y: mp.y, z: mp.z, rad: mp.w, r: mc.x, g: mc.y, b: mc.z, a: mc.w });
        }
      }

      const lipCol = new THREE.Color(appState.lipColor || '#b56468');
      const lipOp = clamp(appState.lipOpacity ?? appState.lipStrength ?? 0.42, 0, 1);
      const { uBrowLine, uBrowFill, uBrowHalf, uBrowShape } = skinMatCtrl.uniforms;
      const [browLine, browFill, browHalf, bs] = [uBrowLine.value, uBrowFill.value, uBrowHalf.value, uBrowShape.value];
      const browLift = (u) => 0.001 * (u < 0.5 ? bs.x + (bs.y - bs.x) * u * 2 : bs.y + (bs.z - bs.y) * (u * 2 - 1));
      const browTintAmt = clamp(appState.browTint ?? 0.55, 0, 1);
      const stubbleAmt = hasStubble ? clamp(appState.stubble ?? 0.48, 0.25, 1.0) : 0.0;
      const hairShadeCol = activeHairColor.clone().lerp(new THREE.Color('#84888e'), activeHairGray * 0.72);
      const vascTintR = 0.86 + (0.55 - 0.86) * skinTone;
      const vascTintG = 0.28 + (0.18 - 0.28) * skinTone;
      const vascTintB = 0.24 + (0.14 - 0.24) * skinTone;

      const isCardBeard = activeBeardStyle === 'shortBoxed' || activeBeardStyle === 'fullBeard' || activeBeardStyle === 'goatee' || activeBeardStyle === 'mustache';
      const beardWFull = activeBeardStyle === 'mustache' || activeBeardStyle === 'goatee' ? 0.0 : 1.0;
      const beardWMust = activeBeardStyle === 'mustache' ? 1.0 : 0.0;
      const beardWGoatee = activeBeardStyle === 'goatee' ? 1.0 : 0.0;

      const count = W * H;
      for (let i = 0; i < count; i++) {
        const p = i * 4;
        const sR = sPx ? sPx[p] / 255 : 0;      // lip mask
        const sG = sPx ? sPx[p + 1] / 255 : 0;  // brow/lash mask
        const sB = sPx ? sPx[p + 2] / 255 : 0.28; // vascularity
        const sA = sPx ? sPx[p + 3] / 255 : 1;  // baked AO
        // Opaque beard_masks.png (A=255): R=full, G=mustache, B=goatee
        const beardR = bPx ? bPx[p] / 255 : 0;
        const beardG = bPx ? bPx[p + 1] / 255 : 0;
        const beardB = bPx ? bPx[p + 2] / 255 : 0;
        const beardZone = Math.min(1, beardR * beardWFull + beardG * beardWMust + beardB * beardWGoatee);
        // Opaque hairline_mask.png (A=255): R=scalp root shadow, B=nostril interior cavity
        const hlR = hPx ? hPx[p] / 255 : 0;
        const nostrilB = hPx ? hPx[p + 2] / 255 : 0;

        let r = baseCol.r;
        let g = baseCol.g;
        let b = baseCol.b;

        const hasRest = restValidUv[i] === 1;
        const rx = hasRest ? restPosUv[i * 3] : 0;
        const ry = hasRest ? restPosUv[i * 3 + 1] : 0.27;
        const rz = hasRest ? restPosUv[i * 3 + 2] : 0.0;
        const arx = Math.abs(rx);
        const uvx = (i % W) / (W - 1);
        const uvy = 1 - ((i / W) | 0) / (H - 1);
        const headGate = hasRest ? smoothstep(0.198, 0.228, ry) : 1.0;

        // Multi-scale mottling & zoning (matches skinShader.js!)
        if (hasRest && skinVar > 0.005) {
          const fhZ = smoothstep(0.315, 0.355, ry) * smoothstep(0.03, 0.10, rz);
          const jawZ = smoothstep(0.245, 0.195, ry) * smoothstep(0.01, 0.08, rz);
          const m1 = fbm2JS(uvx * 7.5 + seedOffX * 0.37, uvy * 7.5 + seedOffY * 0.37) - 0.5;
          const m2 = fbm2JS(uvx * 15.0 + seedOffX, uvy * 15.0 + seedOffY) - 0.5;
          const mul = 1.0 + (m1 * 0.085 + m2 * 0.095) * (0.25 + 0.95 * skinVar);
          r *= (1 + (1.042 - 1) * fhZ * skinVar * 0.62) * (1 + (0.948 - 1) * jawZ * skinVar * 0.52) * mul;
          g *= (1 + (1.016 - 1) * fhZ * skinVar * 0.62) * (1 + (0.986 - 1) * jawZ * skinVar * 0.52) * mul;
          b *= (1 + (0.935 - 1) * fhZ * skinVar * 0.62) * (1 + (1.032 - 1) * jawZ * skinVar * 0.52) * mul;
        }

        // Vascularity warmth (cheeks/nose/ears)
        const vascAmt = clamp((sB - 0.24) * (0.28 + 0.30 * sss), 0, 0.36) * (1 - sR * 0.7) * headGate;
        if (vascAmt > 0.001) {
          const mr = r * 1.19 + vascTintR * 0.045;
          const mg = g * 0.83 + vascTintG * 0.045;
          const mb = b * 0.78 + vascTintB * 0.045;
          r += (mr - r) * vascAmt;
          g += (mg - g) * vascAmt;
          b += (mb - b) * vascAmt;
        }

        if (hasRest) {
          // Erythema / skinRedness
          if (skinRedness > 0.005) {
            const earZ = smoothstep(0.068, 0.088, arx) * smoothstep(0.245, 0.268, ry) * smoothstep(0.308, 0.288, ry);
            const nwL = Math.hypot((rx - 0.014) / 0.013, (ry - 0.263) / 0.012);
            const nwR = Math.hypot((rx + 0.014) / 0.013, (ry - 0.263) / 0.012);
            const nwMin = Math.min(nwL, nwR);
            const noseRed = Math.exp(-nwMin * nwMin * 1.35) * smoothstep(0.110, 0.132, rz);
            const ckL = Math.hypot((rx - 0.039) / 0.028, (ry - 0.273) / 0.022);
            const ckR = Math.hypot((rx + 0.039) / 0.028, (ry - 0.273) / 0.022);
            const ckMin = Math.min(ckL, ckR);
            const ckRed = Math.exp(-ckMin * ckMin * 1.3) * smoothstep(0.072, 0.106, rz);
            const redAmt = clamp((ckRed * 0.68 + noseRed * 0.78 + earZ * 0.52) * skinRedness, 0, 0.72) * headGate * (1 - sR);
            if (redAmt > 0.002) {
              const eR = 0.76 + (0.36 - 0.76) * skinTone;
              const eG = 0.24 + (0.11 - 0.24) * skinTone;
              const eB = 0.20 + (0.08 - 0.20) * skinTone;
              const mixR = r * 1.14 * 0.58 + eR * 0.42;
              const mixG = g * 0.78 * 0.58 + eG * 0.42;
              const mixB = b * 0.75 * 0.58 + eB * 0.42;
              const w = redAmt * 0.46;
              r += (mixR - r) * w;
              g += (mixG - g) * w;
              b += (mixB - b) * w;
            }
          }

          // Infraorbital under-eye shadow
          if (underEyeShadow > 0.005) {
            const ueDx = arx - 0.03085;
            const ueDy = ry - 0.2925;
            const ueMask = Math.exp(-((ueDx / 0.0155) ** 2) - ((ueDy / 0.0068) ** 2))
              * smoothstep(0.2985, 0.2940, ry) * smoothstep(0.086, 0.108, rz);
            if (ueMask > 0.004) {
              const ueR = 0.42 + (0.14 - 0.42) * skinTone;
              const ueG = 0.34 + (0.10 - 0.34) * skinTone;
              const ueB = 0.42 + (0.13 - 0.42) * skinTone;
              const w = ueMask * underEyeShadow * 0.52;
              r += (r * 0.756 + ueR * 0.08 - r) * w;
              g += (g * 0.711 + ueG * 0.08 - g) * w;
              b += (b * 0.792 + ueB * 0.08 - b) * w;
            }
          }

          // Freckles
          if (frecklesAmt > 0.005) {
            const fReg = smoothstep(0.255, 0.278, ry) * smoothstep(0.312, 0.285, ry)
              * smoothstep(0.075, 0.025, arx) * smoothstep(0.078, 0.118, rz) * (1 - sR);
            if (fReg > 0.01) {
              const fn1 = smoothstep(0.68, 0.86, valueNoise2JS(uvx * 115 + seedOffX * 3.1, uvy * 115 + seedOffY * 3.1));
              const fn2 = smoothstep(0.72, 0.90, valueNoise2JS(uvx * 210 + seedOffX * 5.7 + 11.7, uvy * 210 + seedOffY * 5.7 + 11.7));
              const fm = clamp((fn1 * 0.75 + fn2 * 0.65) * fReg * frecklesAmt, 0, 0.85) * 0.62;
              if (fm > 0.003) {
                r += ((0.29 + (0.08 - 0.29) * skinTone) - r) * fm;
                g += ((0.13 + (0.03 - 0.13) * skinTone) - g) * fm;
                b += ((0.06 + (0.015 - 0.06) * skinTone) - b) * fm;
              }
            }
          }

          // Blemishes
          if (blemishesAmt > 0.005) {
            const bReg = smoothstep(0.205, 0.232, ry) * smoothstep(0.352, 0.328, ry)
              * smoothstep(0.068, 0.030, arx) * smoothstep(0.075, 0.110, rz) * (1 - sR);
            if (bReg > 0.01) {
              const bn1 = smoothstep(0.84, 0.95, valueNoise2JS(uvx * 68 + seedOffX * 4.7 + 23.1, uvy * 68 + seedOffY * 4.7 + 23.1));
              const bn2 = smoothstep(0.86, 0.96, valueNoise2JS(uvx * 140 + seedOffX * 6.3 + 5.9, uvy * 140 + seedOffY * 6.3 + 5.9));
              const bm = clamp((bn1 * 0.75 + bn2 * 0.55) * bReg * blemishesAmt, 0, 0.78) * 0.42;
              if (bm > 0.003) {
                r += ((0.62 + (0.24 - 0.62) * skinTone) - r) * bm;
                g += ((0.26 + (0.10 - 0.26) * skinTone) - g) * bm;
                b += ((0.22 + (0.07 - 0.22) * skinTone) - b) * bm;
              }
            }
          }

          // Age spots
          if (ageSpotsAmt > 0.005) {
            const aReg = clamp(
              smoothstep(0.312, 0.335, ry) * smoothstep(0.370, 0.348, ry)
              + smoothstep(0.245, 0.268, ry) * smoothstep(0.305, 0.285, ry) * smoothstep(0.025, 0.052, arx),
              0,
              1
            ) * smoothstep(0.045, 0.095, rz) * (1 - sR);
            if (aReg > 0.01) {
              const ap = fbm2JS(uvx * 26 + seedOffX * 2.1 + 17.4, uvy * 26 + seedOffY * 2.1 + 17.4);
              const af = valueNoise2JS(uvx * 58 + seedOffX * 3.9 + 41.2, uvy * 58 + seedOffY * 3.9 + 41.2);
              const am = clamp(smoothstep(0.66, 0.84, ap * 0.6 + af * 0.55) * aReg * ageSpotsAmt, 0, 0.82) * 0.56;
              if (am > 0.003) {
                r += ((0.34 + (0.10 - 0.34) * skinTone) - r) * am;
                g += ((0.20 + (0.055 - 0.20) * skinTone) - g) * am;
                b += ((0.11 + (0.03 - 0.11) * skinTone) - b) * am;
              }
            }
          }

          // Birthmark patch
          if (birthmarkType > 0 && birthmarkStrength > 0.005) {
            const brx = (rx - bmCx) / bmSx;
            const bry = (ry - bmCy) / bmSy;
            const brz = (rz - bmCz) / bmSz;
            const bmD0 = Math.hypot(brx, bry, brz);
            if (bmD0 < 1.55) {
              const bmWarp = (fbm2JS(uvx * 18 + seedOffX * 1.6 + 8.3, uvy * 18 + seedOffY * 1.6 + 8.3) - 0.5) * 0.72
                + (valueNoise2JS(uvx * 44 + seedOffX * 2.4, uvy * 44 + seedOffY * 2.4) - 0.5) * 0.24;
              const bmM = clamp((1 - smoothstep(0.42, 1.02, bmD0 + bmWarp)) * (1 - sR * 0.85) * birthmarkStrength * 0.78, 0, 0.82);
              if (bmM > 0.003) {
                r += (bmColR - r) * bmM;
                g += (bmColG - g) * bmM;
                b += (bmColB - b) * bmM;
              }
            }
          }

          // Procedural moles
          if (procMoles.length > 0 && rz > 0.055) {
            const fg = smoothstep(0.055, 0.088, rz) * (1 - sR * 0.65);
            for (let mi = 0; mi < procMoles.length; mi++) {
              const m = procMoles[mi];
              const d = Math.hypot(rx - m.x, ry - m.y, (rz - m.z) * 0.38);
              if (d < m.rad * 1.2) {
                const mm = clamp((1 - smoothstep(m.rad * 0.42, m.rad * 1.18, d)) * m.str * fg, 0, 0.92);
                r += (moleColR - r) * mm;
                g += (moleColG - g) * mm;
                b += (moleColB - b) * mm;
              }
            }
          }

          // Custom user/MCP skin marks
          if (customMarks.length > 0) {
            for (let mi = 0; mi < customMarks.length; mi++) {
              const m = customMarks[mi];
              const d = Math.hypot(rx - m.x, ry - m.y, rz - m.z);
              if (d < m.rad * 1.6) {
                const soft = m.rad > 0.006 ? (fbm2JS(uvx * 26 + mi * 7.1, uvy * 26 + mi * 7.1) - 0.5) * m.rad * 0.45 : 0;
                const mm = clamp((1 - smoothstep(m.rad * 0.45, m.rad * 1.15, d + soft)) * m.a, 0, 0.96);
                r += (m.r - r) * mm;
                g += (m.g - g) * mm;
                b += (m.b - b) * mm;
              }
            }
          }
        }

        // Brow/lash root pigment
        const bAmt = sG * browTintAmt * 0.72;
        if (bAmt > 0.001) {
          r += (activeBrowColor.r * 0.82 - r) * bAmt;
          g += (activeBrowColor.g * 0.82 - g) * bAmt;
          b += (activeBrowColor.b * 0.82 - b) * bAmt;
        }

        // Beard / stubble under-shadow (targeted by activeBeardStyle)
        const stM = beardZone * (1 - sR) * (isCardBeard ? Math.max(stubbleAmt, 0.56) : stubbleAmt);
        if (stM > 0.005) {
          const px = i % W;
          const py = (i / W) | 0;
          const grain = (((px * 374761393 + py * 668265263) ^ (px * 1274126177)) >>> 0) / 4294967296;
          const shadowW = clamp(stM * (0.44 + (grain > 0.58 ? 0.24 : 0)), 0, 0.78);
          r += (activeBeardColor.r * 0.68 - r) * shadowW;
          g += (activeBeardColor.g * 0.68 - g) * shadowW;
          b += (activeBeardColor.b * 0.68 - b) * shadowW;
        }

        // Hair roots on the scalp, as the skin shader draws them under the hair
        let scalpUnderBake = 0;
        if (activeHairStyle !== 'bald' && hlR > 0.01) {
          scalpUnderBake = smoothstep(0.05, 0.95, hlR);
          const rootW = scalpUnderBake * (appState.hairlineTint ?? 0.85);
          r += (THREE.MathUtils.lerp(baseCol.r * 0.55, hairShadeCol.r * 0.45, 0.72) - r) * rootW;
          g += (THREE.MathUtils.lerp(baseCol.g * 0.55, hairShadeCol.g * 0.45, 0.72) - g) * rootW;
          b += (THREE.MathUtils.lerp(baseCol.b * 0.55, hairShadeCol.b * 0.45, 0.72) - b) * rootW;
        }

        // Lip vermilion blended with lipColor / lipOpacity
        if (sR > 0.005) {
          const natR = baseCol.r * 1.06 + 0.08 * (1 - skinTone * 0.65);
          const natG = baseCol.g * 0.66 + 0.012 * (1 - skinTone * 0.65);
          const natB = baseCol.b * 0.64 + 0.018 * (1 - skinTone * 0.65);
          const tr = natR + (lipCol.r - natR) * lipOp;
          const tg = natG + (lipCol.g - natG) * lipOp;
          const tb = natB + (lipCol.b - natB) * lipOp;
          r += (tr - r) * sR;
          g += (tg - g) * sR;
          b += (tb - b) * sR;
        }

        // Composite projected photo albedo in linear RGB (masked out of mouthSock, scalpUnder, nostrils)
        const nosDark = 1 - 0.92 * clamp((nostrilB - 0.06) / 0.49, 0, 1);
        if (pPx && photoStrength > 0.001) {
          const pAlpha = pPx[p + 3] / 255;
          if (pAlpha > 0.002) {
            const msVal = mouthSockUv ? smoothstep(0.12, 0.78, mouthSockUv[i]) : 0;
            const nosMask = smoothstep(0.06, 0.55, nostrilB);
            const blend = clamp(pAlpha * photoStrength * (1 - msVal) * (1 - scalpUnderBake) * (1 - nosMask), 0, 1);
            if (blend > 0.001) {
              const pr = srgbByteToLinear(pPx[p]);
              const pg = srgbByteToLinear(pPx[p + 1]);
              const pb = srgbByteToLinear(pPx[p + 2]);
              r += (pr - r) * blend;
              g += (pg - g) * blend;
              b += (pb - b) * blend;
            }
          }
        }

        // Short hairs between the strands, as step 10b in skinShader.js
        if (browFill > 0.01 && restValidUv[i] && restPosUv[i * 3 + 2] > 0.05) {
          const [bx, by] = [Math.abs(restPosUv[i * 3]), restPosUv[i * 3 + 1]];
          if (by > 0.29 && by < 0.35 && bx < 0.075) {
            let best = 1;
            let along = 0;
            for (let k = 0; k < 7; k++) {
              const [ax, ay] = [browLine[k].x, browLine[k].y + browLift(k / 7)];
              const [sx, sy] = [browLine[k + 1].x - ax, browLine[k + 1].y + browLift((k + 1) / 7) - ay];
              const t = clamp(((bx - ax) * sx + (by - ay) * sy) / Math.max(sx * sx + sy * sy, 1e-9), 0, 1);
              const d = Math.hypot(bx - ax - sx * t, by - ay - sy * t);
              if (d < best) { best = d; along = (k + t) / 7; }
            }
            const k = Math.min(6, Math.floor(along * 7));
            const half = browHalf * (browLine[k].z + (browLine[k + 1].z - browLine[k].z) * (along * 7 - k));
            const band = (1 - smoothstep(0.55, 1.18, best / half)) * smoothstep(-0.02, 0.1, along) * (1 - smoothstep(0.93, 1, along)) * browFill;
            r += (activeBrowColor.r * 0.68 - r) * band;
            g += (activeBrowColor.g * 0.68 - g) * band;
            b += (activeBrowColor.b * 0.68 - b) * band;
          }
        }


        // Baked AO + deep nostril interior cavity darkness (opaque hairline_mask.b)
        const ao = 0.28 + 0.72 * sA;
        const aoMix = 1 + (ao - 1) * 0.78;
        out[p] = linearToSRGBByte(r * aoMix * nosDark);
        out[p + 1] = linearToSRGBByte(g * aoMix * nosDark);
        out[p + 2] = linearToSRGBByte(b * aoMix * nosDark);
        out[p + 3] = 255;
      }

      ctx.putImageData(outImg, 0, 0);
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.flipY = true;
      tex.needsUpdate = true;
      tempTextures.push(tex);
      return tex;
    };

    // 2. Bake real 512x512 sRGB eyeball CanvasTexture (iris + jet-black pupil + ivory sclera)
    const bakeEyeTexture = () => {
      const S = 512;
      const canvas = document.createElement('canvas');
      canvas.width = S;
      canvas.height = S;
      const ctx = canvas.getContext('2d');
      const outImg = ctx.createImageData(S, S);
      const out = outImg.data;
      const iPx = readImagePixels(eyeIrisImg, S, S);

      const eyeCol = new THREE.Color(appState.eyeColor || '#4f7386');
      const eyeCenter = new THREE.Color(appState.eyeCenterColor || appState.eyeColor || '#4f7386');
      const pupilSize = clamp(appState.pupilSize ?? 0.44, 0.05, 0.95);
      const limbalRing = clamp(appState.limbalRing ?? 0.55, 0, 1);
      const pupilRad = 0.22 + (0.52 - 0.22) * pupilSize;
      const IRIS_SIN = 0.405;

      for (let py = 0; py < S; py++) {
        // flipY = true => py=0 is v=1 (+Y top), py=S-1 is v=0 (-Y bottom)
        const dy = (1 - py / (S - 1) - 0.5) * 2.0;
        for (let px = 0; px < S; px++) {
          const dx = (px / (S - 1) - 0.5) * 2.0;
          const idx = (py * S + px) * 4;
          const rr = Math.hypot(dx, dy);
          const dz = Math.sqrt(Math.max(0.0, 1.0 - Math.min(1.0, rr * rr)));

          // Ivory sclera with subtle vascular outer edge
          let sr = 0.84, sg = 0.80, sb = 0.76;
          const corner = smoothstep(0.45, 0.95, rr);
          sr += (0.72 - sr) * corner * 0.45;
          sg += (0.54 - sg) * corner * 0.45;
          sb += (0.52 - sb) * corner * 0.45;
          const white = clamp(appState.scleraBrightness ?? 0.9, 0.3, 1.2) / 0.9;
          sr *= white;
          sg *= white;
          sb *= white;

          const ir = rr / IRIS_SIN;
          const irisMask = smoothstep(-0.05, 0.12, dz) * (1 - smoothstep(0.95, 1.06, ir));
          let r = sr, g = sg, b = sb;

          if (irisMask > 0.001) {
            const iu = clamp(Math.floor((0.5 + (dx / IRIS_SIN) * 0.5) * (S - 1)), 0, S - 1);
            const iv = clamp(Math.floor((0.5 - (dy / IRIS_SIN) * 0.5) * (S - 1)), 0, S - 1);
            const ip = (iv * S + iu) * 4;
            const stroma = iPx ? iPx[ip] / 255 : 0.6;
            const collarette = iPx ? iPx[ip + 1] / 255 : 0.1;
            const limbalTex = iPx ? iPx[ip + 3] / 255 : 0.7;

            const sf = clamp(stroma * 1.15, 0, 1);
            const rim = smoothstep(0.42, 0.72, ir + (stroma - 0.5) * 0.25);
            const own = eyeCenter.clone().lerp(eyeCol, rim);
            let irR = own.r * (0.38 + (1.42 - 0.38) * sf) + 0.03 * sf;
            let irG = own.g * (0.38 + (1.42 - 0.38) * sf) + 0.035 * sf;
            let irB = own.b * (0.38 + (1.42 - 0.38) * sf) + 0.04 * sf;

            // Warm amber collarette
            const colW = collarette * 0.48;
            irR += (0.42 - irR) * colW;
            irG += (0.24 - irG) * colW;
            irB += (0.08 - irB) * colW;

            // Crisp dark limbal ring
            const limbAmt = clamp((smoothstep(0.76, 0.95, ir) * 0.95 + (1 - limbalTex) * 0.36) * (0.25 + limbalRing * 1.15), 0, 1);
            irR += (eyeCol.r * 0.14 + 0.015 - irR) * limbAmt;
            irG += (eyeCol.g * 0.14 + 0.020 - irG) * limbAmt;
            irB += (eyeCol.b * 0.14 + 0.026 - irB) * limbAmt;

            // Pure jet-black pupil
            const pupilMask = 1 - smoothstep(pupilRad - 0.035, pupilRad + 0.025, ir);
            irR += (0.004 - irR) * pupilMask;
            irG += (0.004 - irG) * pupilMask;
            irB += (0.005 - irB) * pupilMask;

            r += (irR - r) * irisMask;
            g += (irG - g) * irisMask;
            b += (irB - b) * irisMask;
          }

          out[idx] = linearToSRGBByte(r);
          out[idx + 1] = linearToSRGBByte(g);
          out[idx + 2] = linearToSRGBByte(b);
          out[idx + 3] = 255;
        }
      }

      ctx.putImageData(outImg, 0, 0);
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.flipY = true;
      tex.needsUpdate = true;
      tempTextures.push(tex);
      return tex;
    };

    // 3. Bake tinted sRGB+Alpha hair strand atlas CanvasTexture
    const hairAtlasCache = new Map();
    const bakeHairAtlasTexture = (tintCol, grayAmt) => {
      const key = `${tintCol.getHexString()}_${grayAmt.toFixed(2)}`;
      if (hairAtlasCache.has(key)) return hairAtlasCache.get(key);
      if (!hairAtlasImg) return null;
      const W = Math.min(1024, hairAtlasImg.width || 512);
      const H = Math.min(1024, hairAtlasImg.height || 512);
      const src = readImagePixels(hairAtlasImg, W, H);
      const canvas = document.createElement('canvas');
      canvas.width = W;
      canvas.height = H;
      const ctx = canvas.getContext('2d');
      const outImg = ctx.createImageData(W, H);
      const out = outImg.data;
      const silverR = 0.50, silverG = 0.52, silverB = 0.55;
      const n = W * H;
      for (let i = 0; i < n; i++) {
        const p = i * 4;
        const sr = src[p] / 255;
        const sa = src[p + 3];
        const lum = 0.72 + (1.18 - 0.72) * sr;
        let r = tintCol.r * lum;
        let g = tintCol.g * lum;
        let b = tintCol.b * lum;
        if (grayAmt > 0.02) {
          const noise = ((sr * 5.73 + (i % W) * 0.013) % 1 + 1) % 1;
          const gm = smoothstep(1 - grayAmt * 1.15, 1 - grayAmt * 0.35 + 0.08, noise);
          const ga = clamp(gm * grayAmt * 1.15 + grayAmt * grayAmt * 0.55, 0, 0.92);
          r += (silverR * lum - r) * ga;
          g += (silverG * lum - g) * ga;
          b += (silverB * lum - b) * ga;
        }
        out[p] = linearToSRGBByte(r);
        out[p + 1] = linearToSRGBByte(g);
        out[p + 2] = linearToSRGBByte(b);
        out[p + 3] = sa;
      }
      ctx.putImageData(outImg, 0, 0);
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.flipY = true;
      tex.needsUpdate = true;
      tempTextures.push(tex);
      hairAtlasCache.set(key, tex);
      return tex;
    };

    const bakedSkinTex = bakeSkinTexture();
    const bakedEyeTex = bakeEyeTexture();

    // Precompute posed-rest (identity + pose, NO expression) for non-eye parts so attaching
    // morphTargetInfluences never double-applies the active expression!
    const buildDeformedRestBuffer = () => {
      const out = new Float32Array(numOrig * 3);
      const nm = neckMat.elements;
      const hm = headMat.elements;
      for (let i = 0; i < numOrig; i++) {
        const i3 = i * 3;
        const i4 = i * 4;
        const x = canonicalRest[i3];
        const y = canonicalRest[i3 + 1];
        const z = canonicalRest[i3 + 2];
        const wn = skinWeights[i4];
        const wh = skinWeights[i4 + 1];
        const sumNH = wn + wh;
        if (sumNH < 1e-6 || wn <= 1e-5) {
          out[i3] = hm[0] * x + hm[4] * y + hm[8] * z + hm[12];
          out[i3 + 1] = hm[1] * x + hm[5] * y + hm[9] * z + hm[13];
          out[i3 + 2] = hm[2] * x + hm[6] * y + hm[10] * z + hm[14];
        } else if (wh <= 1e-5) {
          out[i3] = nm[0] * x + nm[4] * y + nm[8] * z + nm[12];
          out[i3 + 1] = nm[1] * x + nm[5] * y + nm[9] * z + nm[13];
          out[i3 + 2] = nm[2] * x + nm[6] * y + nm[10] * z + nm[14];
        } else {
          const inv = 1 / sumNH;
          const nW = wn * inv;
          const hW = wh * inv;
          out[i3] = (nm[0] * x + nm[4] * y + nm[8] * z + nm[12]) * nW + (hm[0] * x + hm[4] * y + hm[8] * z + hm[12]) * hW;
          out[i3 + 1] = (nm[1] * x + nm[5] * y + nm[9] * z + nm[13]) * nW + (hm[1] * x + hm[5] * y + hm[9] * z + hm[13]) * hW;
          out[i3 + 2] = (nm[2] * x + nm[6] * y + nm[10] * z + nm[14]) * nW + (hm[2] * x + hm[6] * y + hm[10] * z + hm[14]) * hW;
        }
      }
      return out;
    };
    const deformedRest = buildDeformedRestBuffer();
    const hm = headMat.elements;

    // Clone geometry with ALL 68 relative OpenXR morph targets for skin, teeth, and tongue
    const buildExportGeometryWithMorphs = (partName, srcGeom) => {
      const pm = partMeta[partName];
      const cloneGeom = srcGeom.clone();
      cloneGeom.deleteAttribute('aRestPos');
      tempGeometries.push(cloneGeom);
      if (!pm) return { geom: cloneGeom, dict: null, influences: null };

      const { renderToOrig, numVerts } = pm;
      // Set base position to posed rest (zero expression) so morphTargetInfluences apply cleanly
      const basePosArr = new Float32Array(numVerts * 3);
      for (let i = 0; i < numVerts; i++) {
        const o3 = renderToOrig[i] * 3;
        const i3 = i * 3;
        basePosArr[i3] = deformedRest[o3];
        basePosArr[i3 + 1] = deformedRest[o3 + 1];
        basePosArr[i3 + 2] = deformedRest[o3 + 2];
      }
      cloneGeom.setAttribute('position', new THREE.BufferAttribute(basePosArr, 3));

      // Build CSR orig -> renderVerts reverse lookup for fast sparse morph construction
      const counts = new Uint16Array(numOrig);
      for (let i = 0; i < numVerts; i++) counts[renderToOrig[i]]++;
      const offsets = new Uint32Array(numOrig + 1);
      for (let o = 0; o < numOrig; o++) offsets[o + 1] = offsets[o] + counts[o];
      const cursor = new Uint32Array(offsets);
      const rList = new Uint32Array(numVerts);
      for (let i = 0; i < numVerts; i++) {
        const o = renderToOrig[i];
        rList[cursor[o]++] = i;
      }

      const morphPosAttrs = [];
      const dict = {};
      const influences = [];
      if (!includeMorphs) {
        return { geom: cloneGeom, dict: null, influences: null };
      }
      for (let e = 0; e < numExpr; e++) {
        const info = expressions[e];
        const deltaArr = new Float32Array(numVerts * 3);
        const s = info.scale / 32767;
        const end = info.offset + info.count;
        for (let k = info.offset; k < end; k++) {
          const orig = exprIndices[k];
          const a = offsets[orig];
          const b = offsets[orig + 1];
          if (a === b) continue;
          const d3 = k * 3;
          const lx = exprDeltas[d3] * s;
          const ly = exprDeltas[d3 + 1] * s;
          const lz = exprDeltas[d3 + 2] * s;
          // Rotate delta vector by head orientation (pure 3x3 upper-left)
          const wx = hm[0] * lx + hm[4] * ly + hm[8] * lz;
          const wy = hm[1] * lx + hm[5] * ly + hm[9] * lz;
          const wz = hm[2] * lx + hm[6] * ly + hm[10] * lz;
          if (!Number.isFinite(wx) || !Number.isFinite(wy) || !Number.isFinite(wz)) continue;
          for (let j = a; j < b; j++) {
            const rv3 = rList[j] * 3;
            deltaArr[rv3] = wx;
            deltaArr[rv3 + 1] = wy;
            deltaArr[rv3 + 2] = wz;
          }
        }
        const attr = new THREE.BufferAttribute(deltaArr, 3);
        attr.name = info.name;
        morphPosAttrs.push(attr);
        dict[info.name] = e;
        influences.push(Number.isFinite(exprWeights[e]) ? exprWeights[e] : 0);
      }
      cloneGeom.morphAttributes.position = morphPosAttrs;
      cloneGeom.morphTargetsRelative = true;
      return { geom: cloneGeom, dict, influences };
    };

    const buildEyeExportGeometry = (srcGeom) => {
      const cloneGeom = srcGeom.clone();
      const posArr = cloneGeom.attributes.position.array;
      const numVerts = cloneGeom.attributes.position.count;
      const uvs = new Float32Array(numVerts * 2);
      const R = 0.0145;
      for (let i = 0; i < numVerts; i++) {
        const i3 = i * 3;
        const x = posArr[i3];
        const y = posArr[i3 + 1];
        const z = posArr[i3 + 2];
        if (z >= 0) {
          uvs[i * 2] = clamp(0.5 + x / (2 * R), 0.01, 0.99);
          uvs[i * 2 + 1] = clamp(0.5 + y / (2 * R), 0.01, 0.99);
        } else {
          uvs[i * 2] = 0.02;
          uvs[i * 2 + 1] = 0.02;
        }
      }
      cloneGeom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
      tempGeometries.push(cloneGeom);
      return cloneGeom;
    };

    const buildTeethExportGeometry = (partName, srcGeom) => {
      const res = buildExportGeometryWithMorphs(partName, srcGeom);
      const g = res.geom;
      const tmAttr = g.attributes.toothMask;
      const numVerts = g.attributes.position.count;
      const colors = new Float32Array(numVerts * 3);
      const enamel = new THREE.Color('#e4dcd0');
      const gum = new THREE.Color('#b0565c');
      for (let i = 0; i < numVerts; i++) {
        const tm = tmAttr ? smoothstep(0.25, 0.75, tmAttr.getX(i)) : 1.0;
        colors[i * 3] = gum.r + (enamel.r - gum.r) * tm;
        colors[i * 3 + 1] = gum.g + (enamel.g - gum.g) * tm;
        colors[i * 3 + 2] = gum.b + (enamel.b - gum.b) * tm;
      }
      g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      return res;
    };

    const toStandardMaterial = (mesh, hairAtlas = null) => {
      const n = mesh.name || '';
      const srcMat = mesh.material;
      let mat;
      if (n === 'skin') {
        mat = new THREE.MeshStandardMaterial({
          name: 'Skin',
          map: bakedSkinTex,
          roughness: 0.56,
          metalness: 0.0,
        });
      } else if (n === 'bustCap') {
        const col = appState.collarColor ?? appState.pedestalColor ?? appState.bustColor ?? srcMat?.color ?? '#1b1f27';
        mat = new THREE.MeshStandardMaterial({
          name: 'BustPedestal',
          color: col.isColor ? col.clone() : new THREE.Color(col),
          roughness: 0.80,
          metalness: 0.02,
        });
      } else if (n.endsWith('_outer')) {
        mat = new THREE.MeshStandardMaterial({
          name: n,
          color: new THREE.Color('#ffffff'),
          roughness: 0.04,
          metalness: 0.0,
          transparent: true,
          opacity: 0.10,
        });
      } else if (n.endsWith('_inner')) {
        mat = new THREE.MeshStandardMaterial({
          name: n,
          map: bakedEyeTex,
          roughness: 0.14,
          metalness: 0.0,
        });
      } else if (n.includes('teeth')) {
        mat = new THREE.MeshStandardMaterial({
          name: n,
          vertexColors: true,
          roughness: 0.28,
          metalness: 0.0,
        });
      } else if (n === 'tongue') {
        mat = new THREE.MeshStandardMaterial({
          name: 'Tongue',
          color: new THREE.Color('#ae555a'),
          roughness: 0.36,
          metalness: 0.0,
        });
      } else if (n === 'eyebrows' || n === 'eyelashes') {
        const col = srcMat?.uniforms?.uColor?.value ?? (n === 'eyelashes' ? new THREE.Color('#141110') : activeBrowColor);
        mat = new THREE.MeshStandardMaterial({
          name: n,
          color: col.clone ? col.clone() : new THREE.Color(col),
          roughness: 0.55,
          metalness: 0.0,
          side: THREE.DoubleSide,
        });
      } else if (n.includes('hair') || n.includes('beard')) {
        const isBeard = n.includes('beard');
        const col = srcMat?.uniforms?.uColor?.value ?? (isBeard ? activeBeardColor : activeHairColor);
        const gray = srcMat?.uniforms?.uGray?.value ?? activeHairGray;
        if (hairAtlas) {
          // Grown scalp hair: brightness and coverage from the lock atlas, self-shadow in the vertex colours
          const { data: src, width: w, height: h } = hairAtlas;
          const c = document.createElement('canvas');
          c.width = w; c.height = h;
          const ctx = c.getContext('2d');
          const img = ctx.createImageData(w, h);
          const mixGray = (v, white) => v + (white - v) * Math.pow(gray, 1.5);
          const rgb = [mixGray(col.r, 0.30), mixGray(col.g, 0.305), mixGray(col.b, 0.32)];
          for (let i = 0; i < src.length; i += 4) {
            const lum = 0.85 + 0.85 * (src[i] / 255);
            for (let k = 0; k < 3; k++) img.data[i + k] = linearToSRGBByte(rgb[k] * lum);
            img.data[i + 3] = Math.min(255, src[i + 3] * 1.7); // fine hairs must survive the alpha cut at a distance
          }
          ctx.putImageData(img, 0, 0);
          const map = new THREE.CanvasTexture(c);
          map.colorSpace = THREE.SRGBColorSpace;
          map.flipY = false;
          tempTextures.push(map);
          mat = new THREE.MeshStandardMaterial({
            name: 'Hair', map, vertexColors: true, roughness: 0.5, metalness: 0.0, alphaTest: 0.4,
          });
          tempMaterials.push(mat);
          return mat;
        }
        if (srcMat?.userData?.isSculptedHairCard) {
          const colorTexImg = srcMat?.uniforms?.uColorTex?.value?.image;
          let bakedTex = null;
          if (colorTexImg && (colorTexImg.width > 0 || colorTexImg.naturalWidth > 0)) {
            const w = Math.min(512, colorTexImg.width || colorTexImg.naturalWidth);
            const h = Math.min(512, colorTexImg.height || colorTexImg.naturalHeight);
            const c = document.createElement('canvas');
            c.width = w; c.height = h;
            const ctx = c.getContext('2d');
            ctx.drawImage(colorTexImg, 0, 0, w, h);
            const imgData = ctx.getImageData(0, 0, w, h);
            const d = imgData.data;
            const cr = col.r ?? 0.25, cg = col.g ?? 0.18, cb = col.b ?? 0.14;
            const gAmt = clamp(gray, 0, 1);
            const linToSrgb = (v) => {
              const x = clamp(v, 0, 1);
              return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
            };
            for (let i = 0; i < d.length; i += 4) {
              const lum = d[i] / 255;
              const tr = cr * (1 - gAmt) + 0.50 * gAmt;
              const tg = cg * (1 - gAmt) + 0.51 * gAmt;
              const tb = cb * (1 - gAmt) + 0.53 * gAmt;
              d[i] = Math.round(linToSrgb(tr * lum * 1.18) * 255);
              d[i + 1] = Math.round(linToSrgb(tg * lum * 1.18) * 255);
              d[i + 2] = Math.round(linToSrgb(tb * lum * 1.18) * 255);
            }
            ctx.putImageData(imgData, 0, 0);
            bakedTex = new THREE.CanvasTexture(c);
            bakedTex.colorSpace = THREE.SRGBColorSpace;
            bakedTex.flipY = true;
            bakedTex.needsUpdate = true;
            tempTextures.push(bakedTex);
          }
          mat = new THREE.MeshStandardMaterial({
            name: n,
            map: bakedTex,
            color: bakedTex ? new THREE.Color('#ffffff') : (col.isColor ? col.clone() : new THREE.Color(col)),
            roughness: 0.58,
            metalness: 0.0,
            side: THREE.DoubleSide,
            alphaTest: bakedTex ? 0.42 : 0.0,
            transparent: false,
          });
          tempMaterials.push(mat);
          return mat;
        }
        const bakedHairTex = bakeHairAtlasTexture(col.isColor ? col : new THREE.Color(col), clamp(gray, 0, 1));
        mat = new THREE.MeshStandardMaterial({
          name: n,
          map: bakedHairTex,
          color: bakedHairTex ? new THREE.Color('#ffffff') : (col.isColor ? col.clone() : new THREE.Color(col)),
          roughness: 0.55,
          metalness: 0.0,
          side: THREE.DoubleSide,
          alphaTest: bakedHairTex ? 0.35 : 0.0,
          transparent: false,
        });
      } else if (n.startsWith('eyewear')) {
        mat = new THREE.MeshStandardMaterial({
          name: n === 'eyewear_lens' ? 'EyewearLens' : 'EyewearFrame',
          color: srcMat.color.clone(),
          roughness: srcMat.roughness,
          metalness: srcMat.metalness,
          transparent: srcMat.transparent,
          opacity: srcMat.opacity,
          side: srcMat.side,
        });
      } else {
        mat = new THREE.MeshStandardMaterial({
          name: n || 'Part',
          color: new THREE.Color('#808080'),
          roughness: 0.5,
        });
      }
      tempMaterials.push(mat);
      return mat;
    };

    const cloneHierarchy = (src, target) => {
      src.traverse((obj) => {
        if (!obj.isMesh || !obj.visible || obj.userData?.exportSkip) return;
        const n = obj.name || '';
        let geom = obj.geometry;
        let dict = null;
        let influences = null;
        if (n === 'skin' || n === 'tongue') {
          const res = buildExportGeometryWithMorphs(n, obj.geometry);
          geom = res.geom; dict = res.dict; influences = res.influences;
        } else if (n === 'upper_teeth' || n === 'lower_teeth') {
          const res = buildTeethExportGeometry(n, obj.geometry);
          geom = res.geom; dict = res.dict; influences = res.influences;
        } else if (n.endsWith('_inner')) {
          geom = buildEyeExportGeometry(obj.geometry);
        }
        const hair = obj.userData?.bakeExport?.();
        if (hair) {
          geom = hair.geometry;
          tempGeometries.push(geom);
        }
        const clone = new THREE.Mesh(geom, toStandardMaterial(obj, hair?.atlas));
        clone.name = obj.name;
        if (obj.userData?.isSculptedHairCard || n.startsWith('eyewear')) {
          obj.updateWorldMatrix(true, false);
          clone.matrixAutoUpdate = true;
          clone.applyMatrix4(obj.matrixWorld);
        } else {
          clone.position.copy(obj.position);
          clone.quaternion.copy(obj.quaternion);
          clone.scale.copy(obj.scale);
        }
        if (dict && influences) {
          clone.morphTargetDictionary = dict;
          clone.morphTargetInfluences = influences;
        }
        target.add(clone);
      });
    };

    cloneHierarchy(group, exportRoot);
    if (extraGroup) cloneHierarchy(extraGroup, exportRoot);
    if (exportOptions?.eyewear?.visible) cloneHierarchy(exportOptions.eyewear, exportRoot);

    const exporter = new GLTFExporter();
    try {
      const result = await new Promise((resolve, reject) => {
        exporter.parse(
          exportRoot,
          (res) => resolve(res),
          (err) => reject(err),
          { binary: true }
        );
      });
      return new Blob([result], { type: 'model/gltf-binary' });
    } finally {
      for (const m of tempMaterials) m.dispose();
      for (const g of tempGeometries) g.dispose();
      for (const t of tempTextures) t.dispose();
    }
  }

  function getPhotoFitData() {
    const skinPM = partMeta.skin;
    const hairlineImg = textures?.hairlineMask?.image || null;
    const hw = hairlineImg?.width || 512;
    const hh = hairlineImg?.height || 512;
    const hlPixels = hairlineImg ? readImagePixels(hairlineImg, hw, hh) : null;
    const hairlineMaskData = hlPixels ? { data: hlPixels, width: hw, height: hh } : null;
    return {
      basePos,
      idQ,
      idScales,
      sliderDefs,
      sliderVectors,
      mirrorIndices,
      expressions,
      exprIndices,
      exprDeltas,
      skinRenderToOrig: skinPM?.renderToOrig || null,
      skinUvs: skinPM?.geom?.attributes?.uv?.array || null,
      skinIndices: skinPM?.indices || null,
      mouthSock: skinPM?.geom?.attributes?.mouthSock?.array || null,
      hairlineMaskData,
    };
  }

  function dispose() {
    for (const mesh of Object.values(parts)) {
      if (mesh.geometry) mesh.geometry.dispose();
    }
    for (const ctrl of [
      skinMatCtrl,
      bustMatCtrl,
      eyeLeftInnerCtrl,
      eyeRightInnerCtrl,
      eyeLeftOuterCtrl,
      eyeRightOuterCtrl,
      teethMatCtrl,
      tongueMatCtrl,
    ]) {
      if (ctrl?.material?.dispose) ctrl.material.dispose();
    }
  }

  return {
    group,
    materials,
    meta,
    sliders: sliderDefs,
    anchors,
    expressionNames,
    mirrorIndices,
    setSemanticSliders,
    getSemanticSliders,
    setRawIdentity,
    getRawIdentity,
    setIdentityDetail,
    getIdentityDetail,
    setAsymmetry,
    getAsymmetry,
    setSkinMarks,
    getSkinMarks,
    setExpressions,
    getExpressions,
    setHeadPose,
    setNeckTurn,
    setEyeGaze,
    getEyeForwardVectors,
    update,
    getDeformedOrigVertices,
    getDeformedOrigNormals,
    getBaseOrigVertices: () => basePos,
    getLandmarksWorld,
    getHeadMatrix,
    getDeformVersion: () => deformVersion,
    // The head's own shape (identity + asymmetry), without expression and pose
    getIdentityOrigVertices: () => canonicalRest,
    getIdentityVersion: () => identityVersion,
    setPhotoAlbedo,
    clearPhotoAlbedo,
    getPhotoAlbedoState,
    getPhotoFitData,
    getUsualBrowLine: () => usualBrowLine,
    bindSkinPoint: (x, y) => bindFrontPoint(basePos, partMeta.skin.renderToOrig, partMeta.skin.indices, x, y),
    exportGLB,
    dispose,
  };
}
