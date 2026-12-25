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

  const exprWeights = new Float32Array(numExpr);
  const exprDict = {};
  for (const name of expressionNames) exprDict[name] = 0;

  // Pose state (unified eye gaze convention: x > 0 = avatar LEFT / +X, y > 0 = UP / +Y)
  const neckPose = { pitch: 0, yaw: 0, roll: 0 };
  const headPose = { pitch: 0, yaw: 0, roll: 0 };
  const eyeGaze = { x: 0, y: 0 };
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
  let lastEyeAppearanceKey = '';

  const nonEyeParts = ['skin', 'upper_teeth', 'lower_teeth', 'tongue'];

  function recomputeRawIdentity() {
    if (hasRawOverride) {
      rawIdentity.set(rawIdentityOverride);
      return;
    }
    rawIdentity.fill(0);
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

  function getRawIdentity() {
    if (identityDirty) recomputeRawIdentity();
    return new Float32Array(rawIdentity);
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

  async function exportGLB(extraGroup, appearanceOverride, hairOverride) {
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

    const isBuzz = activeHairStyle === 'buzz' || (skinMatCtrl.material?.userData?.buzzStrength ?? 0) > 0.5 || (appState.buzzStrength ?? 0) > 0.5;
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

      // Rasterize mouthSock mask onto the 1024x1024 UV canvas when photo albedo compositing is active
      let mouthSockUv = null;
      if (pPx && partMeta.skin?.geom?.attributes?.mouthSock) {
        mouthSockUv = new Float32Array(W * H);
        const sGeom = partMeta.skin.geom;
        const uvArr = sGeom.attributes.uv.array;
        const msArr = sGeom.attributes.mouthSock.array;
        const idxArr = sGeom.index.array;
        for (let t = 0; t < idxArr.length; t += 3) {
          const ia = idxArr[t], ib = idxArr[t + 1], ic = idxArr[t + 2];
          const msMax = Math.max(msArr[ia], msArr[ib], msArr[ic]);
          if (msMax < 0.05) continue;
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
          for (let y = minY; y <= maxY; y++) {
            const py = y + 0.5;
            for (let x = minX; x <= maxX; x++) {
              const px = x + 0.5;
              const w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * invD;
              const w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * invD;
              const w2 = 1 - w0 - w1;
              if (w0 < -0.002 || w1 < -0.002 || w2 < -0.002) continue;
              mouthSockUv[y * W + x] = Math.max(mouthSockUv[y * W + x], w0 * msArr[ia] + w1 * msArr[ib] + w2 * msArr[ic]);
            }
          }
        }
      }

      const skinTone = clamp(appState.skinTone ?? skinMatCtrl.material?.userData?.skinTone ?? 0.36, 0, 1);
      const undertone = appState.skinUndertone ?? appState.undertone ?? 'neutral';
      const baseCol = sampleSkinToneExport(skinTone, undertone);
      const sss = clamp(appState.sss ?? appState.sssStrength ?? 0.62, 0, 1);
      const lipCol = new THREE.Color(appState.lipColor || '#b56468');
      const lipOp = clamp(appState.lipOpacity ?? appState.lipStrength ?? 0.42, 0, 1);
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
        // Opaque hairline_mask.png (A=255): R=scalp root shadow, G=buzz density, B=nostril interior cavity
        const hlR = hPx ? hPx[p] / 255 : 0;
        const hlG = hPx ? hPx[p + 1] / 255 : 0;
        const nostrilB = hPx ? hPx[p + 2] / 255 : 0;

        let r = baseCol.r;
        let g = baseCol.g;
        let b = baseCol.b;

        // Vascularity warmth (cheeks/nose/ears)
        const vascAmt = clamp((sB - 0.24) * (0.28 + 0.30 * sss), 0, 0.36) * (1 - sR * 0.7);
        if (vascAmt > 0.001) {
          const mr = r * 1.19 + vascTintR * 0.045;
          const mg = g * 0.83 + vascTintG * 0.045;
          const mb = b * 0.78 + vascTintB * 0.045;
          r += (mr - r) * vascAmt;
          g += (mg - g) * vascAmt;
          b += (mb - b) * vascAmt;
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

        // Hairline root shadow & Buzz Cut follicle grain
        let scalpUnderBake = 0;
        if (isBuzz && hlG > 0.01) {
          const px = i % W;
          const py = (i / W) | 0;
          const h = (((px * 1597334677 + py * 3812015801) ^ (py * 2246822519)) >>> 0) / 4294967296;
          const buzzW = clamp(hlG * (0.72 + h * 0.22), 0, 0.92);
          const mul = 0.78 + h * 0.28;
          r += (hairShadeCol.r * mul - r) * buzzW;
          g += (hairShadeCol.g * mul - g) * buzzW;
          b += (hairShadeCol.b * mul - b) * buzzW;
          scalpUnderBake = buzzW;
        } else if (activeHairStyle !== 'bald' && hlR > 0.01) {
          const rootW = smoothstep(0.18, 0.72, hlR) * 0.56;
          r += (hairShadeCol.r * 0.45 - r) * rootW;
          g += (hairShadeCol.g * 0.45 - g) * rootW;
          b += (hairShadeCol.b * 0.45 - b) * rootW;
          scalpUnderBake = smoothstep(0.18, 0.72, hlR);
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
            let irR = eyeCol.r * (0.38 + (1.42 - 0.38) * sf) + 0.03 * sf;
            let irG = eyeCol.g * (0.38 + (1.42 - 0.38) * sf) + 0.035 * sf;
            let irB = eyeCol.b * (0.38 + (1.42 - 0.38) * sf) + 0.04 * sf;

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

    const toStandardMaterial = (mesh) => {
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
        const clone = new THREE.Mesh(geom, toStandardMaterial(obj));
        clone.name = obj.name;
        clone.position.copy(obj.position);
        clone.quaternion.copy(obj.quaternion);
        clone.scale.copy(obj.scale);
        if (dict && influences) {
          clone.morphTargetDictionary = dict;
          clone.morphTargetInfluences = influences;
        }
        target.add(clone);
      });
    };

    cloneHierarchy(group, exportRoot);
    if (extraGroup) cloneHierarchy(extraGroup, exportRoot);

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
    setExpressions,
    getExpressions,
    setHeadPose,
    setNeckTurn,
    setEyeGaze,
    getEyeForwardVectors,
    update,
    getDeformedOrigVertices,
    getDeformedOrigNormals,
    getLandmarksWorld,
    getHeadMatrix,
    getDeformVersion: () => deformVersion,
    setPhotoAlbedo,
    clearPhotoAlbedo,
    getPhotoAlbedoState,
    getPhotoFitData,
    exportGLB,
    dispose,
  };
}
