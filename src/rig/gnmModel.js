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

  // Pose state
  const neckPose = { pitch: 0, yaw: 0, roll: 0 };
  const headPose = { pitch: 0, yaw: 0, roll: 0 };
  const eyeGaze = { yaw: 0, pitch: 0 };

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
    eyeEuler.set(eyeGaze.pitch, eyeGaze.yaw, 0, 'YXZ');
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

  function setEyeGaze(yawOrObj, pitch) {
    let y = 0;
    let p = 0;
    if (yawOrObj && typeof yawOrObj === 'object') {
      y = Number(yawOrObj.yaw) || 0;
      p = Number(yawOrObj.pitch) || 0;
    } else {
      y = Number(yawOrObj) || 0;
      p = Number(pitch) || 0;
    }
    if (Math.abs(y - eyeGaze.yaw) > 1e-6 || Math.abs(p - eyeGaze.pitch) > 1e-6) {
      eyeGaze.yaw = y;
      eyeGaze.pitch = p;
      // Fast eye-only rigid transform update; doesn't need full vertex LBS!
      if (!identityDirty && !exprDirty && !poseDirty) {
        updateEyeTransforms();
      } else {
        poseDirty = true;
      }
    }
  }

  function update(appearanceState, keyLightDir) {
    const status = evaluateMesh();
    const state = appearanceState || {};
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

  async function exportGLB(extraGroup) {
    evaluateMesh();

    // Build a clean glTF-friendly clone converting ShaderMaterials to MeshStandardMaterial
    // so Blender, Three.js, and online glTF viewers display representative PBR shading.
    const exportRoot = new THREE.Group();
    exportRoot.name = 'AvatarStudioExport';
    const tempMaterials = [];

    const toStandardMaterial = (mesh) => {
      const n = mesh.name || '';
      const srcMat = mesh.material;
      let mat;
      if (n === 'skin') {
        const col = srcMat?.uniforms?.uSkinColor?.value ?? new THREE.Color('#d8b298');
        mat = new THREE.MeshStandardMaterial({
          name: 'Skin',
          color: col.clone ? col.clone() : new THREE.Color(col),
          roughness: 0.48,
          metalness: 0.0,
        });
      } else if (n === 'bustCap') {
        const col = srcMat?.uniforms?.uColor?.value ?? new THREE.Color('#1b1f27');
        mat = new THREE.MeshStandardMaterial({
          name: 'BustPedestal',
          color: col.clone ? col.clone() : new THREE.Color(col),
          roughness: 0.72,
          metalness: 0.05,
        });
      } else if (n.endsWith('_outer')) {
        mat = new THREE.MeshStandardMaterial({
          name: n,
          color: new THREE.Color('#ffffff'),
          roughness: 0.05,
          metalness: 0.0,
          transparent: true,
          opacity: 0.12,
        });
      } else if (n.endsWith('_inner')) {
        const col = srcMat?.uniforms?.uIrisColor?.value ?? new THREE.Color('#5a6f7a');
        mat = new THREE.MeshStandardMaterial({
          name: n,
          color: col.clone ? col.clone() : new THREE.Color(col),
          roughness: 0.15,
          metalness: 0.0,
        });
      } else if (n.includes('teeth')) {
        mat = new THREE.MeshStandardMaterial({
          name: n,
          color: new THREE.Color('#dfd7c7'),
          roughness: 0.25,
          metalness: 0.0,
        });
      } else if (n === 'tongue') {
        mat = new THREE.MeshStandardMaterial({
          name: 'Tongue',
          color: new THREE.Color('#a45a5d'),
          roughness: 0.35,
          metalness: 0.0,
        });
      } else if (n.includes('hair') || n.includes('brow') || n.includes('lash') || n.includes('beard') || n.includes('scalp')) {
        const col = srcMat?.uniforms?.uColor?.value ?? new THREE.Color('#2d221c');
        mat = new THREE.MeshStandardMaterial({
          name: n,
          color: col.clone ? col.clone() : new THREE.Color(col),
          roughness: 0.55,
          metalness: 0.05,
          side: THREE.DoubleSide,
          map: srcMat?.uniforms?.uAtlas?.value ?? null,
          alphaTest: n.includes('scalp') ? 0 : 0.3,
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
        if (!obj.isMesh || !obj.visible) return;
        const clone = new THREE.Mesh(obj.geometry, toStandardMaterial(obj));
        clone.name = obj.name;
        clone.position.copy(obj.position);
        clone.quaternion.copy(obj.quaternion);
        clone.scale.copy(obj.scale);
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
    }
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
    update,
    getDeformedOrigVertices,
    getDeformedOrigNormals,
    getLandmarksWorld,
    getHeadMatrix,
    getDeformVersion: () => deformVersion,
    exportGLB,
    dispose,
  };
}
