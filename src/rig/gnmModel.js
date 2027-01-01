import { addSliders, keepLips, lipHeight, mouthMm } from './sliders.js';
import { bindFrontPoint } from './skinPoint.js';
import * as THREE from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { sparseMorphs } from './sparseMorphs.js';
import { createTeeth } from './teeth.js';
import { calmNormals, splitEdges } from './finer.js';
import { BARE_ROWS, createLids, LID_ROWS } from './lids.js';
import { createSkinMaterial, createBustPedestalMaterial } from '../render/skinShader.js';
import { createEyeInnerMaterial, createEyeOuterMaterial, LID_REACH } from '../render/eyeShader.js';
import { createTearLine } from '../render/tearLine.js';
import { createTeethGumsMaterial, createTongueMaterial } from '../render/mouthShader.js';

/**
 * Where creases are drawn: the place on the template, without the small slips of the scans' points along the skin.
 * The middle column of the forehead sits 1 mm low, which would break every line there.
 */
function creasePositions(basePos, meanPos, indices, renderToOrig) {
  const next = new Map();
  const join = (a, b) => {
    if (!next.has(a)) next.set(a, new Set());
    next.get(a).add(b);
  };
  for (let i = 0; i < indices.length; i += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => renderToOrig[indices[i + k]]);
    join(a, b); join(b, a); join(b, c); join(c, b); join(c, a); join(a, c);
  }
  let way = basePos.map((v, i) => v - meanPos[i]);
  for (let round = 0; round < 20; round++) {
    const out = way.slice();
    for (const [v, near] of next) {
      for (let a = 0; a < 3; a++) {
        let sum = 0;
        for (const n of near) sum += way[n * 3 + a];
        out[v * 3 + a] = 0.5 * way[v * 3 + a] + (0.5 * sum) / near.size;
      }
    }
    way = out;
  }
  const place = new Float32Array(renderToOrig.length * 3);
  for (let i = 0; i < place.length; i++) {
    const o = renderToOrig[Math.floor(i / 3)] * 3 + (i % 3);
    place[i] = meanPos[o] + way[o];
  }
  return place;
}

const ASSET_FILES = [
  { key: 'meta', url: './assets/gnm_meta.json', type: 'json', weight: 0.02 },
  { key: 'sliders', url: './assets/semantic_sliders.json', type: 'json', weight: 0.02 },
  { key: 'anchors', url: './assets/anchors.json', type: 'json', weight: 0.03 },
  { key: 'meshBuf', url: './assets/gnm_mesh.bin', type: 'buffer', weight: 0.14 },
  { key: 'identityBuf', url: './assets/gnm_identity.bin', type: 'buffer', weight: 0.67 },
  { key: 'exprBuf', url: './assets/gnm_expressions.bin', type: 'buffer', weight: 0.12 },
  { key: 'lidsBuf', url: './assets/lids.bin', type: 'buffer', weight: 0.01 },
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

function linearToSRGBByte(v) {
  const c = clamp(v, 0, 1);
  const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  return clamp(Math.round(s * 255), 0, 255);
}

function asymHash(seed, salt) {
  const s = Math.sin(seed * 12.9898 + salt * 78.233) * 43758.5453;
  return (s - Math.floor(s)) * 2 - 1;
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

  const { meta, sliders: sliderData, anchors, meshBuf, identityBuf, exprBuf, lidsBuf } = loaded;
  const numOrig = meta.canonical.numVerts;

  // Canonical rest arrays
  const basePos = readTypedSlice(meshBuf, meta.canonical.positions);
  const skinWeights = readTypedSlice(meshBuf, meta.canonical.skinWeights);
  const mirrorIndices = readTypedSlice(meshBuf, meta.canonical.mirrorIndices);

  // Learned head shapes (scripts/scans/export_shape.py): <uint32 K, uint32 N>, Float32[K] scales, Float32[K*4*3] joint
  // basis, Float32[4*3] joints and Float32 scale + Int16[N*3] way from the template to the average person, Int16[K*N*3].
  // The last modes are the lips' own (`lips.modes`): the Lip Fullness slider and a photo fit use them, and a head
  // keeps its mouth with them (`keepLips`).
  // Masks and anchors live on the template (basePos); faces start from the average person (meanPos).
  const idDv = new DataView(identityBuf);
  const idK = idDv.getUint32(0, true);
  const idN = idDv.getUint32(4, true);
  if (idN !== numOrig) throw new Error(`Identity buffer mismatch: got N=${idN}, expected N=${numOrig}`);
  const scalesOffset = 8;
  const jointBasisOffset = scalesOffset + idK * 4;
  const meanJointsOffset = jointBasisOffset + idK * 4 * 3 * 4;
  const meanOffset = meanJointsOffset + 52;
  const idQOffset = meanOffset + idN * 6 + 2 * (idN % 2);
  const idScales = new Float32Array(identityBuf, scalesOffset, idK);
  const jointIdBasis = new Float32Array(identityBuf, jointBasisOffset, idK * 12);
  const idQ = new Int16Array(identityBuf, idQOffset, idK * idN * 3);
  const baseJointPos = new Float32Array(identityBuf, meanJointsOffset, 12);
  const meanScale = new Float32Array(identityBuf, meanJointsOffset + 48, 1)[0] / 32767;
  const meanPos = Float32Array.from(new Int16Array(identityBuf, meanOffset, idN * 3), (v, i) => basePos[i] + v * meanScale);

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
  const sliderDefs = [...(sliderData.sliders || [])];
  // The fold of the upper eyelid is not among the learned shapes: src/rig/lids.js draws it
  sliderDefs.splice(sliderDefs.findIndex((s) => s.id === 'eyeDepth') + 1, 0, {
    id: 'lidFold', label: 'Eyelid Fold', category: 'Brows & Eyes', min: -1, max: 1, default: 0, minLabel: 'None (monolid)', maxLabel: 'Deep',
  });
  const sliderVectors = sliderData.vectors || {};
  const lips = sliderData.lips;
  // Where the skin is that of an ear, how much of the light that falls on the ear comes through it there, and which way the
  // skin lies open (ears.py)
  const earSkin = new Float32Array(numOrig * 2), earOpen = new Float32Array(numOrig * 3);
  const { points: earPoints, share, thick, open } = sliderData.ears, solid = Math.exp(-15 / 5);
  earPoints.forEach((left, i) => {
    for (const v of [left, mirrorIndices[left]]) {
      earSkin.set([share[i], share[i] * Math.max(0, Math.exp(-thick[i] / 5) - solid) * 1.9], v * 2);
      earOpen.set([v === left ? open[i * 3] : -open[i * 3], open[i * 3 + 1], open[i * 3 + 2]], v * 3);
    }
  });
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
    faceVariation: 0,
    faceSeed: 1,
    eyeHeightAsym: 0.0,
    browAsym: 0.0,
    noseDeviation: 0.0,
    mouthAsym: 0.0,
    jawAsym: 0.0,
  };
  let skinComposer = null;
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
  const eyeLeftOuterCtrl = createEyeOuterMaterial(eyeLeftInnerCtrl.upperLid);
  const eyeRightOuterCtrl = createEyeOuterMaterial(eyeRightInnerCtrl.upperLid);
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

  const origOf = (name) => readTypedSlice(meshBuf, meta.parts[name].renderToOrig);
  const lidRing = createLids(lidsBuf, {
    basePos, renderToOrig: origOf('skin'), indices: readTypedSlice(meshBuf, meta.parts.skin.indices),
    eyes: Object.fromEntries(['left', 'right'].map((side) => [side, {
      centre: anchors.eyeCenters[side].center, white: anchors.eyeCenters[side].radius,
      ball: [...origOf(`eye_${side}_inner`), ...origOf(`eye_${side}_outer`)],
    }])),
  });

  /** Which edges of the skin get a point in the middle: those that bend on the average head, finest in the face and on the ears. */
  function finerSkin(info, renderToOrig, first) {
    const inMouth = new Uint8Array(numOrig), sock = readTypedSlice(meshBuf, info.attrs.mouthSock);
    renderToOrig.forEach((o, i) => { if (sock[i] > 0.3) inMouth[o] = 1; });
    const inFace = (o) => (meanPos[o * 3 + 2] > 0.02 && meanPos[o * 3 + 1] > 0.19) || earSkin[o * 2] > 0;
    const skin = lidRing.index.subarray(0, lidRing.index.length - lidRing.own[0].length - lidRing.own[1].length);
    const finer = splitEdges(skin, (v) => renderToOrig[v], meanPos, (a, b, bends) => !(inMouth[a] && inMouth[b]) && bends > (inFace(a) && inFace(b) ? 0.00004 : 0.00012), first);
    const index = new Uint32Array(finer.index.length + lidRing.own[0].length + lidRing.own[1].length);
    index.set(finer.index); index.set(lidRing.own[0], finer.index.length); index.set(lidRing.own[1], finer.index.length + lidRing.own[0].length);
    return { ...finer, index };
  }

  for (const name of partOrder) {
    const info = meta.parts[name];
    if (!info) continue;
    const renderToOrig = readTypedSlice(meshBuf, info.renderToOrig);
    const indices = readTypedSlice(meshBuf, info.indices);
    // The ring of the eyelids comes after the skin's own points and takes its values from the skin round it
    // and after that ring the points that round off the skin
    const own = info.numVerts + (name === 'skin' ? lidRing.count : 0);
    const finer = name === 'skin' ? finerSkin(info, renderToOrig, own) : null;
    const total = own + (finer?.count ?? 0);
    const withLids = (values, size) => {
      if (name !== 'skin') return values;
      const all = new Float32Array(total * size);
      all.set(values);
      return finer.mean(lidRing.spread(values, size, all), size);
    };

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(total * 3), 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(total * 3), 3));
    geom.setAttribute('uv', new THREE.BufferAttribute(withLids(readTypedSlice(meshBuf, info.uvs), 2), 2));
    geom.setIndex(new THREE.BufferAttribute(finer?.index ?? indices, 1));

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
      geom.setAttribute('aRestPos', new THREE.BufferAttribute(withLids(restPos, 3), 3));
      if (name === 'skin') {
        geom.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.27, 0), 0.4);
        // (what belongs to the lids is nothing on the new points)
        const lidsOnly = (values, size = 3) => { const all = new Float32Array(total * size); all.set(values); return all; };
        geom.setAttribute('aLid', new THREE.BufferAttribute(lidsOnly(lidRing.paint), 3));
        geom.setAttribute('aLidSkin', new THREE.BufferAttribute(lidsOnly(lidRing.skinFrom(geom.attributes.uv.array), 4), 4));
        geom.setAttribute('aCrease', new THREE.BufferAttribute(withLids(creasePositions(basePos, meanPos, indices, renderToOrig), 3), 3));
        geom.setAttribute('aEar', new THREE.BufferAttribute(withLids(Float32Array.from({ length: info.numVerts * 2 }, (_, i) => earSkin[renderToOrig[i >> 1] * 2 + (i & 1)]), 2), 2));
        geom.setAttribute('aEarOpen', new THREE.BufferAttribute(withLids(Float32Array.from({ length: info.numVerts * 3 }, (_, i) => earOpen[renderToOrig[(i / 3) | 0] * 3 + (i % 3)]), 3), 3));
        geom.setAttribute('aLipNear', new THREE.BufferAttribute(new Float32Array(total * 2), 2));
        geom.setAttribute('aGrain', new THREE.BufferAttribute(new Float32Array(total * 3), 3));
        geom.setAttribute('aGrainWay', new THREE.BufferAttribute(new Float32Array(total * 3), 3));
      }
    }

    if (info.attrs) {
      for (const [attrName, attrInfo] of Object.entries(info.attrs)) {
        const attrData = readTypedSlice(meshBuf, attrInfo);
        const itemSize = Math.round(attrInfo.count / info.numVerts);
        geom.setAttribute(attrName, new THREE.BufferAttribute(withLids(attrData, itemSize), itemSize));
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
    partMeta[name] = { renderToOrig, indices, numVerts: info.numVerts, geom, finer };
    group.add(mesh);
  }

  const calmSkin = calmNormals(partMeta.skin.indices.map((v) => partMeta.skin.renderToOrig[v]), meanPos);
  const shapeTeeth = createTeeth({ upper: partMeta.upper_teeth, lower: partMeta.lower_teeth }, basePos);
  const teethState = { crooked: 0, size: 0 };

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

  // How the head changes with one step of fuller lips, and how full this head's lips are in all, counted in such steps
  const lipField = new Float32Array(numOrig * 3);
  sliderVectors.lipFullness.forEach((c, k) => {
    const w = (c * idScales[k]) / 32767;
    for (let i = 0; i < lipField.length; i++) lipField[i] += w * idQ[k * lipField.length + i];
  });
  let lipsNow = 0;

  // The groove between nose and lip is three points wide in the mesh, too few for the light: its slopes are drawn in the
  // shader, and the normals are those of the skin without it. What one mm of it does to each point, and how deep it is:
  const grooveWay = [];
  for (let i = 0, k = lips.own.philtrum.mode, w = idScales[k] / 32767 / lips.own.philtrum.unit; i < numOrig; i++) {
    const way = [0, 1, 2].map((a) => w * idQ[(k * numOrig + i) * 3 + a]);
    if (Math.hypot(...way) > 1e-7) grooveWay.push([i * 3, ...way]);
  }
  let grooveMm = 0;
  let drawGroove = true;
  function moveGroove(mm) {
    const m = headMat.elements;
    for (const [o, x, y, z] of grooveWay) for (let a = 0; a < 3; a++) deformedOrig[o + a] += mm * (m[a] * x + m[4 + a] * y + m[8 + a] * z);
  }
  /** Runs `take` with the groove in the normals too, for what is drawn without the shader. */
  function withGroove(take) {
    const lay = (drawn) => { drawGroove = drawn; poseDirty = true; evaluateMesh(); };
    try {
      lay(false);
      return take();
    } finally {
      lay(true);
    }
  }
  /** Tells the shader where the groove lies on this head: its middle at the lip and under the nose, and how wide it is. */
  function placeGroove() {
    const [lip, nose, left, right] = lips.groove.points.map((v) => v * 3), p = canonicalRest;
    grooveMm = mouthMm(rawIdentity, 'philtrum', lips);
    // The learned skin holds the shade of an ordinary groove. A face from before it had one keeps that skin until its own is deeper
    const { mean } = lips.own.philtrum, ordinary = mean + rawIdentity[lips.before] * Math.min(0, grooveMm - mean);
    const { uGroove, uGrooveWide, uGrooveDeep } = skinMatCtrl.uniforms, apart = Math.abs(p[right] - p[left]);
    const top = Math.max(p[nose + 1], p[lip + 1] + 0.004); // full lips under a low nose can reach past it
    uGroove.value.set(p[lip], p[lip + 1], p[nose], top);
    uGrooveWide.value.set(...lips.groove.wide.map((w) => w * apart));
    uGrooveDeep.value.set(grooveMm / 1000, (grooveMm - ordinary) / 1000);
  }

  function recomputeRawIdentity() {
    if (hasRawOverride) {
      rawIdentity.set(rawIdentityOverride);
      return;
    }
    rawIdentity.set(identityDetail);
    // What the sliders have no name for: a random draw from how people's faces vary
    const { faceVariation, faceSeed } = asymmetryState;
    let luck = [];
    if (faceVariation > 0) {
      let h = (Math.floor(faceSeed * 9973) ^ 0x5bd1e995) >>> 0;
      const rnd = () => {
        h = (h + 0x6d2b79f5) >>> 0;
        let t = Math.imul(h ^ (h >>> 15), 1 | h);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
      const chance = () => faceVariation * Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
      const draw = Float64Array.from({ length: lips.modes[0] }, chance);
      luck = Object.keys(lips.own).map(chance);
      // A random face keeps its sex: along the gender slider, people of one sex differ less than everybody does
      const gender = sliderVectors.gender;
      const dot = (a, b) => a.reduce((s, v, k) => s + v * b[k], 0);
      const less = ((1 - (sliderData.sameSex ?? 1)) * dot(draw, gender)) / dot(gender, gender);
      const face = draw.map((v, k) => v - less * gender[k]);
      // and its age: how old the draw looks is taken back, or half of the faces would be older than the slider says
      const older = dot(face, sliderData.age.reads);
      keepLips(rawIdentity, face.map((v, k) => v - older * sliderVectors.age[k]), lips);
    }
    addSliders(rawIdentity, semanticValues, { sliderDefs, sliderVectors, lips, age: sliderData.age }, luck);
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
    calmSkin(deformedNormals);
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

  /** Where the lids stand over each eyeball now, as elevation by azimuth: the eyes are shaded along them. */
  function updateLids() {
    for (const [ctrl, joint] of [[eyeLeftInnerCtrl, 2], [eyeRightInnerCtrl, 3]]) {
      for (const [key, upper] of [['upper', 1], ['lower', -1]]) {
        const line = lidRing.sides[joint - 2].line[key];
        const out = ctrl.lids[key];
        const ends = line.reduce(([lo, hi], p) => [p[0] < lo[0] ? p : lo, p[0] > hi[0] ? p : hi], [line[0], line[0]]);
        for (let k = 0; k < out.length; k++) {
          const az = LID_REACH * ((2 * k) / (out.length - 1) - 1);
          let best = az < ends[0][0] ? ends[0][1] : az > ends[1][0] ? ends[1][1] : null;
          for (let i = 1; best === null || i < line.length; i++) {
            if (i >= line.length) { best = 0; break; }
            const [a, b] = [line[i - 1], line[i]];
            if ((a[0] - az) * (b[0] - az) > 0 || a[0] === b[0]) continue;
            const e = a[1] + ((az - a[0]) / (b[0] - a[0])) * (b[1] - a[1]);
            if (best === null || e * upper > best * upper) best = e;
          }
          out[k] = best;
        }
      }
      ctrl.setGaze(eyeGazeQuat);
    }
  }

  const lidPos = new Float32Array((partMeta.skin.numVerts + lidRing.count) * 3);
  let lidsMoved = true;      // the head, its expression or the gaze is new since the lids were shaped
  let lidsRestMoved = true;
  let tears = null;          // the line of tears along the lower lids

  const shapeLids = (now, out, shut, gaze = eyeGazeQuat) => lidRing.shape({
    now, out, shut, rest: canonicalRest, joints: jointPos, gaze, fold: semanticValues.lidFold, restChanged: lidsRestMoved,
  });
  const DOZING = 0.65;   // how far the lids are shut when the grain is laid
  /** Moves the points of a head as one of the expressions does. */
  function addExpression(points, e, weight) {
    const { scale, offset, count } = expressions[e], s = (weight * scale) / 32767;
    for (let i = offset, d = offset * 3; i < offset + count; i++, d += 3) {
      const o = exprIndices[i] * 3;
      points[o] += s * exprDeltas[d]; points[o + 1] += s * exprDeltas[d + 1]; points[o + 2] += s * exprDeltas[d + 2];
    }
  }
  /**
   * Where every point of the skin lies on this person's resting head and which way it faces: the grain is laid by that.
   * The lids are two thirds shut then. Laid on open lids, the skin rolled up in the fold came out in long streaks when they shut.
   */
  function layGrain() {
    const { geom, numVerts, renderToOrig, finer } = partMeta.skin, { aGrain, aGrainWay } = geom.attributes;
    const p = aGrain.array, out = aGrainWay.array, head = canonicalRest.slice();
    for (const side of ['l', 'r']) addExpression(head, expressionNames.indexOf(`eyes_closed_${side}`), DOZING);
    shapeLids(head, p, [DOZING, DOZING], new THREE.Quaternion());   // looking straight ahead, wherever the eyes are now
    for (let i = 0; i < numVerts; i++) for (let a = 0; a < 3; a++) p[i * 3 + a] = head[renderToOrig[i] * 3 + a];
    // (points that the map holds twice, at its seams, face the same way)
    const n = new Float32Array((numOrig + lidRing.count) * 3), own = (v) => (v < numVerts ? renderToOrig[v] : numOrig + v - numVerts) * 3;
    for (let t = 0; t < lidRing.index.length; t += 3) {
      const [i, j, k] = [lidRing.index[t], lidRing.index[t + 1], lidRing.index[t + 2]], a = i * 3, b = j * 3, c = k * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
      for (const v of [own(i), own(j), own(k)]) { n[v] += x; n[v + 1] += y; n[v + 2] += z; }
    }
    for (let i = 0; i < numVerts + lidRing.count; i++) {
      const o = own(i), len = Math.hypot(n[o], n[o + 1], n[o + 2]) || 1;
      for (let a = 0; a < 3; a++) out[i * 3 + a] = n[o + a] / len;
    }
    finer.mean(p, 3); finer.mean(out, 3);
    aGrain.needsUpdate = aGrainWay.needsUpdate = true;
  }

  /** Hands the shades and colours of the lids, as they were last shaped, to the drawn skin. */
  function paintLids() {
    const { aLid } = partMeta.skin.geom.attributes, from = partMeta.skin.numVerts * 3;
    aLid.array.set(lidRing.paint.subarray(from), from);
    aLid.clearUpdateRanges(); aLid.addUpdateRange(from, lidRing.count * 3);
    aLid.needsUpdate = true;
    skinMatCtrl.uniforms.uLidsShut.value.set(...lidRing.sides.map((side) => side.shutting));
  }

  /** Shapes the eyelids on the head as it is now, and lays them into the drawn skin after its own points. */
  function placeLids() {
    if (lidsMoved) {
      if (lidsRestMoved) layGrain();
      shapeLids(canonicalExpr, lidPos, ['l', 'r'].map((side) => clamp(exprDict[`eyes_closed_${side}`] || 0, 0, 1)));
      lidsMoved = lidsRestMoved = false;
      paintLids();
    }
    const { geom } = partMeta.skin;
    const start = partMeta.skin.numVerts, end = start + lidRing.count;
    const p = geom.attributes.position.array, n = geom.attributes.normal.array, m = headMat.elements;
    for (let i = start * 3; i < end * 3; i += 3) {
      const x = lidPos[i], y = lidPos[i + 1], z = lidPos[i + 2];
      p[i] = m[0] * x + m[4] * y + m[8] * z + m[12];
      p[i + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
      p[i + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
      n[i] = n[i + 1] = n[i + 2] = 0;
    }
    for (const tris of lidRing.own) for (let t = 0; t < tris.length; t += 3) {
      const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const v of [a, b, c]) if (v >= start * 3) { n[v] += nx; n[v + 1] += ny; n[v + 2] += nz; }
    }
    for (let i = start * 3; i < end * 3; i += 3) {
      const len = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1;
      n[i] /= len; n[i + 1] /= len; n[i + 2] /= len;
    }
    lidRing.blendNormals(n, deformedNormals);
    partMeta.skin.finer.curve(p, n);
    geom.attributes.position.needsUpdate = geom.attributes.normal.needsUpdate = true;
    const eyes = lidRing.sides.map((side) => ({ line: side.edge.lower, shut: side.shutting }));
    if (!tears) group.add((tears = createTearLine(eyes[0].line.length)).mesh);
    tears.place(eyes, p, headWorldQuat);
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

  // The inside of the lids and their rims, with the distance each point keeps to the middle of the eyeball
  const lidSeats = ['left', 'right'].map((side, k) => {
    const eye = anchors.eyeCenters?.[side];
    const c = eye?.center || eye;
    const list = [];
    if (!c) return { joint: 2 + k, list, ball: [] };
    const far = (i) => Math.hypot(basePos[i * 3] - c[0], basePos[i * 3 + 1] - c[1], basePos[i * 3 + 2] - c[2]);
    for (const i of new Set(partMeta.skin.renderToOrig)) {
      const r = far(i);
      if (r < 0.019) list.push([i, r, 1 - smoothstep(0.0151, 0.019, r)]);
    }
    const ball = [...new Set(partMeta[`eye_${side}_inner`].renderToOrig)].map((i) => [i, far(i)]);
    return { joint: 2 + k, list, ball };
  });

  /** People's faces are learned without the eyeballs, so the lids are laid back onto them: a gap at the corner looks like a mask. */
  function seatLids() {
    for (const { joint, list, ball } of lidSeats) {
      const [cx, cy, cz] = [0, 1, 2].map((a) => jointPos[joint * 3 + a]);
      const far = (i) => Math.hypot(canonicalRest[i * 3] - cx, canonicalRest[i * 3 + 1] - cy, canonicalRest[i * 3 + 2] - cz);
      let size = 0;
      for (const [i, r] of ball) size += far(i) / r / ball.length;
      for (const [i, r, w] of list) {
        const now = far(i);
        const s = 1 + (w * (r * size - now)) / now;
        canonicalRest[i * 3] = cx + (canonicalRest[i * 3] - cx) * s;
        canonicalRest[i * 3 + 1] = cy + (canonicalRest[i * 3 + 1] - cy) * s;
        canonicalRest[i * 3 + 2] = cz + (canonicalRest[i * 3 + 2] - cz) * s;
      }
    }
  }

  // The red of each lip as rows of points from the inside out, each from one corner of the mouth to the other
  const lipRows = [lips.upper, lips.lower];
  const LIP_COLS = lipRows[0][0].length;
  const LIP_FOLLOWS = [0.5, 1, 1, 0.6, 0.25];   // how far each row comes along when its lip is moved
  const LIP_SEAL = 0.0002;                      // metres the lips keep cutting into each other, or the gap between them shows
  const LIP_SHADE = 0.003;                      // metres between the lips at which one no longer shades the other
  const lipOver = new Float32Array(LIP_COLS);
  // The lips are one at the corners of the mouth: nothing is measured or moved there
  const lipCorner = Array.from(lipOver, (_, c) => smoothstep(0, 3, Math.min(c, LIP_COLS - 1 - c)));
  const lipNear = partMeta.skin.geom.getAttribute('aLipNear');
  for (let i = 0; i < lipNear.count; i++) lipNear.array[i * 2] = 9;   // all other skin is far from that line
  const lipPoints = Int32Array.from(lipRows.flat(2).flatMap((v) => [v * 3, v * 3 + 1, v * 3 + 2]));
  const lipWas = new Float32Array(lipPoints.length).fill(NaN);
  const lipDrawn = new Map();
  partMeta.skin.renderToOrig.forEach((o, i) => { if (!lipDrawn.has(o)) lipDrawn.set(o, []); lipDrawn.get(o).push(i); });

  // The triangles of each lip as they are drawn: a quad cut the other way lies up to a tenth of a millimetre
  // elsewhere. Kept per column, as the points of those that lie within four columns of it.
  const lipTris = lipRows.map((rows) => {
    const column = new Map();
    rows.forEach((row) => row.forEach((v, c) => column.set(v, c)));
    const { indices, renderToOrig } = partMeta.skin;
    const seen = new Set();
    const out = [];
    for (let t = 0; t < indices.length; t += 3) {
      const v = [renderToOrig[indices[t]], renderToOrig[indices[t + 1]], renderToOrig[indices[t + 2]]];
      const key = [...v].sort((x, y) => x - y).join();
      if (!v.every((o) => column.has(o)) || seen.has(key)) continue;
      seen.add(key);
      const cols = v.map((o) => column.get(o));
      out.push([v[0] * 3, v[1] * 3, v[2] * 3, Math.min(...cols), Math.max(...cols)]);
    }
    return Array.from({ length: LIP_COLS }, (_, c) => Int32Array.from(out.filter((t) => t[4] >= c - 4 && t[3] <= c + 4).flatMap((t) => t.slice(0, 3))));
  });

  /** How far the point at row r, column c of one lip is from the other lip, straight up or down; below 0 inside it. */
  function lipGap(p, lip, r, c) {
    const tris = lipTris[1 - lip][c];
    const at = lipRows[lip][r][c] * 3;
    const x = p[at], z = p[at + 2];
    let gap = null;
    for (let t = 0; t < tris.length; t += 3) {
      const a = tris[t], b = tris[t + 1], d = tris[t + 2];
      const abx = p[b] - p[a], abz = p[b + 2] - p[a + 2], adx = p[d] - p[a], adz = p[d + 2] - p[a + 2];
      const area = abx * adz - adx * abz;
      if (Math.abs(area) < 1e-12) continue;
      const u = ((x - p[a]) * adz - adx * (z - p[a + 2])) / area;
      const v = (abx * (z - p[a + 2]) - (x - p[a]) * abz) / area;
      if (u < 0 || v < 0 || u + v > 1) continue;
      const y = p[a + 1] + u * (p[b + 1] - p[a + 1]) + v * (p[d + 1] - p[a + 1]);
      const g = lip === 0 ? p[at + 1] - y : y - p[at + 1];
      if (gap === null || g < gap) gap = g;
    }
    return gap;
  }

  /**
   * Resting lips lie against each other. The learned heads let them cut into each other by up to a millimetre, more
   * the fuller they are, and the line between them was then a hard straight edge, as on lips pressed together.
   */
  function seatLips() {
    for (let pass = 0; pass < 2; pass++) {
      lipOver.fill(NaN);
      for (let lip = 0; lip < 2; lip++) {
        for (let r = 1; r < 4; r++) {
          for (let c = 0; c < LIP_COLS; c++) {
            const gap = lipGap(canonicalRest, lip, r, c);
            if (gap !== null && !(lipOver[c] >= -gap)) lipOver[c] = -gap;
          }
        }
      }
      const at = (c) => {
        const o = lipOver[clamp(c, 0, LIP_COLS - 1)];
        return Number.isNaN(o) ? 0 : clamp(o - LIP_SEAL, -0.0015, 0.0025);
      };
      const half = lipCorner.map((corner, c) => (corner * (at(c - 1) + 2 * at(c) + at(c + 1))) / 8);
      for (const [lip, way] of [[0, 1], [1, -1]]) {
        lipRows[lip].forEach((row, r) => row.forEach((v, c) => { canonicalRest[v * 3 + 1] += way * LIP_FOLLOWS[r] * half[c]; }));
      }
    }
  }

  /**
   * Hardly any light gets in where the lips lie against each other: without that shade the line between them is a
   * scratch. Each point of a lip gets its way along the lip to that line in mm, and how near the lips are there.
   * The way is what the shader interpolates, since the points themselves are millimetres apart.
   */
  function shadeLips() {
    const p = canonicalExpr;
    // A blink or a look moves no lip
    let moved = false;
    for (let i = 0; i < lipPoints.length; i++) {
      const v = p[lipPoints[i]];
      if (lipWas[i] !== v) { lipWas[i] = v; moved = true; }
    }
    if (!moved) return;
    const gaps = [0, 0, 0, 0, 0], along = [0, 0, 0, 0, 0];
    for (let lip = 0; lip < 2; lip++) {
      const rows = lipRows[lip];
      for (let c = 0; c < LIP_COLS; c++) {
        let least = Infinity;
        for (let r = 0; r < rows.length; r++) {
          gaps[r] = lipGap(p, lip, r, c) ?? 0.004;
          least = Math.min(least, gaps[r]);
          if (r) {
            const a = rows[r][c] * 3, b = rows[r - 1][c] * 3;
            along[r] = along[r - 1] + Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
          }
        }
        // The line: coming from outside, where the other lip is first as near as it gets
        const level = Math.max(least, 0) + 0.00015;
        let line = along[rows.length - 1];
        for (let r = rows.length - 1; r > 0; r--) {
          if (gaps[r] > level && gaps[r - 1] <= level) {
            line = along[r - 1] + ((level - gaps[r - 1]) / (gaps[r] - gaps[r - 1])) * (along[r] - along[r - 1]);
            break;
          }
        }
        const near = lipCorner[c] * (1 - smoothstep(0.0003, LIP_SHADE, least));
        for (let r = 0; r < rows.length; r++) {
          for (const i of lipDrawn.get(rows[r][c])) {
            lipNear.array[i * 2] = (along[r] - line) * 1000;
            lipNear.array[i * 2 + 1] = near;
          }
        }
      }
    }
    partMeta.skin.finer.mean(lipNear.array, 2);
    lipNear.needsUpdate = true;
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
      lipsNow = lipHeight(rawIdentity, lips) / lips.step;
      canonicalRest.set(meanPos);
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
      seatLids();
      seatLips();
      shapeTeeth(canonicalRest, { ...teethState, seed: asymmetryState.faceSeed });
      placeGroove();

      identityVersion++;
      lidsMoved = lidsRestMoved = true;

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
        const weight = exprWeights[e] * lidsLeft(expressionNames[e]);
        if (Math.abs(weight) >= 1e-6) addExpression(canonicalExpr, e, weight);
      }
      // Fuller lips have more to stretch: a smile, a wide or a pursed mouth thins them
      const mean = (n) => ((exprDict[`${n}_l`] || 0) + (exprDict[`${n}_r`] || 0)) / 2;
      const thinner = 0.45 * Math.max(0, lipsNow) * clamp(mean('lip_corner_puller') + 0.6 * mean('lip_stretcher') + 1.2 * mean('lip_pucker'), 0, 1.2);
      if (thinner > 1e-4) for (let i = 0; i < lipField.length; i++) canonicalExpr[i] -= thinner * lipField[i];
      shadeLips();
      lidsMoved = true;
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

      skinMatCtrl.uniforms.uHeadTurn.value.setFromMatrix4(headMat);
      if (drawGroove) moveGroove(-grooveMm);
      computeCanonicalNormals();
      if (drawGroove) moveGroove(grooveMm);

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
        if (geom !== partMeta.skin.geom) geom.computeBoundingSphere(); // that one has room for every head and pose
      }

      updateBustCap();
      updateEyeTransforms();
      placeLids();
      updateLids();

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

  /** The painter of the skin map (render/skinComposer.js). */
  function setSkinComposer(composer) {
    skinComposer = composer;
    // Where the red of the lips ends in the skin map: the outer row of the upper lip, and back along the lower one.
    // A point on a seam of the map is drawn more than once; the one that lies with the others counts.
    const uv = partMeta.skin.geom.getAttribute('uv');
    const rim = [...lips.upper[lips.upper.length - 1], ...[...lips.lower[lips.lower.length - 1]].reverse()];
    const all = rim.map((o) => lipDrawn.get(o).map((i) => [uv.getX(i), uv.getY(i)]));
    const mid = [0, 1].map((a) => all.flat().map((q) => q[a]).sort((x, y) => x - y)[Math.floor(all.flat().length / 2)]);
    const edge = all.map((qs) => qs.reduce((best, q) => (Math.hypot(q[0] - mid[0], q[1] - mid[1]) < Math.hypot(best[0] - mid[0], best[1] - mid[1]) ? q : best)));
    // The points lie two to three millimetres apart: one more between each two, on the curve through them, or the bow has corners
    const round = (row) => row.flatMap((p, i) => {
      if (i === row.length - 1) return [p];
      const [before, next, after] = [row[Math.max(0, i - 1)], row[i + 1], row[Math.min(row.length - 1, i + 2)]];
      return [p, [0, 1].map((a) => (9 * (p[a] + next[a]) - before[a] - after[a]) / 16)];
    });
    composer.setLipEdge([edge.slice(0, LIP_COLS), edge.slice(LIP_COLS)].flatMap(round));
    skinMatCtrl.setSkinMaps(composer.texture, composer.shine, composer.grain);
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
      ['faceVariation', 0, 1.2],
      ['faceSeed', 0, 1e6],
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

  function setTeeth({ crooked = teethState.crooked, size = teethState.size }) {
    if (crooked === teethState.crooked && size === teethState.size) return;
    Object.assign(teethState, { crooked, size });
    identityDirty = true;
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

  /** A smile has already closed part of the eye, so a blink has less way to go: otherwise the lids cross. */
  function lidsLeft(name) {
    if (!name.startsWith('eyes_closed_')) return 1;
    const side = name.slice(-1);
    return Math.max(0, 1 - 0.37 * (exprDict[`cheek_raiser_${side}`] || 0) - 0.40 * (exprDict[`lid_tightener_${side}`] || 0));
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
      lidsMoved = true;
      // Fast eye-only rigid transform update; doesn't need full vertex LBS!
      if (!identityDirty && !exprDirty && !poseDirty) {
        updateEyeTransforms();
        placeLids();
        updateLids();
        deformVersion++;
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

  function update(appearanceState, keyLightDir, keyLightPower = null) {
    const status = evaluateMesh();
    const state = appearanceState || {};
    lastAppearanceState = { ...state };
    const blinkL = clamp(exprDict.eyes_closed_l || 0, 0, 1);
    const blinkR = clamp(exprDict.eyes_closed_r || 0, 0, 1);

    skinMatCtrl.update(state, exprDict, keyLightDir, null, keyLightPower);
    bustMatCtrl.update(state.pedestalColor ?? state.bustColor ?? '#1b1f27');
    eyeLeftInnerCtrl.update(state, blinkL, keyLightDir);
    eyeRightInnerCtrl.update(state, blinkR, keyLightDir);
    eyeLeftOuterCtrl.update();
    eyeRightOuterCtrl.update();
    const { upperLip, lowerLip } = anchors.landmarks;
    const lipGap = (pos) => pos[upperLip * 3 + 1] - pos[lowerLip * 3 + 1];
    teethMatCtrl.update(exprDict, lipGap(canonicalExpr) - lipGap(canonicalRest), state.teethShade);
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

    const eyeIrisImg = await loadImageIfNeeded(textures?.eyeIris || textures?.eye_iris, './assets/textures/eye_iris.png');

    // Determine active colors/styles (prefer explicit hairOverride, else read live materials in extraGroup)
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
        }
      });
    }
    if (!activeHairColor) activeHairColor = new THREE.Color(appState.hairColor || '#281d18');
    if (!activeBrowColor) activeBrowColor = new THREE.Color(appState.browColor || appState.hairColor || '#34251d');
    if (!activeBeardColor) activeBeardColor = new THREE.Color(appState.stubbleColor || activeHairColor);

    // 1. The skin as it looks without light, drawn by its own shader
    const bakeSkinTexture = () => {
      const S = 1024;
      const flat = skinMatCtrl.createFlatMaterial();
      const mesh = new THREE.Mesh(partMeta.skin.geom, flat);
      mesh.frustumCulled = false;
      // With the expressions in the file its eyes are open at rest, and the veins and lines of a shut lid stay out of the picture
      if (includeMorphs) { shapeLids(canonicalRest, new Float32Array(lidPos.length), [0, 0]); paintLids(); }
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = S;
      canvas.getContext('2d').putImageData(new ImageData(skinComposer.bake(mesh, S), S, S), 0, 0);
      flat.dispose();
      lidsMoved = true; placeLids();
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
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
          const white = clamp(appState.scleraBrightness ?? 0.9, 0.3, 1.2) / 0.9 * 0.55;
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
            const own = eyeCenter.clone().lerp(eyeCol, rim).multiplyScalar(0.55);
            let irR = own.r * (0.38 + (1.42 - 0.38) * sf) + 0.03 * sf;
            let irG = own.g * (0.38 + (1.42 - 0.38) * sf) + 0.035 * sf;
            let irB = own.b * (0.38 + (1.42 - 0.38) * sf) + 0.04 * sf;

            // Warm amber collarette
            const colW = collarette * 0.22;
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
      const cloneGeom = partName === 'skin' ? withGroove(() => srcGeom.clone()) : srcGeom.clone();
      tempGeometries.push(cloneGeom);
      if (partName === 'skin') {
        // Without the points that round off the skin: with all expressions they would double the file
        for (const [name, { array, itemSize }] of Object.entries(cloneGeom.attributes)) cloneGeom.setAttribute(name, new THREE.BufferAttribute(array.slice(0, (pm.numVerts + lidRing.count) * itemSize), itemSize));
        cloneGeom.setIndex(new THREE.BufferAttribute(lidRing.index, 1));
        // The baked picture of the skin has no room for the red corner by the nose and the film of tears
        const { paint, count } = lidRing, colors = new Uint8Array((pm.numVerts + count) * 4).fill(255);
        for (let i = pm.numVerts; i < pm.numVerts + count; i++) if ((i - pm.numVerts) % LID_ROWS < BARE_ROWS) {
          [0.62, 0.36, 0.36].forEach((c, a) => { colors[i * 4 + a] = 255 * (1 - (1 - c) * paint[i * 3 + 1]); });
        }
        cloneGeom.setAttribute('color', new THREE.BufferAttribute(colors, 4, true));
      }
      // Without the expressions in the file the face is written as it looks now
      if (!pm || !includeMorphs) return { geom: cloneGeom, dict: null, influences: null };

      const { renderToOrig, numVerts } = pm;
      const total = cloneGeom.attributes.position.count; // the skin has the ring of the eyelids after its own points
      const lids = partName === 'skin' ? { rest: new Float32Array(total * 3), now: new Float32Array(total * 3), head: new Float32Array(numOrig * 3) } : null;
      // Set base position to posed rest (zero expression) so morphTargetInfluences apply cleanly
      const basePosArr = new Float32Array(total * 3);
      for (let i = 0; i < numVerts; i++) {
        const o3 = renderToOrig[i] * 3;
        const i3 = i * 3;
        basePosArr[i3] = deformedRest[o3];
        basePosArr[i3 + 1] = deformedRest[o3 + 1];
        basePosArr[i3 + 2] = deformedRest[o3 + 2];
      }
      if (lids) {
        shapeLids(canonicalRest, lids.rest, [0, 0]);
        const at = new THREE.Vector3();
        for (let i = numVerts; i < total; i++) at.fromArray(lids.rest, i * 3).applyMatrix4(headMat).toArray(basePosArr, i * 3);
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
        const deltaArr = new Float32Array(total * 3);
        const s = info.scale / 32767;
        lids?.head.set(canonicalRest);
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
          if (lids) { lids.head[orig * 3] += lx; lids.head[orig * 3 + 1] += ly; lids.head[orig * 3 + 2] += lz; }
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
        if (lids) {
          shapeLids(lids.head, lids.now, ['l', 'r'].map((side) => (info.name === `eyes_closed_${side}` ? 1 : 0)));
          for (let i = numVerts * 3; i < total * 3; i += 3) {
            const [x, y, z] = [0, 1, 2].map((a) => { const d = lids.now[i + a] - lids.rest[i + a]; return Math.abs(d) < 3e-5 ? 0 : d; }); // less is not seen, and costs a megabyte
            for (let a = 0; a < 3; a++) deltaArr[i + a] = hm[a] * x + hm[4 + a] * y + hm[8 + a] * z;
          }
        }
        const attr = new THREE.BufferAttribute(deltaArr, 3);
        attr.name = info.name;
        morphPosAttrs.push(attr);
        dict[info.name] = e;
        influences.push(worn[e]);
      }
      // In the file the expressions are only added up, so a squint may have left less for a closed eye to close
      if (lids) lidRing.sides.forEach((side, k) => {
        const [up, low] = ['upper', 'lower'].map((lid) => side.edge[lid][side.edge[lid].length >> 1].point * 3 + 1);
        const closed = dict[`eyes_closed_${k ? 'r' : 'l'}`], open = (a) => a[up] - a[low];
        let left = open(basePosArr);
        morphPosAttrs.forEach((m, e) => { if (e !== closed) left += influences[e] * open(m.array); });
        influences[closed] = clamp(influences[closed], 0, Math.max(0, left / -open(morphPosAttrs[closed].array)));
      });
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
      const enamel = teethMatCtrl.enamel().multiplyScalar(1.15);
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
          vertexColors: true,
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
          const rgb = [mixGray(col.r, 0.40), mixGray(col.g, 0.395), mixGray(col.b, 0.39)];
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
      } else if (n.startsWith('eyewear')) {
        mat = new THREE.MeshStandardMaterial({
          name: { eyewear_lens: 'EyewearLens', eyewear_pad: 'EyewearPad' }[n] || 'EyewearFrame',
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
        // Only what other programs read: our shaders' own values took a megabyte
        const plain = new THREE.BufferGeometry().setIndex(geom.index);
        for (const name of ['position', 'normal', 'uv', 'color']) if (geom.attributes[name]) plain.setAttribute(name, geom.attributes[name]);
        Object.assign(plain, { morphAttributes: geom.morphAttributes, morphTargetsRelative: geom.morphTargetsRelative });
        tempGeometries.push(plain);
        const clone = new THREE.Mesh(plain, toStandardMaterial(obj, hair?.atlas));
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

    const exporter = new GLTFExporter();
    // The expression worn now. The face is written at rest, with this as the weights of its morphs
    const worn = Array.from(exprWeights, (w, e) => w * lidsLeft(expressionNames[e]));
    const put = Array.from(exprWeights);
    const wear = (weights) => {
      expressionNames.forEach((name, e) => { exprWeights[e] = exprDict[name] = weights[e]; });
      exprDirty = true;
      evaluateMesh();
    };
    try {
      try {
        if (includeMorphs) wear(put.map(() => 0));
        cloneHierarchy(group, exportRoot);
      } finally {
        if (includeMorphs) wear(put); // the lids went through every expression for the file
      }
      if (extraGroup) cloneHierarchy(extraGroup, exportRoot);
      if (exportOptions?.eyewear?.visible) cloneHierarchy(exportOptions.eyewear, exportRoot);
      const result = await new Promise((resolve, reject) => {
        exporter.parse(
          exportRoot,
          (res) => resolve(res),
          (err) => reject(err),
          { binary: true }
        );
      });
      return new Blob([sparseMorphs(result)], { type: 'model/gltf-binary' });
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
      meanPos,
      idQ,
      idScales,
      // Age stays at 0 in a fit: how old somebody is shows in the rest of the numbers and in the skin read from the photos
      sliderDefs: sliderDefs.filter((s) => sliderVectors[s.id] && s.id !== 'age'),
      sliderVectors,
      lips,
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
    tears?.dispose();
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
    setSkinComposer,
    getIdentityDetail,
    setAsymmetry,
    setTeeth,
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
    /** The lines the lashes grow from: per eye and lid the points from nose to temple, with the way out (e) and away from the eye (u) in the head's axes. */
    /** The skin as it is drawn, for the checks. */
    getSkinSurface: () => ({ geom: partMeta.skin.geom, lids: [partMeta.skin.numVerts, partMeta.skin.numVerts + lidRing.count] }),
    getLashLines: () => ({ eyes: lidRing.sides.map((side) => ({ ...side.edge, ball: side.ballNow })), paint: lidRing.paint, points: partMeta.skin.geom.attributes.position.array, normals: partMeta.skin.geom.attributes.normal.array }),
    getLandmarksWorld,
    getHeadMatrix,
    getDeformVersion: () => deformVersion,
    // The head's own shape (identity + asymmetry), without expression and pose
    getIdentityOrigVertices: () => canonicalRest,
    /** Counts the shapes the head has had. What was set since the last picture is worked in first, so that the vertices above fit it. */
    getIdentityVersion: () => {
      if (identityDirty) evaluateMesh();
      return identityVersion;
    },
    setPhotoAlbedo,
    clearPhotoAlbedo,
    getPhotoAlbedoState,
    getPhotoFitData,
    bindSkinPoint: (x, y) => bindFrontPoint(basePos, partMeta.skin.renderToOrig, partMeta.skin.indices, x, y),
    exportGLB,
    dispose,
  };
}
