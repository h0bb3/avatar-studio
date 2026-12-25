/**
 * Canonical bilaterally symmetric GNM 3D landmark map (30 core landmarks +
 * optional extended landmarks) verified on the real Google GNM OpenXR Head v4
 * rest mesh.
 *
 * Coordinate convention (GNM canonical rest space, meters):
 *   +X = avatar's LEFT (viewer's RIGHT in a frontal photo)
 *   +Y = UP
 *   +Z = FORWARD (out of the face toward the camera)
 */

/** Head-centered pivot used for weak-perspective yaw/pitch/roll projection. */
export const HEAD_PIVOT = Object.freeze([0.0, 0.270, 0.050]);

/** Per-region default optimizer weights for landmark fitting. */
export const REGION_WEIGHTS = Object.freeze({
  eye: 1.45,
  brow: 1.0,
  nose: 1.35,
  mouth: 1.25,
  chin: 1.2,
  jaw: 0.9,
  cheek: 0.85,
  forehead: 0.75,
  ear: 0.65,
  temple: 0.7,
});

/**
 * 30 bilaterally symmetric canonical GNM landmarks calibrated against MediaPipe
 * 468 Face Mesh landmarks across neutral GNM orthographic & 50mm perspective
 * frontal and 3/4 renders:
 *   - 8 midline landmarks (mirrorName === name, mirrorVertexIndex === vertexIndex)
 *   - 11 left/right symmetric pairs (22 landmarks)
 * All vertex indices are canonical orig-mesh indices (`gnm_mesh.bin` positions)
 * on the outer skin surface (`mouthSock == 0`) with verified mirror error <= 0.25mm.
 */
export const CANONICAL_LANDMARKS = Object.freeze([
  // --- Midline (8) ---
  {
    name: 'forehead',
    region: 'forehead',
    side: 'center',
    vertexIndex: 12352,
    mirrorVertexIndex: 12352,
    mirrorName: 'forehead',
    weight: 0.75,
    source: 'mediapipe_cal_10',
  },
  {
    name: 'glabella',
    region: 'brow',
    side: 'center',
    vertexIndex: 12334,
    mirrorVertexIndex: 12334,
    mirrorName: 'glabella',
    weight: 0.95,
    source: 'mediapipe_cal_9',
  },
  {
    name: 'nose_bridge',
    region: 'nose',
    side: 'center',
    vertexIndex: 12326,
    mirrorVertexIndex: 12326,
    mirrorName: 'nose_bridge',
    weight: 1.25,
    source: 'mediapipe_cal_6',
  },
  {
    name: 'nose_tip',
    region: 'nose',
    side: 'center',
    vertexIndex: 12296,
    mirrorVertexIndex: 12296,
    mirrorName: 'nose_tip',
    weight: 1.5,
    source: 'mediapipe_cal_4',
  },
  {
    name: 'subnasale',
    region: 'nose',
    side: 'center',
    vertexIndex: 12294,
    mirrorVertexIndex: 12294,
    mirrorName: 'subnasale',
    weight: 1.3,
    source: 'mediapipe_cal_2',
  },
  {
    name: 'lip_upper_center',
    region: 'mouth',
    side: 'center',
    vertexIndex: 12276,
    mirrorVertexIndex: 12276,
    mirrorName: 'lip_upper_center',
    weight: 1.3,
    source: 'mediapipe_cal_0',
  },
  {
    name: 'lip_lower_center',
    region: 'mouth',
    side: 'center',
    vertexIndex: 12270,
    mirrorVertexIndex: 12270,
    mirrorName: 'lip_lower_center',
    weight: 1.3,
    source: 'mediapipe_cal_17',
  },
  {
    name: 'chin',
    region: 'chin',
    side: 'center',
    vertexIndex: 12257,
    mirrorVertexIndex: 12257,
    mirrorName: 'chin',
    weight: 1.25,
    source: 'mediapipe_cal_152',
  },

  // --- Eyes (8) ---
  {
    name: 'eye_inner_l',
    region: 'eye',
    side: 'left',
    vertexIndex: 1260,
    mirrorVertexIndex: 7388,
    mirrorName: 'eye_inner_r',
    weight: 1.5,
    source: 'mediapipe_cal_362',
  },
  {
    name: 'eye_inner_r',
    region: 'eye',
    side: 'right',
    vertexIndex: 7388,
    mirrorVertexIndex: 1260,
    mirrorName: 'eye_inner_l',
    weight: 1.5,
    source: 'mediapipe_cal_133',
  },
  {
    name: 'eye_outer_l',
    region: 'eye',
    side: 'left',
    vertexIndex: 6046,
    mirrorVertexIndex: 12174,
    mirrorName: 'eye_outer_r',
    weight: 1.5,
    source: 'mediapipe_cal_263',
  },
  {
    name: 'eye_outer_r',
    region: 'eye',
    side: 'right',
    vertexIndex: 12174,
    mirrorVertexIndex: 6046,
    mirrorName: 'eye_outer_l',
    weight: 1.5,
    source: 'mediapipe_cal_33',
  },
  {
    name: 'eyelid_upper_l',
    region: 'eye',
    side: 'left',
    vertexIndex: 1034,
    mirrorVertexIndex: 7162,
    mirrorName: 'eyelid_upper_r',
    weight: 1.3,
    source: 'mediapipe_cal_386',
  },
  {
    name: 'eyelid_upper_r',
    region: 'eye',
    side: 'right',
    vertexIndex: 7162,
    mirrorVertexIndex: 1034,
    mirrorName: 'eyelid_upper_l',
    weight: 1.3,
    source: 'mediapipe_cal_159',
  },
  {
    name: 'eyelid_lower_l',
    region: 'eye',
    side: 'left',
    vertexIndex: 1022,
    mirrorVertexIndex: 7150,
    mirrorName: 'eyelid_lower_r',
    weight: 1.3,
    source: 'mediapipe_cal_374',
  },
  {
    name: 'eyelid_lower_r',
    region: 'eye',
    side: 'right',
    vertexIndex: 7150,
    mirrorVertexIndex: 1022,
    mirrorName: 'eyelid_lower_l',
    weight: 1.3,
    source: 'mediapipe_cal_145',
  },

  // --- Brows (6) ---
  {
    name: 'brow_inner_l',
    region: 'brow',
    side: 'left',
    vertexIndex: 1302,
    mirrorVertexIndex: 7430,
    mirrorName: 'brow_inner_r',
    weight: 1.0,
    source: 'mediapipe_cal_336',
  },
  {
    name: 'brow_inner_r',
    region: 'brow',
    side: 'right',
    vertexIndex: 7430,
    mirrorVertexIndex: 1302,
    mirrorName: 'brow_inner_l',
    weight: 1.0,
    source: 'mediapipe_cal_107',
  },
  {
    name: 'brow_peak_l',
    region: 'brow',
    side: 'left',
    vertexIndex: 1319,
    mirrorVertexIndex: 7447,
    mirrorName: 'brow_peak_r',
    weight: 1.05,
    source: 'mediapipe_cal_334',
  },
  {
    name: 'brow_peak_r',
    region: 'brow',
    side: 'right',
    vertexIndex: 7447,
    mirrorVertexIndex: 1319,
    mirrorName: 'brow_peak_l',
    weight: 1.05,
    source: 'mediapipe_cal_105',
  },
  {
    name: 'brow_outer_l',
    region: 'brow',
    side: 'left',
    vertexIndex: 1563,
    mirrorVertexIndex: 7691,
    mirrorName: 'brow_outer_r',
    weight: 1.0,
    source: 'mediapipe_cal_300',
  },
  {
    name: 'brow_outer_r',
    region: 'brow',
    side: 'right',
    vertexIndex: 7691,
    mirrorVertexIndex: 1563,
    mirrorName: 'brow_outer_l',
    weight: 1.0,
    source: 'mediapipe_cal_70',
  },

  // --- Nose Alae (2) ---
  {
    name: 'nose_ala_l',
    region: 'nose',
    side: 'left',
    vertexIndex: 5170,
    mirrorVertexIndex: 11298,
    mirrorName: 'nose_ala_r',
    weight: 1.35,
    source: 'mediapipe_cal_358',
  },
  {
    name: 'nose_ala_r',
    region: 'nose',
    side: 'right',
    vertexIndex: 11298,
    mirrorVertexIndex: 5170,
    mirrorName: 'nose_ala_l',
    weight: 1.35,
    source: 'mediapipe_cal_129',
  },

  // --- Mouth Corners (2) ---
  {
    name: 'mouth_corner_l',
    region: 'mouth',
    side: 'left',
    vertexIndex: 4555,
    mirrorVertexIndex: 10683,
    mirrorName: 'mouth_corner_r',
    weight: 1.35,
    source: 'mediapipe_cal_291',
  },
  {
    name: 'mouth_corner_r',
    region: 'mouth',
    side: 'right',
    vertexIndex: 10683,
    mirrorVertexIndex: 4555,
    mirrorName: 'mouth_corner_l',
    weight: 1.35,
    source: 'mediapipe_cal_61',
  },

  // --- Cheeks / Zygoma (2) ---
  {
    name: 'cheek_l',
    region: 'cheek',
    side: 'left',
    vertexIndex: 3880,
    mirrorVertexIndex: 10008,
    mirrorName: 'cheek_r',
    weight: 0.75,
    source: 'mediapipe_cal_352',
  },
  {
    name: 'cheek_r',
    region: 'cheek',
    side: 'right',
    vertexIndex: 10008,
    mirrorVertexIndex: 3880,
    mirrorName: 'cheek_l',
    weight: 0.75,
    source: 'mediapipe_cal_123',
  },

  // --- Jaw / Gonion (2) ---
  {
    name: 'jaw_gonion_l',
    region: 'jaw',
    side: 'left',
    vertexIndex: 719,
    mirrorVertexIndex: 6847,
    mirrorName: 'jaw_gonion_r',
    weight: 0.75,
    source: 'mediapipe_cal_397',
  },
  {
    name: 'jaw_gonion_r',
    region: 'jaw',
    side: 'right',
    vertexIndex: 6847,
    mirrorVertexIndex: 719,
    mirrorName: 'jaw_gonion_l',
    weight: 0.75,
    source: 'mediapipe_cal_172',
  },
]);

/**
 * Optional extended symmetric landmarks (lip midpoints, jaw mid, temple, ears)
 * calibrated to MediaPipe 468 Face Mesh indices.
 */
export const EXTENDED_LANDMARKS = Object.freeze([
  {
    name: 'lip_upper_mid_l',
    region: 'mouth',
    side: 'left',
    vertexIndex: 4606,
    mirrorVertexIndex: 10734,
    mirrorName: 'lip_upper_mid_r',
    weight: 1.0,
    source: 'mediapipe_cal_267',
  },
  {
    name: 'lip_upper_mid_r',
    region: 'mouth',
    side: 'right',
    vertexIndex: 10734,
    mirrorVertexIndex: 4606,
    mirrorName: 'lip_upper_mid_l',
    weight: 1.0,
    source: 'mediapipe_cal_37',
  },
  {
    name: 'lip_lower_mid_l',
    region: 'mouth',
    side: 'left',
    vertexIndex: 4584,
    mirrorVertexIndex: 10712,
    mirrorName: 'lip_lower_mid_r',
    weight: 1.0,
    source: 'mediapipe_cal_314',
  },
  {
    name: 'lip_lower_mid_r',
    region: 'mouth',
    side: 'right',
    vertexIndex: 10712,
    mirrorVertexIndex: 4584,
    mirrorName: 'lip_lower_mid_l',
    weight: 1.0,
    source: 'mediapipe_cal_84',
  },
  {
    name: 'jaw_mid_l',
    region: 'jaw',
    side: 'left',
    vertexIndex: 1896,
    mirrorVertexIndex: 8024,
    mirrorName: 'jaw_mid_r',
    weight: 0.65,
    source: 'mediapipe_cal_365',
  },
  {
    name: 'jaw_mid_r',
    region: 'jaw',
    side: 'right',
    vertexIndex: 8024,
    mirrorVertexIndex: 1896,
    mirrorName: 'jaw_mid_l',
    weight: 0.65,
    source: 'mediapipe_cal_136',
  },
  {
    name: 'temple_l',
    region: 'temple',
    side: 'left',
    vertexIndex: 1648,
    mirrorVertexIndex: 7776,
    mirrorName: 'temple_r',
    weight: 0.35,
    source: 'mediapipe_cal_389',
  },
  {
    name: 'temple_r',
    region: 'temple',
    side: 'right',
    vertexIndex: 7776,
    mirrorVertexIndex: 1648,
    mirrorName: 'temple_l',
    weight: 0.35,
    source: 'mediapipe_cal_162',
  },
  {
    name: 'ear_l',
    region: 'ear',
    side: 'left',
    vertexIndex: 2395,
    mirrorVertexIndex: 8523,
    mirrorName: 'ear_r',
    weight: 0.65,
    source: 'anchors.landmarks.earLeft',
  },
  {
    name: 'ear_r',
    region: 'ear',
    side: 'right',
    vertexIndex: 8523,
    mirrorVertexIndex: 2395,
    mirrorName: 'ear_l',
    weight: 0.65,
    source: 'anchors.landmarks.earRight',
  },
]);

export const ALL_LANDMARKS = Object.freeze([...CANONICAL_LANDMARKS, ...EXTENDED_LANDMARKS]);

export const LANDMARK_BY_NAME = Object.freeze(
  Object.fromEntries(ALL_LANDMARKS.map((lm) => [lm.name, lm]))
);

export const MIRROR_PAIRS = Object.freeze(
  CANONICAL_LANDMARKS.filter((lm) => lm.side === 'left').map((lm) => [lm.name, lm.mirrorName])
);

export const EXTENDED_MIRROR_PAIRS = Object.freeze(
  EXTENDED_LANDMARKS.filter((lm) => lm.side === 'left').map((lm) => [lm.name, lm.mirrorName])
);

export function getLandmarkByName(name) {
  return LANDMARK_BY_NAME[name] || null;
}

export function getLandmarkVertexIndex(name) {
  const lm = LANDMARK_BY_NAME[name];
  return lm ? lm.vertexIndex : -1;
}

export function getLandmarkNames(includeExtended = false) {
  const src = includeExtended ? ALL_LANDMARKS : CANONICAL_LANDMARKS;
  return src.map((lm) => lm.name);
}

/**
 * Extract 3D positions dictionary `{ name: [x, y, z] }` from a canonical
 * GNM positions Float32Array (length numVerts * 3).
 */
export function getCanonicalLandmarkPositions(positions, defs = CANONICAL_LANDMARKS) {
  const out = {};
  for (const lm of defs) {
    const o = lm.vertexIndex * 3;
    out[lm.name] = [positions[o], positions[o + 1], positions[o + 2]];
  }
  return out;
}

/**
 * Pack 3D positions for the ordered landmark definitions into a flat Float32Array.
 */
export function extractLandmarkCoords3D(positions, defs = CANONICAL_LANDMARKS) {
  const out = new Float32Array(defs.length * 3);
  for (let i = 0; i < defs.length; i++) {
    const o = defs[i].vertexIndex * 3;
    const d = i * 3;
    out[d] = positions[o];
    out[d + 1] = positions[o + 1];
    out[d + 2] = positions[o + 2];
  }
  return out;
}

/**
 * Build a 3x3 rotation matrix (row-major array of 9) matching Three.js Euler `'YXZ'`:
 * R = Ry(yaw) * Rx(pitch) * Rz(roll).
 */
export function buildRotationYXZ(yaw = 0, pitch = 0, roll = 0, out = new Float64Array(9)) {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cx = Math.cos(pitch);
  const sx = Math.sin(pitch);
  const cz = Math.cos(roll);
  const sz = Math.sin(roll);

  // R = Ry * Rx * Rz
  out[0] = cy * cz + sy * sx * sz;
  out[1] = cz * sy * sx - cy * sz;
  out[2] = cx * sy;
  out[3] = cx * sz;
  out[4] = cx * cz;
  out[5] = -sx;
  out[6] = cy * sx * sz - cz * sy;
  out[7] = sy * sz + cy * cz * sx;
  out[8] = cy * cx;
  return out;
}

/**
 * Project a 3D GNM point (meters) into 2D image pixel space using a scaled
 * weak-perspective or pinhole-perspective camera pose
 * `{ scale, yaw, pitch, roll, tx, ty, invD? }`.
 * When `invD` (1 / camera distance in meters) is 0 or omitted, this reduces
 * to exact weak-perspective projection.
 * Matches a camera facing the avatar from +Z:
 *   +X (avatar left) -> +x_px (viewer right)
 *   +Y (up)          -> -y_px (image up)
 */
export function projectLandmarkWeakPerspective(pos3, pose, pivot = HEAD_PIVOT, rotBuf = null) {
  const R = rotBuf || buildRotationYXZ(pose.yaw, pose.pitch, pose.roll);
  const px = pos3[0] - pivot[0];
  const py = pos3[1] - pivot[1];
  const pz = pos3[2] - pivot[2];
  const rx = R[0] * px + R[1] * py + R[2] * pz;
  const ry = R[3] * px + R[4] * py + R[5] * pz;
  const rz = R[6] * px + R[7] * py + R[8] * pz;
  const invD = pose.invD || 0;
  const pf = invD > 0 ? 1 / Math.max(0.25, 1 - rz * invD) : 1;
  const s = (pose.scale || 1) * pf;
  return {
    x: s * rx + (pose.tx || 0),
    y: -s * ry + (pose.ty || 0),
    z: rz,
    pf,
  };
}

/**
 * Verify bilateral X-mirror symmetry of landmark definitions against the GNM rest mesh
 * and optional `mirrorIndices` table.
 */
export function verifyMirrorSymmetry(basePos, mirrorIndices = null, defs = CANONICAL_LANDMARKS) {
  const pairs = [];
  const midline = [];
  let maxErrorMm = 0;
  let allMirrorIndicesMatch = true;

  for (const lm of defs) {
    const a = lm.vertexIndex;
    const b = lm.mirrorVertexIndex;
    if (mirrorIndices && mirrorIndices[a] !== b) {
      allMirrorIndicesMatch = false;
    }
    const ax = basePos[a * 3];
    const ay = basePos[a * 3 + 1];
    const az = basePos[a * 3 + 2];
    const bx = basePos[b * 3];
    const by = basePos[b * 3 + 1];
    const bz = basePos[b * 3 + 2];
    const errMm = Math.hypot(ax + bx, ay - by, az - bz) * 1000;
    if (errMm > maxErrorMm) maxErrorMm = errMm;
    if (lm.side === 'center') {
      midline.push({ name: lm.name, vertexIndex: a, mirrorErrorMm: errMm });
    } else if (lm.side === 'left') {
      pairs.push({
        left: lm.name,
        right: lm.mirrorName,
        leftIndex: a,
        rightIndex: b,
        mirrorErrorMm: errMm,
      });
    }
  }

  return {
    count: defs.length,
    midlineCount: midline.length,
    pairCount: pairs.length,
    maxErrorMm,
    allMirrorIndicesMatch,
    allValid: allMirrorIndicesMatch && maxErrorMm < 0.5,
    midline,
    pairs,
  };
}
