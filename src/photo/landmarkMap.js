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
 * 30 bilaterally symmetric canonical GNM landmarks:
 *   - 8 midline landmarks (mirrorName === name, mirrorVertexIndex === vertexIndex)
 *   - 11 left/right symmetric pairs (22 landmarks)
 * All vertex indices are canonical orig-mesh indices (`gnm_mesh.bin` positions)
 * on the outer skin surface (`mouthSock == 0`) with verified mirror error <= 0.20mm.
 */
export const CANONICAL_LANDMARKS = Object.freeze([
  // --- Midline (8) ---
  {
    name: 'forehead',
    region: 'forehead',
    side: 'center',
    vertexIndex: 12339,
    mirrorVertexIndex: 12339,
    mirrorName: 'forehead',
    weight: 0.75,
    source: 'anchors.landmarks.forehead',
  },
  {
    name: 'glabella',
    region: 'brow',
    side: 'center',
    vertexIndex: 12337,
    mirrorVertexIndex: 12337,
    mirrorName: 'glabella',
    weight: 0.95,
    source: 'gnm_midline',
  },
  {
    name: 'nose_bridge',
    region: 'nose',
    side: 'center',
    vertexIndex: 12323,
    mirrorVertexIndex: 12323,
    mirrorName: 'nose_bridge',
    weight: 1.25,
    source: 'anchors.landmarks.noseBridge',
  },
  {
    name: 'nose_tip',
    region: 'nose',
    side: 'center',
    vertexIndex: 12296,
    mirrorVertexIndex: 12296,
    mirrorName: 'nose_tip',
    weight: 1.5,
    source: 'anchors.landmarks.noseTip',
  },
  {
    name: 'subnasale',
    region: 'nose',
    side: 'center',
    vertexIndex: 12298,
    mirrorVertexIndex: 12298,
    mirrorName: 'subnasale',
    weight: 1.3,
    source: 'gnm_midline',
  },
  {
    name: 'lip_upper_center',
    region: 'mouth',
    side: 'center',
    vertexIndex: 12272,
    mirrorVertexIndex: 12272,
    mirrorName: 'lip_upper_center',
    weight: 1.3,
    source: 'anchors.landmarks.upperLip',
  },
  {
    name: 'lip_lower_center',
    region: 'mouth',
    side: 'center',
    vertexIndex: 12284,
    mirrorVertexIndex: 12284,
    mirrorName: 'lip_lower_center',
    weight: 1.3,
    source: 'anchors.landmarks.lowerLip',
  },
  {
    name: 'chin',
    region: 'chin',
    side: 'center',
    vertexIndex: 12256,
    mirrorVertexIndex: 12256,
    mirrorName: 'chin',
    weight: 1.25,
    source: 'anchors.landmarks.chin',
  },

  // --- Eyes (8) ---
  {
    name: 'eye_inner_l',
    region: 'eye',
    side: 'left',
    vertexIndex: 6094,
    mirrorVertexIndex: 12222,
    mirrorName: 'eye_inner_r',
    weight: 1.5,
    source: 'anchors.lashes.upper_left[0]',
  },
  {
    name: 'eye_inner_r',
    region: 'eye',
    side: 'right',
    vertexIndex: 12222,
    mirrorVertexIndex: 6094,
    mirrorName: 'eye_inner_l',
    weight: 1.5,
    source: 'anchors.lashes.upper_right[0]',
  },
  {
    name: 'eye_outer_l',
    region: 'eye',
    side: 'left',
    vertexIndex: 6126,
    mirrorVertexIndex: 12254,
    mirrorName: 'eye_outer_r',
    weight: 1.5,
    source: 'anchors.lashes.upper_left[last]',
  },
  {
    name: 'eye_outer_r',
    region: 'eye',
    side: 'right',
    vertexIndex: 12254,
    mirrorVertexIndex: 6126,
    mirrorName: 'eye_outer_l',
    weight: 1.5,
    source: 'anchors.lashes.upper_right[last]',
  },
  {
    name: 'eyelid_upper_l',
    region: 'eye',
    side: 'left',
    vertexIndex: 6119,
    mirrorVertexIndex: 12247,
    mirrorName: 'eyelid_upper_r',
    weight: 1.3,
    source: 'anchors.lashes.upper_left[peak]',
  },
  {
    name: 'eyelid_upper_r',
    region: 'eye',
    side: 'right',
    vertexIndex: 12247,
    mirrorVertexIndex: 6119,
    mirrorName: 'eyelid_upper_l',
    weight: 1.3,
    source: 'anchors.lashes.upper_right[peak]',
  },
  {
    name: 'eyelid_lower_l',
    region: 'eye',
    side: 'left',
    vertexIndex: 6106,
    mirrorVertexIndex: 12234,
    mirrorName: 'eyelid_lower_r',
    weight: 1.3,
    source: 'anchors.lashes.lower_left[bottom]',
  },
  {
    name: 'eyelid_lower_r',
    region: 'eye',
    side: 'right',
    vertexIndex: 12234,
    mirrorVertexIndex: 6106,
    mirrorName: 'eyelid_lower_l',
    weight: 1.3,
    source: 'anchors.lashes.lower_right[bottom]',
  },

  // --- Brows (6) ---
  {
    name: 'brow_inner_l',
    region: 'brow',
    side: 'left',
    vertexIndex: 1549,
    mirrorVertexIndex: 7677,
    mirrorName: 'brow_inner_r',
    weight: 1.0,
    source: 'anchors.brows.left[0]',
  },
  {
    name: 'brow_inner_r',
    region: 'brow',
    side: 'right',
    vertexIndex: 7677,
    mirrorVertexIndex: 1549,
    mirrorName: 'brow_inner_l',
    weight: 1.0,
    source: 'anchors.brows.right[0]',
  },
  {
    name: 'brow_peak_l',
    region: 'brow',
    side: 'left',
    vertexIndex: 957,
    mirrorVertexIndex: 7085,
    mirrorName: 'brow_peak_r',
    weight: 1.05,
    source: 'anchors.brows.left[mid]',
  },
  {
    name: 'brow_peak_r',
    region: 'brow',
    side: 'right',
    vertexIndex: 7085,
    mirrorVertexIndex: 957,
    mirrorName: 'brow_peak_l',
    weight: 1.05,
    source: 'anchors.brows.right[mid]',
  },
  {
    name: 'brow_outer_l',
    region: 'brow',
    side: 'left',
    vertexIndex: 1544,
    mirrorVertexIndex: 7672,
    mirrorName: 'brow_outer_r',
    weight: 1.0,
    source: 'anchors.brows.left[last]',
  },
  {
    name: 'brow_outer_r',
    region: 'brow',
    side: 'right',
    vertexIndex: 7672,
    mirrorVertexIndex: 1544,
    mirrorName: 'brow_outer_l',
    weight: 1.0,
    source: 'anchors.brows.right[last]',
  },

  // --- Nose Alae (2) ---
  {
    name: 'nose_ala_l',
    region: 'nose',
    side: 'left',
    vertexIndex: 477,
    mirrorVertexIndex: 6605,
    mirrorName: 'nose_ala_r',
    weight: 1.35,
    source: 'gnm_ala',
  },
  {
    name: 'nose_ala_r',
    region: 'nose',
    side: 'right',
    vertexIndex: 6605,
    mirrorVertexIndex: 477,
    mirrorName: 'nose_ala_l',
    weight: 1.35,
    source: 'gnm_ala',
  },

  // --- Mouth Corners (2) ---
  {
    name: 'mouth_corner_l',
    region: 'mouth',
    side: 'left',
    vertexIndex: 4044,
    mirrorVertexIndex: 10172,
    mirrorName: 'mouth_corner_r',
    weight: 1.35,
    source: 'anchors.landmarks.mouthLeft',
  },
  {
    name: 'mouth_corner_r',
    region: 'mouth',
    side: 'right',
    vertexIndex: 10172,
    mirrorVertexIndex: 4044,
    mirrorName: 'mouth_corner_l',
    weight: 1.35,
    source: 'anchors.landmarks.mouthRight',
  },

  // --- Cheeks / Zygoma (2) ---
  {
    name: 'cheek_l',
    region: 'cheek',
    side: 'left',
    vertexIndex: 1473,
    mirrorVertexIndex: 7601,
    mirrorName: 'cheek_r',
    weight: 0.9,
    source: 'gnm_zygoma',
  },
  {
    name: 'cheek_r',
    region: 'cheek',
    side: 'right',
    vertexIndex: 7601,
    mirrorVertexIndex: 1473,
    mirrorName: 'cheek_l',
    weight: 0.9,
    source: 'gnm_zygoma',
  },

  // --- Jaw / Gonion (2) ---
  {
    name: 'jaw_gonion_l',
    region: 'jaw',
    side: 'left',
    vertexIndex: 2610,
    mirrorVertexIndex: 8738,
    mirrorName: 'jaw_gonion_r',
    weight: 0.95,
    source: 'gnm_gonion',
  },
  {
    name: 'jaw_gonion_r',
    region: 'jaw',
    side: 'right',
    vertexIndex: 8738,
    mirrorVertexIndex: 2610,
    mirrorName: 'jaw_gonion_l',
    weight: 0.95,
    source: 'gnm_gonion',
  },
]);

/**
 * Optional extended symmetric landmarks (lip midpoints, jaw mid, temple, ears)
 * that photoFitter / detectors can supply when visible (e.g. profiles or dense sets).
 */
export const EXTENDED_LANDMARKS = Object.freeze([
  {
    name: 'lip_upper_mid_l',
    region: 'mouth',
    side: 'left',
    vertexIndex: 4679,
    mirrorVertexIndex: 10807,
    mirrorName: 'lip_upper_mid_r',
    weight: 1.0,
    source: 'gnm_lip',
  },
  {
    name: 'lip_upper_mid_r',
    region: 'mouth',
    side: 'right',
    vertexIndex: 10807,
    mirrorVertexIndex: 4679,
    mirrorName: 'lip_upper_mid_l',
    weight: 1.0,
    source: 'gnm_lip',
  },
  {
    name: 'lip_lower_mid_l',
    region: 'mouth',
    side: 'left',
    vertexIndex: 4691,
    mirrorVertexIndex: 10819,
    mirrorName: 'lip_lower_mid_r',
    weight: 1.0,
    source: 'gnm_lip',
  },
  {
    name: 'lip_lower_mid_r',
    region: 'mouth',
    side: 'right',
    vertexIndex: 10819,
    mirrorVertexIndex: 4691,
    mirrorName: 'lip_lower_mid_l',
    weight: 1.0,
    source: 'gnm_lip',
  },
  {
    name: 'jaw_mid_l',
    region: 'jaw',
    side: 'left',
    vertexIndex: 3871,
    mirrorVertexIndex: 9999,
    mirrorName: 'jaw_mid_r',
    weight: 0.85,
    source: 'gnm_jaw',
  },
  {
    name: 'jaw_mid_r',
    region: 'jaw',
    side: 'right',
    vertexIndex: 9999,
    mirrorVertexIndex: 3871,
    mirrorName: 'jaw_mid_l',
    weight: 0.85,
    source: 'gnm_jaw',
  },
  {
    name: 'temple_l',
    region: 'temple',
    side: 'left',
    vertexIndex: 3667,
    mirrorVertexIndex: 9795,
    mirrorName: 'temple_r',
    weight: 0.7,
    source: 'gnm_temple',
  },
  {
    name: 'temple_r',
    region: 'temple',
    side: 'right',
    vertexIndex: 9795,
    mirrorVertexIndex: 3667,
    mirrorName: 'temple_l',
    weight: 0.7,
    source: 'gnm_temple',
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
 * Project a 3D GNM point (meters) into 2D image pixel space using a weak-perspective
 * camera pose `{ scale, yaw, pitch, roll, tx, ty }`.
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
  const s = pose.scale || 1;
  return {
    x: s * rx + (pose.tx || 0),
    y: -s * ry + (pose.ty || 0),
    z: rz,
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
