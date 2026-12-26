/**
 * Self-hosted MediaPipe Face Landmarker detector (Apache 2.0, zero CDN requests).
 *
 * Loads `@mediapipe/tasks-vision` WASM runtime and `face_landmarker.task` from
 * `./assets/mediapipe/` lazily on first photo detection.
 *
 * Also supports explicit `options.landmarks2D` passthrough for deterministic
 * tests or manual overrides.
 *
 * When no face is detected by MediaPipe, returns `{ detected: false, landmarks2D: [], confidence: 0 }`
 * instead of hallucinating fixed-proportion fallback landmarks.
 */
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { getLandmarkByName } from './landmarkMap.js';

const VIEW_HINT_YAW = Object.freeze({
  front: 0,
  threeQuarterL: -0.55,
  threeQuarterR: 0.55,
  profileL: -1.22,
  profileR: 1.22,
});

// Mapping from GNM canonical/extended landmark names -> MediaPipe 468 Face Mesh indices.
// Convention: avatar's LEFT (*_l) is at +X (viewer's RIGHT in a frontal photo).
export const MEDIAPIPE_TO_GNM = Object.freeze({
  // Midline
  forehead: [10],
  glabella: [9],
  nose_bridge: [6],
  nose_tip: [4],
  subnasale: [2],
  lip_upper_center: [0],
  lip_lower_center: [17],
  chin: [152],

  // Eyes (avatar LEFT = viewer RIGHT = MP 362/263/386/374)
  eye_inner_l: [362],
  eye_inner_r: [133],
  eye_outer_l: [263],
  eye_outer_r: [33],
  eyelid_upper_l: [386],
  eyelid_upper_r: [159],
  eyelid_lower_l: [374],
  eyelid_lower_r: [145],

  // Brows
  brow_inner_l: [336],
  brow_inner_r: [107],
  brow_peak_l: [334],
  brow_peak_r: [105],
  brow_outer_l: [300],
  brow_outer_r: [70],

  // Nose alae
  nose_ala_l: [358],
  nose_ala_r: [129],

  // Mouth
  mouth_corner_l: [291],
  mouth_corner_r: [61],
  lip_upper_mid_l: [267],
  lip_upper_mid_r: [37],
  lip_lower_mid_l: [314],
  lip_lower_mid_r: [84],

  // Cheeks, jaw & temples
  cheek_l: [352],
  cheek_r: [123],
  jaw_gonion_l: [397],
  jaw_gonion_r: [172],
  jaw_mid_l: [365],
  jaw_mid_r: [136],
  temple_l: [389],
  temple_r: [162],
});

// Landmarks on the far side of the face become occluded at large yaw angles
const OCCLUDABLE_REGIONS = new Set(['cheek', 'jaw', 'temple', 'ear']);
// Silhouette contour points whose 3D surface position slides with viewing angle
const SILHOUETTE_LANDMARKS = new Set([
  'cheek_l',
  'cheek_r',
  'jaw_gonion_l',
  'jaw_gonion_r',
  'jaw_mid_l',
  'jaw_mid_r',
  'temple_l',
  'temple_r',
]);

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

let landmarkerPromise = null;
let cachedBaseUrl = null;

function resolveAssetsBase(customBase) {
  if (customBase) return customBase.replace(/\/+$/, '');
  if (typeof globalThis.location?.href === 'string') {
    return new URL('./assets/mediapipe', globalThis.location.href).href.replace(/\/+$/, '');
  }
  return './assets/mediapipe';
}

export async function getFaceLandmarker(options = {}) {
  const baseUrl = resolveAssetsBase(options.assetsBaseUrl);
  if (landmarkerPromise && cachedBaseUrl === baseUrl) {
    return landmarkerPromise;
  }
  cachedBaseUrl = baseUrl;
  landmarkerPromise = (async () => {
    const vision = await FilesetResolver.forVisionTasks(`${baseUrl}/wasm`);
    return FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: `${baseUrl}/face_landmarker.task`,
        delegate: options.delegate || 'CPU',
      },
      runningMode: 'IMAGE',
      numFaces: 1,
      minFaceDetectionConfidence: options.minFaceDetectionConfidence ?? 0.45,
      minFacePresenceConfidence: options.minFacePresenceConfidence ?? 0.45,
      minTrackingConfidence: 0.45,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    });
  })().catch((err) => {
    landmarkerPromise = null;
    cachedBaseUrl = null;
    throw err;
  });
  return landmarkerPromise;
}

/**
 * Load an Image / Canvas / ImageBitmap / Blob / File / data URL / ImageData
 * into `{ data: Uint8ClampedArray, width, height }`.
 */
export async function loadImageData(input) {
  if (!input) {
    throw new Error('loadImageData: missing image input');
  }
  if (input.data && input.width > 0 && input.height > 0) {
    return {
      data: input.data instanceof Uint8ClampedArray ? input.data : new Uint8ClampedArray(input.data),
      width: input.width,
      height: input.height,
    };
  }
  if (typeof document === 'undefined') {
    throw new Error('loadImageData: DOM canvas is unavailable in this environment');
  }

  let source = input;
  let revokeUrl = null;

  if (typeof input === 'string') {
    source = await new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Failed to decode image URL/dataURL'));
      img.src = input;
    });
  } else if (typeof Blob !== 'undefined' && input instanceof Blob) {
    if (typeof createImageBitmap === 'function') {
      source = await createImageBitmap(input);
    } else {
      const url = URL.createObjectURL(input);
      revokeUrl = url;
      source = await new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error('Failed to decode image Blob'));
        img.src = url;
      });
    }
  }

  try {
    const w = source.naturalWidth || source.videoWidth || source.width;
    const h = source.naturalHeight || source.videoHeight || source.height;
    if (!w || !h) {
      throw new Error('loadImageData: invalid image dimensions');
    }
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(source, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    return { data: imgData.data, width: w, height: h };
  } finally {
    if (revokeUrl) URL.revokeObjectURL(revokeUrl);
  }
}

/**
 * Normalize explicit `landmarks2D` passed as either an array of
 * `{ name, x, y, weight? }` or a dictionary `{ [name]: { x, y, weight? } | [x, y] }`.
 */
export function normalizeLandmarks2D(rawLandmarks, width = 0, height = 0) {
  const out = [];
  const entries = Array.isArray(rawLandmarks)
    ? rawLandmarks
    : rawLandmarks && typeof rawLandmarks === 'object'
      ? Object.entries(rawLandmarks).map(([name, val]) =>
          Array.isArray(val) ? { name, x: val[0], y: val[1] } : { name, ...val },
        )
      : [];

  for (const item of entries) {
    if (!item || typeof item.name !== 'string') continue;
    const def = getLandmarkByName(item.name);
    const x = Number(item.x);
    const y = Number(item.y);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    const weight =
      item.weight !== undefined && Number.isFinite(Number(item.weight))
        ? Math.max(0, Number(item.weight))
        : def
          ? def.weight
          : 1.0;
    const clampedX = width > 0 ? clamp(x, -width * 0.25, width * 1.25) : x;
    const clampedY = height > 0 ? clamp(y, -height * 0.25, height * 1.25) : y;
    out.push({ name: item.name, x: clampedX, y: clampedY, weight });
  }
  return out;
}

function bboxFromLandmarks(landmarks, width, height) {
  if (!landmarks.length) return null;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const lm of landmarks) {
    if (lm.x < minX) minX = lm.x;
    if (lm.y < minY) minY = lm.y;
    if (lm.x > maxX) maxX = lm.x;
    if (lm.y > maxY) maxY = lm.y;
  }
  const padX = Math.max(4, (maxX - minX) * 0.14);
  const padY = Math.max(4, (maxY - minY) * 0.14);
  const x = width > 0 ? Math.max(0, minX - padX) : minX - padX;
  const y = height > 0 ? Math.max(0, minY - padY) : minY - padY;
  const x2 = width > 0 ? Math.min(width, maxX + padX) : maxX + padX;
  const y2 = height > 0 ? Math.min(height, maxY + padY) : maxY + padY;
  return { x, y, width: Math.max(1, x2 - x), height: Math.max(1, y2 - y) };
}

function estimateYawFromLandmarks(landmarks) {
  const byName = new Map(landmarks.map((l) => [l.name, l]));
  const el = byName.get('eye_outer_l');
  const er = byName.get('eye_outer_r');
  const nt = byName.get('nose_tip');
  if (!el || !er || !nt) return 0;
  const midX = 0.5 * (el.x + er.x);
  const span = Math.max(1e-3, Math.abs(el.x - er.x));
  // Nose shifted viewer-right (+X) means avatar turned left (+yaw in YXZ).
  return clamp(((nt.x - midX) / span) * 1.4, -1.35, 1.35);
}

/** Extract yaw (radians, + = avatar turns left / viewer right) from MediaPipe 4x4 column-major matrix. */
function yawFromMatrix(matrixData) {
  if (!matrixData || matrixData.length < 16) return null;
  // Column-major 4x4: forward Z axis is column 2 = (m[8], m[9], m[10])
  const zx = matrixData[8];
  const zz = matrixData[10];
  if (!Number.isFinite(zx) || !Number.isFinite(zz)) return null;
  const yaw = Math.atan2(zx, zz);
  return clamp(yaw, -1.45, 1.45);
}

function viewHintToYaw(viewHint) {
  if (!viewHint || viewHint === 'auto') return null;
  const val = VIEW_HINT_YAW[viewHint];
  return Number.isFinite(val) ? val : null;
}

function imageDataToCanvas(imageData) {
  const canvas = document.createElement('canvas');
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  const ctx = canvas.getContext('2d');
  const arr =
    imageData.data instanceof Uint8ClampedArray
      ? imageData.data
      : new Uint8ClampedArray(imageData.data);
  ctx.putImageData(new ImageData(arr, imageData.width, imageData.height), 0, 0);
  return canvas;
}

/**
 * Detect face bbox, yaw estimate, and mapped GNM landmarks using self-hosted
 * MediaPipe Face Landmarker. Never hallucinates landmarks on empty/non-face images.
 */
export async function detectFace(input, options = {}) {
  const viewYawSeed = viewHintToYaw(options.viewHint);

  // Fast path: explicit landmarks2D passthrough (works in Node & browser)
  const hasExplicit =
    options.landmarks2D &&
    (Array.isArray(options.landmarks2D)
      ? options.landmarks2D.length > 0
      : Object.keys(options.landmarks2D).length > 0);
  if (hasExplicit) {
    const imgW = input?.width || options.width || 0;
    const imgH = input?.height || options.height || 0;
    const landmarks2D = normalizeLandmarks2D(options.landmarks2D, imgW, imgH);
    const bbox = bboxFromLandmarks(landmarks2D, imgW, imgH);
    const yawEst = Number.isFinite(options.yawEst)
      ? Number(options.yawEst)
      : viewYawSeed !== null
        ? viewYawSeed
        : estimateYawFromLandmarks(landmarks2D);
    return {
      detected: landmarks2D.length >= 4,
      bbox,
      yawEst,
      landmarks2D,
      confidence: landmarks2D.length >= 4 ? 1.0 : 0,
      width: imgW,
      height: imgH,
      source: 'explicit',
    };
  }

  const imageData = await loadImageData(input);
  const { width, height } = imageData;
  if (typeof document === 'undefined') {
    return {
      detected: false,
      bbox: null,
      yawEst: viewYawSeed ?? 0,
      landmarks2D: [],
      confidence: 0,
      width,
      height,
      source: 'mediapipe',
      reason: 'DOM/WASM runtime unavailable in Node.',
    };
  }

  const landmarker = await getFaceLandmarker(options);
  const canvas = imageDataToCanvas(imageData);
  let mpResult = landmarker.detect(canvas);
  let face = mpResult?.faceLandmarks?.[0];
  let cropRect = { x: 0, y: 0, w: 1, h: 1 };

  // Half-body portraits can place the face too small for single-pass detection;
  // retry on 3 overlapping portrait crops and map landmarks back into full-image pixel space.
  if (!face || face.length < 468) {
    const retryCrops = [
      [0.175, 0.0, 0.65, 0.65],
      [0.25, 0.02, 0.50, 0.50],
      [0.20, 0.15, 0.60, 0.60],
    ];
    for (const [cx, cy, cw, ch] of retryCrops) {
      const sx = Math.max(0, Math.round(cx * width));
      const sy = Math.max(0, Math.round(cy * height));
      const sw = Math.max(1, Math.min(width - sx, Math.round(cw * width)));
      const sh = Math.max(1, Math.min(height - sy, Math.round(ch * height)));
      const cropCanvas = document.createElement('canvas');
      cropCanvas.width = sw;
      cropCanvas.height = sh;
      cropCanvas.getContext('2d').drawImage(canvas, sx, sy, sw, sh, 0, 0, sw, sh);
      const retryResult = landmarker.detect(cropCanvas);
      const retryFace = retryResult?.faceLandmarks?.[0];
      if (retryFace && retryFace.length >= 468) {
        mpResult = retryResult;
        face = retryFace;
        cropRect = { x: sx / width, y: sy / height, w: sw / width, h: sh / height };
        break;
      }
    }
  }

  if (!face || face.length < 468) {
    return {
      detected: false,
      bbox: null,
      yawEst: viewYawSeed ?? 0,
      landmarks2D: [],
      confidence: 0,
      width,
      height,
      source: 'mediapipe',
      reason: 'No face detected in photo.',
    };
  }

  const mat = mpResult?.facialTransformationMatrixes?.[0]?.data;
  const matYaw = yawFromMatrix(mat);
  const blendCats = mpResult?.faceBlendshapes?.[0]?.categories || [];
  let smileL = 0;
  let smileR = 0;
  let jawOpen = 0;
  for (const cat of blendCats) {
    if (cat.categoryName === 'mouthSmileLeft') smileL = cat.score || 0;
    else if (cat.categoryName === 'mouthSmileRight') smileR = cat.score || 0;
    else if (cat.categoryName === 'jawOpen') jawOpen = cat.score || 0;
  }
  const smileScore = 0.5 * (smileL + smileR);
  const hasExpression = smileScore > 0.35 || jawOpen > 0.14;
  const exprDampRegions = new Set(['mouth', 'cheek', 'jaw']);
  const preliminaryLm = [];
  for (const [name, indices] of Object.entries(MEDIAPIPE_TO_GNM)) {
    let sx = 0;
    let sy = 0;
    let c = 0;
    for (const idx of indices) {
      const pt = face[idx];
      if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue;
      sx += (cropRect.x + pt.x * cropRect.w) * width;
      sy += (cropRect.y + pt.y * cropRect.h) * height;
      c++;
    }
    if (!c) continue;
    preliminaryLm.push({ name, x: sx / c, y: sy / c });
  }

  const lmYaw = estimateYawFromLandmarks(preliminaryLm);
  const yawEst = Number.isFinite(options.yawEst)
    ? Number(options.yawEst)
    : viewYawSeed !== null
      ? viewYawSeed
      : matYaw !== null
        ? matYaw
        : lmYaw;

  // Down-weight / omit occluded far-side & view-shifting silhouette landmarks on turned views
  const absYaw = Math.abs(yawEst);
  const farSide = yawEst > 0.30 ? 'left' : yawEst < -0.30 ? 'right' : null;
  const landmarks2D = [];

  for (const pt of preliminaryLm) {
    const def = getLandmarkByName(pt.name);
    let w = def?.weight ?? 1.0;
    if (farSide && def?.side === farSide) {
      if (OCCLUDABLE_REGIONS.has(def.region) && absYaw > 0.35) {
        // Omit far-side occluded cheek/jaw/temple landmarks completely
        continue;
      }
      if (absYaw > 0.85) {
        continue;
      }
      w *= absYaw > 0.55 ? 0.20 : 0.45;
    }
    if (SILHOUETTE_LANDMARKS.has(pt.name) && absYaw > 0.25) {
      // MediaPipe silhouette points (352/123/397/172/365/136/389/162) shift with yaw
      w *= 0.35;
    }
    // Down-weight smile/open-mouth-affected landmarks so expressions don't warp neutral resting shape
    if (hasExpression && exprDampRegions.has(def?.region)) {
      w *= 0.25;
    }
    landmarks2D.push({
      name: pt.name,
      x: clamp(pt.x, -width * 0.25, width * 1.25),
      y: clamp(pt.y, -height * 0.25, height * 1.25),
      weight: w,
    });
  }

  const bbox = bboxFromLandmarks(landmarks2D, width, height);
  // Confidence combines valid landmark coverage and frontal/3-quarter usability
  const coverageScore = clamp(landmarks2D.length / 30, 0, 1);
  const angleScore = absYaw > 1.15 ? 0.35 : absYaw > 0.80 ? 0.72 : 1.0;
  const confidence = Number((clamp(0.4 + 0.6 * coverageScore, 0, 1) * angleScore).toFixed(3));

  return {
    detected: landmarks2D.length >= 8,
    bbox,
    yawEst,
    landmarks2D,
    confidence,
    width,
    height,
    source: 'mediapipe',
    rawCount: face.length,
    // Every face point in full-image pixels, the last ten on the irises.
    points478: face.map((pt) => [
      (cropRect.x + pt.x * cropRect.w) * width,
      (cropRect.y + pt.y * cropRect.h) * height,
    ]),
    expressions: {
      smileScore: Number(smileScore.toFixed(3)),
      jawOpen: Number(jawOpen.toFixed(3)),
    },
    viewHint: options.viewHint || 'auto',
  };
}
