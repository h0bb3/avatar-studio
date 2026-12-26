/**
 * Multi-view UV albedo projector with software z-buffer visibility testing,
 * `pow(max(0, dot(N, V)), 3)` view weighting, 1st-order `a + b·N` delighting
 * per photo, and feathered anatomical UV alpha blending.
 *
 * Exports both a pure pixel-buffer API (`projectPhotosToBuffer`, Node-safe)
 * and the browser `THREE.CanvasTexture` wrapper (`projectPhotosToAlbedo`).
 */
import * as THREE from 'three';
import { HEAD_PIVOT, buildRotationYXZ } from './landmarkMap.js';
import { solveLinearSystem } from './photoFitter.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function srgbToLinear(cByte) {
  const c = clamp(cByte / 255, 0, 1);
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

// Exact Fitzpatrick I-VI sRGB stops matching src/render/skinShader.js SKIN_STOPS
const SKIN_SHADER_STOPS = [
  { t: 0.0, r: 0xf2, g: 0xdd, b: 0xd3 },
  { t: 0.2, r: 0xe6, g: 0xc0, b: 0xaa },
  { t: 0.4, r: 0xd0, g: 0x9f, b: 0x80 },
  { t: 0.6, r: 0xaf, g: 0x7a, b: 0x57 },
  { t: 0.8, r: 0x7a, g: 0x4d, b: 0x34 },
  { t: 1.0, r: 0x45, g: 0x29, b: 0x1c },
];

function sampleSkinShaderBaseLinear(tone, undertone = 'neutral') {
  const t = clamp(tone ?? 0.36, 0, 1);
  let i = 0;
  while (i < SKIN_SHADER_STOPS.length - 2 && t > SKIN_SHADER_STOPS[i + 1].t) i++;
  const a = SKIN_SHADER_STOPS[i];
  const b = SKIN_SHADER_STOPS[i + 1];
  const f = clamp((t - a.t) / (b.t - a.t), 0, 1);
  let r = srgbToLinear(a.r) * (1 - f) + srgbToLinear(b.r) * f;
  let g = srgbToLinear(a.g) * (1 - f) + srgbToLinear(b.g) * f;
  let bl = srgbToLinear(a.b) * (1 - f) + srgbToLinear(b.b) * f;
  if (undertone === 'warm') {
    r *= 1.055; g *= 1.01; bl *= 0.89;
  } else if (undertone === 'cool') {
    r *= 1.01; g *= 0.965; bl *= 1.07;
  } else if (undertone === 'olive') {
    r *= 0.96; g *= 1.035; bl *= 0.885;
  }
  return [clamp(r, 0.01, 1), clamp(g, 0.01, 1), clamp(bl, 0.01, 1)];
}

function linearToSrgbByte(v) {
  const c = clamp(v, 0, 1);
  const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  return clamp(Math.round(s * 255), 0, 255);
}

/** Deform canonical GNM rest positions using exact semantic slider PCA vectors. */
export function deformCanonicalPositions(gnmData, sliders = {}, detail = null, expressions = null) {
  const { basePos, idQ, idScales, sliderDefs, sliderVectors } = gnmData;
  const out = new Float32Array(basePos);
  if (!idQ || !idScales || !sliderDefs || !sliderVectors) return out;

  const K = idScales.length;
  const stride = basePos.length;
  const raw = new Float64Array(K);
  if (detail) raw.set(detail);
  for (const def of sliderDefs) {
    const val = Number(sliders[def.id]) || 0;
    if (Math.abs(val) < 1e-7) continue;
    const vec = sliderVectors[def.id];
    if (!vec) continue;
    for (let k = 0; k < Math.min(K, vec.length); k++) raw[k] += val * vec[k];
  }
  for (let k = 0; k < K; k++) {
    if (Math.abs(raw[k]) < 1e-7) continue;
    const w = (raw[k] * idScales[k]) / 32767;
    const qBase = k * stride;
    for (let i = 0; i < stride; i++) out[i] += w * idQ[qBase + i];
  }
  // What the face does at rest in the photos
  for (const [name, weight] of Object.entries(expressions || {})) {
    const info = gnmData.expressions.find((e) => e.name === name);
    for (let i = info?.offset ?? 0; i < (info?.offset ?? 0) + (info?.count ?? 0); i++) {
      for (let a = 0; a < 3; a++) out[gnmData.exprIndices[i] * 3 + a] += (weight * gnmData.exprDeltas[i * 3 + a] * info.scale) / 32767;
    }
  }
  return out;
}

/** Compute smooth per-orig-vertex normals for the GNM skin mesh. */
export function computeSkinNormals(pos, skinR2O, skinIdx) {
  const norm = new Float32Array(pos.length);
  for (let t = 0; t < skinIdx.length; t += 3) {
    const a = skinR2O[skinIdx[t]];
    const b = skinR2O[skinIdx[t + 1]];
    const c = skinR2O[skinIdx[t + 2]];
    const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
    const e1x = pos[b * 3] - ax, e1y = pos[b * 3 + 1] - ay, e1z = pos[b * 3 + 2] - az;
    const e2x = pos[c * 3] - ax, e2y = pos[c * 3 + 1] - ay, e2z = pos[c * 3 + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    for (const v of [a, b, c]) {
      const o = v * 3;
      norm[o] += nx;
      norm[o + 1] += ny;
      norm[o + 2] += nz;
    }
  }
  for (let i = 0; i < norm.length; i += 3) {
    const l = Math.hypot(norm[i], norm[i + 1], norm[i + 2]);
    if (l > 1e-10) {
      norm[i] /= l;
      norm[i + 1] /= l;
      norm[i + 2] /= l;
    } else {
      norm[i] = 0;
      norm[i + 1] = 0;
      norm[i + 2] = 1;
    }
  }
  return norm;
}

/** Rasterize a per-photo weak-perspective z-buffer storing max camera-space Z. */
function buildPhotoZBuffer(pos, skinR2O, skinIdx, pose, width, height, zSize, pivot) {
  const zBuf = new Float32Array(zSize * zSize);
  zBuf.fill(-1e9);
  const R = buildRotationYXZ(pose.yaw, pose.pitch, pose.roll);
  const s = pose.scale;
  const tx = pose.tx;
  const ty = pose.ty;
  const invD = pose.invD || 0;
  const sx = zSize / Math.max(1, width);
  const sy = zSize / Math.max(1, height);

  const numOrig = pos.length / 3;
  const pxArr = new Float32Array(numOrig);
  const pyArr = new Float32Array(numOrig);
  const pzArr = new Float32Array(numOrig);

  for (let i = 0; i < numOrig; i++) {
    const o = i * 3;
    const x = pos[o] - pivot[0];
    const y = pos[o + 1] - pivot[1];
    const z = pos[o + 2] - pivot[2];
    const rx = R[0] * x + R[1] * y + R[2] * z;
    const ry = R[3] * x + R[4] * y + R[5] * z;
    const rz = R[6] * x + R[7] * y + R[8] * z;
    const pf = invD > 0 ? 1 / Math.max(0.25, 1 - rz * invD) : 1;
    pxArr[i] = (s * pf * rx + tx) * sx;
    pyArr[i] = (-s * pf * ry + ty) * sy;
    pzArr[i] = rz;
  }

  for (let t = 0; t < skinIdx.length; t += 3) {
    const a = skinR2O[skinIdx[t]];
    const b = skinR2O[skinIdx[t + 1]];
    const c = skinR2O[skinIdx[t + 2]];

    const ax = pxArr[a], ay = pyArr[a], az = pzArr[a];
    const bx = pxArr[b], by = pyArr[b], bz = pzArr[b];
    const cx = pxArr[c], cy = pyArr[c], cz = pzArr[c];

    const denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(denom) < 1e-6) continue;
    const invD = 1 / denom;

    const minX = Math.max(0, Math.floor(Math.min(ax, bx, cx)));
    const maxX = Math.min(zSize - 1, Math.ceil(Math.max(ax, bx, cx)));
    const minY = Math.max(0, Math.floor(Math.min(ay, by, cy)));
    const maxY = Math.min(zSize - 1, Math.ceil(Math.max(ay, by, cy)));
    if (minX > maxX || minY > maxY) continue;

    for (let y = minY; y <= maxY; y++) {
      const py = y + 0.5;
      const row = y * zSize;
      for (let x = minX; x <= maxX; x++) {
        const px = x + 0.5;
        const w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * invD;
        const w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * invD;
        const w2 = 1 - w0 - w1;
        if (w0 < -0.001 || w1 < -0.001 || w2 < -0.001) continue;
        const z = w0 * az + w1 * bz + w2 * cz;
        if (z > zBuf[row + x]) zBuf[row + x] = z;
      }
    }
  }
  return { zBuf, zSize, sx, sy, rot: R };
}

/**
 * How much of a photo is covered by spectacles, 0 to 1 per z-buffer cell. `points`
 * lie on the frame. The margin also takes the frame's own narrow shadow.
 */
function frameMask(points, pose, { zSize, sx, sy, rot: R }, pivot) {
  const mask = new Float32Array(zSize * zSize);
  const [rx, ry] = [0.005 * pose.scale * sx, 0.005 * pose.scale * sy];
  for (let i = 0; i < points.length; i += 3) {
    const [x, y, z] = [points[i] - pivot[0], points[i + 1] - pivot[1], points[i + 2] - pivot[2]];
    const pf = 1 / Math.max(0.25, 1 - (R[6] * x + R[7] * y + R[8] * z) * (pose.invD || 0));
    const cx = (pose.scale * pf * (R[0] * x + R[1] * y + R[2] * z) + pose.tx) * sx;
    const cy = (-pose.scale * pf * (R[3] * x + R[4] * y + R[5] * z) + pose.ty) * sy;
    for (let v = Math.max(0, Math.floor(cy - ry)); v <= Math.min(zSize - 1, cy + ry); v++) {
      for (let u = Math.max(0, Math.floor(cx - rx)); u <= Math.min(zSize - 1, cx + rx); u++) {
        const c = 1 - smoothstep(0.45, 1, Math.hypot((u + 0.5 - cx) / rx, (v + 0.5 - cy) / ry));
        if (c > mask[v * zSize + u]) mask[v * zSize + u] = c;
      }
    }
  }
  return mask;
}

function coverAt({ covered, zSize, sx, sy }, x, y) {
  if (!covered) return 0;
  const [u, v] = [clamp(x * sx - 0.5, 0, zSize - 1.001), clamp(y * sy - 0.5, 0, zSize - 1.001)];
  const [i, j] = [Math.floor(u), Math.floor(v)];
  const row = (k) => covered[k * zSize + i] * (1 - u + i) + covered[k * zSize + i + 1] * (u - i);
  return row(j) * (1 - v + j) + row(j + 1) * (v - j);
}

/** Bilinearly sample RGBA photo in linear RGB space. */
function samplePhotoLinear(imageData, x, y, out) {
  const { data, width, height } = imageData;
  const cx = clamp(x, 0, width - 1);
  const cy = clamp(y, 0, height - 1);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;

  const i00 = (y0 * width + x0) * 4;
  const i10 = (y0 * width + x1) * 4;
  const i01 = (y1 * width + x0) * 4;
  const i11 = (y1 * width + x1) * 4;

  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  out[0] =
    w00 * srgbToLinear(data[i00]) +
    w10 * srgbToLinear(data[i10]) +
    w01 * srgbToLinear(data[i01]) +
    w11 * srgbToLinear(data[i11]);
  out[1] =
    w00 * srgbToLinear(data[i00 + 1]) +
    w10 * srgbToLinear(data[i10 + 1]) +
    w01 * srgbToLinear(data[i01 + 1]) +
    w11 * srgbToLinear(data[i11 + 1]);
  out[2] =
    w00 * srgbToLinear(data[i00 + 2]) +
    w10 * srgbToLinear(data[i10 + 2]) +
    w01 * srgbToLinear(data[i01 + 2]) +
    w11 * srgbToLinear(data[i11 + 2]);
}

/** Sample hairline mask channels (flipY=true convention). */
function sampleHairlineMask(maskData, u, v, out) {
  if (!maskData || !maskData.data) {
    out[0] = 0;
    out[1] = 0;
    out[2] = 0;
    return;
  }
  const { data, width, height } = maskData;
  const x = clamp(Math.floor(u * (width - 1)), 0, width - 1);
  const y = clamp(Math.floor((1 - v) * (height - 1)), 0, height - 1);
  const i = (y * width + x) * 4;
  out[0] = data[i] / 255;
  out[1] = data[i + 1] / 255;
  out[2] = data[i + 2] / 255;
}

/**
 * Compute coverage metrics from a projected RGBA pixel buffer.
 * `coverage` = fraction of pixels with alpha >= 128 across the full buffer.
 */
export function computeAlbedoCoverage(pixels, width, height) {
  const total = width * height;
  let opaqueCount = 0;
  let anyAlpha = 0;
  let alphaSum = 0;
  for (let i = 0; i < total; i++) {
    const a = pixels[i * 4 + 3];
    if (a >= 128) opaqueCount++;
    if (a > 4) anyAlpha++;
    alphaSum += a / 255;
  }
  return {
    atlasCoverage: total > 0 ? opaqueCount / total : 0,
    nonzeroCoverage: total > 0 ? anyAlpha / total : 0,
    meanAlpha: total > 0 ? alphaSum / total : 0,
    opaqueTexels: opaqueCount,
    totalTexels: total,
  };
}

/**
 * Pure Node/browser projector that builds a delighted `size x size` sRGB RGBA
 * pixel buffer from 1-10 fitted photos.
 */
export function projectPhotosToBuffer(photos, poses, gnmData, options = {}) {
  const size = options.size ?? 1024;
  const zSize = options.zBufferSize ?? 384;
  const delight = options.delight !== false;
  const pivot = options.pivot || HEAD_PIVOT;
  const zEps = options.zEps ?? 0.0045; // 4.5 mm visibility tolerance
  const allowedIndices = Array.isArray(options.acceptedPhotoIndices)
    ? new Set(options.acceptedPhotoIndices)
    : null;
  const perPhotoErrors = Array.isArray(options.perPhotoErrors) ? options.perPhotoErrors : null;
  const maxProjectError = options.maxProjectError ?? 0.048;
  const maxProjectYaw = options.maxProjectYaw ?? 1.05; // ~60 deg; never smear extreme side profiles
  // Adaptive reflectance match gain:
  // Bright studio renders scale down (~0.68..0.75) while darker/flash real photos stay near 0.90..1.15
  // so light-tan skin is never crushed to dark brown when re-lit by PBR + ACES.
  const explicitGain = Number.isFinite(options.albedoGain) ? options.albedoGain : null;
  const targetSkinTone = Number.isFinite(options.skinTone) ? clamp(options.skinTone, 0, 1) : null;
  const targetUndertone = options.undertone || 'neutral';
  const hasExplicitGain = explicitGain !== null;
  const defaultGain = hasExplicitGain ? explicitGain : 0.68;

  const {
    basePos,
    skinRenderToOrig,
    skinUvs,
    skinIndices,
    mouthSock,
    hairlineMaskData,
  } = gnmData;

  const fittedSliders = options.sliders || gnmData.fittedSliders || {};
  const deformedPos = deformCanonicalPositions(gnmData, fittedSliders, options.identityDetail, options.restingFace);
  const deformedNorm = computeSkinNormals(deformedPos, skinRenderToOrig, skinIndices);

  const validPhotos = [];
  for (let i = 0; i < Math.min(10, photos.length); i++) {
    if (allowedIndices && !allowedIndices.has(i)) continue;
    if (perPhotoErrors && Number.isFinite(perPhotoErrors[i]) && perPhotoErrors[i] > maxProjectError) continue;
    const photo = photos[i];
    const pose = poses[i];
    if (!photo?.imageData?.data || !pose) continue;
    if (Math.abs(pose.yaw || 0) > maxProjectYaw) continue;
    const zInfo = buildPhotoZBuffer(
      deformedPos,
      skinRenderToOrig,
      skinIndices,
      pose,
      photo.imageData.width,
      photo.imageData.height,
      zSize,
      pivot
    );
    validPhotos.push({
      index: i,
      photo,
      imageData: photo.imageData,
      pose,
      weight: photo.weight !== undefined ? Math.max(0.05, Number(photo.weight)) : 1.0,
      hasSmileOrOpenMouth: (photo.expressions?.smileScore || 0) > 0.30 || (photo.expressions?.jawOpen || 0) > 0.12,
      ...zInfo,
      covered: options.framePoints ? frameMask(options.framePoints, pose, zInfo, pivot) : null,
      // 1st-order `a + b·N` delighting normal equations (4x4 for R, G, B)
      ata: new Float64Array(16),
      atbR: new Float64Array(4),
      atbG: new Float64Array(4),
      atbB: new Float64Array(4),
      sumW: 0,
      fitR: [0.35, 0, 0, 0],
      fitG: [0.25, 0, 0, 0],
      fitB: [0.20, 0, 0, 0],
      baseMean: [0.35, 0.25, 0.20],
    });
  }

  const totalPx = size * size;
  const pixels = new Uint8ClampedArray(totalPx * 4);
  if (!validPhotos.length) {
    return {
      pixels,
      width: size,
      height: size,
      coverage: 0,
      photoCount: 0,
      stats: { atlasCoverage: 0, faceCoverage: 0, eligibleFaceTexels: 0, coveredFaceTexels: 0 },
    };
  }

  // Per-texel geometry cache stored directly on rasterized UV atlas
  const texMask = new Uint8Array(totalPx);       // 1 = inside skin UV triangle
  const texAlpha = new Float32Array(totalPx);    // feathered anatomical UV alpha
  const texPos = new Float32Array(totalPx * 3);  // deformed 3D position
  const texNorm = new Float32Array(totalPx * 3); // deformed 3D normal
  const texFaceEligible = new Uint8Array(totalPx);
  const texScalp = new Float32Array(totalPx); // where hair may grow, when the avatar is bald

  const hlSample = new Float32Array(3);
  const rgbTmp = new Float32Array(3);

  // Pass 1: Rasterize skin UV triangles into the atlas with anatomical feather mask
  for (let t = 0; t < skinIndices.length; t += 3) {
    const ia = skinIndices[t];
    const ib = skinIndices[t + 1];
    const ic = skinIndices[t + 2];

    const oa = skinRenderToOrig[ia];
    const ob = skinRenderToOrig[ib];
    const oc = skinRenderToOrig[ic];

    // flipY=true => row 0 is v=1 (top)
    const ax = skinUvs[ia * 2] * (size - 1);
    const ay = (1 - skinUvs[ia * 2 + 1]) * (size - 1);
    const bx = skinUvs[ib * 2] * (size - 1);
    const by = (1 - skinUvs[ib * 2 + 1]) * (size - 1);
    const cx = skinUvs[ic * 2] * (size - 1);
    const cy = (1 - skinUvs[ic * 2 + 1]) * (size - 1);

    const denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(denom) < 1e-6) continue;
    const invD = 1 / denom;

    const minX = Math.max(0, Math.floor(Math.min(ax, bx, cx)));
    const maxX = Math.min(size - 1, Math.ceil(Math.max(ax, bx, cx)));
    const minY = Math.max(0, Math.floor(Math.min(ay, by, cy)));
    const maxY = Math.min(size - 1, Math.ceil(Math.max(ay, by, cy)));

    const msA = mouthSock ? mouthSock[ia] : 0;
    const msB = mouthSock ? mouthSock[ib] : 0;
    const msC = mouthSock ? mouthSock[ic] : 0;

    for (let y = minY; y <= maxY; y++) {
      const py = y + 0.5;
      const row = y * size;
      for (let x = minX; x <= maxX; x++) {
        const px = x + 0.5;
        const w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * invD;
        const w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * invD;
        const w2 = 1 - w0 - w1;
        if (w0 < -0.002 || w1 < -0.002 || w2 < -0.002) continue;

        const ti = row + x;
        const t3 = ti * 3;
        const wx = w0 * deformedPos[oa * 3] + w1 * deformedPos[ob * 3] + w2 * deformedPos[oc * 3];
        const wy = w0 * deformedPos[oa * 3 + 1] + w1 * deformedPos[ob * 3 + 1] + w2 * deformedPos[oc * 3 + 1];
        const wz = w0 * deformedPos[oa * 3 + 2] + w1 * deformedPos[ob * 3 + 2] + w2 * deformedPos[oc * 3 + 2];

        const rpx = w0 * basePos[oa * 3] + w1 * basePos[ob * 3] + w2 * basePos[oc * 3];
        const rpy = w0 * basePos[oa * 3 + 1] + w1 * basePos[ob * 3 + 1] + w2 * basePos[oc * 3 + 1];
        const rpz = w0 * basePos[oa * 3 + 2] + w1 * basePos[ob * 3 + 2] + w2 * basePos[oc * 3 + 2];

        let nx = w0 * deformedNorm[oa * 3] + w1 * deformedNorm[ob * 3] + w2 * deformedNorm[oc * 3];
        let ny = w0 * deformedNorm[oa * 3 + 1] + w1 * deformedNorm[ob * 3 + 1] + w2 * deformedNorm[oc * 3 + 1];
        let nz = w0 * deformedNorm[oa * 3 + 2] + w1 * deformedNorm[ob * 3 + 2] + w2 * deformedNorm[oc * 3 + 2];
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl;
        ny /= nl;
        nz /= nl;

        const ms = w0 * msA + w1 * msB + w2 * msC;
        const u = (x + 0.5) / size;
        const v = 1 - (y + 0.5) / size;
        sampleHairlineMask(hairlineMaskData, u, v, hlSample);

        // Feathered anatomical exclusion mask:
        //  - mouth interior (mouthSock)
        //  - nostril cavities (hairlineMask.b)
        //  - hairline / crown scalp (hairlineMask.r or high Y fallback)
        //  - ears (outer |x| behind z=0.025)
        //  - lower neck & back of head
        const mouthFade = 1 - smoothstep(0.05, 0.25, ms);
        const nostrilFade = 1 - smoothstep(0.06, 0.45, hlSample[2]);
        const hairline = hairlineMaskData
          ? 1 - smoothstep(0.18, 0.72, Math.max(hlSample[0], hlSample[1] * 0.9))
          : 1 - smoothstep(0.352, 0.376, rpy);
        const hairlineFade = options.bald ? 1 - smoothstep(0.38, 0.41, rpy) : hairline;
        if (options.bald) texScalp[ti] = 1 - hairline;
        const earFade = 1 - smoothstep(0.068, 0.085, Math.abs(rpx)) * (1 - smoothstep(0.008, 0.036, rpz));
        const neckFade = smoothstep(0.165, 0.205, rpy);
        const backFade = smoothstep(-0.015, 0.035, rpz);
        const maskA = mouthFade * nostrilFade * hairlineFade * earFade * neckFade * backFade;

        texMask[ti] = 1;
        texAlpha[ti] = maskA;
        texPos[t3] = wx;
        texPos[t3 + 1] = wy;
        texPos[t3 + 2] = wz;
        texNorm[t3] = nx;
        texNorm[t3 + 1] = ny;
        texNorm[t3 + 2] = nz;
        if (maskA > 0.35 && rpz > 0.045 && rpy > 0.195 && rpy < 0.355 && Math.abs(rpx) < 0.072) {
          texFaceEligible[ti] = 1;
        }
      }
    }
  }

  // Pass 2: Accumulate 1st-order `a + b·N` linear least-squares stats per photo
  if (delight) {
    // Subsample every 2nd pixel in X & Y for fast, accurate delighting regression
    for (let y = 0; y < size; y += 2) {
      const row = y * size;
      for (let x = 0; x < size; x += 2) {
        const ti = row + x;
        if (!texMask[ti] || texAlpha[ti] < 0.25) continue;
        const t3 = ti * 3;
        const px = texPos[t3] - pivot[0];
        const py = texPos[t3 + 1] - pivot[1];
        const pz = texPos[t3 + 2] - pivot[2];
        const wnx = texNorm[t3];
        const wny = texNorm[t3 + 1];
        const wnz = texNorm[t3 + 2];

        for (const vp of validPhotos) {
          const R = vp.rot;
          const rx = R[0] * px + R[1] * py + R[2] * pz;
          const ry = R[3] * px + R[4] * py + R[5] * pz;
          const rz = R[6] * px + R[7] * py + R[8] * pz;
          const ncz = R[6] * wnx + R[7] * wny + R[8] * wnz;
          if (ncz <= 0.14) continue;

          const invD = vp.pose.invD || 0;
          const pf = invD > 0 ? 1 / Math.max(0.25, 1 - rz * invD) : 1;
          const uPx = vp.pose.scale * pf * rx + vp.pose.tx;
          const vPx = -vp.pose.scale * pf * ry + vp.pose.ty;
          if (uPx < 1 || uPx >= vp.imageData.width - 1 || vPx < 1 || vPx >= vp.imageData.height - 1) continue;

          const zx = clamp(Math.floor(uPx * vp.sx), 0, vp.zSize - 1);
          const zy = clamp(Math.floor(vPx * vp.sy), 0, vp.zSize - 1);
          if (rz < vp.zBuf[zy * vp.zSize + zx] - zEps) continue;

          const w = Math.pow(ncz, 3) * vp.weight * texAlpha[ti] * (1 - coverAt(vp, uPx, vPx));
          if (w < 0.01) continue;

          samplePhotoLinear(vp.imageData, uPx, vPx, rgbTmp);
          const basis = [1, wnx, wny, wnz];
          for (let a = 0; a < 4; a++) {
            const wa = w * basis[a];
            vp.atbR[a] += wa * rgbTmp[0];
            vp.atbG[a] += wa * rgbTmp[1];
            vp.atbB[a] += wa * rgbTmp[2];
            for (let b = a; b < 4; b++) vp.ata[a * 4 + b] += wa * basis[b];
          }
          vp.sumW += w;
        }
      }
    }

    // Solve 4x4 delighting systems per photo and compute shared target frontal baseline
    const target = [0, 0, 0];
    let totalPhotoW = 0;
    for (const vp of validPhotos) {
      if (vp.sumW < 2.0) continue;
      for (let a = 0; a < 4; a++) {
        for (let b = 0; b < a; b++) vp.ata[a * 4 + b] = vp.ata[b * 4 + a];
      }
      const ridge = 0.08 * vp.sumW;
      vp.ata[0] += 1e-4;
      vp.ata[5] += ridge;
      vp.ata[10] += ridge;
      vp.ata[15] += ridge;

      vp.fitR = Array.from(solveLinearSystem(vp.ata, vp.atbR, 4));
      vp.fitG = Array.from(solveLinearSystem(vp.ata, vp.atbG, 4));
      vp.fitB = Array.from(solveLinearSystem(vp.ata, vp.atbB, 4));

      // Neutral frontal skin baseline (normal ~ (0, 0, 1))
      vp.baseMean = [
        clamp(vp.fitR[0] + vp.fitR[3], 0.04, 0.95),
        clamp(vp.fitG[0] + vp.fitG[3], 0.04, 0.95),
        clamp(vp.fitB[0] + vp.fitB[3], 0.04, 0.95),
      ];
      const front = (f) => f[0] + f[3];
      vp.skinLum = 0.2126 * front(vp.fitR) + 0.7152 * front(vp.fitG) + 0.0722 * front(vp.fitB); // unclamped, for dim photos
      target[0] += vp.baseMean[0] * vp.sumW;
      target[1] += vp.baseMean[1] * vp.sumW;
      target[2] += vp.baseMean[2] * vp.sumW;
      totalPhotoW += vp.sumW;
    }

    if (totalPhotoW > 0) {
      target[0] /= totalPhotoW;
      target[1] /= totalPhotoW;
      target[2] /= totalPhotoW;
      for (const vp of validPhotos) {
        vp.targetMean = target;
      }
    }
  }

  // Match delighted frontal mean directly toward skinShader.js base Fitzpatrick linear RGB
  // (~85% luminance match + ~35% subtle white-balance alignment, clamped [0.62, 1.35])
  // so projected face tone stays aligned with the procedural neck without crushing flash photos dark.
  let gainR = defaultGain;
  let gainG = defaultGain;
  let gainB = defaultGain;
  const baseRgb = sampleSkinShaderBaseLinear(targetSkinTone !== null ? targetSkinTone : 0.36, targetUndertone);
  if (!hasExplicitGain && validPhotos[0]?.targetMean) {
    const tm = validPhotos[0].targetMean;
    const tLum = Math.max(0.03, 0.2126 * tm[0] + 0.7152 * tm[1] + 0.0722 * tm[2]);
    const bLum = Math.max(0.04, 0.2126 * baseRgb[0] + 0.7152 * baseRgb[1] + 0.0722 * baseRgb[2]);
    const lumRatio = bLum / tLum;
    const lumGain = clamp(1.0 + 0.85 * (lumRatio - 1.0), 0.62, 1.35);
    const wbR = clamp(1.0 + 0.35 * ((baseRgb[0] / bLum) / Math.max(0.20, tm[0] / tLum) - 1.0), 0.85, 1.18);
    const wbG = clamp(1.0 + 0.35 * ((baseRgb[1] / bLum) / Math.max(0.20, tm[1] / tLum) - 1.0), 0.85, 1.18);
    const wbB = clamp(1.0 + 0.35 * ((baseRgb[2] / bLum) / Math.max(0.20, tm[2] / tLum) - 1.0), 0.85, 1.18);
    gainR = clamp(lumGain * wbR, 0.62, 1.35);
    gainG = clamp(lumGain * wbG, 0.62, 1.35);
    gainB = clamp(lumGain * wbB, 0.62, 1.35);
  }

  // Pass 3: Project & blend delighted linear RGB across all views
  const accumR = new Float32Array(totalPx);
  const accumG = new Float32Array(totalPx);
  const accumB = new Float32Array(totalPx);
  const accumW = new Float32Array(totalPx);

  let eligibleFaceTexels = 0;
  let coveredFaceTexels = 0;

  for (let ti = 0; ti < totalPx; ti++) {
    if (!texMask[ti]) continue;
    const maskA = texAlpha[ti];
    if (maskA < 0.01) continue;

    const t3 = ti * 3;
    const px = texPos[t3] - pivot[0];
    const py = texPos[t3 + 1] - pivot[1];
    const pz = texPos[t3 + 2] - pivot[2];
    const wnx = texNorm[t3];
    const wny = texNorm[t3 + 1];
    const wnz = texNorm[t3 + 2];

    let rSum = 0;
    let gSum = 0;
    let bSum = 0;
    let wSum = 0;
    let maxNcz = 0;
    let mouthAlphaSum = 0;
    let rawWSum = 0;

    for (const vp of validPhotos) {
      const R = vp.rot;
      const rx = R[0] * px + R[1] * py + R[2] * pz;
      const ry = R[3] * px + R[4] * py + R[5] * pz;
      const rz = R[6] * px + R[7] * py + R[8] * pz;
      const ncz = R[6] * wnx + R[7] * wny + R[8] * wnz;
      if (ncz <= 0.25) continue;

      const invD = vp.pose.invD || 0;
      const pf = invD > 0 ? 1 / Math.max(0.25, 1 - rz * invD) : 1;
      const uPx = vp.pose.scale * pf * rx + vp.pose.tx;
      const vPx = -vp.pose.scale * pf * ry + vp.pose.ty;
      const iw = vp.imageData.width;
      const ih = vp.imageData.height;
      if (uPx < 0 || uPx >= iw - 1 || vPx < 0 || vPx >= ih - 1) continue;

      const zx = clamp(Math.floor(uPx * vp.sx), 0, vp.zSize - 1);
      const zy = clamp(Math.floor(vPx * vp.sy), 0, vp.zSize - 1);
      if (rz < vp.zBuf[zy * vp.zSize + zx] - zEps) continue;

      // View weighting: pow(max(0, dot(N, V)), 4) * soft border fade to prevent ghosting at oblique angles
      const edgeFade =
        smoothstep(0, 8, uPx) *
        smoothstep(0, 8, iw - 1 - uPx) *
        smoothstep(0, 8, vPx) *
        smoothstep(0, 8, ih - 1 - vPx);
      const w = Math.pow(ncz, 4) * edgeFade * vp.weight * (1 - coverAt(vp, uPx, vPx));
      if (w < 1e-4) continue;

      // Smooth elliptical mouth feather when smiling/open mouth so procedural lips blend naturally (no hard box or teeth bake!)
      let mouthFadeSmile = 1;
      if (vp.hasSmileOrOpenMouth && texPos[t3 + 2] > 0.110) {
        const mx = texPos[t3] / 0.028;
        const my = (texPos[t3 + 1] - 0.2315) / 0.0115;
        mouthFadeSmile = smoothstep(0.55, 1.35, Math.hypot(mx, my));
        if (mouthFadeSmile < 1e-3) continue;
      }
      samplePhotoLinear(vp.imageData, uPx, vPx, rgbTmp);
      let viewWeight = w * mouthFadeSmile;
      if (texScalp[ti] > 0 && vp.sumW >= 2.0) {
        // The person may have hair even if the avatar has none: take only what is as light as the skin
        const shade = (0.2126 * rgbTmp[0] + 0.7152 * rgbTmp[1] + 0.0722 * rgbTmp[2]) /
          Math.max(1e-3, vp.skinLum);
        viewWeight *= 1 - texScalp[ti] * (1 - smoothstep(0.4, 0.65, shade));
        if (viewWeight < 1e-4) continue;
      }
      let cr = rgbTmp[0];
      let cg = rgbTmp[1];
      let cb = rgbTmp[2];

      if (delight && vp.targetMean && vp.sumW >= 2.0) {
        // Multiplicative shading removal + cross-view exposure harmonization
        const predR = vp.fitR[0] + vp.fitR[1] * wnx + vp.fitR[2] * wny + vp.fitR[3] * wnz;
        const predG = vp.fitG[0] + vp.fitG[1] * wnx + vp.fitG[2] * wny + vp.fitG[3] * wnz;
        const predB = vp.fitB[0] + vp.fitB[1] * wnx + vp.fitB[2] * wny + vp.fitB[3] * wnz;
        const predLum = Math.max(0.08, 0.2126 * predR + 0.7152 * predG + 0.0722 * predB);
        const baseLum = Math.max(0.08, 0.2126 * vp.baseMean[0] + 0.7152 * vp.baseMean[1] + 0.0722 * vp.baseMean[2]);
        const shadeGain = clamp(baseLum / predLum, 0.58, 1.75);
        const expR = clamp(vp.targetMean[0] / vp.baseMean[0], 0.68, 1.50);
        const expG = clamp(vp.targetMean[1] / vp.baseMean[1], 0.68, 1.50);
        const expB = clamp(vp.targetMean[2] / vp.baseMean[2], 0.68, 1.50);
        cr = clamp(cr * shadeGain * expR, 0, 1);
        cg = clamp(cg * shadeGain * expG, 0, 1);
        cb = clamp(cb * shadeGain * expB, 0, 1);
      }

      // Normalized reflectance gain (aligns delighted photo with skinShader base Fitzpatrick tone)
      cr = clamp(cr * gainR, 0, 1);
      cg = clamp(cg * gainG, 0, 1);
      cb = clamp(cb * gainB, 0, 1);

      rSum += cr * viewWeight;
      gSum += cg * viewWeight;
      bSum += cb * viewWeight;
      wSum += viewWeight;
      mouthAlphaSum += w * mouthFadeSmile;
      rawWSum += w;
      if (ncz > maxNcz) maxNcz = ncz;
    }

    if (texFaceEligible[ti]) eligibleFaceTexels++;
    if (wSum > 1e-4) {
      accumR[ti] = rSum / wSum;
      accumG[ti] = gSum / wSum;
      accumB[ti] = bSum / wSum;
      // Smooth grazing-angle & elliptical smile-mouth feather so lips blend seamlessly into base shader
      const angleFade = smoothstep(0.28, 0.62, maxNcz);
      const confFade = smoothstep(0.008, 0.085, wSum);
      const mouthMask = rawWSum > 1e-5 ? mouthAlphaSum / rawWSum : 1;
      accumW[ti] = maskA * mouthMask * Math.min(angleFade, confFade);
      if (texFaceEligible[ti] && accumW[ti] >= 0.35) coveredFaceTexels++;
    }
  }

  // Pass 3.5: Frequency-separated reflectance equalization in UV space.
  // Removes uneven flash/shadow low-frequency gradients while retaining crisp photo micro-detail
  // (pores, skin texture, creases, brows/stubble) anchored to skinShader's fitted base tone.
  if (delight && !hasExplicitGain) {
    const lfSize = 64;
    const lfTotal = lfSize * lfSize;
    const lfR = new Float32Array(lfTotal);
    const lfG = new Float32Array(lfTotal);
    const lfB = new Float32Array(lfTotal);
    const lfW = new Float32Array(lfTotal);
    const scaleDown = lfSize / size;

    for (let y = 0; y < size; y++) {
      const ly = Math.min(lfSize - 1, Math.floor(y * scaleDown));
      const row = y * size;
      const lRow = ly * lfSize;
      for (let x = 0; x < size; x++) {
        const ti = row + x;
        const w = accumW[ti];
        if (w <= 0.001) continue;
        const li = lRow + Math.min(lfSize - 1, Math.floor(x * scaleDown));
        lfR[li] += accumR[ti] * w;
        lfG[li] += accumG[ti] * w;
        lfB[li] += accumB[ti] * w;
        lfW[li] += w;
      }
    }
    for (let i = 0; i < lfTotal; i++) {
      if (lfW[i] > 1e-4) {
        lfR[i] /= lfW[i];
        lfG[i] /= lfW[i];
        lfB[i] /= lfW[i];
      }
    }

    // 4 passes of weighted 3x3 blur over populated cells only (ignores empty UV background)
    const tmpR = new Float32Array(lfTotal);
    const tmpG = new Float32Array(lfTotal);
    const tmpB = new Float32Array(lfTotal);
    const tmpW = new Float32Array(lfTotal);
    for (let pass = 0; pass < 4; pass++) {
      tmpR.fill(0); tmpG.fill(0); tmpB.fill(0); tmpW.fill(0);
      for (let ly = 0; ly < lfSize; ly++) {
        const y0 = Math.max(0, ly - 1);
        const y1 = Math.min(lfSize - 1, ly + 1);
        for (let lx = 0; lx < lfSize; lx++) {
          const x0 = Math.max(0, lx - 1);
          const x1 = Math.min(lfSize - 1, lx + 1);
          let sr = 0, sg = 0, sb = 0, sw = 0;
          for (let ny = y0; ny <= y1; ny++) {
            const nr = ny * lfSize;
            for (let nx = x0; nx <= x1; nx++) {
              const ni = nr + nx;
              const cw = lfW[ni];
              if (cw <= 1e-4) continue;
              sr += lfR[ni] * cw;
              sg += lfG[ni] * cw;
              sb += lfB[ni] * cw;
              sw += cw;
            }
          }
          const di = ly * lfSize + lx;
          if (sw > 1e-4) {
            tmpR[di] = sr / sw;
            tmpG[di] = sg / sw;
            tmpB[di] = sb / sw;
            tmpW[di] = Math.min(1, sw / 3.0);
          }
        }
      }
      lfR.set(tmpR); lfG.set(tmpG); lfB.set(tmpB); lfW.set(tmpW);
    }

    const lowFreqBlend = validPhotos.length <= 1 ? 0.88 : 0.62;
    const toGrid = lfSize / size;
    for (let y = 0; y < size; y++) {
      const gy = clamp((y + 0.5) * toGrid - 0.5, 0, lfSize - 1);
      const y0 = Math.floor(gy);
      const y1 = Math.min(lfSize - 1, y0 + 1);
      const fy = gy - y0;
      const row = y * size;
      for (let x = 0; x < size; x++) {
        const ti = row + x;
        if (accumW[ti] <= 0.001) continue;
        const gx = clamp((x + 0.5) * toGrid - 0.5, 0, lfSize - 1);
        const x0 = Math.floor(gx);
        const x1 = Math.min(lfSize - 1, x0 + 1);
        const fx = gx - x0;

        const i00 = y0 * lfSize + x0;
        const i10 = y0 * lfSize + x1;
        const i01 = y1 * lfSize + x0;
        const i11 = y1 * lfSize + x1;
        const w00 = (1 - fx) * (1 - fy) * lfW[i00];
        const w10 = fx * (1 - fy) * lfW[i10];
        const w01 = (1 - fx) * fy * lfW[i01];
        const w11 = fx * fy * lfW[i11];
        const ws = w00 + w10 + w01 + w11;
        if (ws <= 1e-4) continue;

        const lowR = Math.max(0.03, (lfR[i00] * w00 + lfR[i10] * w10 + lfR[i01] * w01 + lfR[i11] * w11) / ws);
        const lowG = Math.max(0.03, (lfG[i00] * w00 + lfG[i10] * w10 + lfG[i01] * w01 + lfG[i11] * w11) / ws);
        const lowB = Math.max(0.03, (lfB[i00] * w00 + lfB[i10] * w10 + lfB[i01] * w01 + lfB[i11] * w11) / ws);

        const rRatio = clamp(accumR[ti] / lowR, 0.62, 1.38);
        const gRatio = clamp(accumG[ti] / lowG, 0.62, 1.38);
        const bRatio = clamp(accumB[ti] / lowB, 0.62, 1.38);

        accumR[ti] = clamp((lowR * (1 - lowFreqBlend) + baseRgb[0] * lowFreqBlend) * rRatio, 0, 1);
        accumG[ti] = clamp((lowG * (1 - lowFreqBlend) + baseRgb[1] * lowFreqBlend) * gRatio, 0, 1);
        accumB[ti] = clamp((lowB * (1 - lowFreqBlend) + baseRgb[2] * lowFreqBlend) * bRatio, 0, 1);
      }
    }
  }

  // Pass 4: Write sRGB RGBA pixels
  for (let i = 0; i < totalPx; i++) {
    const p = i * 4;
    if (accumW[i] > 0.001) {
      pixels[p] = linearToSrgbByte(accumR[i]);
      pixels[p + 1] = linearToSrgbByte(accumG[i]);
      pixels[p + 2] = linearToSrgbByte(accumB[i]);
      pixels[p + 3] = clamp(Math.round(accumW[i] * 255), 0, 255);
    }
  }

  // Pass 5: Light 3px RGB gutter dilation (preserves A=0 outside mask so seams never bleed black)
  const tmpRgb = new Uint8ClampedArray(pixels);
  const dirs = [-1, 1, -size, size];
  for (let pass = 0; pass < 3; pass++) {
    const src = pass % 2 === 0 ? pixels : tmpRgb;
    const dst = pass % 2 === 0 ? tmpRgb : pixels;
    if (pass > 0) dst.set(src);
    for (let y = 1; y < size - 1; y++) {
      const row = y * size;
      for (let x = 1; x < size - 1; x++) {
        const ti = row + x;
        const p = ti * 4;
        if (src[p + 3] > 2) continue;
        let rs = 0, gs = 0, bs = 0, c = 0;
        for (const d of dirs) {
          const np = (ti + d) * 4;
          if (src[np + 3] > 16) {
            rs += src[np];
            gs += src[np + 1];
            bs += src[np + 2];
            c++;
          }
        }
        if (c > 0) {
          dst[p] = (rs / c) | 0;
          dst[p + 1] = (gs / c) | 0;
          dst[p + 2] = (bs / c) | 0;
          dst[p + 3] = 0;
        }
      }
    }
  }
  pixels.set(tmpRgb);

  const cov = computeAlbedoCoverage(pixels, size, size);
  const faceCoverage = eligibleFaceTexels > 0 ? coveredFaceTexels / eligibleFaceTexels : 0;

  return {
    pixels,
    width: size,
    height: size,
    coverage: faceCoverage,
    photoCount: validPhotos.length,
    stats: {
      ...cov,
      faceCoverage,
      eligibleFaceTexels,
      coveredFaceTexels,
      delighted: delight,
    },
  };
}

/**
 * Browser wrapper returning a Three.js r172 `SRGBColorSpace` CanvasTexture
 * ready for `gnmModel.setPhotoAlbedo(texture, strength, canvas)`.
 */
export function projectPhotosToAlbedo(photos, poses, gnmData, options = {}) {
  const result = projectPhotosToBuffer(photos, poses, gnmData, options);
  const { pixels, width, height, coverage, photoCount, stats } = result;

  if (typeof document === 'undefined') {
    return {
      texture: null,
      canvas: null,
      pixels,
      coverage,
      photoCount,
      stats,
      dispose: () => {},
    };
  }

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  const imgData = new ImageData(pixels, width, height);
  ctx.putImageData(imgData, 0, 0);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.flipY = true;
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.needsUpdate = true;

  return {
    texture,
    canvas,
    coverage,
    photoCount,
    stats,
    dispose: () => {
      texture.dispose();
    },
  };
}
