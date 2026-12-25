/**
 * Avatar Studio — Main Application Orchestrator
 * Loads GNM v4 model, textures, hair/beard system, studio lighting/camera,
 * autonomous life, lip-sync, expression store, UI, and exposes window.__avatarStudio.
 */

import * as THREE from 'three';
import { createStudioScene, LIGHTING_PRESETS } from './render/scene.js';
import { createStudioCamera, CAMERA_PRESETS } from './render/camera.js';
import { loadGnmModel } from './rig/gnmModel.js';
import {
  createHairSystem,
  HAIR_STYLES,
  HAIR_COLORS,
  BROW_STYLES,
  BEARD_STYLES,
} from './rig/hairSystem.js';
import { AVATAR_PRESETS } from './rig/presets.js';
import {
  EXPRESSION_CATEGORIES,
  EXPRESSION_LABELS,
  EXPRESSION_PRESETS,
} from './anim/blendshapeMap.js';
import { createPerformanceController } from './anim/performance.js';
import { createLipSyncEngine } from './anim/lipsync.js';
import { createExpressionStore } from './anim/expressionStore.js';
import { createStudioUI } from './ui/controls.js';

const TEXTURE_MANIFEST = [
  { key: 'skinMasks', file: 'skin_masks.png', repeat: false },
  { key: 'wrinkleMasks', file: 'wrinkle_masks.png', repeat: false },
  { key: 'beardMasks', file: 'beard_masks.png', repeat: false },
  { key: 'hairlineMask', file: 'hairline_mask.png', repeat: false },
  { key: 'poreNormal', file: 'pore_normal.png', repeat: true },
  { key: 'eyeIris', file: 'eye_iris.png', repeat: false },
  { key: 'hairAtlas', file: 'hair_strand_atlas.png', repeat: false },
  { key: 'hairNormal', file: 'hair_strand_normal.png', repeat: false },
];

const CAMERA_KEY_ALIASES = {
  bust: ['bust', 'default', 'hero'],
  face: ['face', 'closeup', 'closeUp', 'portrait'],
  eyes: ['eyes', 'eye', 'macroEyes'],
  mouth: ['mouth', 'lips', 'jaw'],
  threeQuarter: ['threeQuarter', 'threeQuarterL', 'threeQuarterR', 'three_quarter', '3/4'],
  profile: ['profile', 'profileL', 'profileR', 'side'],
};

const runtimeErrors = [];
window.addEventListener('error', (e) => {
  runtimeErrors.push(String(e.message || e.error || 'Unknown error'));
});
window.addEventListener('unhandledrejection', (e) => {
  runtimeErrors.push(String(e.reason?.message || e.reason || 'Unhandled rejection'));
});

// UI DOM refs for loader & error banner
const loadingOverlay = document.getElementById('loading-overlay');
const loadingBarFill = document.getElementById('loading-bar-fill');
const loadingStatus = document.getElementById('loading-status');
const loadingPct = document.getElementById('loading-pct');
const errorBanner = document.getElementById('error-banner');
const errorBannerText = document.getElementById('error-banner-text');
const viewportPane = document.getElementById('viewport-pane');
const canvas = document.getElementById('studio-canvas');

function setProgress(pct, text) {
  const p = Math.max(0, Math.min(100, pct));
  if (loadingBarFill) loadingBarFill.style.width = `${p.toFixed(1)}%`;
  if (loadingPct) loadingPct.textContent = `${Math.round(p)}%`;
  if (loadingStatus && text) loadingStatus.textContent = text;
}

function showFatalError(err) {
  const msg = err?.message || String(err);
  runtimeErrors.push(msg);
  console.error('[Avatar Studio]', err);
  if (errorBanner && errorBannerText) {
    errorBannerText.textContent = msg;
    errorBanner.hidden = false;
  }
  if (loadingStatus) loadingStatus.textContent = `Error: ${msg}`;
}

function loadStudioTextures(onProgress) {
  const loader = new THREE.TextureLoader();
  let loaded = 0;
  const total = TEXTURE_MANIFEST.length;
  const textures = {};

  const promises = TEXTURE_MANIFEST.map(
    (item) =>
      new Promise((resolve, reject) => {
        loader.load(
          `./assets/textures/${item.file}`,
          (tex) => {
            tex.colorSpace = THREE.NoColorSpace;
            tex.flipY = true;
            if (item.repeat) {
              tex.wrapS = THREE.RepeatWrapping;
              tex.wrapT = THREE.RepeatWrapping;
            } else {
              tex.wrapS = THREE.ClampToEdgeWrapping;
              tex.wrapT = THREE.ClampToEdgeWrapping;
            }
            tex.generateMipmaps = true;
            tex.minFilter = THREE.LinearMipmapLinearFilter;
            tex.magFilter = THREE.LinearFilter;
            tex.needsUpdate = true;
            textures[item.key] = tex;
            loaded++;
            onProgress(loaded / total, `Loaded ${item.file}`);
            resolve(tex);
          },
          undefined,
          (err) => reject(new Error(`Failed to load texture ${item.file}: ${err?.message || err}`)),
        );
      }),
  );

  return Promise.all(promises).then(() => textures);
}

function resolveCameraPresetName(requested) {
  if (!requested) return 'bust';
  if (CAMERA_PRESETS && Object.prototype.hasOwnProperty.call(CAMERA_PRESETS, requested)) {
    return requested;
  }
  const aliases = CAMERA_KEY_ALIASES[requested];
  if (aliases && CAMERA_PRESETS) {
    for (const candidate of aliases) {
      if (Object.prototype.hasOwnProperty.call(CAMERA_PRESETS, candidate)) return candidate;
    }
  }
  // Fallback reverse lookup
  for (const [canonical, list] of Object.entries(CAMERA_KEY_ALIASES)) {
    if (list.includes(requested)) {
      for (const candidate of list) {
        if (CAMERA_PRESETS && Object.prototype.hasOwnProperty.call(CAMERA_PRESETS, candidate)) {
          return candidate;
        }
      }
      return canonical;
    }
  }
  return requested;
}

function canonicalCameraTab(presetName) {
  for (const [canonical, aliases] of Object.entries(CAMERA_KEY_ALIASES)) {
    if (canonical === presetName || aliases.includes(presetName)) return canonical;
  }
  return 'bust';
}

function lookupExpressionPreset(id) {
  if (!EXPRESSION_PRESETS) return null;
  if (Array.isArray(EXPRESSION_PRESETS)) {
    return EXPRESSION_PRESETS.find((p) => p.id === id || p.name === id) || null;
  }
  return EXPRESSION_PRESETS[id] || null;
}

function lookupLightingPreset(id) {
  if (!LIGHTING_PRESETS) return null;
  if (Array.isArray(LIGHTING_PRESETS)) {
    return LIGHTING_PRESETS.find((p) => p.id === id || p.name === id) || null;
  }
  return LIGHTING_PRESETS[id] || null;
}

function getPresetById(id) {
  if (!Array.isArray(AVATAR_PRESETS)) return null;
  return AVATAR_PRESETS.find((p) => p.id === id) || null;
}

function clamp01(x) {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function isLowerFaceSpeechKey(name) {
  return (
    name.startsWith('jaw_') ||
    name.startsWith('lip_') ||
    name.startsWith('lips_') ||
    name.startsWith('upper_lip_') ||
    name.startsWith('lower_lip_') ||
    name.startsWith('mouth_') ||
    name.startsWith('tongue_') ||
    name.startsWith('chin_') ||
    name.startsWith('dimpler_') ||
    name.startsWith('cheek_puff_') ||
    name.startsWith('cheek_suck_')
  );
}

function defaultStudioState() {
  const firstLightKey = Array.isArray(LIGHTING_PRESETS)
    ? LIGHTING_PRESETS[0]?.id
    : Object.keys(LIGHTING_PRESETS || {})[0];
  const lp = firstLightKey ? lookupLightingPreset(firstLightKey) : null;
  return {
    lightingPreset: firstLightKey || 'studioSoft',
    keyAzimuth: lp?.keyAzimuth ?? 32,
    keyElevation: lp?.keyElevation ?? 24,
    keyIntensity: lp?.keyIntensity ?? 2.65,
    rimIntensity: lp?.rimIntensity ?? 1.55,
    fillIntensity: lp?.fillIntensity ?? 0.72,
    exposure: lp?.exposure ?? 1.04,
    backdropColor: lp?.backdropColor ?? '#1d222b',
    backdropAccent: lp?.backdropAccent ?? '#303949',
  };
}

function defaultAppearanceState() {
  return {
    skinTone: 0.32,
    undertone: 'neutral',
    skinVariation: 0.35,
    freckles: 0.12,
    poreStrength: 0.55,
    skinRoughness: 0.46,
    sssStrength: 0.65,
    wrinkles: 0.15,
    eyeColor: '#5d7c99',
    limbalRing: 0.55,
    pupilSize: 0.34,
    browColor: '#3a2d24',
    lipColor: '#b56e6b',
    lipOpacity: 0.22,
    lipGloss: 0.38,
    blush: 0.14,
    blushColor: '#c97872',
    eyeshadow: 0.08,
    eyeshadowColor: '#5b4b52',
    eyeliner: 0.15,
    stubble: 0.0,
    stubbleColor: '#3a2d24',
    collarColor: '#1d2028',
  };
}

function normalizeLightingPresetId(id) {
  if (!id) return 'studioSoft';
  if (LIGHTING_PRESETS && Object.prototype.hasOwnProperty.call(LIGHTING_PRESETS, id)) return id;
  const map = {
    dramatic: 'dramaticRim',
    editorial: 'studioSoft',
    daylight: 'windowDaylight',
    window: 'windowDaylight',
    soft: 'studioSoft',
    neutral: 'neutralFlat',
    flat: 'neutralFlat',
  };
  return map[String(id).toLowerCase()] || 'studioSoft';
}

function hexToSkinTone(hex) {
  if (typeof hex === 'number' && Number.isFinite(hex)) return clamp01(hex);
  const s = String(hex || '').trim();
  const c = new THREE.Color();
  try {
    c.set(s);
  } catch {
    return 0.32;
  }
  // sRGB perceptual luminance mapped inversely to Fitzpatrick I (0.08) .. VI (0.92)
  const r = Math.pow(c.r, 1 / 2.2);
  const g = Math.pow(c.g, 1 / 2.2);
  const b = Math.pow(c.b, 1 / 2.2);
  const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  // Fair porcelain #f2d3be ~0.85 -> 0.10, Deep espresso #4f3224 ~0.23 -> 0.88
  return clamp01((0.92 - luma) / 0.78);
}

function normalizePresetAppearance(ap = {}, hair = {}) {
  const out = { ...defaultAppearanceState(), ...ap };
  if (typeof ap.skinTone === 'string') {
    out.skinTone = hexToSkinTone(ap.skinTone);
  }
  if (ap.undertone === undefined && typeof ap.skinWarmth === 'number') {
    out.undertone = ap.skinWarmth > 0.14 ? 'warm' : ap.skinWarmth < -0.04 ? 'cool' : 'neutral';
  }
  if (ap.skinRoughness === undefined && typeof ap.roughness === 'number') {
    out.skinRoughness = ap.roughness;
  }
  if (ap.lipOpacity === undefined && typeof ap.lipStrength === 'number') {
    out.lipOpacity = ap.lipStrength;
  }
  if (ap.eyeshadow === undefined && typeof ap.makeupEye === 'number') {
    out.eyeshadow = ap.makeupEye;
    out.eyeliner = Math.min(1, ap.makeupEye * 0.9);
  }
  if (ap.pedestalColor && !ap.collarColor) out.collarColor = ap.pedestalColor;
  if (ap.collarColor && !ap.pedestalColor) out.pedestalColor = ap.collarColor;
  if (ap.browColor) out.browColor = ap.browColor;
  else if (hair.browColor) out.browColor = hair.browColor;
  if (ap.stubble === undefined) {
    if (hair.beardStyle === 'stubble') {
      out.stubble = Math.max(0.62, clamp01(0.62 * (hair.beardDensity ?? 1.0)));
      out.stubbleColor = hair.beardColor || hair.color || out.stubbleColor;
    } else {
      out.stubble = 0.0;
    }
  }
  return out;
}

function normalizePresetStudio(st = {}) {
  const lpId = normalizeLightingPresetId(st.lightingPreset);
  const lp = lookupLightingPreset(lpId) || {};
  const out = {
    ...defaultStudioState(),
    ...lp,
    lightingPreset: lpId,
  };
  if (typeof st.keyIntensity === 'number') out.keyIntensity = st.keyIntensity;
  if (typeof st.rimIntensity === 'number') out.rimIntensity = st.rimIntensity;
  if (typeof st.fillIntensity === 'number') out.fillIntensity = st.fillIntensity;
  if (typeof st.exposure === 'number') out.exposure = st.exposure;
  if (typeof st.keyAzimuth === 'number') out.keyAzimuth = st.keyAzimuth;
  else if (typeof st.keyAngle === 'number') {
    out.keyAzimuth = Math.abs(st.keyAngle) <= Math.PI * 2
      ? THREE.MathUtils.radToDeg(st.keyAngle)
      : st.keyAngle;
  }
  if (typeof st.keyElevation === 'number') {
    out.keyElevation = Math.abs(st.keyElevation) <= Math.PI
      ? THREE.MathUtils.radToDeg(st.keyElevation)
      : st.keyElevation;
  }
  if (st.backdropColor || st.backdrop || st.bgColor) {
    out.backdropColor = st.backdropColor || st.backdrop || st.bgColor;
    out.backdropAccent = st.backdropAccent;
  }
  return out;
}

function defaultHairState() {
  return {
    style: 'shortTextured',
    color: '#3a2d24',
    gray: 0.0,
    density: 1.0,
    browStyle: 'natural',
    browColor: '#3a2d24',
    browThickness: 1.0,
    beardStyle: 'none',
    beardColor: '#3a2d24',
    beardDensity: 0.85,
  };
}

function extractVisemeLabel(pose) {
  if (!pose) return 'REST';
  if (typeof pose.viseme === 'string' && pose.viseme) return pose.viseme;
  if (typeof pose.label === 'string' && pose.label) return pose.label;
  const expr = pose.expressions || pose;
  const pucker = (expr.lip_pucker_l || 0) + (expr.mouth_funnel_t || 0);
  const close = (expr.mouth_close_l || 0) + (expr.lips_together || 0);
  const jaw = expr.jaw_drop || 0;
  const smile = (expr.lip_corner_puller_l || 0) + (expr.lip_stretcher_l || 0);
  if (close > 0.35) return 'M/B/P';
  if (pucker > 0.35) return 'OO/W';
  if (jaw > 0.4) return 'AA';
  if (jaw > 0.18) return 'EH';
  if (smile > 0.3) return 'EE';
  return 'REST';
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function init() {
  let ready = false;
  let studioScene = null;
  let studioCam = null;
  let gnmModel = null;
  let hairSystem = null;
  let ui = null;

  const state = {
    presetId: null,
    identity: {},
    appearance: defaultAppearanceState(),
    hair: defaultHairState(),
    studio: defaultStudioState(),
    expressionPresetId: 'neutral',
    expressions: {},
    animation: {
      enabled: true,
      blinks: true,
      saccades: true,
      breathing: true,
      headMotion: true,
    },
    cameraPreset: 'bust',
  };

  // Preset base head pose & gaze (layered under autonomous life when active)
  let exprHeadPose = { yaw: 0, pitch: 0, roll: 0 };
  let exprGaze = { x: 0, y: 0 };

  // Live animation buffers
  const mergedExpr = {};
  const keyLightDir = new THREE.Vector3(0.4, 0.5, 0.7).normalize();

  // Performance, lip-sync, expression store
  const performance = createPerformanceController(42);
  performance.setOptions?.(state.animation);
  performance.setEnabled?.(state.animation.enabled);

  const lipSync = createLipSyncEngine();
  const expressionStore = createExpressionStore();

  let latestLipSyncInfo = { active: false, mode: 'idle', viseme: 'REST' };
  lipSync.onStateChange?.((info) => {
    latestLipSyncInfo = {
      active: Boolean(info?.active ?? lipSync.isActive?.()),
      mode: info?.mode ?? lipSync.getMode?.() ?? 'idle',
      viseme: info?.viseme ?? 'REST',
    };
    ui?.updateLipSyncStatus(latestLipSyncInfo);
  });

  // Setup WebGL2 renderer & scene early
  setProgress(5, 'Creating WebGL2 studio scene…');
  studioScene = createStudioScene(canvas, { preserveDrawingBuffer: true });
  studioCam = createStudioCamera(canvas);

  function handleResize() {
    if (!viewportPane || !studioScene || !studioCam) return;
    const rect = viewportPane.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    studioScene.resize(w, h);
    studioCam.resize(w, h);
  }
  handleResize();
  window.addEventListener('resize', handleResize);
  const ro = new ResizeObserver(handleResize);
  ro.observe(viewportPane);

  // Load textures (5% -> 35%)
  setProgress(10, 'Loading PBR skin, eye & hair textures…');
  const textures = await loadStudioTextures((frac, msg) => {
    setProgress(10 + frac * 25, msg);
  });

  // Load GNM v4 model (35% -> 82%)
  setProgress(35, 'Loading Google GNM OpenXR Head v4…');
  gnmModel = await loadGnmModel(textures, (frac, msg) => {
    const p = typeof frac === 'number' ? (frac <= 1 ? frac * 100 : frac) : 50;
    setProgress(35 + (p / 100) * 47, msg || 'Building GNM head rig…');
  });
  studioScene.scene.add(gnmModel.group);

  // Build anchored hair/brow/lash/beard system (82% -> 94%)
  setProgress(86, 'Binding anchored hair, brows, lashes & beard…');
  hairSystem = createHairSystem(textures, gnmModel);
  if (hairSystem?.group) {
    studioScene.scene.add(hairSystem.group);
  }

  // Initialize expression map cleanly
  for (const name of gnmModel.expressionNames || []) {
    state.expressions[name] = 0;
  }

  // Core state mutators
  function getCameraState() {
    if (!studioCam) return { preset: state.cameraPreset, focalLength: 50, mode: 'perspective' };
    if (typeof studioCam.getState === 'function') {
      return { ...studioCam.getState(), preset: state.cameraPreset };
    }
    return {
      preset: state.cameraPreset,
      focalLength: studioCam.focalLength ?? 50,
      mode: studioCam.mode ?? 'perspective',
      orthographic: studioCam.mode === 'orthographic',
    };
  }

  function syncKeyLightDir() {
    if (studioScene?.keyDir) {
      keyLightDir.copy(studioScene.keyDir).normalize();
    } else if (studioScene?.keyLight?.position) {
      keyLightDir.copy(studioScene.keyLight.position).normalize();
    }
  }

  function applyStudioState(partial = {}) {
    const normalized = { ...partial };
    if (normalized.lightingPreset) {
      normalized.lightingPreset = normalizeLightingPresetId(normalized.lightingPreset);
    }
    if ((normalized.backdrop || normalized.bgColor) && !normalized.backdropColor) {
      normalized.backdropColor = normalized.backdrop || normalized.bgColor;
      delete normalized.backdrop;
      delete normalized.bgColor;
    }
    if (normalized.backdropColor && !normalized.backdropAccent && !normalized.lightingPreset) {
      normalized.backdropAccent = undefined;
    }
    Object.assign(state.studio, normalized);
    studioScene.applyLighting(state.studio);
    if (normalized.backdropColor !== undefined && studioScene.setBackdrop) {
      studioScene.setBackdrop(normalized.backdropColor, state.studio.backdropAccent);
    }
    if (normalized.exposure !== undefined && studioScene.setExposure) {
      studioScene.setExposure(normalized.exposure);
    }
    syncKeyLightDir();
    ui?.syncStudio(state.studio, getCameraState());
  }

  function applyAppearanceState(partial = {}) {
    const next = { ...partial };
    if (typeof next.skinTone === 'string') next.skinTone = hexToSkinTone(next.skinTone);
    if (next.collarColor && !next.pedestalColor) next.pedestalColor = next.collarColor;
    if (next.pedestalColor && !next.collarColor) next.collarColor = next.pedestalColor;
    Object.assign(state.appearance, next);
    if (next.browColor !== undefined) {
      state.hair.browColor = next.browColor;
      ui?.syncHair(state.hair);
    }
    ui?.syncAppearance(state.appearance);
  }

  function applyHairState(partial = {}) {
    Object.assign(state.hair, partial);
    if (partial.browColor !== undefined) {
      state.appearance.browColor = partial.browColor;
      ui?.syncAppearance(state.appearance);
    }
    if (partial.beardStyle === 'stubble') {
      state.appearance.stubble = Math.max(state.appearance.stubble ?? 0, 0.62);
      state.appearance.stubbleColor =
        state.hair.beardColor || state.hair.color || state.appearance.stubbleColor;
      ui?.syncAppearance(state.appearance);
    } else if (partial.beardStyle === 'none') {
      state.appearance.stubble = 0.0;
      ui?.syncAppearance(state.appearance);
    }
    hairSystem?.update?.(state.hair, gnmModel, keyLightDir);
    ui?.syncHair(state.hair);
  }

  function buildShaderAppearance() {
    const hs = state.hair || {};
    const bs = hs.beardStyle;
    const isCardBeard = bs === 'shortBoxed' || bs === 'fullBeard' || bs === 'goatee' || bs === 'mustache';
    return {
      ...state.appearance,
      // Targeted under-shadow only in the active beard zone (uBeardMaskWeights)
      stubble: isCardBeard
        ? Math.max(state.appearance.stubble ?? 0, bs === 'fullBeard' ? 0.72 : bs === 'shortBoxed' ? 0.62 : 0.48)
        : (state.appearance.stubble ?? 0),
      stubbleColor: isCardBeard
        ? (hs.beardColor || hs.color || state.appearance.stubbleColor)
        : state.appearance.stubbleColor,
      beardStyle: bs,
      beardColor: hs.beardColor || hs.color || state.appearance.stubbleColor,
      hairColor: hs.color,
      hairGray: hs.gray ?? 0,
      buzzStrength:
        hs.style === 'buzz'
          ? Math.max(0.82, Math.min(1.0, (hs.density ?? 1.0) * 0.92))
          : 0.0,
      hairlineTint: hs.style === 'bald' || hs.style === 'buzz' ? 0.0 : 1.0,
    };
  }

  function applySemanticSliders(map = {}, clearPreset = true) {
    for (const [k, v] of Object.entries(map)) {
      if (Number.isFinite(Number(v))) state.identity[k] = Number(v);
    }
    if (clearPreset) state.presetId = null;
    gnmModel.setSemanticSliders(state.identity);
    hairSystem?.update?.(state.hair, gnmModel, keyLightDir);
    ui?.syncIdentity(state.identity, state.presetId);
  }

  function applyExpressionsMap(map = {}, clearPreset = true) {
    for (const [k, v] of Object.entries(map)) {
      if (k in state.expressions) state.expressions[k] = clamp01(Number(v) || 0);
    }
    if (clearPreset) state.expressionPresetId = null;
    ui?.syncExpressions(state.expressions, state.expressionPresetId);
  }

  function resetExpressions(keepPresetId = null) {
    for (const k of Object.keys(state.expressions)) state.expressions[k] = 0;
    exprHeadPose = { yaw: 0, pitch: 0, roll: 0 };
    exprGaze = { x: 0, y: 0 };
    state.expressionPresetId = keepPresetId;
    ui?.syncExpressions(state.expressions, state.expressionPresetId);
  }

  function applyExpressionPreset(id) {
    const preset = lookupExpressionPreset(id);
    resetExpressions(id);
    if (!preset) return false;
    const weights = preset.values || preset.weights || preset.expressions || preset;
    for (const [k, v] of Object.entries(weights)) {
      if (k in state.expressions && typeof v === 'number') {
        state.expressions[k] = clamp01(v);
      }
    }
    if (preset.headPose) {
      exprHeadPose = {
        yaw: preset.headPose.yaw || 0,
        pitch: preset.headPose.pitch || 0,
        roll: preset.headPose.roll || 0,
      };
    }
    if (preset.gaze) {
      exprGaze = { x: preset.gaze.x || 0, y: preset.gaze.y || 0 };
    }
    ui?.syncExpressions(state.expressions, state.expressionPresetId);
    return true;
  }

  function applyLightingPreset(id) {
    const lp = lookupLightingPreset(id);
    if (!lp) return false;
    applyStudioState({ ...lp, lightingPreset: id });
    return true;
  }

  function applyPreset(id) {
    const preset = getPresetById(id) || AVATAR_PRESETS?.[0];
    if (!preset) return false;
    state.presetId = preset.id;

    // Reset identity sliders first so presets are deterministic
    const resetId = {};
    for (const s of gnmModel.sliders || []) resetId[s.id] = s.default ?? 0;
    state.identity = { ...resetId, ...(preset.identity || {}) };
    gnmModel.setSemanticSliders(state.identity);

    // Reset hair to defaults + preset override
    state.hair = { ...defaultHairState(), ...(preset.hair || {}) };
    if (!preset.hair?.browColor && preset.appearance?.browColor) {
      state.hair.browColor = preset.appearance.browColor;
    }

    // Reset appearance to defaults + normalized preset override
    state.appearance = normalizePresetAppearance(preset.appearance || {}, state.hair);

    // Studio overrides
    if (preset.studio) {
      state.studio = normalizePresetStudio(preset.studio);
      studioScene.applyLighting(state.studio);
      if (state.studio.backdropColor) {
        studioScene.setBackdrop?.(state.studio.backdropColor, state.studio.backdropAccent);
      }
      if (state.studio.exposure !== undefined) studioScene.setExposure?.(state.studio.exposure);
      syncKeyLightDir();
    }

    ui?.syncIdentity(state.identity, state.presetId);
    ui?.syncAppearance(state.appearance);
    ui?.syncHair(state.hair);
    ui?.syncStudio(state.studio, getCameraState());

    // Push immediate model + hair update
    updateRig(0.016);
    return true;
  }

  function setCameraPreset(presetName, instant = false) {
    const resolved = resolveCameraPresetName(presetName);
    state.cameraPreset = canonicalCameraTab(presetName);
    if (typeof studioCam.goToPreset === 'function') {
      studioCam.goToPreset(resolved, instant);
    } else {
      studioCam.setPreset?.(resolved, instant);
    }
    ui?.syncCameraPreset(state.cameraPreset);
    ui?.syncStudio(state.studio, getCameraState());
  }

  function setLiveAnimation(enabled) {
    state.animation.enabled = Boolean(enabled);
    performance.setEnabled?.(state.animation.enabled);
    ui?.syncAnimationOptions(state.animation);
    if (!state.animation.enabled) {
      gnmModel.setHeadPose?.(exprHeadPose);
      gnmModel.setEyeGaze?.(exprGaze);
    }
  }

  let speechAttenBlend = 0;

  function updateRig(dt) {
    // Evaluate lip-sync
    const lipPose = lipSync.update?.(dt) || lipSync.getPose?.() || null;
    const lipActive = Boolean(lipPose?.active ?? lipSync.isActive?.());
    const lipExpr = lipPose?.expressions || null;
    const speechSignal = {
      active: lipActive,
      energy: lipPose?.energy ?? 0,
      emphasis: lipPose?.emphasis ?? 0,
    };

    // Smooth ~100 ms fade in/out for lower-face expression attenuation (zero start/stop pop!)
    const stepDt = Math.max(0.0, Number.isFinite(dt) ? dt : 0);
    const targetAtten = lipActive ? 1.0 : 0.0;
    if (stepDt === 0) {
      speechAttenBlend = targetAtten;
    } else {
      const ramp = Math.min(1.0, stepDt * 10.0);
      speechAttenBlend += (targetAtten - speechAttenBlend) * ramp;
    }
    const lowerAtten = 1.0 - 0.92 * speechAttenBlend;

    // Evaluate autonomous life performance
    const perfPose = performance.update?.(dt, speechSignal) || performance.getPose?.() || {};
    const perfExpr = perfPose.expressions || {};

    // Combine gaze BEFORE expressions so eyelids ALWAYS follow setGaze() & preset gaze!
    const pGaze = state.animation.enabled ? (perfPose.gaze || {}) : {};
    const finalGazeX = Math.max(-1, Math.min(1, (exprGaze.x || 0) + (pGaze.x || 0)));
    const finalGazeY = Math.max(-1, Math.min(1, (exprGaze.y || 0) + (pGaze.y || 0)));

    // Merge manual expressions + performance + lip-sync cleanly to [0, 1]
    const allNames = gnmModel.expressionNames || [];
    for (let i = 0; i < allNames.length; i++) {
      const name = allNames[i];
      let v = state.expressions[name] || 0;
      if (state.animation.enabled && perfExpr[name]) {
        v += perfExpr[name];
      }
      if (speechAttenBlend > 0.001 && isLowerFaceSpeechKey(name)) {
        v *= lowerAtten;
      }
      if (lipActive && lipExpr && typeof lipExpr[name] === 'number') {
        v = isLowerFaceSpeechKey(name)
          ? Math.max(v, lipExpr[name])
          : v + lipExpr[name];
      }
      mergedExpr[name] = clamp01(v);
    }

    // Drive OpenXR eyelid look morphs from unified gaze (eyelids track setGaze/presets/saccades!)
    const lookL = Math.max(0, finalGazeX) * 0.72;
    const lookR = Math.max(0, -finalGazeX) * 0.72;
    const lookU = Math.max(0, finalGazeY) * 0.68;
    const lookD = Math.max(0, -finalGazeY) * 0.72;
    if ('eyes_look_left_l' in mergedExpr) mergedExpr.eyes_look_left_l = Math.max(mergedExpr.eyes_look_left_l, lookL);
    if ('eyes_look_left_r' in mergedExpr) mergedExpr.eyes_look_left_r = Math.max(mergedExpr.eyes_look_left_r, lookL);
    if ('eyes_look_right_l' in mergedExpr) mergedExpr.eyes_look_right_l = Math.max(mergedExpr.eyes_look_right_l, lookR);
    if ('eyes_look_right_r' in mergedExpr) mergedExpr.eyes_look_right_r = Math.max(mergedExpr.eyes_look_right_r, lookR);
    if ('eyes_look_up_l' in mergedExpr) mergedExpr.eyes_look_up_l = Math.max(mergedExpr.eyes_look_up_l, lookU);
    if ('eyes_look_up_r' in mergedExpr) mergedExpr.eyes_look_up_r = Math.max(mergedExpr.eyes_look_up_r, lookU);
    if ('eyes_look_down_l' in mergedExpr) mergedExpr.eyes_look_down_l = Math.max(mergedExpr.eyes_look_down_l, lookD);
    if ('eyes_look_down_r' in mergedExpr) mergedExpr.eyes_look_down_r = Math.max(mergedExpr.eyes_look_down_r, lookD);
    // Raise upper eyelids on up-gaze so rising pupil is not half covered
    if (finalGazeY > 0.01) {
      const lidLift = finalGazeY * 0.45;
      if ('upper_lid_raiser_l' in mergedExpr) mergedExpr.upper_lid_raiser_l = clamp01(mergedExpr.upper_lid_raiser_l + lidLift);
      if ('upper_lid_raiser_r' in mergedExpr) mergedExpr.upper_lid_raiser_r = clamp01(mergedExpr.upper_lid_raiser_r + lidLift);
    }

    // Enforce GNM lips_toward invariant so sealed lips never push through an open jaw
    if (mergedExpr.lips_toward > 0) {
      mergedExpr.lips_toward = Math.min(
        mergedExpr.lips_toward,
        (mergedExpr.jaw_drop || 0) * 1.1 + 0.14,
      );
    }

    // Gently dampen smiling cheeks during bilabial p/b/m so cheeks don't pull lips apart
    const bilabialAmt =
      typeof lipPose?.bilabial === 'number'
        ? lipPose.bilabial
        : lipPose?.viseme === 'bilabial'
          ? (lipExpr?.lips_toward ?? 0)
          : 0;
    if (lipActive && bilabialAmt > 0.25) {
      const cheekDamp = 1 - 0.55 * clamp01(bilabialAmt);
      if (mergedExpr.cheek_raiser_l !== undefined) mergedExpr.cheek_raiser_l *= cheekDamp;
      if (mergedExpr.cheek_raiser_r !== undefined) mergedExpr.cheek_raiser_r *= cheekDamp;
    }

    gnmModel.setExpressions(mergedExpr);

    // Head pose & eye gaze (blend expression preset base + autonomous life)
    const pHead = state.animation.enabled ? (perfPose.headPose || perfPose.head || {}) : {};
    gnmModel.setHeadPose?.({
      yaw: (exprHeadPose.yaw || 0) + (pHead.yaw || 0),
      pitch: (exprHeadPose.pitch || 0) + (pHead.pitch || 0),
      roll: (exprHeadPose.roll || 0) + (pHead.roll || 0),
    });

    gnmModel.setEyeGaze?.({
      x: finalGazeX,
      y: finalGazeY,
    });

    syncKeyLightDir();
    const shaderAppearance = buildShaderAppearance();
    gnmModel.update(shaderAppearance, keyLightDir);
    hairSystem?.update?.(state.hair, gnmModel, keyLightDir);

    if (lipActive) {
      ui?.updateLipSyncStatus({
        active: true,
        mode: lipPose?.mode || lipSync.getMode?.() || latestLipSyncInfo.mode || 'text',
        viseme: lipPose?.viseme || extractVisemeLabel(lipPose),
      });
    }
  }

  function renderFrameNow(dt = 0.016) {
    updateRig(dt);
    studioCam.update(dt);
    const activeCam = studioCam.getActiveCamera ? studioCam.getActiveCamera() : studioCam.camera;
    studioScene.render(activeCam);
  }

  function snapshotDataURL() {
    renderFrameNow(0);
    return canvas.toDataURL('image/png');
  }

  // Apply first preset immediately before showing UI
  setProgress(94, 'Applying default studio preset…');
  const firstPreset = AVATAR_PRESETS?.[0];
  if (firstPreset) {
    applyPreset(firstPreset.id);
  } else {
    applyStudioState(state.studio);
    updateRig(0.016);
  }
  setCameraPreset('bust', true);

  // Build Inspector UI
  ui = createStudioUI({
    avatars: AVATAR_PRESETS,
    sliders: gnmModel.sliders || [],
    expressionNames: gnmModel.expressionNames || [],
    expressionCategories: EXPRESSION_CATEGORIES,
    expressionLabels: EXPRESSION_LABELS,
    expressionPresets: EXPRESSION_PRESETS,
    hairStyles: HAIR_STYLES,
    hairColors: HAIR_COLORS,
    browStyles: BROW_STYLES,
    beardStyles: BEARD_STYLES,
    lightingPresets: LIGHTING_PRESETS,
    expressionStore,
    initialState: {
      ...state,
      cameraState: getCameraState(),
    },
    callbacks: {
      onApplyPreset: (id) => {
        if (applyPreset(id)) {
          const p = getPresetById(id);
          ui.toast(`Loaded ${p?.name || id}`);
        }
      },
      onSemanticSlider: (id, val) => applySemanticSliders({ [id]: val }, true),
      onResetIdentity: () => {
        const reset = {};
        for (const s of gnmModel.sliders || []) reset[s.id] = s.default ?? 0;
        applySemanticSliders(reset, true);
        ui.toast('Identity reset to GNM neutral');
      },
      onRandomizeIdentity: () => {
        const rand = {};
        for (const s of gnmModel.sliders || []) {
          const min = Number.isFinite(s.min) ? s.min : -1;
          const max = Number.isFinite(s.max) ? s.max : 1;
          const span = Math.min(0.65, (max - min) * 0.34);
          rand[s.id] = Number(((Math.random() * 2 - 1) * span).toFixed(2));
        }
        applySemanticSliders(rand, true);
        ui.toast('Generated random identity');
      },
      onAppearanceChange: (partial) => applyAppearanceState(partial),
      onHairChange: (partial) => applyHairState(partial),
      onExpressionPreset: (id) => applyExpressionPreset(id),
      onExpressionSlider: (name, val) => applyExpressionsMap({ [name]: val }, true),
      onResetExpressions: () => resetExpressions('neutral'),
      onSaveExpression: (name) => {
        const active = {};
        for (const [k, v] of Object.entries(state.expressions)) {
          if (Math.abs(v) > 0.004) active[k] = Number(v.toFixed(3));
        }
        expressionStore.save(name, active);
      },
      onApplyCustomExpression: (item) => {
        const weights = item?.values || item?.weights || item?.expressions || {};
        resetExpressions(null);
        applyExpressionsMap(weights, true);
      },
      onAnimationToggle: (partial) => {
        Object.assign(state.animation, partial);
        performance.setEnabled?.(state.animation.enabled);
        performance.setOptions?.(state.animation);
        if (!state.animation.enabled) {
          gnmModel.setHeadPose?.({ pitch: 0, yaw: 0, roll: 0 });
          gnmModel.setNeckTurn?.(0);
          gnmModel.setEyeGaze?.({ x: 0, y: 0 });
        }
        ui.syncAnimationOptions(state.animation);
      },
      onBlinkNow: () => {
        performance.triggerBlink?.();
      },
      onSpeakText: (text, lang) => {
        try {
          lipSync.speakText?.(text, lang ? { lang } : undefined);
        } catch (err) {
          ui.toast(`Speech error: ${err.message}`, 'error');
        }
      },
      onStopLipSync: () => {
        lipSync.stop?.();
        lipSync.stopMic?.();
        ui.updateLipSyncStatus({ active: false, mode: 'idle', viseme: 'REST' });
      },
      onPlayAudioFile: async (file) => {
        try {
          await lipSync.playAudioFile?.(file);
        } catch (err) {
          ui.toast(`Audio error: ${err.message}`, 'error');
        }
      },
      onToggleMic: async () => {
        try {
          if (lipSync.getMode?.() === 'mic' && lipSync.isActive?.()) {
            lipSync.stopMic?.();
          } else {
            await lipSync.startMic?.();
          }
        } catch (err) {
          ui.toast(`Mic unavailable: ${err.message}`, 'error');
        }
      },
      onLightingPreset: (id) => applyLightingPreset(id),
      onStudioChange: (partial) => applyStudioState(partial),
      onCameraPreset: (key) => setCameraPreset(key, false),
      onFocalLength: (mm) => {
        studioCam.setFocalLength?.(mm);
        ui.syncStudio(state.studio, getCameraState());
      },
      onOrthographic: (flag) => {
        if (typeof studioCam.setProjection === 'function') {
          studioCam.setProjection(flag ? 'orthographic' : 'perspective');
        } else {
          studioCam.setOrthographic?.(flag);
        }
        ui.syncStudio(state.studio, getCameraState());
      },
      onSnapshotPNG: () => {
        try {
          const dataUrl = snapshotDataURL();
          const a = document.createElement('a');
          a.href = dataUrl;
          a.download = `avatar-studio-${state.presetId || 'custom'}.png`;
          document.body.appendChild(a);
          a.click();
          a.remove();
          ui.toast('Snapshot PNG saved');
        } catch (err) {
          ui.toast(`Snapshot failed: ${err.message}`, 'error');
        }
      },
      onExportGLB: async () => {
        try {
          ui.toast('Exporting GLB…');
          const result = await gnmModel.exportGLB?.(
            hairSystem?.group,
            buildShaderAppearance(),
            state.hair,
          );
          if (result instanceof Blob) {
            downloadBlob(result, `avatar-studio-${state.presetId || 'custom'}.glb`);
          } else if (result instanceof ArrayBuffer) {
            downloadBlob(
              new Blob([result], { type: 'model/gltf-binary' }),
              `avatar-studio-${state.presetId || 'custom'}.glb`,
            );
          }
          ui.toast('Exported GLB (bust + hair)');
        } catch (err) {
          ui.toast(`Export failed: ${err.message}`, 'error');
        }
      },
    },
  });

  // Render initial crisp frame before hiding loader
  renderFrameNow(0);
  setProgress(100, 'Ready');
  ready = true;
  loadingOverlay?.classList.add('is-hidden');

  // Animation loop + FPS meter
  let lastTime = window.performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let lastFps = 0;

  function loop(now) {
    requestAnimationFrame(loop);
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
    lastTime = now;

    renderFrameNow(dt);

    fpsAccum += dt;
    fpsFrames++;
    if (fpsAccum >= 0.5) {
      lastFps = fpsFrames / fpsAccum;
      ui?.setFps(lastFps);
      fpsAccum = 0;
      fpsFrames = 0;
    }
  }
  requestAnimationFrame(loop);

  // Public automation & MCP hook
  function getMeshStats() {
    let verts = 0;
    let tris = 0;
    studioScene.scene.traverse((obj) => {
      if (obj.isMesh && obj.geometry && obj.visible) {
        const g = obj.geometry;
        const pos = g.attributes?.position;
        if (pos) verts += pos.count;
        if (g.index) tris += Math.floor(g.index.count / 3);
        else if (pos) tris += Math.floor(pos.count / 3);
      }
    });
    return { verts, tris };
  }

  window.__avatarStudio = {
    isReady: () => ready,
    applyPreset: (id) => {
      const ok = applyPreset(id);
      renderFrameNow(0);
      return ok;
    },
    setSemanticSliders: (map) => {
      applySemanticSliders(map, true);
      renderFrameNow(0);
    },
    setAppearance: (partial) => {
      applyAppearanceState(partial);
      renderFrameNow(0);
    },
    setHair: (partial) => {
      applyHairState(partial);
      renderFrameNow(0);
    },
    setStudio: (partial) => {
      if (partial?.lightingPreset) applyLightingPreset(partial.lightingPreset);
      applyStudioState(partial);
      renderFrameNow(0);
    },
    setExpressionPreset: (id) => {
      const ok = applyExpressionPreset(id);
      renderFrameNow(0);
      return ok;
    },
    setExpressions: (map) => {
      applyExpressionsMap(map, true);
      renderFrameNow(0);
    },
    setLiveAnimation: (enabled) => {
      setLiveAnimation(enabled);
      renderFrameNow(0);
    },
    setCamera: (presetName, instant = true) => {
      setCameraPreset(presetName, instant);
      renderFrameNow(0);
    },
    setTab: (tabName) => {
      ui?.setTab(tabName);
    },
    speakText: (text, opts) => lipSync.speakText?.(text, opts),
    setLipSyncProgress: (p) => {
      const pose = lipSync.setPoseAtProgress?.(p);
      renderFrameNow(0);
      return pose;
    },
    getLipSyncTimeline: (text, rate, lang) => lipSync.buildVisemeTimeline?.(text, rate, lang),
    getExpressions: () => ({ ...mergedExpr }),
    setGaze: (x, y) => {
      exprGaze = { x: Number(x) || 0, y: Number(y) || 0 };
      gnmModel.setEyeGaze?.({ x: exprGaze.x, y: exprGaze.y });
      renderFrameNow(0);
    },
    getEyeForwardVectors: () => gnmModel.getEyeForwardVectors?.(),
    setDebugScalpMagenta: (enabled) => {
      state.appearance.debugScalpMagenta = Boolean(enabled);
      renderFrameNow(0);
    },
    getHairState: () => ({ ...state.hair }),
    getAppearanceState: () => ({ ...state.appearance }),
    exportGLBBytes: async () => {
      renderFrameNow(0);
      const shaderAppearance = buildShaderAppearance();
      const result = await gnmModel.exportGLB?.(hairSystem?.group, shaderAppearance, state.hair);
      let buf;
      if (result instanceof Blob) {
        buf = await result.arrayBuffer();
      } else if (result instanceof ArrayBuffer) {
        buf = result;
      } else if (ArrayBuffer.isView(result)) {
        buf = result.buffer.slice(result.byteOffset, result.byteOffset + result.byteLength);
      } else {
        throw new Error('exportGLB did not return a Blob or ArrayBuffer');
      }
      const bytes = new Uint8Array(buf);
      let binary = '';
      const chunk = 0x8000;
      for (let i = 0; i < bytes.length; i += chunk) {
        binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
      }
      const view = new DataView(buf);
      const magic = view.getUint32(0, true);
      const version = view.getUint32(4, true);
      const length = view.getUint32(8, true);
      const jsonChunkLen = view.getUint32(12, true);
      const jsonChunkType = view.getUint32(16, true);
      const jsonBytes = new Uint8Array(buf, 20, jsonChunkLen);
      const json = JSON.parse(new TextDecoder().decode(jsonBytes));
      return {
        byteLength: bytes.length,
        magic,
        version,
        length,
        jsonChunkType,
        json,
        base64: btoa(binary),
      };
    },
    snapshotDataURL: () => snapshotDataURL(),
    getStats: () => {
      const { verts, tris } = getMeshStats();
      return {
        verts,
        tris,
        fps: Number(lastFps.toFixed(1)),
        errors: [...runtimeErrors],
        currentPreset: state.presetId,
        currentExpressionPreset: state.expressionPresetId,
        cameraPreset: state.cameraPreset,
        expressionNames: [...(gnmModel.expressionNames || [])],
        availablePresets: (AVATAR_PRESETS || []).map((p) => p.id),
      };
    },
    renderFrames: (n = 3) => {
      const count = Math.max(1, Number(n) || 1);
      for (let i = 0; i < count; i++) renderFrameNow(0);
    },
  };
}

init().catch(showFatalError);
