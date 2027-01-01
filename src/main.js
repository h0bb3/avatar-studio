/**
 * Avatar Studio — Main Application Orchestrator
 * Loads GNM v4 model, textures, hair/beard system, studio lighting/camera,
 * autonomous life, lip-sync, expression store, UI, and exposes window.__avatarStudio.
 */

import * as THREE from 'three';
import { createStudioScene, LIGHTING_PRESETS } from './render/scene.js';
import { createStudioCamera, CAMERA_PRESETS } from './render/camera.js';
import { loadGnmModel } from './rig/gnmModel.js';
import { addSliders } from './rig/sliders.js';
import { agedSkin, createSkinComposer, skinSettings, faceColor } from './render/skinComposer.js';
import { personalExpression } from './anim/personal.js';
import {
  createHairSystem,
  browLineOf,
  HAIR_STYLES,
  HAIR_COLORS,
  BROW_STYLES,
  BEARD_STYLES,
} from './rig/hairSystem.js';
import { AVATAR_PRESETS } from './rig/presets.js';
import { captureRecipe, createRecipeStore, readRecipe, recipeFileName } from './rig/recipeStore.js';
import {
  EXPRESSION_CATEGORIES,
  EXPRESSION_LABELS,
  EXPRESSION_PRESETS,
} from './anim/blendshapeMap.js';
import { createPerformanceController } from './anim/performance.js';
import { createLipSyncEngine } from './anim/lipsync.js';
import { createExpressionStore } from './anim/expressionStore.js';
import { createStudioUI } from './ui/controls.js';
import { loadImageData, detectFace } from './photo/faceDetector.js';
import { fitPhotos } from './photo/photoFitter.js';
import { createEyewear } from './rig/eyewear.js';
import { FILM_ROW, LASH_ROW, LID_ROWS } from './rig/lids.js';
import { defaultEyewearState, EYEWEAR_STYLES } from './api/eyewearStyles.js';
import { fitShape, splitIdentity } from './photo/shapeFitter.js';
import { readBrowLine } from './photo/browReader.js';
import { readAppearance } from './photo/appearance.js';
import { readSkin } from './photo/skinReader.js';
import { readDetails } from './photo/detailReader.js';
import { HEAD_PIVOT, buildRotationYXZ } from './photo/landmarkMap.js';
import { projectPhotosToAlbedo } from './photo/albedoProjector.js';
import { createBridge } from './api/bridge.js';
import { createToolRunner } from './api/runner.js';
import { INSTRUCTIONS, TOOLS } from './api/schema.js';

const TEXTURE_MANIFEST = [
  { key: 'skinMasks', file: 'skin_masks.png', repeat: false },
  { key: 'beardMasks', file: 'beard_masks.png', repeat: false },
  { key: 'hairlineMask', file: 'hairline_mask.png', repeat: false },
  { key: 'eyeIris', file: 'eye_iris.png', repeat: false },
];

const CAMERA_KEY_ALIASES = {
  bust: ['bust', 'default', 'hero', 'front'],
  face: ['face', 'closeup', 'closeUp', 'portrait'],
  eyes: ['eyes', 'eye', 'macroEyes'],
  mouth: ['mouth', 'lips', 'jaw'],
  threeQuarter: ['threeQuarter', 'threeQuarterL', 'threeQuarterR', 'three_quarter', '3/4'],
  profile: ['profile', 'profileL', 'profileR', 'side'],
  back: ['back', 'rear'],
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
    // Skin (render/skinComposer.js). 0.3-0.35 is what people usually have.
    skinTone: 0.3,
    undertone: 'neutral',
    skinWarmth: 0,
    skinVariation: 0.6,
    mottling: 1,
    teethShade: 0.4,
    teethCrooked: 0.3,
    teethSize: 0,
    skinSeed: 1.0,
    skinDetail: null,
    skinRedness: 0.3,
    underEyeShadow: 0.35,
    beardShadow: 0.3,
    lipDarkness: 0,
    lipRedness: 0,
    poreStrength: 0.35,
    wrinkles: 0,
    freckles: 0,
    blemishes: 0,
    ageSpots: 0,
    skinRoughness: 0.46,
    sssStrength: 0.65,
    moles: 0,
    birthmark: 'none',
    birthmarkStrength: 0,
    skinMarks: [],
    stubble: 0,
    stubbleColor: '#3a2d24',
    eyeColor: '#5d7c99',
    limbalRing: 0.55,
    pupilSize: 0.34,
    browColor: '#3a2d24',
    // Make-up is off until somebody puts it on
    lipColor: '#b56e6b',
    lipOpacity: 0,
    lipGloss: 0.05,
    blush: 0,
    blushColor: '#c97872',
    eyeshadow: 0,
    eyeshadowColor: '#5b4b52',
    eyeliner: 0,
    collarColor: '#1d2028',
  };
}

function defaultAsymmetryState() {
  return {
    asymmetry: 0.14,
    asymmetrySeed: 1,
    faceVariation: 0,
    faceSeed: 1,
    eyeHeightAsym: 0.0,
    browAsym: 0.0,
    noseDeviation: 0.0,
    mouthAsym: 0.0,
    jawAsym: 0.0,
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
  const lightingPreset = normalizeLightingPresetId(st.lightingPreset);
  const out = { ...defaultStudioState(), ...lookupLightingPreset(lightingPreset), ...st, lightingPreset };
  if (st.backdropColor) out.backdropAccent = st.backdropAccent;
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
    browShape: [0, 0, 0],
    browSpacing: 0,
    browLine: null,
    lashLength: 1.0,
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
  let eyewear = null;
  let avatarRevision = 0; // counts changes of shape, so that a slow photo fit does not land on another avatar
  let ui = null;

  const state = {
    presetId: null,
    name: 'Avatar',
    identity: {},
    asymmetry: defaultAsymmetryState(),
    appearance: defaultAppearanceState(),
    hair: defaultHairState(),
    eyewear: defaultEyewearState(),
    studio: defaultStudioState(),
    expressionPresetId: 'neutral',
    expressions: {},
    restingFace: {},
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
  const recipeStore = createRecipeStore();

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
  const skinReady = createSkinComposer(studioScene.renderer);
  gnmModel = await loadGnmModel(textures, (frac, msg) => {
    const p = typeof frac === 'number' ? (frac <= 1 ? frac * 100 : frac) : 50;
    setProgress(35 + (p / 100) * 47, msg || 'Building GNM head rig…');
  });
  const skinComposer = await skinReady;
  gnmModel.setSkinComposer(skinComposer);
  studioScene.scene.add(gnmModel.group);

  // Build sculpted hair-card + brow/lash/beard system (82% -> 94%)
  setProgress(86, 'Loading sculpted hair, brows, lashes & beard…');
  hairSystem = createHairSystem();
  if (hairSystem?.group) {
    studioScene.scene.add(hairSystem.group);
  }
  await hairSystem.waitForReady?.();
  eyewear = createEyewear(gnmModel);
  studioScene.scene.add(eyewear.group);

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
    // A new iris colour is the colour of the whole iris unless the centre is given too
    if (next.eyeColor !== undefined && next.eyeCenterColor === undefined) next.eyeCenterColor = null;
    Object.assign(state.appearance, next);
    if (Array.isArray(next.skinMarks)) {
      gnmModel.setSkinMarks?.(next.skinMarks);
    }
    if (next.browColor !== undefined) {
      state.hair.browColor = next.browColor;
      ui?.syncHair(state.hair);
    }
    ui?.syncAppearance(state.appearance);
  }

  function applyAsymmetryState(partial = {}) {
    Object.assign(state.asymmetry, partial);
    gnmModel.setAsymmetry?.(state.asymmetry);
    hairSystem?.update?.(state.hair, gnmModel, keyLightDir, hairLights());
    ui?.syncAsymmetry?.(state.asymmetry);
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
    hairSystem?.update?.(state.hair, gnmModel, keyLightDir, hairLights());
    ui?.syncHair(state.hair);
  }

  function applyEyewearState(partial = {}) {
    if (partial.style !== undefined && !EYEWEAR_STYLES[partial.style]) return false;
    Object.assign(state.eyewear, partial);
    eyewear.update(state.eyewear);
    ui?.syncEyewear?.(state.eyewear);
    return true;
  }

  function hairLights() {
    const { keyLight, fillLight, rimLight, scene } = studioScene;
    return { key: keyLight, fill: fillLight, rim: rimLight, envIntensity: scene.environmentIntensity };
  }

  /** The hairs of a beard or stubble are grown; the skin only shows those still in it. `all`: no hairs are drawn, paint the stubble. */
  function paintSkin(ap, all) {
    skinComposer.render(skinSettings({ ...ap, stubble: ap.cardBeard ? 0 : (all ? 1 : 0.2) * ap.stubble }, skinComposer.meta.controls));
  }

  function buildShaderAppearance() {
    const hs = state.hair || {};
    const bs = hs.beardStyle;
    const isCardBeard = bs === 'shortBoxed' || bs === 'fullBeard' || bs === 'goatee' || bs === 'mustache';
    return {
      ...agedSkin(state.appearance, state.identity.age),
      // Targeted under-shadow only in the active beard zone (uBeardMaskWeights)
      stubble: isCardBeard
        ? Math.max(state.appearance.stubble ?? 0, bs === 'fullBeard' ? 0.72 : bs === 'shortBoxed' ? 0.62 : 0.48)
        : (state.appearance.stubble ?? 0),
      cardBeard: isCardBeard,
      // The painted brow of the head model has a fixed place, so a brow with its own line goes without
      // The painted brow has the natural shape
      // (and would be left behind by brows that are moved apart)
      browTint: hs.browLine || hs.browStyle !== 'soft' ? 0 : (state.appearance.browTint ?? 0.18) * Math.max(0, 1 - 4 * Math.max(0, hs.browSpacing ?? 0)),
      browShape: hs.browShape,
      browLine: browLineOf(hs).map((knot) => knot.map((v) => v * 0.001)),
      browThickness: Math.min(1.6, hs.browThickness ?? 1) * ({ thick: 1.38, thin: 0.58 }[hs.browStyle] ?? 1),
      stubbleColor: isCardBeard
        ? (hs.beardColor || hs.color || state.appearance.stubbleColor)
        : state.appearance.stubbleColor,
      beardStyle: bs,
      beardColor: hs.beardColor || hs.color || state.appearance.stubbleColor,
      hairColor: hs.color,
      hairGray: hs.gray ?? 0,
      hairShade: hairSystem?.getShade(hs.style) ?? null,
      hairlineTint: Math.min(1, 0.25 + 0.75 * (hs.density ?? 1)), // thin hair shows the scalp
    };
  }

  function applySemanticSliders(map = {}, clearPreset = true) {
    avatarRevision++;
    for (const [k, v] of Object.entries(map)) {
      if (Number.isFinite(Number(v))) state.identity[k] = Number(v);
    }
    if (clearPreset) state.presetId = null;
    gnmModel.setSemanticSliders(state.identity);
    hairSystem?.update?.(state.hair, gnmModel, keyLightDir, hairLights());
    ui?.syncIdentity(state.identity, state.presetId);
  }

  function applyExpressionsMap(map = {}, clearPreset = true) {
    for (const [k, v] of Object.entries(map)) {
      if (!(k in state.expressions)) continue;
      // An explicit weight is absolute, so it replaces what the photos gave at rest.
      delete state.restingFace[k];
      state.expressions[k] = clamp01(Number(v) || 0);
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
    // The preset says what the face means, the person how it is made
    const { faceSeed = 1, faceVariation = 0 } = state.asymmetry;
    const weights = personalExpression(preset.values || preset.weights || preset.expressions || preset, faceSeed, Math.min(1, faceVariation / 0.7));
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

  /** Puts on a whole avatar: a preset or a recipe. What it leaves out gets the usual value. */
  function applyAvatar(avatar, presetId = null) {
    state.presetId = presetId;

    // Clear any projected photo albedo so the previous subject's face never sticks onto another avatar
    photoSkinSource = null;
    clearPhotoAlbedo();

    avatarRevision++;
    gnmModel.setIdentityDetail(avatar.identityDetail ?? null);
    state.restingFace = { ...avatar.restingFace };
    const usual = Object.fromEntries((gnmModel.sliders || []).map((s) => [s.id, s.default ?? 0]));
    state.identity = { ...usual, ...avatar.identity };
    gnmModel.setSemanticSliders(state.identity);
    state.asymmetry = { ...defaultAsymmetryState(), ...avatar.asymmetry };
    gnmModel.setAsymmetry?.(state.asymmetry);

    state.hair = { ...defaultHairState(), ...avatar.hair };
    applyEyewearState({ ...defaultEyewearState(), ...avatar.eyewear });
    state.appearance = normalizePresetAppearance(avatar.appearance, state.hair);
    state.studio = normalizePresetStudio(avatar.studio);
    studioScene.applyLighting(state.studio);
    syncKeyLightDir();

    ui?.syncIdentity(state.identity, state.presetId);
    ui?.syncAsymmetry?.(state.asymmetry);
    ui?.syncAppearance(state.appearance);
    ui?.syncHair(state.hair);
    ui?.syncStudio(state.studio, getCameraState());

    // Push immediate model + hair update
    updateRig(0.016);
  }

  function applyPreset(id) {
    const preset = getPresetById(id);
    if (!preset) return false;
    state.name = preset.name;
    applyAvatar(preset, preset.id);
    return true;
  }

  /** The avatar as it is now, as a recipe (rig/recipeStore.js). Skin taken from photos is never part of it. */
  function getRecipe(name = state.name) {
    return captureRecipe(
      name,
      { ...state, identityDetail: gnmModel.getIdentityDetail(), headPose: exprHeadPose, gaze: exprGaze },
      gnmModel.expressionNames,
      (color) => `#${new THREE.Color(color).getHexString()}`,
    );
  }

  /** Throws, with the avatar untouched, when the recipe is wrong. `ready` is false when its hair could not be loaded. */
  async function applyRecipe(input) {
    const recipe = readRecipe(input, gnmModel.expressionNames);
    state.name = recipe.name || 'Avatar';
    resetExpressions(recipe.expressions ? null : 'neutral');
    Object.assign(state.expressions, recipe.expressions);
    Object.assign(exprHeadPose, recipe.headPose);
    Object.assign(exprGaze, recipe.gaze);
    applyAvatar(recipe);
    ui?.syncExpressions(state.expressions, state.expressionPresetId);
    return { recipe, ready: (await hairSystem.waitForReady()) !== false };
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
      let v = clamp01((state.expressions[name] || 0) + (state.restingFace[name] || 0));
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
    gnmModel.setTeeth({ crooked: state.appearance.teethCrooked, size: state.appearance.teethSize });
    gnmModel.update(shaderAppearance, keyLightDir, studioScene.keyLight.intensity);
    paintSkin(shaderAppearance, !hairSystem?.group.visible);
    hairSystem?.update?.({ ...state.hair, stubble: state.appearance.stubble, stubbleColor: state.appearance.stubbleColor }, gnmModel, keyLightDir, hairLights());
    eyewear?.update(state.eyewear);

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

  function renderImageWithSize({ camera, width, height } = {}) {
    const prevPreset = state.cameraPreset;
    if (camera) setCameraPreset(camera, true);
    const rect = viewportPane.getBoundingClientRect();
    const origW = Math.max(1, Math.floor(rect.width));
    const origH = Math.max(1, Math.floor(rect.height));
    const needResize =
      Number.isFinite(width) &&
      Number.isFinite(height) &&
      width > 0 &&
      height > 0 &&
      (width !== origW || height !== origH);
    if (needResize) {
      studioScene.resize(width, height);
      studioCam.resize(width, height);
    }
    renderFrameNow(0);
    const png = canvas.toDataURL('image/png');
    if (needResize) {
      studioScene.resize(origW, origH);
      studioCam.resize(origW, origH);
      renderFrameNow(0);
    }
    if (camera && prevPreset !== state.cameraPreset) {
      // Keep the requested camera preset active for intuitive visual inspection
    }
    return png;
  }

  // A camera that stands where the photographer stood. `pose` comes from the photo
  // fit: pinhole distance 1/invD, focal length scale/invD pixels, and the pivot
  // projected to (tx, ty). `orbit` turns the camera further (radians).
  const photoCamera = new THREE.PerspectiveCamera();
  photoCamera.matrixAutoUpdate = false;
  function aimPhotoCamera(pose, photoW, photoH, orbit = {}) {
    const invD = Math.max(pose.invD || 0, 0.05);
    const dist = 1 / invD;
    const focal = pose.scale * dist;
    const R = buildRotationYXZ(pose.yaw, pose.pitch, pose.roll);
    // Rows of the head rotation are the camera axes expressed in head space.
    const view = new THREE.Matrix4().set(
      R[0], R[3], R[6], 0,
      R[1], R[4], R[7], 0,
      R[2], R[5], R[8], 0,
      0, 0, 0, 1,
    );
    const turn = new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(orbit.pitch || 0, orbit.yaw || 0, 0, 'YXZ'));
    const pivot = new THREE.Vector3(...HEAD_PIVOT);
    photoCamera.matrix.makeTranslation(pivot.x, pivot.y, pivot.z).multiply(turn).multiply(view)
      .multiply(new THREE.Matrix4().makeTranslation(0, 0, dist));
    photoCamera.updateMatrixWorld(true);
    const near = Math.max(0.02, dist - 0.6);
    const far = dist + 9;
    photoCamera.projectionMatrix.set(
      (2 * focal) / photoW, 0, 1 - (2 * pose.tx) / photoW, 0,
      0, (2 * focal) / photoH, (2 * pose.ty) / photoH - 1, 0,
      0, 0, -(far + near) / (far - near), (-2 * far * near) / (far - near),
      0, 0, -1, 0,
    );
    photoCamera.projectionMatrixInverse.copy(photoCamera.projectionMatrix).invert();
    return photoCamera;
  }

  /** Render from a solved photo pose. `frame` is the pixel size that the pose refers to. */
  function renderPose(pose, frame, { height = 768, orbit } = {}) {
    const outH = Math.max(128, Math.min(2048, Math.round(height)));
    const outW = Math.max(128, Math.min(2048, Math.round((outH * frame.width) / frame.height)));
    const rect = viewportPane.getBoundingClientRect();
    studioScene.resize(outW, outH);
    updateRig(0);
    studioScene.render(aimPhotoCamera(pose, frame.width, frame.height, orbit));
    const png = canvas.toDataURL('image/png');
    studioScene.resize(Math.max(1, Math.floor(rect.width)), Math.max(1, Math.floor(rect.height)));
    renderFrameNow(0);
    return { png, width: outW, height: outH };
  }

  /** For readDetails: the bare avatar as each photo sees it, with some appearance changed. */
  function drawnBesidePhotos(views) {
    const c = document.createElement('canvas');
    const g = c.getContext('2d', { willReadFrequently: true });
    return (index, appearance) => {
      const { frame, pose } = views[index];
      const keep = Object.fromEntries(Object.keys(appearance).map((k) => [k, state.appearance[k]]));
      const rect = viewportPane.getBoundingClientRect();
      applyAppearanceState(appearance);
      hairSystem.group.visible = false;
      studioScene.resize(frame.width, frame.height);
      updateRig(0);
      hairSystem.group.visible = false;
      studioScene.render(aimPhotoCamera(pose, frame.width, frame.height));
      c.width = frame.width;
      c.height = frame.height;
      g.drawImage(canvas, 0, 0, frame.width, frame.height);
      hairSystem.group.visible = true;
      applyAppearanceState(keep);
      studioScene.resize(Math.max(1, Math.floor(rect.width)), Math.max(1, Math.floor(rect.height)));
      return g.getImageData(0, 0, frame.width, frame.height);
    };
  }

  /** Render the avatar from the solved camera of fitted photo `index` (0-based). */
  function renderPhotoView(index, opts) {
    const pose = photoState.poses?.[index];
    const photo = photoState.photos[index];
    return pose && photo ? renderPose(pose, photo.imageData, opts) : null;
  }

  /** What the face does at rest, on average over photos without a smile or open mouth. */
  function restingFace(photos) {
    const calm = photos.filter((p) => !p.posed);
    const out = {};
    for (const name of Object.keys(calm[0]?.expressions || {})) {
      const v = calm.reduce((s, p) => s + p.expressions[name], 0) / calm.length;
      if (v > 0.04) out[name] = Number(Math.min(0.6, v).toFixed(3));
    }
    return out;
  }

  // M2: Multi-photo fitting & delighted UV albedo state (in memory only!)
  let nextPhotoId = 1;
  let activePhotoAlbedo = null;
  let photoSkinSource = null; // the last fit, so photo skin can be chosen afterwards without fitting again
  let photoSkinWanted = false; // the latest click on the skin choice
  let facePoints = null;
  const photoState = {
    photos: [],
    fitting: false,
    hasAlbedo: false,
    albedoStrength: 0,
    lastFit: null,
    poses: null,
    statusMessage: '',
  };

  function getPublicPhotoState() {
    return {
      photos: photoState.photos.map((p) => ({
        id: p.id,
        name: p.name,
        mimeType: p.mimeType,
        viewHint: p.viewHint,
        width: p.imageData?.width ?? 0,
        height: p.imageData?.height ?? 0,
        confidence: p.detected?.confidence ?? 0,
        yawEst: p.detected?.yawEst ?? 0,
        dataUrl: p.dataUrl,
      })),
      photoCount: photoState.photos.length,
      fitting: photoState.fitting,
      hasAlbedo: photoState.hasAlbedo,
      photoSkinAvailable: Boolean(photoSkinSource),
      albedoStrength: photoState.albedoStrength,
      lastFit: photoState.lastFit ? { ...photoState.lastFit } : null,
      statusMessage: photoState.statusMessage,
    };
  }

  function getPhotoFitSummary() {
    return {
      photoCount: photoState.photos.length,
      fitting: photoState.fitting,
      hasAlbedo: photoState.hasAlbedo,
      photoSkinAvailable: Boolean(photoSkinSource),
      albedoStrength: photoState.albedoStrength,
      lastFit: photoState.lastFit ? { ...photoState.lastFit } : null,
      statusMessage: photoState.statusMessage,
    };
  }

  function syncPhotoUI() {
    ui?.syncPhoto(getPublicPhotoState());
  }

  async function uploadPhotos(entries = [], { clearExisting = false } = {}) {
    if (clearExisting) {
      photoState.photos = [];
      photoState.poses = null;
      photoSkinSource = null;
    }
    const remaining = Math.max(0, 10 - photoState.photos.length);
    const slice = entries.slice(0, remaining);
    for (const entry of slice) {
      const dataUrl = String(entry.dataUrl || '');
      if (!dataUrl) continue;
      const imageData = await loadImageData(dataUrl);
      const detectOpts = { viewHint: entry.viewHint || 'auto' };
      if (Array.isArray(entry.landmarks2D) && entry.landmarks2D.length) {
        detectOpts.landmarks2D = entry.landmarks2D;
      }
      if (Number.isFinite(entry.yawEst)) {
        detectOpts.yawEst = entry.yawEst;
      }
      const detected = await detectFace(imageData, detectOpts);
      photoState.photos.push({
        id: nextPhotoId++,
        name: entry.name || `photo-${nextPhotoId - 1}`,
        dataUrl,
        mimeType: entry.mimeType || 'image/jpeg',
        viewHint: entry.viewHint || 'auto',
        imageData,
        detected,
      });
    }
    photoState.statusMessage =
      photoState.photos.length > 0
        ? `${photoState.photos.length} photo(s) staged locally. Click Fit Avatar to optimize.`
        : '';
    syncPhotoUI();
    return getPhotoFitSummary();
  }

  function removePhoto(id) {
    photoState.photos = photoState.photos.filter((p) => p.id !== id);
    photoState.poses = null;
    photoSkinSource = null;
    syncPhotoUI();
  }

  function clearPhotos() {
    photoState.photos = [];
    photoState.poses = null;
    photoSkinSource = null;
    photoState.statusMessage = '';
    if (photoState.hasAlbedo) {
      clearPhotoAlbedo();
    }
    syncPhotoUI();
  }

  function setPhotoAlbedoStrength(strength) {
    const s = clamp01(Number(strength) || 0);
    if (activePhotoAlbedo?.texture) {
      photoState.albedoStrength = s;
      gnmModel.setPhotoAlbedo(activePhotoAlbedo.texture, s, activePhotoAlbedo.canvas);
    } else if (s > 0) {
      applyPhotoSkin(s);
    }
    syncPhotoUI();
    return {
      hasAlbedo: photoState.hasAlbedo,
      albedoStrength: photoState.albedoStrength,
    };
  }

  function clearPhotoAlbedo() {
    if (activePhotoAlbedo?.dispose) activePhotoAlbedo.dispose();
    activePhotoAlbedo = null;
    gnmModel.clearPhotoAlbedo();
    photoState.hasAlbedo = false;
    photoState.albedoStrength = 0;
    if (photoState.lastFit) Object.assign(photoState.lastFit, { coverage: 0, albedoStats: null });
    syncPhotoUI();
    return { hasAlbedo: false, albedoStrength: 0 };
  }

  /**
   * Take the skin from the photos of the last fit. Uses the glasses and hairstyle
   * the avatar has now, so both can be chosen between the fit and this call.
   */
  function applyPhotoSkin(strength) {
    if (!photoSkinSource) return false;
    const { prepared, fit, gnmData, detail, rest } = photoSkinSource;
    eyewear.update(state.eyewear); // on the current face, since the frame is left out of the skin
    const proj = projectPhotosToAlbedo(prepared, fit.poses, gnmData, {
      size: 1024,
      sliders: fit.sliders,
      identityDetail: detail,
      restingFace: rest,
      bald: state.hair.style === 'bald',
      framePoints: eyewear.framePoints(),
      skinBase: faceColor(skinSettings(state.appearance, skinComposer.meta.controls), skinComposer.meta.controls),
      acceptedPhotoIndices: fit.acceptedPhotoIndices,
      perPhotoErrors: fit.perPhotoErrors,
      delight: true,
    });
    clearPhotoAlbedo();
    if (!proj.photoCount) return false;
    activePhotoAlbedo = proj;
    // Lower initial blend on single-view or warned fits so uneven photo lighting never dominates base PBR skin
    const s = strength ?? ((fit.quality?.status === 'warn' || fit.acceptedPhotoIndices.length <= 1) ? 0.55 : 0.85);
    gnmModel.setPhotoAlbedo(proj.texture, s, proj.canvas);
    photoState.hasAlbedo = true;
    photoState.albedoStrength = s;
    if (photoState.lastFit) {
      Object.assign(photoState.lastFit, { coverage: Number(proj.coverage.toFixed(4)), albedoStats: proj.stats });
    }
    syncPhotoUI();
    return true;
  }

  async function fitAvatarFromPhotos(opts = {}) {
    if (photoState.photos.length === 0) {
      throw new Error('Upload at least 1 reference photo before fitting.');
    }
    photoState.fitting = true;
    photoState.statusMessage = 'Fitting the face to the photos…';
    syncPhotoUI();
    try {
      const gnmData = gnmModel.getPhotoFitData();
      const photos = [...photoState.photos];
      const revision = avatarRevision;
      const prepared = photos.map((p) => ({
        name: p.name,
        imageData: p.imageData,
        detected: p.detected.detected,
        reason: p.detected.reason,
        landmarks2D: p.detected.landmarks2D,
        yawEst: p.detected.yawEst,
        bbox: p.detected.bbox,
        confidence: p.detected.confidence,
        expressions: p.detected.expressions || { smileScore: 0, jawOpen: 0 },
        weight: p.detected.confidence || 0,
      }));
      const fit = fitPhotos(prepared, gnmData, {
        iterations: opts.iterations,
        lambdaPrior: opts.regularization !== undefined ? Number(opts.regularization) * 1e-4 : undefined,
      });

      // Quality gate: refuse to apply sliders or project albedo on rejected fits
      if (fit.quality?.status === 'rejected') {
        photoState.lastFit = {
          normalizedError: Number.isFinite(fit.normalizedError) ? Number(fit.normalizedError.toFixed(6)) : null,
          perPhotoErrors: fit.perPhotoErrors.map((e) => (Number.isFinite(e) ? Number(e.toFixed(6)) : null)),
          landmarksUsed: fit.landmarksUsed,
          iterations: fit.iterations,
          photoCount: prepared.length,
          acceptedCount: fit.acceptedPhotoIndices.length,
          rejectedPhotos: fit.rejectedPhotos,
          saturatedCount: fit.saturatedCount,
          quality: fit.quality,
          coverage: 0,
        };
        photoState.statusMessage = `Fit rejected: ${(fit.quality.warnings || ['Low confidence']).join(' ')}`;
        return getPhotoFitSummary();
      }

      // Refine with every face point and all identity modes. Photos with explicit
      // landmarks have no dense points and keep the slider fit.
      const dense = fit.acceptedPhotoIndices.filter((i) => photos[i].detected.points478);
      let detail = null;
      let rest = {};
      let shapeErrorMm = null;
      if (dense.length > 0 && opts.dense !== false) {
        facePoints ??= await (await fetch('./assets/face_points.json')).json();
        const start = new Float64Array(gnmData.idScales.length);
        addSliders(start, fit.sliders, gnmData);
        const shape = fitShape(
          dense.map((i) => ({ points478: photos[i].detected.points478, pose: fit.poses[i] })),
          gnmData,
          facePoints,
          {
            start,
            iterations: opts.iterations,
            // 4 is the slider solver's default weight, so the option scales both alike.
            strength: opts.strength ?? (opts.regularization !== undefined ? 24 / Math.max(0.24, opts.regularization) : undefined),
          },
        );
        if (shape) {
          const split = splitIdentity(shape.identity, gnmData);
          fit.sliders = split.sliders;
          fit.saturatedCount = gnmData.sliderDefs.filter((s) => Math.abs(split.sliders[s.id]) >= 0.96 * s.max).length;
          fit.quality.saturatedCount = fit.saturatedCount;
          detail = split.detail;
          shapeErrorMm = Number(shape.errorMm.toFixed(2));
          // The gate has only seen the coarse fit; from here on this one counts. A face is about 90 mm from brow to chin.
          dense.forEach((i, n) => { fit.perPhotoErrors[i] = shape.photoErrorsMm[n] / 90; });
          fit.normalizedError = shape.errorMm / 90;
          const { quality } = fit;
          quality.normalizedError = Number(fit.normalizedError.toFixed(6));
          quality.warnings = (quality.warnings || []).filter((w) => !w.startsWith('Moderate fit residual'));
          if (shape.errorMm > 2.2) quality.warnings.push(`The face points are off by ${shapeErrorMm} mm on average.`);
          quality.status = quality.warnings.length ? 'warn' : 'good';
          dense.forEach((i, n) => { fit.poses[i] = shape.poses[n]; });
          rest = restingFace(dense.map((i, n) => ({
            expressions: shape.expressions[n],
            posed: (photos[i].detected.expressions?.smileScore || 0) > 0.35 ||
              (photos[i].detected.expressions?.jawOpen || 0) > 0.14,
          })));
        }
      }
      if (photos.some((p, i) => p !== photoState.photos[i]) || photos.length !== photoState.photos.length || revision !== avatarRevision) {
        throw new Error('The avatar or the photos changed meanwhile, so nothing was applied.');
      }

      // Apply the fitted shape. The solved faces are symmetric, so the random
      // asymmetry of a preset would only move them away from the photos.
      state.asymmetry = { ...defaultAsymmetryState(), asymmetry: 0 }; // and no random face under the fitted one
      gnmModel.setAsymmetry?.(state.asymmetry);
      ui?.syncAsymmetry?.(state.asymmetry);
      gnmModel.setIdentityDetail(detail);
      state.restingFace = { ...rest }; // expression edits change this copy, not the fit
      applySemanticSliders({ lidFold: 0, age: 0, lipBow: 0, philtrum: 0, ...fit.sliders }, true); // not read from photos, the last two when only the coarse fit worked: not the last avatar's
      photoState.poses = fit.poses;

      // Apply calibrated appearance estimates
      if (fit.appearance) {
        const apPatch = {};
        if (Number.isFinite(fit.appearance.skinTone)) apPatch.skinTone = fit.appearance.skinTone;
        if (fit.appearance.skinUndertone) apPatch.undertone = fit.appearance.skinUndertone;
        if (fit.appearance.eyeColor) apPatch.eyeColor = fit.appearance.eyeColor;
        if (fit.appearance.lipColor) apPatch.lipColor = fit.appearance.lipColor;
        const seen = readAppearance(fit.acceptedPhotoIndices.map((i) => ({
          imageData: prepared[i].imageData,
          points478: photos[i].detected.points478,
        })));
        if (seen) {
          apPatch.skinTone = Number(seen.tone.toFixed(3));
          apPatch.undertone = seen.undertone;
          apPatch.eyeColor = seen.eyeColor;
          apPatch.lipColor = seen.lipColor;
          if (seen.browThickness !== null) {
            const thick = seen.browThickness > 1.6;
            const withPoints = fit.acceptedPhotoIndices.filter((i) => photos[i].detected.points478?.length >= 478);
            const line = readBrowLine(
              withPoints.map((i) => ({ imageData: prepared[i].imageData, points478: photos[i].detected.points478 })),
              withPoints.map((i) => fit.poses[i]),
              gnmData,
              { sliders: fit.sliders, identityDetail: detail, restingFace: rest },
            );
            fit.appearance.browLine = line;
            applyHairState({
              browShape: [0, 0, 0],
              browSpacing: 0,
              browLine: line && line.map(([x, y, half]) => [x, y, Number((half / seen.browThickness).toFixed(2))]),
              browStyle: thick ? 'thick' : 'natural',
              browThickness: Number((seen.browThickness / (thick ? 1.38 : 1)).toFixed(2)),
              ...(seen.browColor ? { browColor: seen.browColor } : {}),
            });
            if (seen.browColor) apPatch.browColor = seen.browColor;
          }
          Object.assign(fit.appearance, { skinTone: apPatch.skinTone, skinUndertone: apPatch.undertone, eyeColor: seen.eyeColor, lipColor: seen.lipColor, seen });
        }
        // The skin controls, solved together with the light
        const skin = readSkin(
          fit.acceptedPhotoIndices.map((i) => prepared[i]),
          fit.acceptedPhotoIndices.map((i) => fit.poses[i]),
          gnmData,
          skinComposer.sampleModel(gnmData.skinUvs),
          { sliders: fit.sliders, identityDetail: detail, restingFace: rest, lights: seen?.lights },
        );
        if (skin) {
          Object.assign(apPatch, skin.settings);
          if (seen) apPatch.eyeColor = seen.eyeColorIn(skin.cast);
          Object.assign(fit.appearance, { skinTone: skin.settings.skinTone, skinUndertone: skin.settings.undertone, skin: skin.controls });
        }
        applyAppearanceState(apPatch);
        const details = readDetails(
          fit.acceptedPhotoIndices.map((i) => prepared[i]),
          fit.acceptedPhotoIndices.map((i) => fit.poses[i]),
          gnmData,
          { sliders: fit.sliders, identityDetail: detail, restingFace: rest },
          drawnBesidePhotos(fit.acceptedPhotoIndices.map((i) => ({ frame: prepared[i].imageData, pose: fit.poses[i] }))),
        );
        applyAppearanceState(details);
        fit.appearance.details = details;
      }

      photoState.lastFit = {
        normalizedError: Number(fit.normalizedError.toFixed(6)),
        perPhotoErrors: fit.perPhotoErrors.map((e) => (Number.isFinite(e) ? Number(e.toFixed(6)) : null)),
        landmarksUsed: fit.landmarksUsed,
        iterations: fit.iterations,
        photoCount: prepared.length,
        acceptedCount: fit.acceptedPhotoIndices.length,
        rejectedPhotos: fit.rejectedPhotos,
        saturatedCount: fit.saturatedCount,
        quality: fit.quality,
        coverage: 0,
        albedoStats: null,
        sliders: fit.sliders,
        shapeErrorMm,
        restingFace: rest,
        poses: fit.poses,
        identityDetail: detail ? detail.map((v) => Number(v.toFixed(3))) : null,
        appearance: fit.appearance,
      };
      photoState.statusMessage = '';
      photoSkinSource = { prepared, fit, gnmData, detail, rest };
      if (opts.applyAlbedo !== true || !applyPhotoSkin(opts.albedoStrength)) clearPhotoAlbedo();
      renderFrameNow(0);
      return getPhotoFitSummary();
    } catch (err) {
      photoState.statusMessage = `Fit failed: ${err.message}`;
      throw err;
    } finally {
      photoState.fitting = false;
      syncPhotoUI();
    }
  }

  async function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
      reader.readAsDataURL(file);
    });
  }

  /** A picture or a model with the previous hair would look finished and be wrong. */
  async function hairOrError() {
    if ((await hairSystem?.waitForReady?.()) === false) throw new Error(`${hairSystem.getMissing()} could not be loaded`);
  }

  async function exportGLBBytesInternal({ includeMorphs = true, download = false, includeBase64 = true, maxBase64Bytes = Infinity, filename } = {}) {
    await hairOrError();
    renderFrameNow(0);
    const shaderAppearance = buildShaderAppearance();
    paintSkin(shaderAppearance, true);
    const result = await gnmModel.exportGLB?.(hairSystem?.group, shaderAppearance, state.hair, { includeMorphs, eyewear: eyewear?.group });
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
    let downloaded = false;
    if (download) {
      downloadBlob(
        new Blob([buf], { type: 'model/gltf-binary' }),
        filename || `avatar-studio-${state.presetId || 'custom'}.glb`,
      );
      downloaded = true;
    }
    let base64;
    if (includeBase64 && bytes.length <= maxBase64Bytes) {
      let binary = '';
      const chunk = 0x8000;
      for (let i = 0; i < bytes.length; i += chunk) {
        binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
      }
      base64 = btoa(binary);
    }
    const view = new DataView(buf);
    const magic = view.getUint32(0, true);
    const version = view.getUint32(4, true);
    const length = view.getUint32(8, true);
    const jsonChunkLen = view.getUint32(12, true);
    const jsonChunkType = view.getUint32(16, true);
    const jsonBytes = new Uint8Array(buf, 20, jsonChunkLen);
    const json = JSON.parse(new TextDecoder().decode(jsonBytes));
    const skinMesh = json.meshes?.find((m) => m.name?.toLowerCase?.().includes('skin')) || json.meshes?.[0];
    const morphTargetCount = skinMesh?.primitives?.[0]?.targets?.length ?? 0;
    return {
      byteLength: bytes.length,
      magic,
      version,
      length,
      jsonChunkType,
      json,
      morphTargetCount,
      downloaded,
      hasProjectedPhotoSkin: Boolean(photoState.hasAlbedo && photoState.albedoStrength > 0),
      base64,
    };
  }

  // M3: MCP bridge client + 16-tool runner
  const mcpStudioController = {
    getFullState: () => ({
      presetId: state.presetId,
      identity: { ...state.identity },
      asymmetry: { ...state.asymmetry },
      appearance: { ...state.appearance },
      hair: { ...state.hair },
      eyewear: { ...state.eyewear },
      studio: { ...state.studio },
      camera: getCameraState(),
      expressionPresetId: state.expressionPresetId,
      expressions: { ...mergedExpr },
      animation: { ...state.animation },
      photo: getPhotoFitSummary(),
      stats: {
        ...getMeshStats(),
        fps: Number(lastFps.toFixed(1)),
      },
      recipe: getRecipe(),
    }),
    getRecipe,
    applyRecipe,
    listPresets: () => ({
      avatars: (AVATAR_PRESETS || []).map((p) => ({ id: p.id, name: p.name, tagline: p.tagline })),
      expressions: (Array.isArray(EXPRESSION_PRESETS) ? EXPRESSION_PRESETS : Object.values(EXPRESSION_PRESETS || {})).map(
        (p) => ({ id: p.id || p.name, name: p.label || p.name || p.id }),
      ),
      lighting: Object.keys(LIGHTING_PRESETS || {}),
      cameras: Object.keys(CAMERA_PRESETS || {}),
      hairStyles: Array.isArray(HAIR_STYLES) ? HAIR_STYLES.map((s) => s.id ?? s) : Object.keys(HAIR_STYLES || {}),
      browStyles: Array.isArray(BROW_STYLES) ? BROW_STYLES.map((s) => s.id ?? s) : Object.keys(BROW_STYLES || {}),
      beardStyles: Array.isArray(BEARD_STYLES) ? BEARD_STYLES.map((s) => s.id ?? s) : Object.keys(BEARD_STYLES || {}),
      eyewearStyles: Object.keys(EYEWEAR_STYLES),
      identitySliders: (gnmModel.sliders || []).map((s) => s.id),
      expressionNames: [...(gnmModel.expressionNames || [])],
    }),
    getSliderDefs: () => gnmModel.sliders || [],
    getPresetId: () => state.presetId,
    getIdentityState: () => ({ ...state.identity }),
    getAppearanceState: () => ({ ...state.appearance }),
    getHairState: () => ({ ...state.hair }),
    getEyewearState: () => ({ ...state.eyewear }),
    waitForHairReady: () => hairSystem?.waitForReady?.(),
    getMissingHair: () => hairSystem?.getMissing(),
    getStudioState: () => ({ ...state.studio }),
    getCameraState,
    getExpressions: () => ({ ...mergedExpr }),
    applyPreset: (id) => applyPreset(id),
    setSemanticSliders: (map) => applySemanticSliders(map, true),
    setAsymmetry: (partial) => applyAsymmetryState(partial),
    getAsymmetry: () => ({ ...state.asymmetry }),
    setAppearance: (partial) => applyAppearanceState(partial),
    setSkinMarks: (marks) => applyAppearanceState({ skinMarks: Array.isArray(marks) ? marks : [] }),
    getSkinMarks: () => gnmModel.getSkinMarks?.() || [],
    setHair: (partial) => applyHairState(partial),
    setEyewear: (partial) => applyEyewearState(partial),
    setExpressionPreset: (id) => applyExpressionPreset(id),
    setExpressions: (map) => applyExpressionsMap(map, true),
    resetExpressions: () => resetExpressions('neutral'),
    setGaze: (x, y) => {
      exprGaze = { x: Number(x) || 0, y: Number(y) || 0 };
      gnmModel.setEyeGaze?.({ x: exprGaze.x, y: exprGaze.y });
    },
    setLiveAnimation: (flag) => setLiveAnimation(flag),
    speakText: (text, opts) => lipSync.speakText?.(text, opts),
    stopSpeech: () => {
      lipSync.stop?.();
      lipSync.stopMic?.();
    },
    uploadPhotos,
    fitAvatarFromPhotos,
    setPhotoAlbedoStrength,
    setStudio: (partial) => {
      if (partial?.lightingPreset) applyLightingPreset(partial.lightingPreset);
      applyStudioState(partial);
    },
    setCamera: (name, instant) => setCameraPreset(name, instant),
    setFocalLength: (mm) => {
      studioCam.setFocalLength?.(mm);
      ui?.syncStudio(state.studio, getCameraState());
    },
    setOrthographic: (flag) => {
      if (typeof studioCam.setProjection === 'function') {
        studioCam.setProjection(flag ? 'orthographic' : 'perspective');
      } else {
        studioCam.setOrthographic?.(flag);
      }
      ui?.syncStudio(state.studio, getCameraState());
    },
    renderNow: () => renderFrameNow(0),
    renderImage: (opts) => renderImageWithSize(opts),
    exportGLBBytes: (opts) => exportGLBBytesInternal(opts),
  };

  const runMcpTool = createToolRunner(mcpStudioController);
  const mcpBridge = createBridge({
    run: runMcpTool,
    tools: TOOLS,
    instructions: INSTRUCTIONS,
    onChange: (ms) => ui?.syncMcp(ms),
    onToolEvent: ({ name, answer }) => {
      if (!answer?.ok) ui?.toast(`MCP ${name} failed: ${answer?.error}`, 'error');
    },
  });

  // Apply first preset immediately before showing UI
  setProgress(94, 'Applying default studio preset…');
  const firstPreset = AVATAR_PRESETS?.[0];
  if (firstPreset) {
    applyPreset(firstPreset.id);
  } else {
    applyStudioState(state.studio);
    updateRig(0.016);
  }
  await hairSystem?.waitForReady?.();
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
    eyewearStyles: EYEWEAR_STYLES,
    hairColors: HAIR_COLORS,
    browStyles: BROW_STYLES,
    beardStyles: BEARD_STYLES,
    lightingPresets: LIGHTING_PRESETS,
    expressionStore,
    recipeStore,
    initialState: {
      ...state,
      cameraState: getCameraState(),
      photo: getPublicPhotoState(),
      mcp: mcpBridge.state(),
    },
    callbacks: {
      onApplyPreset: (id) => {
        if (applyPreset(id)) {
          const p = getPresetById(id);
          ui.toast(`Loaded ${p?.name || id}`);
        }
      },
      onSemanticSlider: (id, val) => applySemanticSliders({ [id]: val }, true),
      onAsymmetryChange: (partial) => applyAsymmetryState(partial),
      onRandomizeAsymmetry: () => {
        applyAsymmetryState({
          faceSeed: Math.floor(Math.random() * 999) + 1,
          faceVariation: state.asymmetry?.faceVariation || 0.7,
          asymmetrySeed: Math.floor(Math.random() * 999) + 1,
          eyeHeightAsym: Number(((Math.random() * 2 - 1) * 0.45).toFixed(2)),
          browAsym: Number(((Math.random() * 2 - 1) * 0.55).toFixed(2)),
          noseDeviation: Number(((Math.random() * 2 - 1) * 0.35).toFixed(2)),
          mouthAsym: Number(((Math.random() * 2 - 1) * 0.40).toFixed(2)),
          jawAsym: Number(((Math.random() * 2 - 1) * 0.35).toFixed(2)),
        });
      },
      onResetIdentity: () => {
        const reset = {};
        for (const s of gnmModel.sliders || []) reset[s.id] = s.default ?? 0;
        gnmModel.setIdentityDetail(null);
        state.restingFace = {};
        applySemanticSliders(reset, true);
        applyAsymmetryState({ ...defaultAsymmetryState(), asymmetry: 0 });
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
      onEyewearChange: (partial) => applyEyewearState(partial),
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
      onSaveRecipe: (name) => {
        const replaced = recipeStore.save(getRecipe(name));
        state.name = name;
        ui.toast(`${replaced ? 'Updated' : 'Saved'} "${name}"${photoState.hasAlbedo ? ' without the skin from photos' : ''}`);
      },
      onLoadRecipe: async (input) => {
        const { recipe, ready } = await applyRecipe(input);
        if (ready) ui.toast(`Loaded "${recipe.name || 'avatar'}"`);
        else ui.toast('Loaded, but its hair could not be fetched. Try again in a few seconds.', 'warn');
      },
      onExportRecipe: (name) => {
        const json = JSON.stringify(getRecipe(name), null, 2);
        downloadBlob(new Blob([json], { type: 'application/json' }), recipeFileName(name));
        ui.toast(`Exported "${name}"${photoState.hasAlbedo ? ' without the skin from photos' : ''}`);
      },
      onSnapshotPNG: async () => {
        try {
          await hairOrError();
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
          await exportGLBBytesInternal({ download: true, includeBase64: false });
          ui.toast('Exported GLB (bust + hair)');
        } catch (err) {
          ui.toast(`Export failed: ${err.message}`, 'error');
        }
      },
      onAddPhotoFiles: async (files) => {
        try {
          const entries = [];
          for (const file of files) {
            const dataUrl = await readFileAsDataUrl(file);
            entries.push({ name: file.name, mimeType: file.type || 'image/jpeg', dataUrl });
          }
          await uploadPhotos(entries);
          ui.toast(`Added ${entries.length} photo(s)`);
        } catch (err) {
          ui.toast(`Photo load failed: ${err.message}`, 'error');
        }
      },
      onRemovePhoto: (id) => removePhoto(id),
      onClearPhotos: () => clearPhotos(),
      onFitPhotos: async () => {
        try {
          // A new fit keeps the skin the user chose after the last one. The first is always clean.
          const res = await fitAvatarFromPhotos({ applyAlbedo: photoState.hasAlbedo, albedoStrength: photoState.hasAlbedo ? photoState.albedoStrength : undefined });
          const q = res.lastFit?.quality;
          if (q?.status === 'rejected') {
            ui.toast(`Fit rejected: ${(q.warnings || ['low quality'])[0]}`, 'error');
          } else if (q?.status === 'warn') {
            ui.toast(`Fit applied (${res.lastFit?.normalizedError?.toFixed(4)}) with warning`, 'warn');
          } else {
            ui.toast(`Fit done · err ${res.lastFit?.normalizedError?.toFixed(4)}`);
          }
        } catch (err) {
          ui.toast(`Fit failed: ${err.message}`, 'error');
        }
      },
      onPhotoAlbedoStrength: (val) => setPhotoAlbedoStrength(val),
      onPhotoSkin: async (on) => {
        photoSkinWanted = on;
        if (!on) {
          clearPhotoAlbedo();
          return;
        }
        if (photoState.hasAlbedo) return;
        ui.toast('Reading the skin from your photos…');
        await new Promise((resolve) => setTimeout(resolve, 60)); // let the message show, since this takes a second or two
        if (!photoSkinWanted || photoState.fitting || photoState.hasAlbedo) return;
        if (!applyPhotoSkin()) ui.toast('No skin could be read from these photos', 'error');
      },
      onMcpToggle: () => {
        const s = mcpBridge.state();
        if (s.wanted || s.status === 'on' || s.status === 'connecting') {
          mcpBridge.disconnect();
          ui.toast('MCP disconnected');
        } else {
          mcpBridge.connect();
          ui.toast('Connecting to MCP relay…');
        }
      },
      onMcpRotate: () => {
        mcpBridge.rotateCode();
        ui.toast('Generated new MCP URL');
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
    setAsymmetry: (partial) => {
      applyAsymmetryState(partial);
      renderFrameNow(0);
    },
    getAsymmetry: () => ({ ...state.asymmetry }),
    setSkinMarks: (marks) => {
      applyAppearanceState({ skinMarks: Array.isArray(marks) ? marks : [] });
      renderFrameNow(0);
    },
    getSkinMarks: () => gnmModel.getSkinMarks?.() || [],
    setAppearance: (partial) => {
      applyAppearanceState(partial);
      renderFrameNow(0);
    },
    setHair: (partial) => {
      applyHairState(partial);
      renderFrameNow(0);
    },
    setEyewear: (partial) => {
      const ok = applyEyewearState(partial);
      renderFrameNow(0);
      return ok;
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
    /** For the checks: a copy of every point of the head at rest, x, y and z in metres. */
    getRestingHead: () => gnmModel.getIdentityOrigVertices().slice(),
    /**
     * For the checks: the spectacles in pieces, and the skin they are fitted to. `index` are triangles of points in
     * `getRestingHead()`, and the points of the pieces lie in the same space.
     */
    getEyewearFit: () => {
      eyewear.update(state.eyewear);
      const { skinIndices, skinRenderToOrig } = gnmModel.getPhotoFitData();
      return { pieces: eyewear.pieces(), head: gnmModel.getIdentityOrigVertices(), index: skinIndices.map((i) => skinRenderToOrig[i]) };
    },
    /** For the checks: the skin's triangles, and where their corners lie, face and have their grain. `inner`: wet or in the mouth. `lids`: first and last point of the lids. */
    getSkin: () => {
      const { geom: { index, attributes: a }, lids } = gnmModel.getSkinSurface();
      const inner = Array.from({ length: a.position.count }, (_, i) => a.mouthSock.getX(i) > 0.05 || Math.max(a.aLid.getX(i), a.aLid.getY(i)) > 0.05);
      return { index: index.array, position: a.position.array, normal: a.normal.array, grain: a.aGrain.array, grainWay: a.aGrainWay.array, inner, lids };
    },
    /**
     * For the checks: the edges of both eyes' lids from nose to temple, and the roots and tips of the lashes, in metres.
     * `above`: the skin above each point of the upper edge, row by row: how far up along the eyeball and how far out from it
     * in millimetres. `sees`: where along each lid one stops seeing the eyeball, in millimetres from its middle (towards the
     * temple, up) and out from its surface, and how red the lid is from there in. Both with the head held straight.
     */
    getEyelids: () => {
      const { eyes, points, paint } = gnmModel.getLashLines();
      const sees = (k, [x, y, z, radius]) => {
        const first = k.point - LASH_ROW, i = (first + FILM_ROW) * 3, d = [points[i] - x, points[i + 1] - y, points[i + 2] - z];
        return { x: Math.abs(d[0]) * Math.sign(d[0] * x) * 1000, y: d[1] * 1000, out: (Math.hypot(...d) - radius) * 1000, red: Math.max(...Array.from({ length: FILM_ROW + 1 }, (_, r) => paint[(first + r) * 3 + 1])) };
      };
      const edge = (line, ball) => line.map((k) => ({ s: k.s, at: [...points.subarray(k.point * 3, k.point * 3 + 3)], sees: sees(k, ball) }));
      const above = (k) => Array.from({ length: LID_ROWS - LASH_ROW }, (_, r) => [k.u, k.e].map((axis) =>
        axis.reduce((sum, v, x) => sum + v * (points[(k.point + r) * 3 + x] - points[k.point * 3 + x]) * 1000, 0)));
      return { eyes: eyes.map((e) => ({ upper: edge(e.upper, e.ball).map((k, i) => ({ ...k, above: above(e.upper[i]) })), lower: edge(e.lower, e.ball) })), lashes: hairSystem.getLashRoots() };
    },
    setDebugScalpMagenta: (enabled) => {
      state.appearance.debugScalpMagenta = Boolean(enabled);
      renderFrameNow(0);
    },
    getHairState: () => ({ ...state.hair }),
    waitForHairReady: () => hairSystem?.waitForReady?.(),
    getMissingHair: () => hairSystem?.getMissing(),
    getAppearanceState: () => ({ ...state.appearance }),
    getRecipe,
    applyRecipe: async (input) => {
      const { ready } = await applyRecipe(input);
      renderFrameNow(0);
      return ready;
    },
    uploadPhotos: (entries, opts) => uploadPhotos(entries, opts),
    fitAvatarFromPhotos: (opts) => fitAvatarFromPhotos(opts),
    setPhotoAlbedoStrength: (val) => setPhotoAlbedoStrength(val),
    applyPhotoSkin: (strength) => applyPhotoSkin(strength),
    clearPhotoAlbedo: () => clearPhotoAlbedo(),
    getPhotoFitState: () => getPhotoFitSummary(),
    renderPhotoView: (index, opts) => renderPhotoView(index, opts),
    renderPose: (pose, frame, opts) => renderPose(pose, frame, opts),
    getPhotoFitData: () => gnmModel.getPhotoFitData(),
    readAppearance, // for tools/calibrate-landmarks.mjs
    getAvatarState: () => ({ ...mcpStudioController.getFullState(), identityDetail: gnmModel.getIdentityDetail(), restingFace: { ...state.restingFace } }),
    setIdentityDetail: (arr) => {
      gnmModel.setIdentityDetail(arr);
      renderFrameNow(0);
    },
    mcpConnect: () => {
      mcpBridge.connect();
      return mcpBridge.state();
    },
    mcpDisconnect: () => {
      mcpBridge.disconnect();
      return mcpBridge.state();
    },
    getMcpState: () => mcpBridge.state(),
    getMcpUrl: () => mcpBridge.mcpUrl(),
    exportGLBBytes: (opts) => exportGLBBytesInternal(opts),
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
