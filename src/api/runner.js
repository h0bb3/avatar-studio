/**
 * Avatar Studio — MCP Tool Runner
 * Executes the 15 MCP tools from src/api/schema.js against the live studio controller
 * with strict enum/key validation and compact GLB export metadata by default.
 */

import { TOOLS } from './schema.js';

const ANGLE_RAD_TO_DEG = 180 / Math.PI;
// 23 MiB raw base64-encodes to ~30.7 MiB, safely under the 32 MB WS/HTTP relay envelope cap.
const MAX_BASE64_GLB_BYTES = 23 * 1024 * 1024;
const VALID_APPEARANCE_KEYS = new Set([
  'skinTone', 'undertone', 'skinWarmth', 'skinVariation', 'freckles', 'poreStrength',
  'roughness', 'skinRoughness', 'sssStrength', 'wrinkles',
  'skinRedness', 'underEyeShadow', 'moles', 'blemishes', 'ageSpots', 'skinSeed',
  'birthmark', 'birthmarkStrength', 'skinMarks',
  'stubble', 'stubbleColor',
  'lipColor', 'lipStrength', 'lipOpacity', 'lipGloss',
  'blush', 'blushColor',
  'eyeColor', 'eyeCenterColor', 'eyeHue', 'irisDetail', 'eyeDetail', 'limbalRing', 'pupilSize', 'scleraBrightness',
  'browColor', 'makeupEye', 'eyeshadow', 'eyeshadowColor', 'eyeliner',
  'pedestalColor', 'collarColor',
]);
const VALID_BIRTHMARKS = new Set(['none', 'cafeAuLait', 'portWine', 'cheekPatch', 'foreheadMark']);
const VALID_UNDERTONES = new Set(['warm', 'neutral', 'cool', 'olive']);
const VALID_CAMERA_ALIASES = new Set([
  'default',
  'bust',
  'front',
  'face',
  'threeQuarter',
  'threeQuarterL',
  'threeQuarterR',
  'profile',
  'profileL',
  'profileR',
  'back',
  'eyes',
  'mouth',
]);

function normalizePhotoInput(entry, idx) {
  if (!entry || typeof entry !== 'object') {
    throw new Error(`photos[${idx}] must be an object with dataUrl.`);
  }
  const raw = String(entry.dataUrl || '').trim();
  if (!raw) {
    throw new Error(`photos[${idx}].dataUrl is required.`);
  }
  let dataUrl = raw;
  if (!raw.startsWith('data:')) {
    const mime = entry.mimeType || 'image/jpeg';
    dataUrl = `data:${mime};base64,${raw}`;
  }
  const out = {
    name: entry.name ? String(entry.name) : `photo-${idx + 1}`,
    dataUrl,
    mimeType: entry.mimeType || (dataUrl.match(/^data:([^;,]+)/)?.[1] ?? 'image/jpeg'),
    viewHint: entry.viewHint || 'auto',
  };
  if (Number.isFinite(Number(entry.yawEst))) {
    out.yawEst = Number(entry.yawEst);
  }
  if (Array.isArray(entry.landmarks2D) && entry.landmarks2D.length > 0) {
    out.landmarks2D = entry.landmarks2D;
  }
  return out;
}

function normalizeAppearanceArgs(args = {}) {
  const out = { ...args };
  if (out.skinWarmth !== undefined && out.undertone === undefined) {
    out.undertone = out.skinWarmth > 0.14 ? 'warm' : out.skinWarmth < -0.04 ? 'cool' : 'neutral';
  }
  if (out.roughness !== undefined && out.skinRoughness === undefined) {
    out.skinRoughness = out.roughness;
  }
  if (out.lipStrength !== undefined && out.lipOpacity === undefined) {
    out.lipOpacity = out.lipStrength;
  }
  if (out.makeupEye !== undefined) {
    if (out.eyeshadow === undefined) out.eyeshadow = out.makeupEye;
    if (out.eyeliner === undefined) out.eyeliner = Math.min(1, out.makeupEye * 0.9);
  }
  if (out.pedestalColor !== undefined && out.collarColor === undefined) {
    out.collarColor = out.pedestalColor;
  }
  return out;
}

function normalizeStudioArgs(args = {}) {
  const out = {};
  if (args.lightingPreset !== undefined) out.lightingPreset = args.lightingPreset;
  if (args.keyIntensity !== undefined) out.keyIntensity = args.keyIntensity;
  if (args.fillIntensity !== undefined) out.fillIntensity = args.fillIntensity;
  if (args.rimIntensity !== undefined) out.rimIntensity = args.rimIntensity;
  if (args.envIntensity !== undefined) out.envIntensity = args.envIntensity;
  if (args.exposure !== undefined) out.exposure = args.exposure;
  if (args.keyAngle !== undefined) {
    out.keyAzimuth = Math.abs(args.keyAngle) <= Math.PI * 2
      ? args.keyAngle * ANGLE_RAD_TO_DEG
      : args.keyAngle;
  }
  if (args.keyElevation !== undefined) {
    out.keyElevation = Math.abs(args.keyElevation) <= Math.PI
      ? args.keyElevation * ANGLE_RAD_TO_DEG
      : args.keyElevation;
  }
  if (args.backdropColor !== undefined) out.backdropColor = args.backdropColor;
  else if (args.bgColor !== undefined) out.backdropColor = args.bgColor;
  return out;
}

/** The relay does not enforce the schema, so check keys, types, ranges and colours here. */
function checkAgainstSchema(tool, args) {
  const { properties } = TOOLS.find((t) => t.name === tool).inputSchema;
  for (const [key, value] of Object.entries(args)) {
    const rule = properties[key];
    if (!rule) return `Unknown ${tool} key "${key}".`;
    if (rule.type === 'number' && !(Number.isFinite(value) && value >= rule.minimum && value <= rule.maximum)) {
      return `"${key}" must be a number between ${rule.minimum} and ${rule.maximum}.`;
    }
    if (rule.type === 'string' && typeof value !== 'string') return `"${key}" must be a string.`;
    if (/color$/i.test(key) && !/^#[0-9a-f]{6}$/i.test(value)) return `"${key}" must be a hex color like "#8a6a3a".`;
  }
  return null;
}

export function createToolRunner(studio) {
  return async function runTool(name, args = {}) {
    const hairMissing = () => ({ ok: false, error: `The hairstyle "${studio.getHairState().style}" could not be loaded; the previous one is still shown. Try again in a few seconds.` });
    try {
      const presetsInfo = () => studio.listPresets();

      switch (name) {
        case 'get_state': {
          return { ok: true, result: studio.getFullState() };
        }

        case 'list_presets': {
          return { ok: true, result: presetsInfo() };
        }

        case 'apply_preset': {
          if (!args.id || typeof args.id !== 'string') {
            return { ok: false, error: 'apply_preset requires string "id".' };
          }
          const ok = studio.applyPreset(args.id);
          if (!ok) {
            const validIds = presetsInfo().avatars.map((a) => a.id).join(', ');
            return { ok: false, error: `Unknown preset "${args.id}". Valid presets: ${validIds}` };
          }
          if ((await studio.waitForHairReady()) === false) return hairMissing();
          studio.renderNow();
          return {
            ok: true,
            result: {
              applied: args.id,
              state: studio.getFullState(),
            },
          };
        }

        case 'set_identity': {
          const hasSliders = args.sliders && typeof args.sliders === 'object';
          const hasAsym = args.asymmetry && typeof args.asymmetry === 'object';
          if (!hasSliders && !hasAsym && !args.reset) {
            return { ok: false, error: 'set_identity requires "sliders", "asymmetry", or reset: true.' };
          }
          if (hasSliders || args.reset) {
            const defs = studio.getSliderDefs();
            const validKeys = new Set(defs.map((s) => s.id));
            const map = {};
            if (args.reset) {
              for (const s of defs) map[s.id] = s.default ?? 0;
            }
            for (const [k, v] of Object.entries(args.sliders || {})) {
              if (!validKeys.has(k)) {
                return { ok: false, error: `Unknown identity slider "${k}".` };
              }
              const num = Number(v);
              if (!Number.isFinite(num)) {
                return { ok: false, error: `Invalid numeric value for slider "${k}".` };
              }
              map[k] = Math.max(-1, Math.min(1, num));
            }
            studio.setSemanticSliders(map);
          }
          if (hasAsym) {
            studio.setAsymmetry?.(args.asymmetry);
          }
          studio.renderNow();
          return {
            ok: true,
            result: {
              identity: studio.getIdentityState(),
              asymmetry: studio.getAsymmetry?.(),
            },
          };
        }

        case 'set_appearance': {
          for (const k of Object.keys(args || {})) {
            if (!VALID_APPEARANCE_KEYS.has(k)) {
              return { ok: false, error: `Unknown appearance key "${k}".` };
            }
          }
          const normalized = normalizeAppearanceArgs(args);
          if (normalized.birthmark !== undefined && !VALID_BIRTHMARKS.has(normalized.birthmark)) {
            return { ok: false, error: `Invalid birthmark "${normalized.birthmark}". Valid: ${[...VALID_BIRTHMARKS].join(', ')}` };
          }
          if (normalized.undertone !== undefined && !VALID_UNDERTONES.has(normalized.undertone)) {
            return { ok: false, error: `Invalid undertone "${normalized.undertone}". Valid: ${[...VALID_UNDERTONES].join(', ')}` };
          }
          studio.setAppearance(normalized);
          studio.renderNow();
          return {
            ok: true,
            result: {
              appearance: studio.getAppearanceState(),
            },
          };
        }

        case 'set_hair': {
          const p = presetsInfo();
          if (args.browShape !== undefined && !(Array.isArray(args.browShape) && args.browShape.length === 3 && args.browShape.every((v) => Math.abs(v) <= 8 && typeof v === 'number'))) {
            return { ok: false, error: 'browShape must be three numbers in millimetres, each between -8 and 8.' };
          }
          if (args.style !== undefined && !p.hairStyles.includes(args.style)) {
            return { ok: false, error: `Unknown hair style "${args.style}". Valid: ${p.hairStyles.join(', ')}` };
          }
          if (args.browStyle !== undefined && !p.browStyles.includes(args.browStyle)) {
            return { ok: false, error: `Unknown brow style "${args.browStyle}". Valid: ${p.browStyles.join(', ')}` };
          }
          if (args.beardStyle !== undefined && !p.beardStyles.includes(args.beardStyle)) {
            return { ok: false, error: `Unknown beard style "${args.beardStyle}". Valid: ${p.beardStyles.join(', ')}` };
          }
          studio.setHair(args);
          if ((await studio.waitForHairReady()) === false) return hairMissing();
          studio.renderNow();
          return {
            ok: true,
            result: {
              hair: studio.getHairState(),
            },
          };
        }

        case 'set_eyewear': {
          const problem = checkAgainstSchema('set_eyewear', args);
          if (problem) return { ok: false, error: problem };
          const styles = presetsInfo().eyewearStyles;
          if (args.style !== undefined && !styles.includes(args.style)) {
            return { ok: false, error: `Unknown eyewear style "${args.style}". Valid: ${styles.join(', ')}` };
          }
          studio.setEyewear(args);
          studio.renderNow();
          return { ok: true, result: { eyewear: studio.getEyewearState() } };
        }

        case 'set_expressions': {
          const validExpr = new Set(presetsInfo().expressionNames);
          if (args.weights && typeof args.weights === 'object') {
            for (const k of Object.keys(args.weights)) {
              if (!validExpr.has(k)) {
                return { ok: false, error: `Unknown expression blendshape "${k}".` };
              }
            }
          }
          if (typeof args.liveAnimation === 'boolean') {
            studio.setLiveAnimation(args.liveAnimation);
          }
          if (args.preset) {
            const ok = studio.setExpressionPreset(args.preset);
            if (!ok) {
              return { ok: false, error: `Unknown expression preset "${args.preset}".` };
            }
          } else if (args.reset) {
            studio.resetExpressions();
          }
          if (args.weights && typeof args.weights === 'object') {
            studio.setExpressions(args.weights);
          }
          if (args.gaze && typeof args.gaze === 'object') {
            studio.setGaze(Number(args.gaze.x) || 0, Number(args.gaze.y) || 0);
          }
          studio.renderNow();
          return {
            ok: true,
            result: {
              expressions: studio.getExpressions(),
            },
          };
        }

        case 'speak_text': {
          if (args.stop) {
            studio.stopSpeech();
            studio.renderNow();
            return { ok: true, result: { stopped: true } };
          }
          const text = String(args.text || '').trim();
          if (!text) {
            return { ok: false, error: 'speak_text requires non-empty "text" or stop: true.' };
          }
          const opts = {};
          if (args.lang) opts.lang = String(args.lang);
          if (Number.isFinite(Number(args.rate))) opts.rate = Number(args.rate);
          studio.speakText(text, Object.keys(opts).length ? opts : undefined);
          studio.renderNow();
          return {
            ok: true,
            result: {
              speaking: true,
              text,
              lang: opts.lang || null,
            },
          };
        }

        case 'upload_photos': {
          if (!Array.isArray(args.photos) || args.photos.length === 0) {
            return { ok: false, error: 'upload_photos requires a non-empty "photos" array.' };
          }
          if (args.photos.length > 10) {
            return { ok: false, error: 'Maximum 10 photos per upload.' };
          }
          const normalized = args.photos.map(normalizePhotoInput);
          const photoState = await studio.uploadPhotos(normalized, {
            clearExisting: Boolean(args.clearExisting),
          });
          return { ok: true, result: photoState };
        }

        case 'fit_avatar_from_photos': {
          const fit = await studio.fitAvatarFromPhotos({
            mode: args.mode || 'auto',
            iterations: args.iterations,
            applyAlbedo: args.applyAlbedo === true,
            regularization: args.regularization,
          });
          studio.renderNow();
          return { ok: true, result: fit };
        }

        case 'set_photo_albedo_strength': {
          const strength = Number(args.strength);
          if (!Number.isFinite(strength)) {
            return { ok: false, error: 'set_photo_albedo_strength requires numeric "strength".' };
          }
          const res = studio.setPhotoAlbedoStrength(Math.max(0, Math.min(1, strength)));
          studio.renderNow();
          return { ok: true, result: res };
        }

        case 'set_studio': {
          const p = presetsInfo();
          if (args.lightingPreset !== undefined && !p.lighting.includes(args.lightingPreset)) {
            return { ok: false, error: `Unknown lightingPreset "${args.lightingPreset}". Valid: ${p.lighting.join(', ')}` };
          }
          if (args.cameraPreset !== undefined && !VALID_CAMERA_ALIASES.has(args.cameraPreset) && !p.cameras.includes(args.cameraPreset)) {
            return { ok: false, error: `Unknown cameraPreset "${args.cameraPreset}". Valid: ${p.cameras.join(', ')}` };
          }
          const studioPatch = normalizeStudioArgs(args);
          if (Object.keys(studioPatch).length > 0) {
            studio.setStudio(studioPatch);
          }
          if (args.cameraPreset !== undefined) {
            studio.setCamera(args.cameraPreset, true);
          }
          if (args.focalLength !== undefined) {
            studio.setFocalLength(Number(args.focalLength));
          }
          if (typeof args.orthographic === 'boolean') {
            studio.setOrthographic(args.orthographic);
          }
          studio.renderNow();
          return {
            ok: true,
            result: {
              studio: studio.getStudioState(),
              camera: studio.getCameraState(),
            },
          };
        }

        case 'render_image': {
          const camera = args.camera || 'default';
          const p = presetsInfo();
          if (!VALID_CAMERA_ALIASES.has(camera) && !p.cameras.includes(camera)) {
            return { ok: false, error: `Unknown camera "${camera}". Valid: ${[...VALID_CAMERA_ALIASES].join(', ')}` };
          }
          const width = args.width ? Math.max(128, Math.min(2048, Math.round(Number(args.width)))) : null;
          const height = args.height ? Math.max(128, Math.min(2048, Math.round(Number(args.height)))) : null;
          await studio.waitForHairReady();
          const png = studio.renderImage({ camera, width, height });
          return {
            ok: true,
            result: {
              png,
              camera,
              width: width || undefined,
              height: height || undefined,
            },
          };
        }

        case 'export_glb': {
          const includeMorphs = args.includeMorphs !== false;
          const download = args.download !== false;
          const includeBase64 = Boolean(args.includeBase64);
          const filename = args.filename ? String(args.filename) : `avatar-studio-${studio.getPresetId() || 'custom'}.glb`;
          const glb = await studio.exportGLBBytes({
            includeMorphs,
            download,
            includeBase64,
            maxBase64Bytes: MAX_BASE64_GLB_BYTES,
            filename,
          });
          const out = {
            filename,
            mimeType: 'model/gltf-binary',
            byteLength: glb.byteLength,
            morphTargetCount: glb.morphTargetCount,
            hasProjectedPhotoSkin: glb.hasProjectedPhotoSkin,
            downloaded: Boolean(glb.downloaded),
          };
          if (includeBase64) {
            if (glb.byteLength > MAX_BASE64_GLB_BYTES) {
              return {
                ok: false,
                error: `GLB size (${(glb.byteLength / 1048576).toFixed(1)} MB) exceeds 23 MB inline base64 cap; retry with includeMorphs: false or download: true.`,
              };
            }
            out.base64 = glb.base64;
          }
          return { ok: true, result: out };
        }

        default:
          return { ok: false, error: `Unknown tool "${name}".` };
      }
    } catch (err) {
      return { ok: false, error: err?.message || String(err) };
    }
  };
}
