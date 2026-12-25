/**
 * Avatar Studio — MCP Tool Runner
 * Executes the 14 MCP tools from src/api/schema.js against the live studio controller.
 */

const ANGLE_RAD_TO_DEG = 180 / Math.PI;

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
  return {
    name: entry.name ? String(entry.name) : `photo-${idx + 1}`,
    dataUrl,
    mimeType: entry.mimeType || (dataUrl.match(/^data:([^;,]+)/)?.[1] ?? 'image/jpeg'),
    viewHint: entry.viewHint || 'auto',
  };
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

export function createToolRunner(studio) {
  return async function runTool(name, args = {}) {
    try {
      switch (name) {
        case 'get_state': {
          return { ok: true, result: studio.getFullState() };
        }

        case 'list_presets': {
          return { ok: true, result: studio.listPresets() };
        }

        case 'apply_preset': {
          if (!args.id || typeof args.id !== 'string') {
            return { ok: false, error: 'apply_preset requires string "id".' };
          }
          const ok = studio.applyPreset(args.id);
          if (!ok) {
            return { ok: false, error: `Unknown preset "${args.id}".` };
          }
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
          if (!args.sliders || typeof args.sliders !== 'object') {
            return { ok: false, error: 'set_identity requires object "sliders".' };
          }
          const map = {};
          if (args.reset) {
            for (const s of studio.getSliderDefs()) {
              map[s.id] = s.default ?? 0;
            }
          }
          for (const [k, v] of Object.entries(args.sliders)) {
            const num = Number(v);
            if (!Number.isFinite(num)) {
              return { ok: false, error: `Invalid numeric value for slider "${k}".` };
            }
            map[k] = Math.max(-1, Math.min(1, num));
          }
          studio.setSemanticSliders(map);
          studio.renderNow();
          return {
            ok: true,
            result: {
              identity: studio.getIdentityState(),
            },
          };
        }

        case 'set_appearance': {
          const normalized = normalizeAppearanceArgs(args);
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
          studio.setHair(args);
          studio.renderNow();
          return {
            ok: true,
            result: {
              hair: studio.getHairState(),
            },
          };
        }

        case 'set_expressions': {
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
            applyAlbedo: args.applyAlbedo !== false,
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
          const width = args.width ? Math.max(128, Math.min(2048, Math.round(Number(args.width)))) : null;
          const height = args.height ? Math.max(128, Math.min(2048, Math.round(Number(args.height)))) : null;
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
          const filename = args.filename ? String(args.filename) : `avatar-studio-${studio.getPresetId() || 'custom'}.glb`;
          const glb = await studio.exportGLBBytes({ includeMorphs });
          return {
            ok: true,
            result: {
              filename,
              mimeType: 'model/gltf-binary',
              byteLength: glb.byteLength,
              morphTargetCount: glb.morphTargetCount,
              hasProjectedPhotoSkin: glb.hasProjectedPhotoSkin,
              base64: glb.base64,
            },
          };
        }

        default:
          return { ok: false, error: `Unknown tool "${name}".` };
      }
    } catch (err) {
      return { ok: false, error: err?.message || String(err) };
    }
  };
}
