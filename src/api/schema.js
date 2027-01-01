/**
 * Avatar Studio — MCP Tool Schema
 * Defines the 16 browser-tab tools, read-only annotations, and client instructions
 * advertised through the Avatar Studio MCP relay (bridge/tab-relay.cjs).
 */

import { EYEWEAR_STYLES } from './eyewearStyles.js';

export const INSTRUCTIONS = [
  'Avatar Studio is a photorealistic parametric 3D avatar bust studio running in the user\'s browser tab (Google GNM OpenXR Head v4).',
  'Use list_presets and get_state to inspect the current avatar before editing.',
  'Use apply_preset, set_identity, set_appearance, set_hair, set_eyewear, set_expressions, and set_studio to sculpt and style the bust.',
  'get_state also gives the whole avatar as a "recipe". Keep it to return to that avatar later, or to start a variant: apply_recipe takes it back in one call.',
  'Use speak_text to preview lip-sync speech animation with bilabial closure.',
  'Face shape and skin are learned from scans of many real people, so every setting stays within how people look. Settings near 0 (or a control\'s usual value) are ordinary. Many extremes at once are not.',
  'To match a person in photos: upload_photos (front plus both sides at about 45 degrees is best), then fit_avatar_from_photos. It solves the head shape and the skin controls and leaves everything adjustable.',
  'Then compare render_image with the photo from the same angle and correct one thing at a time, largest first: head and jaw outline (set_identity), hair and beard style, length, colour and gray (set_hair), brows, skinTone, skinWarmth and skinRedness, then age signs: wrinkles, spots, freckles, underEyeShadow, stubble (set_appearance). Photo light is never painted onto the skin unless applyAlbedo is asked for.',
  'Use render_image to inspect visual results from specific camera presets (default, bust, front, threeQuarterL, threeQuarterR, profileL, profileR, back, eyes, mouth).',
  'Use export_glb to export the finished avatar bust with optional OpenXR morph targets.',
].join(' ');

export const READS = new Set([
  'get_state',
  'list_presets',
  'render_image',
]);

const CAMERA_PRESETS = [
  'default',
  'bust',
  'front',
  'threeQuarterL',
  'threeQuarterR',
  'profileL',
  'profileR',
  'back',
  'eyes',
  'mouth',
];

const IDENTITY_SLIDERS = [
  'gender',
  'age',
  'faceFullness',
  'faceWidth',
  'faceLength',
  'foreheadHeight',
  'jawWidth',
  'jawAngle',
  'chinLength',
  'chinProminence',
  'cheekbones',
  'cheekFullness',
  'browRidge',
  'eyeSize',
  'eyeSpacing',
  'eyeTilt',
  'eyeDepth',
  'lidFold',
  'noseLength',
  'noseWidth',
  'noseBridge',
  'noseTipTilt',
  'mouthWidth',
  'lipFullness',
  'lipBow',
  'philtrum',
  'earSize',
  'earProtrusion',
];

const HAIR_STYLE_IDS = [
  'bald',
  'buzz',
  'shortTextured',
  'sweptBack',
  'sidePart',
  'mediumWavy',
  'classicBob',
  'longLayered',
  'highBun',
  'softWaves',
  'lowBun',
  'curls',
];

const BROW_STYLE_IDS = ['natural', 'arched', 'soft', 'thick', 'thin'];

const BEARD_STYLE_IDS = [
  'none',
  'stubble',
  'shortBoxed',
  'goatee',
  'fullBeard',
  'mustache',
];

const LIGHTING_PRESET_IDS = [
  'studioSoft',
  'rembrandt',
  'windowDaylight',
  'dramaticRim',
  'neutralFlat',
];

const COLOR = { type: 'string', pattern: '^#[0-9a-fA-F]{6}$' };

const sliderProps = Object.fromEntries(
  IDENTITY_SLIDERS.map((key) => [
    key,
    {
      type: 'number',
      minimum: key === 'lipFullness' ? -2 : -1,
      maximum: key === 'lipFullness' ? 2 : 1,
      description: key === 'lipFullness'
        ? 'Thin (-2) to full (2) lips, from where this head has them. The steps shrink towards what people have at most and at least: 9 to 28 mm of lip height, usually 12 to 24.'
        : key === 'age'
        ? 'How old the head and its skin are, learned from real people: -1 a teenager, -0.5 mid-twenties, 0 about 35, 0.5 about 45, 1 between 45 and 60 (older with gray hair). Changes shape, lips, skin colour, pores, wrinkles and sun spots; the settings for wrinkles, poreStrength and ageSpots add to it. Gray hair is set apart. A face fitted to photos starts at 0, whatever its age, and is made younger or older from there.'
        : key === 'lipBow'
        ? "Cupid's bow: how far the edge of the upper lip dips between its two tops. -1 next to flat, 0 ordinary for this face (about 1.5 mm, a little more on men and on the young, and different on every faceSeed), 1 clear (3 mm, as much as people have)."
        : key === 'philtrum'
        ? 'The groove between nose and upper lip: -1 next to smooth, 0 ordinary for this face (about 1.2 mm deep, a little deeper on men, shallower with age, and different on every faceSeed), 1 deep with clear ridges (2.3 mm).'
        : key === 'lidFold'
        ? 'Fold of the upper eyelid: -1 none, with skin over the corner by the nose (monolid with epicanthus), -0.6 a low narrow fold, 0 ordinary, 1 deep and high. Does not move the brows.'
        : `Semantic identity slider "${key}" in [-1, 1].`,
    },
  ]),
);

export const TOOLS = [
  {
    name: 'get_state',
    description:
      'Return the complete current Avatar Studio state: active preset, semantic identity sliders, skin/eye appearance, hair/brow/beard settings, active expressions, studio lighting/camera, mesh stats, and photo-fitting status. "recipe" holds the whole avatar in the form apply_recipe takes.',
    inputSchema: {
      type: 'object',
      properties: {},
      additionalProperties: false,
    },
  },
  {
    name: 'list_presets',
    description:
      'List available avatar presets, expression presets, lighting presets, camera presets, hair styles, brow styles, beard styles, identity slider names, and OpenXR expression blendshape names.',
    inputSchema: {
      type: 'object',
      properties: {},
      additionalProperties: false,
    },
  },
  {
    name: 'apply_preset',
    description:
      'Apply a built-in avatar preset by ID (e.g. "nordicStudio", "warmEditorial"), replacing identity, appearance, hair, and studio settings.',
    inputSchema: {
      type: 'object',
      properties: {
        id: {
          type: 'string',
          description: 'Preset ID from list_presets.',
        },
      },
      required: ['id'],
      additionalProperties: false,
    },
  },
  {
    name: 'set_identity',
    description:
      'Update one or more bilaterally symmetric semantic identity sliders in [-1, 1] (lipFullness in [-2, 2]) and/or natural facial micro-asymmetry parameters. Unspecified values keep their current state unless reset is true.',
    inputSchema: {
      type: 'object',
      properties: {
        sliders: {
          type: 'object',
          description: 'Map of semantic identity slider names to values in [-1, 1], lipFullness in [-2, 2].',
          properties: sliderProps,
          additionalProperties: { type: 'number', minimum: -1, maximum: 1 },
        },
        asymmetry: {
          type: 'object',
          description: 'Optional natural facial micro-asymmetry parameters.',
          properties: {
            asymmetry: { type: 'number', minimum: 0, maximum: 1 },
            asymmetrySeed: { type: 'number' },
            faceVariation: { type: 'number', minimum: 0, maximum: 1.2, description: 'How far the face departs from the average in ways the sliders have no name for. 0.7 gives an individual face.' },
            faceSeed: { type: 'integer', minimum: 0, maximum: 1000000, description: 'Which individual face faceVariation gives.' },
            eyeHeightAsym: { type: 'number', minimum: -1, maximum: 1 },
            browAsym: { type: 'number', minimum: -1, maximum: 1 },
            noseDeviation: { type: 'number', minimum: -1, maximum: 1 },
            mouthAsym: { type: 'number', minimum: -1, maximum: 1 },
            jawAsym: { type: 'number', minimum: -1, maximum: 1 },
          },
          additionalProperties: false,
        },
        reset: {
          type: 'boolean',
          description: 'If true, reset unspecified identity sliders to 0 before applying.',
          default: false,
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'set_appearance',
    description:
      'Update PBR skin, lip, eye, makeup, or pedestal appearance parameters. Only supplied fields are changed.',
    inputSchema: {
      type: 'object',
      properties: {
        skinTone: { type: 'number', minimum: 0, maximum: 1, description: 'How dark the skin is: 0 very fair, 0.2 fair, 0.4 olive, 0.6 brown, 0.8 dark, 1 very dark.' },
        undertone: { type: 'string', enum: ['neutral', 'warm', 'cool', 'olive'] },
        skinWarmth: { type: 'number', minimum: -1, maximum: 1, description: 'Pink (-1) to golden (1).' },
        mottling: { type: 'number', minimum: 0, maximum: 2, description: 'How uneven the tone is, a few millimetres at a time. 1 is usual, 0 looks like foundation.' },
        skinVariation: { type: 'number', minimum: 0, maximum: 1.5, description: 'How much the skin has blotches and shades of its own, the way real people differ. skinSeed picks which.' },
        skinDetail: { type: 'array', maxItems: 29, items: { type: 'number', minimum: -4, maximum: 4 }, description: 'Fine tuning of where the skin is lighter, darker or redder: strengths of the 19 learned variation maps, then what the named controls do not cover of tone, warmth, rosiness, redness, under-eye, eyelid, beard zone, lip depth, lip red and neck, all in standard deviations. A photo fit fills this in.' },
        beardShadow: { type: 'number', minimum: 0, maximum: 1, description: 'Darker, cooler skin where a shaved beard grows. 0 for none.' },
        lipDarkness: { type: 'number', minimum: -1, maximum: 1, description: 'How much darker the lips are than on most people with this skin. 0 is usual.' },
        lipRedness: { type: 'number', minimum: -1, maximum: 1, description: 'How much redder the lips are than on most people with this skin. 0 is usual.' },
        teethShade: { type: 'number', minimum: 0, maximum: 1, description: 'White (0) to yellow (1). 0.4 is usual.' },
        teethCrooked: { type: 'number', minimum: 0, maximum: 1, description: '0 is a perfect row, 0.3 usual, 1 very crooked. faceSeed picks which teeth.' },
        teethSize: { type: 'number', minimum: -1, maximum: 1, description: 'Short and small to long and large teeth.' },
        freckles: { type: 'number', minimum: 0, maximum: 1 },
        blush: { type: 'number', minimum: 0, maximum: 1 },
        wrinkles: { type: 'number', minimum: 0, maximum: 1 },
        skinRedness: { type: 'number', minimum: 0, maximum: 1, description: 'Red cheeks and nose. 0.35 is usual.' },
        underEyeShadow: { type: 'number', minimum: 0, maximum: 1, description: '0.35 is usual.' },
        moles: { type: 'number', minimum: 0, maximum: 1 },
        blemishes: { type: 'number', minimum: 0, maximum: 1 },
        ageSpots: { type: 'number', minimum: 0, maximum: 1 },
        skinSeed: { type: 'number' },
        birthmark: {
          type: 'string',
          enum: ['none', 'cafeAuLait', 'portWine', 'cheekPatch', 'foreheadMark'],
        },
        birthmarkStrength: { type: 'number', minimum: 0, maximum: 1 },
        skinMarks: {
          type: 'array',
          maxItems: 8,
          description: 'Up to 8 custom moles/birthmarks in rest-space meters ({ x, y, z, radius, color, opacity }).',
          items: {
            type: 'object',
            properties: {
              x: { type: 'number' },
              y: { type: 'number' },
              z: { type: 'number' },
              radius: { type: 'number', minimum: 0.0005, maximum: 0.04 },
              color: { type: 'string' },
              opacity: { type: 'number', minimum: 0, maximum: 1 },
            },
            required: ['x', 'y', 'z'],
            additionalProperties: false,
          },
        },
        poreStrength: { type: 'number', minimum: 0, maximum: 1 },
        roughness: { type: 'number', minimum: 0, maximum: 1 },
        sssStrength: { type: 'number', minimum: 0, maximum: 1 },
        stubble: { type: 'number', minimum: 0, maximum: 1 },
        lipColor: { type: 'string', description: 'Hex lip tint color (e.g. "#b5746e").' },
        lipStrength: { type: 'number', minimum: 0, maximum: 1 },
        lipGloss: { type: 'number', minimum: 0, maximum: 1 },
        eyeColor: { type: 'string', description: 'Hex iris color (e.g. "#698899"). Also clears eyeCenterColor unless that is given too.' },
        eyeCenterColor: { type: 'string', description: 'Hex iris color around the pupil, when it differs from the rim (e.g. hazel in a gray eye).' },
        eyeHue: { type: 'number', minimum: -1, maximum: 1 },
        irisDetail: { type: 'number', minimum: 0, maximum: 1 },
        pupilSize: { type: 'number', minimum: 0, maximum: 1 },
        scleraBrightness: { type: 'number', minimum: 0, maximum: 1 },
        browColor: { type: 'string', description: 'Hex eyebrow color (e.g. "#4c4036").' },
        makeupEye: { type: 'number', minimum: 0, maximum: 1 },
        pedestalColor: { type: 'string', description: 'Hex bust pedestal color (e.g. "#2c323d").' },
      },
      additionalProperties: true,
    },
  },
  {
    name: 'set_hair',
    description:
      'Update hairstyle, hair color, graying, density, eyebrows, or beard/mustache styling. Only supplied fields are changed.',
    inputSchema: {
      type: 'object',
      properties: {
        style: { type: 'string', enum: HAIR_STYLE_IDS, description: 'Scalp hairstyle ID.' },
        color: { type: 'string', description: 'Hex hair color (e.g. "#5f5246").' },
        gray: { type: 'number', minimum: 0, maximum: 1, description: 'Graying factor in [0, 1].' },
        density: { type: 'number', minimum: 0.2, maximum: 2.0, description: 'Strand density multiplier.' },
        browStyle: { type: 'string', enum: BROW_STYLE_IDS, description: 'Eyebrow style ID.' },
        browThickness: { type: 'number', minimum: 0.3, maximum: 2.0, description: 'Eyebrow thickness multiplier.' },
        browShape: { type: 'array', items: { type: 'number', minimum: -8, maximum: 8 }, minItems: 3, maxItems: 3, description: 'Height of the brow hair at its inner end, middle and tail, in millimetres up (+) or down (-). [-2, 0, 0] lowers the inner ends.' },
        browSpacing: { type: 'number', minimum: -1, maximum: 1, description: 'Distance between the eyebrows: -1 grown together (unibrow), -0.5 nearly, 0 usual (about 28 mm), 1 far apart.' },
        browColor: { type: 'string', description: 'Hex eyebrow color.' },
        lashLength: { type: 'number', minimum: 0.2, maximum: 1.5, description: 'Eyelash length multiplier.' },
        beardStyle: { type: 'string', enum: BEARD_STYLE_IDS, description: 'Facial hair style ID.' },
        beardColor: { type: 'string', description: 'Hex beard/mustache color.' },
        beardDensity: { type: 'number', minimum: 0, maximum: 2.0, description: 'Beard density multiplier.' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'set_eyewear',
    description: 'Put spectacles on the avatar, fitted to its nose, eyes and ears, or take them off. Only supplied fields are changed.',
    inputSchema: {
      type: 'object',
      properties: {
        style: { type: 'string', enum: Object.keys(EYEWEAR_STYLES), description: 'Frame style ID; "none" removes the spectacles.' },
        color: { ...COLOR, description: 'Hex frame color (e.g. "#8a6a3a" for old gold, "#1c1a19" for black acetate).' },
        metalness: { type: 'number', minimum: 0, maximum: 1, description: '1 for metal wire, 0 for acetate.' },
        size: { type: 'number', minimum: 0.7, maximum: 1.3, description: 'Lens size multiplier.' },
        lensHeight: { type: 'number', minimum: 0.6, maximum: 1.5, description: 'Lens height multiplier; higher makes an oval rounder.' },
        thickness: { type: 'number', minimum: 0.5, maximum: 2.5, description: 'Frame thickness multiplier.' },
        height: { type: 'number', minimum: -1, maximum: 1, description: 'Moves the frame up or down the nose, in centimetres.' },
        lensColor: { ...COLOR, description: 'Hex lens tint.' },
        lensOpacity: { type: 'number', minimum: 0, maximum: 0.95, description: 'Lens tint strength; 0.06 is clear glass.' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'set_expressions',
    description:
      'Set OpenXR facial expression blendshape weights (0..1), optionally starting from a named expression preset, and optionally set eye gaze or toggle autonomous live animation.',
    inputSchema: {
      type: 'object',
      properties: {
        preset: {
          type: 'string',
          description: 'Optional expression preset ID to apply first.',
        },
        weights: {
          type: 'object',
          description: 'Map of OpenXR blendshape names to weights in [0, 1].',
          additionalProperties: { type: 'number', minimum: 0, maximum: 1 },
        },
        reset: {
          type: 'boolean',
          description: 'If true, zero all unspecified expression weights.',
          default: false,
        },
        gaze: {
          type: 'object',
          description: 'Optional eye gaze target (x > 0 = avatar left, y > 0 = up).',
          properties: {
            x: { type: 'number', minimum: -1, maximum: 1 },
            y: { type: 'number', minimum: -1, maximum: 1 },
          },
          additionalProperties: false,
        },
        liveAnimation: {
          type: 'boolean',
          description: 'Enable or disable autonomous blinking, saccades, and breathing.',
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'speak_text',
    description:
      'Synthesize and animate lip-sync speech on the avatar (with proper bilabial p/b/m closure and language-aware number expansion), or stop active speech.',
    inputSchema: {
      type: 'object',
      properties: {
        text: {
          type: 'string',
          description: 'Utterance text to speak and lip-sync. Omit or leave empty when stop is true.',
        },
        lang: {
          type: 'string',
          description: 'Optional BCP-47 language tag (e.g. "en-US", "sv-SE").',
        },
        rate: {
          type: 'number',
          minimum: 0.5,
          maximum: 2.0,
          description: 'Optional speech rate multiplier.',
        },
        stop: {
          type: 'boolean',
          description: 'If true, stop any active speech/lip-sync playback immediately.',
          default: false,
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'upload_photos',
    description:
      'Upload 1 to 10 reference face photos (base64 data URLs or raw base64 strings) into the browser session for multi-photo identity fitting and albedo projection. When MCP is connected, photo payloads pass transiently through the relay (not stored). Optional landmarks2D/yawEst allow explicit overrides.',
    inputSchema: {
      type: 'object',
      properties: {
        photos: {
          type: 'array',
          minItems: 1,
          maxItems: 10,
          description: 'Reference photos to stage for fitting.',
          items: {
            type: 'object',
            properties: {
              name: { type: 'string', description: 'Optional photo label or filename.' },
              dataUrl: {
                type: 'string',
                description: 'Image data URL (e.g. "data:image/jpeg;base64,...") or base64 payload.',
              },
              mimeType: {
                type: 'string',
                enum: ['image/jpeg', 'image/png', 'image/webp'],
                description: 'MIME type when dataUrl is raw base64.',
              },
              viewHint: {
                type: 'string',
                enum: ['auto', 'front', 'threeQuarterL', 'threeQuarterR', 'profileL', 'profileR'],
                description: 'Optional head pose hint used as yaw seed.',
                default: 'auto',
              },
              yawEst: {
                type: 'number',
                minimum: -1.57,
                maximum: 1.57,
                description: 'Optional explicit head yaw in radians.',
              },
              landmarks2D: {
                type: 'array',
                description: 'Optional explicit landmark overrides ({ name, x, y, weight? } in pixels).',
                items: {
                  type: 'object',
                  properties: {
                    name: { type: 'string' },
                    x: { type: 'number' },
                    y: { type: 'number' },
                    weight: { type: 'number', minimum: 0 },
                  },
                  required: ['name', 'x', 'y'],
                  additionalProperties: false,
                },
              },
            },
            required: ['dataUrl'],
            additionalProperties: false,
          },
        },
        clearExisting: {
          type: 'boolean',
          description: 'If true, replace any previously uploaded photos in the session.',
          default: false,
        },
      },
      required: ['photos'],
      additionalProperties: false,
    },
  },
  {
    name: 'fit_avatar_from_photos',
    description:
      'Run multi-photo facial landmarking and identity optimization on the uploaded session photos to fit the GNM avatar shape, tone, and optional projected albedo texture. A photo does not tell dark skin in bright light from fairer skin in dim light, so dark skin often reads too light: compare with the photo afterwards and set skinTone yourself. The fold of the upper eyelid is not read either: set lidFold.',
    inputSchema: {
      type: 'object',
      properties: {
        mode: {
          type: 'string',
          enum: ['landmarks', 'photometric', 'auto'],
          description: 'Fitting pipeline mode.',
          default: 'auto',
        },
        iterations: {
          type: 'integer',
          minimum: 1,
          maximum: 500,
          description: 'Optional optimization iteration budget.',
        },
        applyAlbedo: {
          type: 'boolean',
          description: 'Opt-in experimental projection of raw photo pixels onto the skin albedo texture (may mix photo lighting with 3D studio lighting). Leave false for clean parametric PBR skin sculpted via set_appearance.',
          default: false,
        },
        regularization: {
          type: 'number',
          minimum: 0,
          maximum: 10,
          description: 'Optional PCA shape regularization weight.',
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'set_photo_albedo_strength',
    description:
      'Blend [0, 1] of skin taken from the photos over the clean PBR skin. After a fit, a value above 0 also puts the photo skin on without fitting again (opt-in: closer likeness, but photo lighting can come along). Set glasses and hairstyle first.',
    inputSchema: {
      type: 'object',
      properties: {
        strength: {
          type: 'number',
          minimum: 0,
          maximum: 1,
          description: 'Blend weight between procedural skin (0) and projected photo albedo (1).',
        },
      },
      required: ['strength'],
      additionalProperties: false,
    },
  },
  {
    name: 'set_studio',
    description:
      'Update studio lighting preset, light intensities/angles, backdrop color, exposure, camera preset, lens focal length, or projection mode.',
    inputSchema: {
      type: 'object',
      properties: {
        lightingPreset: {
          type: 'string',
          enum: LIGHTING_PRESET_IDS,
          description: 'Studio lighting preset ID.',
        },
        keyIntensity: { type: 'number', minimum: 0, maximum: 10 },
        keyAngle: { type: 'number', minimum: -3.15, maximum: 3.15 },
        keyElevation: { type: 'number', minimum: -1.5, maximum: 1.5 },
        fillIntensity: { type: 'number', minimum: 0, maximum: 10 },
        rimIntensity: { type: 'number', minimum: 0, maximum: 10 },
        envIntensity: { type: 'number', minimum: 0, maximum: 5 },
        exposure: { type: 'number', minimum: 0.1, maximum: 4 },
        bgColor: { type: 'string', description: 'Hex backdrop color (e.g. "#12151c").' },
        backdropColor: { type: 'string', description: 'Alias for bgColor.' },
        cameraPreset: {
          type: 'string',
          enum: CAMERA_PRESETS,
          description: 'Optional camera framing preset to activate.',
        },
        focalLength: {
          type: 'number',
          minimum: 18,
          maximum: 200,
          description: 'Lens focal length in mm (on 24 mm sensor height).',
        },
        orthographic: {
          type: 'boolean',
          description: 'If true, switch to orthographic projection.',
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'render_image',
    description:
      'Render a PNG snapshot of the live 3D avatar bust from a chosen camera preset and optional resolution, returned as an MCP image content block.',
    inputSchema: {
      type: 'object',
      properties: {
        camera: {
          type: 'string',
          enum: CAMERA_PRESETS,
          description: 'Camera preset to render from.',
          default: 'default',
        },
        width: {
          type: 'integer',
          minimum: 128,
          maximum: 2048,
          description: 'Optional output image width in pixels.',
        },
        height: {
          type: 'integer',
          minimum: 128,
          maximum: 2048,
          description: 'Optional output image height in pixels.',
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'export_glb',
    description:
      'Export the current avatar bust (with baked sRGB skin/eye/hair textures and optional 68 OpenXR morph targets) as a binary glTF (.glb) asset. Returns compact metadata and triggers a browser download by default; pass includeBase64: true to receive base64 bytes (up to 24 MB).',
    inputSchema: {
      type: 'object',
      properties: {
        includeMorphs: {
          type: 'boolean',
          description: 'Include the 68 OpenXR blendshape morph targets in the exported GLB.',
          default: true,
        },
        download: {
          type: 'boolean',
          description: 'Trigger a browser file download of the exported GLB.',
          default: true,
        },
        includeBase64: {
          type: 'boolean',
          description: 'Include base64-encoded GLB payload in the tool response (capped at 24 MB raw).',
          default: false,
        },
        filename: {
          type: 'string',
          description: 'Optional suggested filename for the exported GLB (e.g. "avatar.glb").',
        },
      },
      additionalProperties: false,
    },
  },
];

export const RECIPE_FORMAT = 'avatar-studio-recipe';
export const RECIPE_VERSION = 4;

/** Longest name of an avatar. */
export const RECIPE_NAME = 60;

const NUMBER = (minimum, maximum) => ({ type: 'number', minimum, maximum });
const SETTINGS = (properties) => ({ type: 'object', properties, additionalProperties: false });
const LIST = (length, items) => ({ type: 'array', minItems: length, maxItems: length, items });

/** The settings of a tool, without the explanations they have there and without second names for the same thing. */
function settingsOf(tool, { skip = [], add = {} } = {}) {
  const plain = (rule) => {
    const { description, ...out } = rule;
    if (out.items) out.items = plain(out.items);
    if (out.properties) out.properties = named(out.properties);
    return out;
  };
  const named = (props) => Object.fromEntries(Object.entries(props).map(([key, rule]) => [key, /color$/i.test(key) ? COLOR : plain(rule)]));
  const props = { ...tool, ...add };
  for (const key of skip) delete props[key];
  return SETTINGS(named(props));
}

const toolProps = (name) => TOOLS.find((t) => t.name === name).inputSchema.properties;

const RECIPE_PARTS = {
  identity: settingsOf(toolProps('set_identity').sliders.properties),
  identityDetail: LIST(71, NUMBER(-4, 4)),
  asymmetry: settingsOf(toolProps('set_identity').asymmetry.properties),
  appearance: settingsOf(toolProps('set_appearance'), {
    skip: ['roughness', 'lipStrength', 'makeupEye', 'pedestalColor', 'browColor', 'eyeHue', 'irisDetail'],
    add: {
      skinRoughness: NUMBER(0, 1),
      limbalRing: NUMBER(0, 1),
      lipOpacity: NUMBER(0, 1),
      blushColor: COLOR,
      eyeshadow: NUMBER(0, 1),
      eyeshadowColor: COLOR,
      eyeliner: NUMBER(0, 1),
      stubbleColor: COLOR,
      collarColor: COLOR,
    },
  }),
  hair: settingsOf(toolProps('set_hair'), { add: { browLine: LIST(8, LIST(3, NUMBER(-400, 400))) } }),
  eyewear: settingsOf(toolProps('set_eyewear')),
  studio: SETTINGS({
    lightingPreset: { type: 'string', enum: LIGHTING_PRESET_IDS },
    keyAzimuth: NUMBER(-180, 180),
    keyElevation: NUMBER(-90, 90),
    keyIntensity: NUMBER(0, 10),
    fillIntensity: NUMBER(0, 10),
    rimIntensity: NUMBER(0, 10),
    envIntensity: NUMBER(0, 5),
    exposure: NUMBER(0.25, 2.5),
    backdropColor: COLOR,
    backdropAccent: COLOR,
  }),
  headPose: SETTINGS({ yaw: NUMBER(-1, 1), pitch: NUMBER(-1, 1), roll: NUMBER(-1, 1) }),
  gaze: SETTINGS({ x: NUMBER(-1, 1), y: NUMBER(-1, 1) }),
};

/** A whole avatar. The names of the expressions come from the head model. */
export function recipeSchema(expressionNames) {
  const weights = SETTINGS(Object.fromEntries(expressionNames.map((name) => [name, NUMBER(0, 1)])));
  return {
    ...SETTINGS({
      format: { type: 'string', enum: [RECIPE_FORMAT] },
      version: { type: 'integer', minimum: 1, maximum: RECIPE_VERSION },
      name: { type: 'string', maxLength: RECIPE_NAME },
      ...RECIPE_PARTS,
      restingFace: weights,
      expressions: weights,
    }),
    required: ['format', 'version'],
  };
}

const WEIGHTS = { type: 'object', additionalProperties: NUMBER(0, 1) };
const OLD_OR_NEW = { ...RECIPE_PARTS.identityDetail, minItems: 64 }; // recipes of version 1 to 3 have fewer, and readRecipe adds the rest
TOOLS.push({
  name: 'apply_recipe',
  description:
    'Load a whole avatar in one call: face, skin, hair, beard, glasses, light and expression. Takes the "recipe" from get_state, or the content of a file from Export JSON. It replaces the present avatar, and whatever the recipe leaves out gets its usual value. A recipe with any unknown or impossible setting is refused and changes nothing. The settings mean the same as in the set_ tools; angles of the light are in degrees, of the head in radians.',
  inputSchema: {
    ...SETTINGS({
      recipe: {
        ...recipeSchema([]),
        properties: { ...recipeSchema([]).properties, identityDetail: OLD_OR_NEW, restingFace: WEIGHTS, expressions: WEIGHTS },
      },
    }),
    required: ['recipe'],
  },
});
