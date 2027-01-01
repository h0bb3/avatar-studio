/**
 * The skin material: colour and fine relief come from the painted map of skinComposer.js,
 * which is learned from scans. This file adds what sits on the skin (make-up, moles, marks, brow
 * and hair roots), how it shines, and how light travels through it.
 */
import * as THREE from 'three';
import { GRAIN_SLOPE } from './skinComposer.js';
import { NOISE } from './noise.js';

const _tmpCol = new THREE.Color();

function configureDataTexture(tex, repeat = false) {
  if (!tex) return null;
  tex.colorSpace = THREE.NoColorSpace;
  tex.flipY = true;
  tex.premultiplyAlpha = false;
  if (repeat) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
  } else {
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
  }
  tex.needsUpdate = true;
  return tex;
}

/**
 * Tiny 1x1 white/neutral fallback textures so shaders compile cleanly even before
 * optional maps finish loading or if a single texture is missing.
 */
function makeFallbackTex(r, g, b, a, colorSpace = THREE.NoColorSpace) {
  const data = new Uint8Array([r, g, b, a]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.colorSpace = colorSpace;
  tex.needsUpdate = true;
  return tex;
}

function exprVal(expr, name) {
  if (!expr) return 0;
  const v = expr[name];
  return typeof v === 'number' && Number.isFinite(v) ? THREE.MathUtils.clamp(v, 0, 1) : 0;
}

const BIRTHMARK_TYPES = {
  none: 0,
  cafeAuLait: 1,
  portWine: 2,
  cheekPatch: 3,
  foreheadMark: 4,
};

const MAX_SKIN_MARKS = 8;
// How far light that falls on a lip reaches round it: 0 lights only what faces the lamp, 1 all but the far side
const LIP_WRAP = 0.8;

function resolveBirthmarkType(val) {
  if (typeof val === 'number' && Number.isFinite(val)) {
    return THREE.MathUtils.clamp(Math.round(val), 0, 4);
  }
  return BIRTHMARK_TYPES[val] ?? 0;
}

export function createSkinMaterial(textures = {}, opts = {}) {
  const skinMasksTex = configureDataTexture(textures.skinMasks || textures.skin_masks) || makeFallbackTex(0, 0, 72, 255);
  const beardMasksTex = configureDataTexture(textures.beardMasks || textures.beard_masks) || makeFallbackTex(0, 0, 0, 0);
  const suppliedHairlineMask = textures.hairlineMask || textures.hairline_mask;
  const hairlineMaskTex = configureDataTexture(suppliedHairlineMask) || makeFallbackTex(0, 0, 0, 0);
  const noShade = makeFallbackTex(0, 0, 0, 255);
  const photoAlbedoFallback = makeFallbackTex(0, 0, 0, 0, THREE.SRGBColorSpace);

  const skinMarkPosArr = Array.from({ length: MAX_SKIN_MARKS }, () => new THREE.Vector4(0, 0, 0, 0.001));
  const skinMarkColArr = Array.from({ length: MAX_SKIN_MARKS }, () => new THREE.Vector4(0, 0, 0, 0));

  const uniforms = {
    uSkinMasks: { value: skinMasksTex },
    uBeardMasks: { value: beardMasksTex },
    uHairlineMask: { value: hairlineMaskTex },
    uPhotoAlbedo: { value: photoAlbedoFallback },
    uPhotoAlbedoStrength: { value: 0.0 },
    // Painted by skinComposer.js: colour (sRGB) with the relief of the wrinkles in alpha, and where a face is oily
    uSkinMap: { value: makeFallbackTex(190, 150, 130, 128) },
    uShineMap: { value: makeFallbackTex(128, 128, 128, 128) },
    // A square of pores and fine lines that repeats: slope (rg) and height (b)
    uGrain: { value: makeFallbackTex(128, 128, 128, 128) },
    uSkinTone: { value: 0.36 },
    uMoles: { value: 0.22 },
    uSkinSeed: { value: 1.0 },
    uBirthmarkType: { value: 0 },
    uBirthmarkStrength: { value: 0.0 },
    uSkinMarkPos: { value: skinMarkPosArr },
    uSkinMarkCol: { value: skinMarkColArr },
    uSkinMarkCount: { value: 0 },
    uSSS: { value: 0.62 },
    uRoughnessOffset: { value: 0.0 },
    uPoreStrength: { value: opts.poreStrength ?? 0.65 },
    uWrinkles: { value: 0.3 },
    uLipColor: { value: new THREE.Color('#b56468') },
    uLipOpacity: { value: 0.42 },
    uLipGloss: { value: 0.40 },
    uBrowTint: { value: 0.52 },
    uBrowLine: { value: Array.from({ length: 8 }, () => new THREE.Vector3()) }, // x, y and half height,
    uBrowFill: { value: 0 },
    uBrowHalf: { value: 1 },
    uBrowShape: { value: new THREE.Vector3() },
    uBrowColor: { value: new THREE.Color('#34251d') },
    uHairlineTint: { value: 0.0 },
    uHairShade: { value: noShade }, // of the hairstyle: how dark the skin is under it (r), well inside the hairline (g)
    uDebugScalpMagenta: { value: 0.0 },
    uHairColor: { value: new THREE.Color('#2d221a') },
    uHairGray: { value: 0.0 },
    uStubble: { value: 0.0 },
    uStubbleColor: { value: new THREE.Color('#2d221a') },
    uBeardMaskWeights: { value: new THREE.Vector4(1.0, 0.0, 0.0, 0.0) }, // x=full, y=mustache, z=goatee, w=sideburns
    uBlush: { value: 0.22 },
    uBlushColor: { value: new THREE.Color('#c86869') },
    uEyeshadow: { value: 0.0 },
    uEyeshadowColor: { value: new THREE.Color('#6b5059') },
    uEyeliner: { value: 0.0 },
    // Live expression weights driving wrinkles & mouth socket shadow
    uWrinkleExpr: { value: new THREE.Vector4(0, 0, 0, 0) }, // x=forehead, y=crows, z=nasolabial, w=glabella
    uJawOpen: { value: 0.0 },
    uKeyLightDir: { value: new THREE.Vector3(0.45, 0.35, 0.82).normalize() },
    uKeyLightColor: { value: new THREE.Color('#fff4e6') },
    uKeyLightPower: { value: 2.38 },
    uLidsShut: { value: new THREE.Vector2() },   // the left and the right eye
    uGroove: { value: new THREE.Vector4() },     // the middle of the groove between nose and lip, at the lip and under the nose
    uGrooveWide: { value: new THREE.Vector2(1, 1) },   // from there to the top of a column
    uGrooveDeep: { value: new THREE.Vector2() },       // how deep it is, and how much deeper than the one in the learned skin (all in metres)
    uHeadTurn: { value: new THREE.Matrix3() },
  };

  // Self-load hairline_mask.png if caller did not pass it via textures
  if (!suppliedHairlineMask) {
    new THREE.TextureLoader().load(
      './assets/textures/hairline_mask.png',
      (tex) => {
        configureDataTexture(tex, false);
        uniforms.uHairlineMask.value = tex;
      },
      undefined,
      () => {
        // Keep neutral fallback if texture fails to load
      }
    );
  }

  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.63,
    metalness: 0.0,
    sheen: 0.12,
    sheenRoughness: 0.80,
    sheenColor: new THREE.Color('#f7d8cc'),
    clearcoat: 0.012,
    clearcoatRoughness: 0.58,
    ior: 1.4,
    envMapIntensity: 0.66,
  });

  material.customProgramCacheKey = () => 'avatar-studio-skin-v31';
  // By default the far sides cast the shadow, and light leaked in where the nose rests on the lip
  material.shadowSide = THREE.FrontSide;
  material.defines = { ...material.defines, SHADOW_LEANS: '' }; // see softboxShadow in scene.js

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    // --- Vertex Shader ---
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        attribute float mouthSock;
        attribute vec3 aRestPos;
        attribute vec3 aLid;
        attribute vec4 aLidSkin;
        attribute vec3 aCrease;
        attribute vec2 aLipNear;
        attribute vec2 aEar;
        attribute vec3 aEarOpen;
        uniform mat3 uHeadTurn;
        attribute vec3 aGrain;
        attribute vec3 aGrainWay;
        varying vec3 vGrain;
        varying vec3 vGrainWay;
        varying vec2 vLipNear;
        varying vec2 vEar;
        varying vec3 vEarOpen;
        varying vec3 vCrease;
        varying vec3 vLid;
        varying vec4 vLidSkin;
        varying vec2 vSkinUv;
        varying vec3 vSkinRestPos;
        varying float vMouthSock;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vSkinUv = uv;
        vSkinRestPos = aRestPos;
        vLid = aLid;
        vLidSkin = aLidSkin;
        vCrease = aCrease;
        vLipNear = aLipNear;
        vEar = aEar;
        vEarOpen = uHeadTurn * aEarOpen;
        vGrain = aGrain;
        vGrainWay = aGrainWay;
        vMouthSock = mouthSock;
        `
      );

    // --- Fragment Shader declarations & helpers ---
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        #define GRAIN_WIDE 0.072
        #define GRAIN_TEXELS 1024.0
        #define GRAIN_SLOPE ${GRAIN_SLOPE.toFixed(1)}
        // The skin of an ear: thin and stretched over gristle, with pores half as wide and half as deep as a cheek's.
        // On 39 ears of 20 people, in the scanner's even light, red is 1.20 times as strong against green as on the hairless
        // skin in front of them, whatever their tone, and green about as strong. The learned map has 1.08 and 0.78
        #define EAR_FINER 1.9
        #define EAR_DEEP 0.5
        #define EAR_TINT vec3(1.24, 1.11, 1.09)
        #define EAR_ROUGH 0.55
        #define EAR_GLOW vec3(0.78, 0.21, 0.09)
        uniform sampler2D uSkinMasks;
        uniform sampler2D uBeardMasks;
        uniform sampler2D uHairlineMask;
        uniform sampler2D uPhotoAlbedo;
        uniform float uPhotoAlbedoStrength;
        uniform sampler2D uSkinMap;
        uniform sampler2D uShineMap;
        uniform sampler2D uGrain;
        uniform float uSkinTone;
        uniform float uMoles;
        uniform float uSkinSeed;
        uniform int uBirthmarkType;
        uniform float uBirthmarkStrength;
        uniform vec4 uSkinMarkPos[8];
        uniform vec4 uSkinMarkCol[8];
        uniform int uSkinMarkCount;
        uniform float uSSS;
        uniform float uRoughnessOffset;
        uniform float uPoreStrength;
        uniform float uWrinkles;
        uniform vec3 uLipColor;
        uniform float uLipOpacity;
        uniform float uLipGloss;
        uniform float uBrowTint;
        uniform vec3 uBrowLine[8];
        uniform float uBrowFill;
        uniform float uBrowHalf;
        uniform vec3 uBrowShape;
        uniform vec3 uBrowColor;
        uniform float uHairlineTint;
        uniform sampler2D uHairShade;
        uniform float uDebugScalpMagenta;
        uniform vec3 uHairColor;
        uniform float uHairGray;
        uniform float uStubble;
        uniform vec3 uStubbleColor;
        uniform vec4 uBeardMaskWeights;
        uniform float uBlush;
        uniform vec3 uBlushColor;
        uniform float uEyeshadow;
        uniform vec3 uEyeshadowColor;
        uniform float uEyeliner;
        uniform vec4 uWrinkleExpr;
        uniform float uJawOpen;
        uniform vec3 uKeyLightDir;
        uniform vec3 uKeyLightColor;
        uniform float uKeyLightPower;
        uniform vec2 uLidsShut;
        uniform vec4 uGroove;
        uniform vec2 uGrooveWide;
        uniform vec2 uGrooveDeep;
        uniform mat3 uHeadTurn;

        varying vec2 vSkinUv;
        varying vec3 vLid;
        varying vec4 vLidSkin;
        varying vec3 vCrease;
        varying vec3 vSkinRestPos;
        varying float vMouthSock;
        varying vec2 vLipNear;
        varying vec2 vEar;   // how much the skin here is that of an ear (x), and how much light comes through it (y)
        varying vec3 vEarOpen;   // which way it lies open there, in the room
        varying vec3 vGrain;
        varying vec3 vGrainWay;
        vec4 skinGrain;      // the grain here: which way it rises (xyz, in the head's axes, per metre) and its height (w)

        // Height of the brow hair against the head model, in metres
        float browLift(float u) {
          return 0.001 * (u < 0.5 ? mix(uBrowShape.x, uBrowShape.y, u * 2.0) : mix(uBrowShape.y, uBrowShape.z, u * 2.0 - 1.0));
        }

        // Compact deterministic 2D hash, for numbers drawn once per face
        float hash21(vec2 p) {
          p = fract(p * vec2(123.34, 456.21));
          p += dot(p, p + 45.32);
          return fract(p.x * p.y);
        }

        ${NOISE}
        float fbm2(vec2 p) {
          float v = 0.0;
          float a = 0.5;
          mat2 m = mat2(0.8, 0.6, -0.6, 0.8);
          for (int i = 0; i < 3; i++) {
            v += a * valueNoise(p);
            p = m * p * 2.03;
            a *= 0.5;
          }
          return v;
        }

        // Height-gradient normal perturbation for dynamic wrinkle creases
        // (sigmaX and sigmaY: how far the surface goes in one pixel to the right and up. Taken outside any branch: inside, they are undefined)
        vec3 perturbByHeight(vec3 N, vec3 sigmaX, vec3 sigmaY, float dHdx, float dHdy, float strength) {
          vec3 r1 = cross(sigmaY, N);
          vec3 r2 = cross(N, sigmaX);
          float det = dot(sigmaX, r1);
          if (abs(det) < 1e-10) return N;
          vec3 surfGrad = sign(det) * (dHdx * r1 + dHdy * r2);
          return normalize(abs(det) * N - strength * surfGrad);
        }

        // Height of the skin in a groove one deep between nose and lip, p as the head lies at rest (groove() in export_shape.py).
        // Only there: the back of the neck is as high up and as near the middle, and higher up the width ends in nothing
        float groove(vec3 p) {
          float t = (p.y - uGroove.y) / (uGroove.w - uGroove.y);
          if (p.z < 0.05 || t < -0.45 || t > 1.35) return 0.0;
          float x = abs(p.x - mix(uGroove.x, uGroove.z, t)) / mix(uGrooveWide.x, uGrooveWide.y, t);
          float across = (x < 1.0 ? -0.5 - 0.5 * cos(3.14159265 * x) : 0.0) + 0.12 * exp(-(x - 1.0) * (x - 1.0) / 0.16);
          return across * smoothstep(-0.45, 0.35, t) * (1.0 - smoothstep(0.6, 1.35, t));
        }

        // The fine folds across the lips, about one a millimetre, none like the next (0 to 1 deep)
        float lipFolds(vec3 p) {
          float bend = (fbm2(p.xy * 260.0) - 0.5) * 1.6 + p.x * abs(p.y - 0.236) * 9000.0;
          vec2 q = vec2(p.x * 1050.0 + bend, p.y * 420.0);
          float thin = smoothstep(0.35, 0.95, fwidth(q.x));
          float a = 1.0 - abs(valueNoise(q) * 2.0 - 1.0), b = 1.0 - abs(valueNoise(q * vec2(1.9, 1.6) + 31.0) * 2.0 - 1.0);
          float here = 0.25 + 0.75 * smoothstep(0.30, 0.70, valueNoise(p.xy * 330.0 + 5.0));
          return mix((smoothstep(0.45, 1.0, a) * 0.6 + smoothstep(0.4, 1.0, b) * 0.4) * here, 0.2, thin);
        }

        // The fine creases of the thin skin round the eye (0 to 1 deep). They run along the lids, on the upper lid from
        // the lashes to past the fold and below the eye nine millimetres down, most of them from the corners
        float lidLines(vec3 p) {
          vec2 q = vec2(abs(p.x) - 0.0316, p.y - 0.3015) * 1000.0;      // mm from the middle of the eye
          float bow = q.y > 0.0 ? 0.030 : 0.024, far = q.y > 0.0 ? q.y + bow * q.x * q.x : -q.y + bow * q.x * q.x * (q.x > 0.0 ? 0.55 : 1.1);
          float here = smoothstep(2.6, 4.6, far) * (1.0 - smoothstep(9.0, 15.0, far)) * (1.0 - smoothstep(17.0, 26.0, abs(q.x))) * smoothstep(0.3, 2.5, abs(q.y)) * step(0.03, p.z);
          if (here < 0.004) return 0.0;
          float seed = uSkinSeed * 1.7 + (p.x > 0.0 ? 0.0 : 23.0) + (q.y > 0.0 ? 0.0 : 51.0);
          float at = far * 0.62 + 0.9 * (valueNoise(q * 0.19 + seed) - 0.5);
          float ridge = 1.0 - abs(valueNoise(vec2(q.x * 0.06 + seed, at)) * 2.0 - 1.0);
          return here * smoothstep(0.35, 1.0, ridge) * (0.2 + 0.8 * smoothstep(0.30, 0.75, valueNoise(q * vec2(0.17, 0.30) + seed + 7.0)));
        }
        // The thin skin of the lids is crepe: shallow lines a third to half a millimetre apart, along the lid and crossed
        // by others aslant (0 to 1.25 high, on average 0.63). The place is the one on the person's own head, so it follows the skin in a blink
        float lidCrepe(vec3 at) {
          vec2 q = vec2(abs(at.x) - 0.0316, at.y - 0.3015) * 1000.0 + uSkinSeed * 3.1;
          q.y += 0.9 * valueNoise(q * 0.45);
          float along = valueNoise(q * vec2(1.0, 2.7)) + 0.5 * valueNoise(q * vec2(2.3, 5.2) + 13.0);
          float aslant = valueNoise(vec2(q.x * 1.9 + q.y * 1.3, q.y * 0.9 - q.x * 0.6) + 29.0) + valueNoise(vec2(q.x * 1.9 - q.y * 1.5, q.y * 0.9 + q.x * 0.6) + 47.0);
          return 0.38 * along + 0.34 * aslant;
        }
        // The crease that goes on outwards from the outer corner of a shut eye (0 to 1 deep): on photos five to eight
        // millimetres, nearly level, a soft brown line that widens and fades
        float cornerCrease(vec3 p, float above) {
          float shut = p.x > 0.0 ? uLidsShut.x : uLidsShut.y, out_ = (abs(p.x) - 0.0447) * 1000.0;      // (mm from the corner)
          float off = above - 0.22 * out_ - 0.5 * (valueNoise(vec2(out_ * 0.5, uSkinSeed)) - 0.5), wide = 0.34 + 0.05 * max(out_, 0.0);
          return shut * smoothstep(-1.5, 0.5, out_) * (1.0 - smoothstep(1.0, 6.5, out_)) * exp(-off * off / (wide * wide));
        }
        // What shows through the thin skin over the eye: a few bluish veins, 0.5-0.8 mm wide, that part and join (x), and
        // patches where it is redder or paler (y). They lie in the skin, so they follow it in a blink
        vec2 lidBlood(vec3 p) {
          vec2 q = vec2(abs(p.x) - 0.0316, p.y - 0.3015) * 1000.0;
          float here = smoothstep(1.0, 4.0, q.y + 0.030 * q.x * q.x) * (1.0 - smoothstep(10.0, 17.0, q.y + 0.012 * q.x * q.x)) * (1.0 - smoothstep(13.0, 20.0, q.x)) * smoothstep(-12.0, -6.0, q.x) * step(0.03, p.z);
          if (here < 0.004) return vec2(0.0);
          float seed = uSkinSeed * 2.3 + (p.x > 0.0 ? 0.0 : 31.0);
          q = vec2(abs(vGrain.x) - 0.0316, vGrain.y - 0.3015) * 1000.0;      // as they lie on a lid nearly shut, or they crowd at the lashes
          // Two sets of long winding lines, about a centimetre apart, each there only now and then: where they cross, one parts
          vec2 wind = vec2(valueNoise(q * 0.17 + seed), valueNoise(q * 0.17 + seed + 40.0)) + 0.28 * vec2(valueNoise(q * 0.55 + seed + 9.0), valueNoise(q * 0.55 + seed + 60.0)) - 0.64;
          vec2 line = abs(fract(vec2(dot(q, vec2(0.090, 0.050)), dot(q, vec2(-0.035, 0.105))) + 0.9 * wind + seed * 0.31) - 0.5);
          vec2 there = smoothstep(vec2(0.30, 0.36), vec2(0.50, 0.56), vec2(valueNoise(q * 0.12 + seed + 17.0), valueNoise(q * 0.12 + seed + 29.0)));
          vec2 thin = exp(-line * line / vec2(0.0024, 0.0016)) * there;
          float vein = max(thin.x, thin.y);
          float blotch = valueNoise(q * 0.34 + seed + 80.0) + 0.6 * valueNoise(q * 0.8 + seed + 90.0) - 0.8;
          return here * vec2(vein, blotch);
        }
        vec3 lidLine;      // how deep the folds under the eye are here, and one pixel to the right and up
        vec3 crepe;        // the same of the crepe
        vec3 cornered;     // and of the crease beyond the outer corner
        float grooveWall = 0.0;      // how steep the side of the groove between nose and lip is here, above all where it turns away from the eye

        // The grain of the skin, laid on the person's own head from the sides it faces, so that it is as dense and as even
        // in all directions everywhere. Nine sides: with three, skin halfway between two is drawn out 1.4 times. No more
        // than three are read at any place. As uneven below the eyes as on photos of the scanned people, size by size
        const vec3 GRAIN_U[9] = vec3[9](vec3(1, 0, 0), vec3(0, 0, 1), vec3(1, 0, 0), vec3(0.7071, 0, -0.7071), vec3(0.7071, 0, 0.7071), vec3(1, 0, 0), vec3(1, 0, 0), vec3(0, 0, 1), vec3(0, 0, 1));
        const vec3 GRAIN_V[9] = vec3[9](vec3(0, 1, 0), vec3(0, 1, 0), vec3(0, 0, 1), vec3(0, 1, 0), vec3(0, 1, 0), vec3(0, 0.7071, -0.7071), vec3(0, 0.7071, 0.7071), vec3(0.7071, 0.7071, 0), vec3(-0.7071, 0.7071, 0));
        // How far the skin is drawn out here against its shape at rest: 0 up to 2.4 times, 1 from five times. Where a shut
        // lid unrolls its fold, pores and spots would be streaks
        float drawnOut() {
          #ifndef STANDARD
          return 0.0;      // the picture for a GLB is baked flat, with a plainer material
          #else
          vec3 a = dFdx(vGrain) * 1000.0, b = dFdy(vGrain) * 1000.0, c = dFdx(vViewPosition) * 1000.0, d = dFdy(vViewPosition) * 1000.0;
          float A = dot(a, a), B = dot(a, b), C = dot(b, b), E = dot(c, c), F = dot(c, d), G = dot(d, d), whole = max(E * G - F * F, 1e-4 * E * G + 1e-12);      // (in mm; the floor is for skin seen edge on)
          float half_ = 0.5 * (G * A - 2.0 * F * B + E * C) / whole;
          return 1.0 - smoothstep(0.20, 0.42, sqrt(max(half_ - sqrt(max(half_ * half_ - (A * C - B * B) / whole, 0.0)), 0.0)));
          #endif
        }
        // (finer: so many times smaller than on the face. What the lips take away and the steps to the next pixels are read
        // outside every branch, as derivatives must be)
        vec4 grainAt(float finer, float lip, vec3 stepX, vec3 stepY) {
          float here = (1.0 - 0.5 * lip)
            * (1.0 - max(vLid.x, vLid.y)) * (1.0 - smoothstep(0.12, 0.78, vMouthSock));
          vec3 from = fract(uSkinSeed * vec3(0.37, 0.73, 0.19)) * GRAIN_WIDE;
          float wide = GRAIN_WIDE / finer;
          vec3 at = (vGrain + from) / wide, ax = stepX / wide, ay = stepY / wide;
          if (here < 0.004) return vec4(0.0);     // the wet edge of the lids and the inside of the mouth
          vec3 way = normalize(vGrainWay);
          vec4 g = vec4(0.0);
          float energy = 1e-9;
          for (int i = 0; i < 9; i++) {
            vec3 u = GRAIN_U[i], v = GRAIN_V[i];
            float w = dot(way, cross(u, v));
            w = w * w; w = max(0.0, w - 0.62); w = w * w;      // nothing from a side it is turned 38 degrees from
            if (w == 0.0) continue;
            vec3 t = textureGrad(uGrain, vec2(dot(at, u), dot(at, v)) + 0.37 * float(i), vec2(dot(ax, u), dot(ax, v)), vec2(dot(ay, u), dot(ay, v))).rgb - 0.5;
            g += w * vec4(t.x * u + t.y * v, t.z);
            energy += w * w;
          }
          // Grain that does not match is added in energy
          g /= sqrt(energy);
          g.xyz *= GRAIN_TEXELS / (wide * GRAIN_SLOPE);
          return g * here;
        }

        // Smooth analytical facial wrinkle field (zero mesh-triangle faceting!)
        vec4 evalSmoothWrinkles(vec3 p) {
          float ax = abs(p.x);
          // No two faces crease alike
          vec2 own = vec2(uSkinSeed * 0.37, uSkinSeed * 0.73);
          float warp = (fbm2(p.xy * 70.0 + own) - 0.5) * 0.0030;
          float side = p.x > 0.0 ? 1.0 : 0.0;
          float front = smoothstep(0.072, 0.106, p.z);

          // x: forehead horizontal expression lines (soft undulating bands)
          float fhEnv = smoothstep(0.330, 0.342, p.y) * smoothstep(0.376, 0.358, p.y)
            * smoothstep(0.056, 0.026, ax) * front;
          float fhCurve = (p.y - 0.336 - 0.0018 * cos((p.x + 0.0025) * 68.0) + warp) * 320.0;
          float fh = fhEnv * pow(0.5 + 0.5 * cos(fhCurve), 2.2);

          // y: subtle radiating crow's feet outside outer eye corners
          float ox = ax - 0.046;
          float oy = p.y - 0.301 + warp * 0.6;
          float rCrow = length(vec2(ox, oy));
          float ang = atan(oy, max(ox, 0.0005));
          float cEnv = smoothstep(0.002, 0.009, ox) * smoothstep(0.026, 0.011, rCrow)
            * smoothstep(0.85, 0.35, abs(ang)) * smoothstep(0.062, 0.098, p.z);
          float crow = 0.75 * cEnv * pow(0.5 + 0.5 * cos(ang * mix(11.0, 19.0, hash21(own + side)) + 6.0 * hash21(own + side + 5.0) + (fbm2(p.yz * 190.0 + own) - 0.5) * 7.0), 1.7)
            * (0.35 + 0.95 * fbm2(p.yz * 110.0 - own));

          // z: soft nasolabial folds sweeping smoothly from nose alae past mouth corners
          float nlX = 0.0175 + 0.0185 * smoothstep(0.268, 0.228, p.y) + 0.004 * smoothstep(0.228, 0.198, p.y);
          float nlEnv = smoothstep(0.272, 0.260, p.y) * smoothstep(0.204, 0.224, p.y) * smoothstep(0.088, 0.116, p.z);
          float nl = nlEnv * exp(-pow((ax - nlX + warp * 0.45) / 0.0052, 2.0));

          // w: glabella soft twin vertical frown creases between brows
          float glEnv = smoothstep(0.310, 0.318, p.y) * smoothstep(0.336, 0.326, p.y) * smoothstep(0.016, 0.008, ax) * front;
          float lean = (hash21(own + side + 21.0) - 0.5) * 0.35 * (p.y - 0.322);
          float gl = glEnv * exp(-pow((ax - 0.0056 + lean + warp * 1.6 + 0.0040 * (hash21(own + side + 9.0) - 0.5)) / mix(0.0018, 0.0036, hash21(own + side + 13.0)), 2.0))
            * (0.15 + 0.9 * hash21(own + side + 3.0)) * (0.45 + 1.1 * fbm2(p.xy * 160.0 + own));

          return vec4(fh, crow, nl, gl);
        }

        // 3D rest-space hash for distortion-free scalp/beard follicle fields (no UV stretching!)
        float hash31(vec3 p) {
          p = fract(p * 0.1031);
          p += dot(p, p.yzx + 33.33);
          return fract((p.x + p.y) * p.z);
        }

        // Uniform 3D rest-position follicle dots with high organic jitter (zero square grid pattern!)
        float follicle3D(vec3 restPos, float freq, float radius, float sparsity) {
          vec3 p = restPos * freq;
          vec3 cell = floor(p);
          vec3 f = fract(p) - 0.5;
          vec3 j = vec3(
            hash31(cell),
            hash31(cell + 17.3),
            hash31(cell + 43.7)
          ) - 0.5;
          float d = length(f - j * 0.72);
          float fw = max(length(fwidth(p.x)), length(fwidth(p.y)));
          fw = max(fw, length(fwidth(p.z)));
          float aa = max(fw * 0.65, 0.06);
          float present = step(sparsity, hash31(cell + 91.7));
          float dotVal = present * (1.0 - smoothstep(radius - aa * 0.5, radius + aa * 0.85, d));
          float avgCov = (1.0 - sparsity) * clamp(radius * radius * 2.2, 0.0, 0.68);
          return mix(dotVal, avgCov, smoothstep(0.55, 1.35, fw));
        }

        // Fixed orthonormal 3D rotation to break any lattice alignment between follicle octaves
        const mat3 FOLLICLE_ROT = mat3(
           0.80, -0.48,  0.36,
           0.54,  0.83, -0.14,
          -0.23,  0.29,  0.93
        );

        // Deterministic asymmetric procedural beauty marks / nevi (returns xy: x=albedo mask, y=raised height)
        vec2 evalProceduralMoles(vec3 restPos, float seed, float molesAmt) {
          if (molesAmt <= 0.005) return vec2(0.0);
          float maskSum = 0.0;
          float hSum = 0.0;
          for (int i = 0; i < 7; i++) {
            float fi = float(i);
            float h1 = hash21(vec2(seed * 3.17 + fi * 13.7, seed * 1.91 + 7.3));
            float h2 = hash21(vec2(seed * 7.43 + fi * 29.1, seed * 4.29 + 19.7));
            float h3 = hash21(vec2(seed * 11.1 + fi * 41.3, seed * 2.57 + 31.1));
            float h4 = hash21(vec2(seed * 5.83 + fi * 53.9, seed * 8.13 + 3.1));
            // Active threshold scales naturally with molesAmt so 0.22 shows ~1-2 tasteful beauty marks
            float present = step(1.0 - clamp(molesAmt * 0.92 + 0.06, 0.0, 1.0), h4);
            if (present < 0.5) continue;
            // Asymmetric side selection & anatomical placement on front/3-4 facial planes
            float side = (h1 > 0.48) ? 1.0 : -1.0;
            float px = side * mix(0.014, 0.060, fract(h1 * 2.37));
            float py = mix(0.195, 0.348, h2);
            // Keep clear of immediate eye opening (y ~ 0.292..0.312, |x| ~ 0.017..0.047) & center lips
            if (py > 0.290 && py < 0.314 && abs(px) > 0.016 && abs(px) < 0.048) {
              py -= 0.028;
            }
            if (py > 0.220 && py < 0.244 && abs(px) < 0.027) {
              px += side * 0.016;
            }
            // Approximate convex front face Z from X/Y so distance is tight against skin surface
            float pz = 0.130 - (px * px) * 7.5 - pow((py - 0.275) * 2.2, 2.0) * 0.018;
            float rad = mix(0.00085, 0.00235, h3 * h3);
            vec3 dVec = restPos - vec3(px, py, pz);
            // Weigh XY slightly tighter than Z so slight nose/cheek depth variation doesn't hide the mark
            float d = length(vec3(dVec.x, dVec.y, dVec.z * 0.38));
            float m = 1.0 - smoothstep(rad * 0.42, rad * 1.18, d);
            float frontGate = smoothstep(0.055, 0.088, restPos.z);
            m *= frontGate;
            float strength = mix(0.68, 0.96, fract(h3 * 4.7));
            maskSum = max(maskSum, m * strength);
            float bump = (1.0 - smoothstep(0.0, rad * 0.95, d)) * frontGate * smoothstep(0.0011, 0.0020, rad);
            hSum = max(hSum, bump);
          }
          return vec2(maskSum, hSum);
        }

        // Raised micro-bump height for custom user/MCP skin marks (beauty marks / small raised moles)
        float evalCustomMarkBump(vec3 restPos) {
          float hSum = 0.0;
          for (int i = 0; i < 8; i++) {
            if (i >= uSkinMarkCount) break;
            vec4 mp = uSkinMarkPos[i];
            vec4 mc = uSkinMarkCol[i];
            if (mc.a <= 0.40 || mp.w <= 0.0001 || mp.w > 0.0045) continue;
            float d = length(restPos - mp.xyz);
            float b = (1.0 - smoothstep(0.0, mp.w * 0.95, d)) * mc.a;
            hSum = max(hSum, b);
          }
          return hSum;
        }
        `
      )
      // --- Albedo composition: melanin, vascularity, variation, freckles, lips, brows, hairline, makeup, stubble, AO ---
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
        #include <color_fragment>

        vec4 sMask = texture2D(uSkinMasks, vSkinUv);
        vec4 bMask = texture2D(uBeardMasks, vSkinUv);
        vec4 hMask = texture2D(uHairlineMask, vSkinUv);

        float mouthSockMask = smoothstep(0.12, 0.78, vMouthSock);
        float lipMask = sMask.r * (1.0 - mouthSockMask * 0.85);
        float browLashMask = sMask.g * (1.0 - mouthSockMask);
        vec2 seedOff = vec2(uSkinSeed * 1.73, uSkinSeed * 2.91);

        // 1. The skin itself
        vec3 painted = texture2D(uSkinMap, vSkinUv).rgb;
        // An ear has none of the pores and blotches of a cheek, which the map has everywhere
        if (vEar.x > 0.0) painted = mix(painted, textureLod(uSkinMap, vSkinUv, 3.0).rgb, 0.75 * vEar.x);
        vec3 baseCol = mix(painted / 12.92, pow((painted + 0.055) / 1.055, vec3(2.4)), step(0.04045, painted));
        baseCol *= mix(vec3(1.0), EAR_TINT, vEar.x);

        float loose = drawnOut();      // (outside every branch, as derivatives must be)
        // The learned map is dark with lashes near the eyes: the lids take the tone of the skin further out, a little redder
        if (vLidSkin.z > 0.001) {
          vec3 here = pow(textureLod(uSkinMap, vSkinUv, 2.0).rgb, vec3(2.2)), there = pow(textureLod(uSkinMap, vLidSkin.xy, 5.6).rgb, vec3(2.2));
          baseCol *= pow(here / max(baseCol, vec3(0.004)), vec3(mix(0.6, 1.0, loose) * vLidSkin.z));      // what is painted there was a scan's lid, and blotches
          baseCol *= mix(vec3(1.0), there / max(here, vec3(0.004)) * mix(vec3(0.88, 0.84, 0.84), vec3(0.98, 0.965, 0.955), max(-vLid.z, 0.0)), 0.90 * vLidSkin.z);
        }

        // Pores are darker than the skin between them, and more red
        vec3 grainX = dFdx(vGrain), grainY = dFdy(vGrain);
        skinGrain = vEar.x < 1.0 ? grainAt(1.0, sMask.r, grainX, grainY) * sqrt(1.0 - vEar.x) : vec4(0.0);
        if (vEar.x > 0.0) skinGrain += grainAt(EAR_FINER, sMask.r, grainX, grainY) * EAR_DEEP * sqrt(vEar.x);
        skinGrain *= 1.0 - 0.9 * loose;
        // (the skin of the lids is thin and finer: there they are blotches)
        baseCol *= exp(vec3(0.77, 1.07, 1.37) * skinGrain.w * (1.0 - 0.6 * vLidSkin.z));
        vec3 toX = dFdx(vSkinRestPos), toY = dFdy(vSkinRestPos);
        vec2 asideStep = vec2(dFdx(vLidSkin.w), dFdy(vLidSkin.w));
        lidLine = vec3(lidLines(vSkinRestPos), 0.0, 0.0);
        if (lidLine.x > 0.0) {
          lidLine.yz = vec2(lidLines(vSkinRestPos + toX), lidLines(vSkinRestPos + toY));
          float pixel = 1000.0 * max(length(toX), length(toY));      // mm: from afar they would flicker
          lidLine *= (1.0 - max(vLid.x, vLid.y)) * (0.5 + 0.5 * uWrinkles) * (1.0 - smoothstep(0.4, 1.0, pixel));
          lidLine *= 1.0 + (0.6 + 2.0 * uWrinkles) * max(-vLid.z, 0.0);      // they show the most on a shut lid
          baseCol *= exp(vec3(-0.10, -0.15, -0.17) * lidLine.x);
        }
        crepe = vec3(0.0);
        baseCol *= exp(50.0 * uGrooveDeep.y * min(groove(vGrain), 0.0));      // the learned skin holds the shade of an ordinary one
        float fine = smoothstep(0.30, 1.0, vLidSkin.z) * (1.0 - smoothstep(0.0435, 0.0475, abs(vSkinRestPos.x))) * (1.0 - max(vLid.x, vLid.y)) * (1.0 - smoothstep(0.07, 0.20, 1000.0 * max(length(grainX), length(grainY))));
        if (fine > 0.004) {
          crepe = fine * vec3(lidCrepe(vGrain), lidCrepe(vGrain + grainX), lidCrepe(vGrain + grainY));
          baseCol *= exp(vec3(0.10, 0.16, 0.18) * (crepe.x - 0.63 * fine));
        }
        cornered = vec3(0.0);
        if (vLidSkin.z > 0.0 && (vSkinRestPos.x > 0.0 ? uLidsShut.x : uLidsShut.y) > 0.01 && abs(vSkinRestPos.x) > 0.0431) {
          cornered = vLidSkin.z * vec3(cornerCrease(vSkinRestPos, vLidSkin.w), cornerCrease(vSkinRestPos + toX, vLidSkin.w + asideStep.x), cornerCrease(vSkinRestPos + toY, vLidSkin.w + asideStep.y));
          baseCol *= exp(vec3(-0.30, -0.55, -0.62) * cornered.x);
        }
        vec2 lidBlooded = lidBlood(vSkinRestPos) * (1.0 - max(vLid.y, max(vLid.x, 0.0)));
        baseCol *= exp(vec3(-0.135, -0.115, -0.050) * lidBlooded.x * mix(0.25, 1.0, max(-vLid.z, 0.0)) * (1.0 - smoothstep(0.30, 0.70, uSkinTone)) + vec3(-0.065, -0.130, -0.140) * lidBlooded.y);

        // 3d. Asymmetric organic birthmark patch (cafeAuLait, portWine, cheekPatch, foreheadMark)
        if (uBirthmarkType > 0 && uBirthmarkStrength > 0.005) {
          float bmSide = (hash21(vec2(uSkinSeed * 4.3, 19.7)) > 0.5) ? 1.0 : -1.0;
          vec3 bmCenter = vec3(bmSide * 0.038, 0.266, 0.106);
          vec3 bmScale = vec3(0.022, 0.018, 0.030);
          vec3 bmCol = mix(vec3(0.46, 0.30, 0.18), vec3(0.19, 0.11, 0.06), uSkinTone);
          if (uBirthmarkType == 2) {
            // portWine: vascular plum/berry patch across cheek/temple
            bmCenter = vec3(bmSide * 0.044, 0.282, 0.102);
            bmScale = vec3(0.028, 0.034, 0.036);
            bmCol = mix(vec3(0.50, 0.15, 0.20), vec3(0.24, 0.06, 0.09), uSkinTone);
          } else if (uBirthmarkType == 3) {
            // cheekPatch: soft warm tan/brown cheek patch
            bmCenter = vec3(bmSide * 0.042, 0.262, 0.108);
            bmScale = vec3(0.020, 0.016, 0.028);
            bmCol = mix(vec3(0.38, 0.22, 0.12), vec3(0.15, 0.08, 0.045), uSkinTone);
          } else if (uBirthmarkType == 4) {
            // foreheadMark: irregular organic mark off-center on forehead
            bmCenter = vec3(bmSide * 0.022, 0.340, 0.118);
            bmScale = vec3(0.018, 0.014, 0.026);
            bmCol = mix(vec3(0.42, 0.24, 0.14), vec3(0.16, 0.09, 0.05), uSkinTone);
          }
          vec3 bmRel = (vSkinRestPos - bmCenter) / bmScale;
          float bmWarp = (fbm2(vSkinUv * 18.0 + seedOff * 1.6 + 8.3) - 0.5) * 0.72
            + (valueNoise(vSkinUv * 44.0 + seedOff * 2.4) - 0.5) * 0.24;
          float bmDist = length(bmRel) + bmWarp;
          float bmMask = (1.0 - smoothstep(0.42, 1.02, bmDist)) * (1.0 - mouthSockMask) * (1.0 - lipMask * 0.85);
          baseCol = mix(baseCol, bmCol, clamp(bmMask * uBirthmarkStrength * 0.78, 0.0, 0.82));
        }

        // 3e. Asymmetric procedural beauty marks / nevi (with raised micro-bump in normal pass)
        vec2 moleEval = evalProceduralMoles(vSkinRestPos, uSkinSeed, uMoles);
        if (moleEval.x > 0.005) {
          vec3 moleCol = mix(vec3(0.13, 0.068, 0.038), vec3(0.035, 0.018, 0.012), uSkinTone);
          baseCol = mix(baseCol, moleCol, clamp(moleEval.x * (1.0 - mouthSockMask) * (1.0 - lipMask * 0.65), 0.0, 0.92));
        }

        // 3f. Arbitrary custom user/MCP skin marks (moles, beauty marks, scars, birthmarks)
        if (uSkinMarkCount > 0) {
          for (int i = 0; i < 8; i++) {
            if (i >= uSkinMarkCount) break;
            vec4 mp = uSkinMarkPos[i];
            vec4 mc = uSkinMarkCol[i];
            if (mc.a <= 0.002 || mp.w <= 0.0001) continue;
            float md = length(vSkinRestPos - mp.xyz);
            float softEdge = (mp.w > 0.006)
              ? (fbm2(vSkinUv * 26.0 + float(i) * 7.1) - 0.5) * mp.w * 0.45
              : 0.0;
            float mm = (1.0 - smoothstep(mp.w * 0.45, mp.w * 1.15, md + softEdge)) * mc.a * (1.0 - mouthSockMask);
            baseCol = mix(baseCol, mc.rgb, clamp(mm, 0.0, 0.96));
          }
        }

        // 4. Cheek blush makeup
        if (uBlush > 0.005) {
          float ckL = length((vSkinRestPos.xy - vec2( 0.045, 0.270)) / vec2(0.034, 0.026));
          float ckR = length((vSkinRestPos.xy - vec2(-0.045, 0.270)) / vec2(0.034, 0.026));
          float ckMask = exp(-min(ckL, ckR) * min(ckL, ckR) * 1.45) * smoothstep(0.065, 0.105, vSkinRestPos.z);
          baseCol = mix(baseCol, uBlushColor, ckMask * uBlush * 0.52 * (1.0 - lipMask));
        }

        // 5. Upper eyelid eyeshadow & lash-line eyeliner
        float eyeDx = abs(vSkinRestPos.x) - 0.03085;
        float eyeDy = vSkinRestPos.y - 0.30314;
        float eyeFront = smoothstep(0.085, 0.106, vSkinRestPos.z) * (1.0 - mouthSockMask);
        if (uEyeshadow > 0.005) {
          float lidEnv = exp(-pow(eyeDx / 0.017, 2.0))
            * smoothstep(0.001, 0.006, eyeDy) * smoothstep(0.021, 0.010, eyeDy) * eyeFront;
          baseCol = mix(baseCol, uEyeshadowColor, lidEnv * uEyeshadow * 0.68);
        }
        // Dark crisp eyeliner along the baked lash-line border around eyes
        float lashZone = smoothstep(0.290, 0.296, vSkinRestPos.y) * smoothstep(0.314, 0.309, vSkinRestPos.y) * eyeFront;
        float lashMask = browLashMask * lashZone;
        if (uEyeliner > 0.005) {
          baseCol = mix(baseCol, vec3(0.018, 0.015, 0.016), lashMask * uEyeliner * 0.88);
        }

        // 6. Eyebrow & lash root pigment shadow (underneath hair cards for dense natural roots)
        // Lowered to match real GNM orbital brow bone (~y = 0.315-0.321)
        float browZone = smoothstep(0.311, 0.315, vSkinRestPos.y);
        baseCol = mix(baseCol, uBrowColor * 0.82, browLashMask * browZone * uBrowTint * 0.72);

        // 6b. The scalp under the hair: in its shade where some of it covers the skin, and dark as its roots where all does.
        // Between the hairs of a thin edge the skin is skin: on photos there is no tone of its own
        vec3 hairOver = texture2D(uHairShade, vSkinUv).rgb * (1.0 - mouthSockMask);
        #ifdef HAIR_PAINTED
          // A GLB has no single hairs along the hairline: their tone is in its skin
          hairOver.r = max(hairOver.r, hairOver.b * 0.72);
        #endif
        float scalpUnder = hairOver.r * uHairlineTint;
        // The hairs of the hairline take a little of the light from the skin between them
        baseCol *= 1.0 - vec3(0.10, 0.13, 0.15) * (hairOver.b * uHairlineTint);
        if (scalpUnder > 0.005) {
          float hairLum = dot(uHairColor, vec3(0.2126, 0.7152, 0.0722));
          vec3 effHairCol = mix(uHairColor, vec3(mix(0.42, 0.78, hairLum)), clamp(uHairGray, 0.0, 1.0));
          float uNoise = 0.84 + 0.28 * follicle3D(vSkinRestPos, 560.0, 0.34, 0.16);
          vec3 rootCol = mix(baseCol * vec3(0.48, 0.53, 0.56), effHairCol * 0.45, 0.74) * uNoise;
          baseCol = mix(baseCol, rootCol, scalpUnder);
        }

        // 7. Targeted 3D rest-space beard follicle bed & clearly visible stubble (opaque bMask.rgb!)
        float rawBeardMask = clamp(dot(bMask.rgb, uBeardMaskWeights.xyz), 0.0, 1.0);
        float stubbleMask = rawBeardMask * (1.0 - lipMask) * (1.0 - mouthSockMask);
        if (uStubble > 0.005) {
          float d1 = follicle3D(vSkinRestPos, 880.0, 0.31, 0.16);
          float d2 = follicle3D(FOLLICLE_ROT * vSkinRestPos + vec3(0.017, 0.009, 0.029), 1300.0, 0.28, 0.22);
          float dots = clamp(d1 * 0.65 + d2 * 0.60, 0.0, 1.0);
          if (stubbleMask > 0.01) {
            float isHeavyBeard = smoothstep(0.50, 0.62, uStubble);
            float beardToneDrop = mix(mix(0.76, 0.88, uSkinTone), 0.45, isHeavyBeard); // skin in the shade of a beard
            vec3 shadowTint = mix(uStubbleColor * vec3(0.84, 0.90, 1.02), uStubbleColor, 0.62);
            float bedMix = clamp(stubbleMask * uStubble * mix(0.72, 0.80, isHeavyBeard), 0.0, mix(0.82, 0.88, isHeavyBeard));
            baseCol = mix(baseCol, mix(baseCol * beardToneDrop, shadowTint, mix(0.48, 0.80, isHeavyBeard)), bedMix);
            baseCol = mix(baseCol, uStubbleColor * 0.48, dots * stubbleMask * uStubble * mix(0.68, 0.76, isHeavyBeard));
          }
        }

        // 8. Lipstick over the lips' own colour
        baseCol = mix(baseCol, uLipColor, lipMask * uLipOpacity);
        baseCol *= mix(vec3(1.0), mix(vec3(1.0, 0.94, 0.935), vec3(0.88, 0.76, 0.76), lipFolds(vSkinRestPos)), lipMask);

        // 9. Creases of the live expression (the resting ones are in the skin map)
        vec4 wSmooth = evalSmoothWrinkles(vCrease);
        vec4 wWeights = uWrinkleExpr * vec4(0.26, 0.09, 0.30, 0.14);
        float wrinkleDepth = dot(wSmooth, wWeights);
        baseCol *= 1.0 - clamp(wrinkleDepth * 0.09, 0.0, 0.13);

        // 9b. The wet rim of the eyelids and the red corner by the nose
        // (pale pink on photos, and the skin goes over into it without a line: dark red it was a drawn rim)
        float rim = smoothstep(0.02, 1.0, vLid.x + 0.22 * (valueNoise(vSkinRestPos.xx * 1500.0 + uSkinSeed) - 0.5) * smoothstep(0.0, 0.2, vLid.x));
        baseCol = mix(baseCol, baseCol * vec3(0.87, 0.66, 0.64), rim);
        // (on photos hardly redder than the skin: a pale fold beside the white, then the caruncle)
        float blood = mix(0.5, 1.0, smoothstep(0.02, 0.35, baseCol.r));
        baseCol = mix(baseCol, mix(vec3(0.29, 0.205, 0.180), vec3(0.27, 0.132, 0.115), smoothstep(0.3, 0.9, vLid.y)) * blood, 0.8 * smoothstep(0.0, 0.3, vLid.y));

        // 10. Whole nostril interior cavity darkness (opaque hairline_mask.b!)
        float nostrilDark = smoothstep(0.06, 0.55, hMask.b);

        // 10a. Optional delighted photo-projected UV albedo overlay (SRGBColorSpace decoded by WebGL2)
        if (uPhotoAlbedoStrength > 0.001) {
          vec4 photoCol = texture2D(uPhotoAlbedo, vSkinUv);
          float photoMask = (1.0 - mouthSockMask) * (1.0 - scalpUnder) * (1.0 - nostrilDark);
          float photoBlend = clamp(photoCol.a * uPhotoAlbedoStrength * photoMask, 0.0, 1.0);
          baseCol = mix(baseCol, photoCol.rgb, photoBlend);
        }

        // 10b. Short hairs and their shadow between the strands of a full brow
        if (uBrowFill > 0.01 && vSkinRestPos.z > 0.05) {
          vec2 bp = vec2(abs(vSkinRestPos.x), vSkinRestPos.y);
          float best = 1.0;
          float across = 0.0;
          float along = 0.0;
          float halfBand = 0.003;
          for (int i = 0; i < 7; i++) {
            vec2 from = uBrowLine[i].xy + vec2(0.0, browLift(float(i) / 7.0));
            vec2 seg = uBrowLine[i + 1].xy + vec2(0.0, browLift(float(i + 1) / 7.0)) - from;
            float t = clamp(dot(bp - from, seg) / max(dot(seg, seg), 1e-9), 0.0, 1.0);
            vec2 off = bp - from - seg * t;
            float d = length(off);
            if (d < best) { best = d; across = off.y; along = (float(i) + t) / 7.0; halfBand = uBrowHalf * mix(uBrowLine[i].z, uBrowLine[i + 1].z, t); }
          }
          // Densest a third of the way out and thin at both ends, as the hairs are (browDensity in hairSystem.js)
          vec2 grain = vec2((bp.x - across * 0.9) * 2600.0, (bp.y + bp.x * 0.45) * 420.0);
          float hairs = valueNoise(grain) * 0.6 + valueNoise(grain * 2.1 + 7.0) * 0.4;
          float dense = smoothstep(-0.02, 0.26, along) * mix(1.0, 0.05, clamp((along - 0.32) / 0.62, 0.0, 1.0));
          float band = dense * exp(-pow(best / halfBand, 2.0) * 1.1) * (0.8 + 0.4 * hairs);
          // Skin seen between hairs, in their shade: it takes their colour and gets darker
          vec3 under = baseCol * mix(vec3(1.0), uBrowColor / max(max(uBrowColor.r, max(uBrowColor.g, uBrowColor.b)), 1e-3), 0.45) * 0.42;
          baseCol = mix(baseCol, min(under, baseCol), clamp(band * uBrowFill * 2.1, 0.0, 0.95));
        }

        baseCol *= mix(1.0, 0.05, nostrilDark);

        // 11. Inner mouth socket (deep warm oral mucosa that opens naturally with jaw_drop)
        if (mouthSockMask > 0.005) {
          float depthFade = smoothstep(0.125, 0.095, vSkinRestPos.z);
          float openLift = mix(0.22, 0.85, smoothstep(0.0, 0.65, uJawOpen));
          vec3 mucosaCol = vec3(0.085, 0.016, 0.018) * mix(1.0, 0.28, depthFade * (1.0 - openLift * 0.55));
          baseCol = mix(baseCol, mucosaCol, mouthSockMask);
        }

        diffuseColor.rgb = baseCol;
        `
      )
      // --- Roughness: oily and dry areas, wet lips ---
      .replace(
        '#include <roughnessmap_fragment>',
        /* glsl */ `
        float roughnessFactor = roughness + uRoughnessOffset;
        vec4 sMaskR = texture2D(uSkinMasks, vSkinUv);
        vec4 hMaskR = texture2D(uHairlineMask, vSkinUv);
        float mouthR = smoothstep(0.12, 0.78, vMouthSock);
        float lipR = sMaskR.r * (1.0 - mouthR * 0.85);

        // Where a face is usually oily and where it is dry; the floor of a pore is duller than its rim
        roughnessFactor -= 0.01 + (texture2D(uShineMap, vSkinUv).r - 0.5) * 0.36;
        roughnessFactor -= ((texture2D(uSkinMap, vSkinUv).a - 0.5) * (1.0 - 0.75 * vEar.x) + skinGrain.w) * 0.30;
        roughnessFactor = mix(roughnessFactor, EAR_ROUGH + uRoughnessOffset, 0.8 * vEar.x);

        // Matte under hair
        roughnessFactor = mix(roughnessFactor, 0.92, scalpUnder);

        // Matte dark interior nostril cavity (zero shiny nostril skin!)
        float nostrilR = smoothstep(0.06, 0.55, hMaskR.b);
        roughnessFactor = mix(roughnessFactor, 0.98, nostrilR);

        // Dry lips shine a little less than the cheeks: on 121 scanned people the lips give 0.7 of the cheek's shine
        // (half of them between 0.6 and 0.8). They look glossier only because they are darker. At 0.47 the highlight
        // lay over the whole lower lip and took its colour; at 0.72 they were flat as paint. uLipGloss makes them wet.
        float targetLipRough = mix(0.64, 0.12, uLipGloss);
        roughnessFactor = mix(roughnessFactor, targetLipRough, lipR);

        // Moist inner mouth cavity
        roughnessFactor = mix(roughnessFactor, 0.24, smoothstep(0.15, 0.8, vMouthSock));

        roughnessFactor = mix(roughnessFactor, 0.22, smoothstep(0.70, 1.0, max(vLid.x, vLid.y)));
        roughnessFactor = clamp(roughnessFactor, 0.10, 0.98);
        `
      )
      // --- Clearcoat roughness boost on glossy lips (MUST run after lights_physical_fragment declares `material`) ---
      .replace(
        '#include <lights_physical_fragment>',
        /* glsl */ `
        #include <lights_physical_fragment>
        #ifdef USE_CLEARCOAT
          float mouthCc = smoothstep(0.12, 0.78, vMouthSock);
          vec4 hMaskCc = texture2D(uHairlineMask, vSkinUv);
          float nostrilCc = smoothstep(0.06, 0.55, hMaskCc.b);
          float lipGlossMask = texture2D(uSkinMasks, vSkinUv).r * (1.0 - mouthCc);
          float skinCc = mix(0.012, 0.006, uSkinTone) * (1.0 - nostrilCc) * (1.0 - scalpUnder);
          material.clearcoat = mix(skinCc, mix(0.02, 0.85, uLipGloss), lipGlossMask);
          float targetCcRough = mix(0.58, mix(0.48, 0.09, uLipGloss), lipGlossMask);
          material.clearcoatRoughness = clamp(targetCcRough + geometryRoughness, 0.0525, 1.0);
        #endif
        #ifdef USE_SHEEN
          material.sheenColor *= 1.0 - scalpUnder;
        #endif
        `
      )
      // --- Relief of the skin, live creases and raised moles ---
      .replace(
        '#include <normal_fragment_maps>',
        /* glsl */ `
        #include <normal_fragment_maps>
        {
          float mouthM = smoothstep(0.12, 0.78, vMouthSock);
          vec3 stepX = dFdx(-vViewPosition), stepY = dFdy(-vViewPosition);
          // Dark pores and creases in even light lie deeper: the photographed relief, one tap per axis
          float h0 = texture2D(uSkinMap, vSkinUv).a, own = 1.0 - 0.75 * vEar.x;
          float hx = texture2D(uSkinMap, vSkinUv + dFdx(vSkinUv)).a - h0;
          float hy = texture2D(uSkinMap, vSkinUv + dFdy(vSkinUv)).a - h0;
          normal = perturbByHeight(normal, stepX, stepY, hx * own + dot(skinGrain.xyz, dFdx(vGrain)), hy * own + dot(skinGrain.xyz, dFdy(vGrain)), 0.0005 * uPoreStrength * (1.0 - mouthM));
          if (crepe.x > 0.0) normal = perturbByHeight(normal, stepX, stepY, crepe.y - crepe.x, crepe.z - crepe.x, mix(0.00009, 0.00005, max(-vLid.z, 0.0)));
          if (cornered.x > 0.0) normal = perturbByHeight(normal, stepX, stepY, cornered.x - cornered.y, cornered.x - cornered.z, 0.00010);
          // The slopes of the groove between nose and lip, seen from the front of the head, less what the light evens out inside the skin
          float grooved = groove(vGrain);
          vec2 slope = 0.8 * uGrooveDeep.x * vec2(groove(vGrain + vec3(1e-4, 0.0, 0.0)) - grooved, groove(vGrain + vec3(0.0, 1e-4, 0.0)) - grooved) * 1e4;
          vec3 ahead = (viewMatrix * vec4(uHeadTurn[2], 0.0)).xyz;
          normal = normalize(normal - max(dot(normal, ahead), 0.0) * (viewMatrix * vec4(uHeadTurn * vec3(slope, 0.0), 0.0)).xyz);
          grooveWall = min(1.0, 4.0 * length(slope)) * (1.0 - 0.5 * smoothstep(0.35, 0.80, dot(normal, normalize(vViewPosition))));
          if (lidLine.x > 0.0) normal = perturbByHeight(normal, stepX, stepY, lidLine.x - lidLine.y, lidLine.x - lidLine.z, 0.00008);

          vec4 wSmoothN = evalSmoothWrinkles(vCrease);
          vec4 wWeightsN = uWrinkleExpr * vec4(0.22, 0.07, 0.28, 0.13);
          float wH = -dot(wSmoothN, wWeightsN);
          // Subtle lenticular raised bump on larger procedural moles & custom beauty marks
          float mBump = max(evalProceduralMoles(vSkinRestPos, uSkinSeed, uMoles).y, evalCustomMarkBump(vSkinRestPos));
          wH += mBump * 0.42 * (1.0 - mouthM);
          normal = perturbByHeight(normal, stepX, stepY, dFdx(wH), dFdy(wH), 0.014 * (1.0 - mouthM));
          float lipM = texture2D(uSkinMasks, vSkinUv).r * (1.0 - mouthM);
          if (lipM > 0.01) {
            float lipH = -lipFolds(vSkinRestPos);
            normal = perturbByHeight(normal, stepX, stepY, dFdx(lipH), dFdy(lipH), 0.00009 * lipM);
          }
        }
        `
      )
      // The lamps are softboxes and light spreads in skin, red light the furthest, so it dies out gradually where the
      // skin turns away from a lamp. Cut off there it drew a line down every cheek from cheekbone to jaw.
      .replace(
        '#include <lights_physical_pars_fragment>',
        THREE.ShaderChunk.lights_physical_pars_fragment.replace(
          'reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );',
          'reflectedLight.directDiffuse += litSkin( dot( geometryNormal, directLight.direction ), dot( directLight.direction, directionalLights[ 0 ].direction ) > 0.9999 ? KEY_SIZE : 0.35 ) * directLight.color * BRDF_Lambert( material.diffuseColor );'
        ).replace('void RE_Direct_Physical', /* glsl */ `
        // Share of a lamp's light on skin whose normal has the cosine c to it: 0 and c beyond the reach, a parabola between.
        // The first lamp is the key light. The others cast no shadow, so a wide one would light the face from behind.
        #define KEY_SIZE 0.6
        vec3 litSkin( const in float c, const in float size ) {
          vec3 reach = size + uSSS * vec3( 0.22, 0.14, 0.10 );
          vec3 t = clamp( ( c + reach ) / ( 2.0 * reach ), 0.0, 1.0 );
          return max( reach * t * t, c );
        }
        void RE_Direct_Physical`)
      )
      // Only the key light casts shadows. The other lamps reach the skin of an ear from the side it lies open to, or the one
      // behind the head shines through the ear into its bowl
      .replace(
        '#include <lights_fragment_begin>',
        THREE.ShaderChunk.lights_fragment_begin.replace(
          'getDirectionalLightInfo( directionalLight, directLight );',
          `getDirectionalLightInfo( directionalLight, directLight );
          #if UNROLLED_LOOP_INDEX > 0
            directLight.color *= mix( 1.0, smoothstep( - 0.1, 0.6, dot( vEarOpen, inverseTransformDirection( directLight.direction, viewMatrix ) ) / max( length( vEarOpen ), 0.01 ) ), vEar.x );
          #endif`
        )
      )
      // --- Warm backlit ear/nose translucency (gated above neck & out of nostrils) ---
      .replace(
        '#include <lights_fragment_end>',
        /* glsl */ `
        #include <lights_fragment_end>
        {
          vec4 sMaskS = texture2D(uSkinMasks, vSkinUv);
          vec4 hMaskS = texture2D(uHairlineMask, vSkinUv);
          float nostrilS = smoothstep(0.06, 0.55, hMaskS.b);
          float mouthS = smoothstep(0.2, 0.85, vMouthSock);
          float headSssGate = smoothstep(0.198, 0.228, vSkinRestPos.y);
          float sssScale = uSSS * (1.0 - mouthS) * headSssGate * (1.0 - nostrilS) * (1.0 - scalpUnder);
          reflectedLight.directSpecular *= (1.0 - nostrilS) * (1.0 - scalpUnder * 0.90);
          reflectedLight.indirectSpecular *= (1.0 - nostrilS) * (1.0 - scalpUnder * 0.90);
          // A lip is thin and full of blood: light that falls on it comes out all over it, so the part of a lip that
          // faces away from the lamp is not dark as a fold is. Without this the upper lip, which faces down, was a
          // brown band a fifth as bright as the skin above it and twice as red as on people (in even light theirs
          // is 0.45 of that skin from the front and 0.7 from the side), and a dark band reads as a lip drawn in.
          float lipLit = dot(geometryNormal, normalize((viewMatrix * vec4(uKeyLightDir, 0.0)).xyz));
          reflectedLight.directDiffuse += diffuseColor.rgb * RECIPROCAL_PI * uKeyLightColor * uKeyLightPower * sMaskS.r * (1.0 - mouthS)
            * max(clamp((lipLit + ${LIP_WRAP.toFixed(2)}) / ${(1 + LIP_WRAP).toFixed(2)}, 0.0, 1.0) - litSkin(lipLit, KEY_SIZE), 0.0);
          // Where the lips lie against each other hardly any light gets in
          float lipShade = 1.0 - vLipNear.y * (0.55 * (1.0 - smoothstep(-0.2, 1.2, vLipNear.x)) + 0.10 * (1.0 - smoothstep(-0.2, 3.0, vLipNear.x)));
          // Under the hanging skin of the upper eyelid neither
          // ... but what does passes on through the thin skin, so the fold is brown and not black
          // (below nothing it says how far the lid is shut: then it is a dome out in the light)
          float lidShade = max(vLid.z, 0.0), lidShut = max(-vLid.z, 0.0), lidCast = max(-vLid.x, 0.0);
          vec3 foldShade = mix(vec3(1.0), vec3(0.21, 0.12, 0.09), lidShade);
          // (a little less of the lamps' light, which throws shadows of its own)
          reflectedLight.directDiffuse *= lipShade * min(mix(vec3(1.0), vec3(0.21, 0.12, 0.09), 0.75 * lidShade), mix(vec3(1.0), vec3(0.34, 0.28, 0.26), 0.92 * lidCast));
          reflectedLight.indirectDiffuse *= lipShade * min(foldShade, mix(vec3(1.0), vec3(0.36, 0.29, 0.27), 0.30 * lidCast));
          // The light on the skin beside a fold seeps into it, red most of all: on photos the line of the fold has a third
          // of the light of the skin above it, and without this it had a hundredth under a lamp. Not on a shut eye, where
          // the shade is that of the lashes and of the line where the lids meet
          float seep = smoothstep(0.30, 0.95, lidShade) * (0.55 + 0.9 * valueNoise(vSkinRestPos.xx * 420.0 + uSkinSeed)) * (1.0 - 0.7 * smoothstep(0.85, 1.0, vLid.x)) * (1.0 - vLid.y) * (1.0 - (vSkinRestPos.x > 0.0 ? uLidsShut.x : uLidsShut.y));
          reflectedLight.indirectDiffuse += diffuseColor.rgb * RECIPROCAL_PI * uKeyLightColor * uKeyLightPower * max(uKeyLightDir.z, 0.0) * vec3(0.30, 0.175, 0.13) * seep;
          // The thin skin of the lids hardly shines
          lipShade *= (1.0 - 0.55 * vLidSkin.z * (1.0 - max(vLid.x, vLid.y))) * (1.0 - 0.8 * max(lidShade, 0.75 * lidCast));
          // The sides of the groove between nose and lip shade each other: the blue side lamp drew a thin violet line on the
          // one that turns away from the eye, and on dark skin the other got a greasy streak
          lipShade *= 1.0 - 0.6 * grooveWall;
          // The rounded front of the wet edge caught the lamps from the side as a hard white wire
          lipShade *= 1.0 - 0.6 * smoothstep(0.0, 0.3, vLid.x) * (1.0 - vLid.y);
          // Tears stand along the inside of the lower edge, and what light there is glints in them, here more and there less
          float tears = smoothstep(0.86, 0.98, vLid.x) * (1.0 - max(vLid.y, lidShade)) * (0.45 + 0.25 * valueNoise(vSkinRestPos.xx * 900.0 + 7.0));
          reflectedLight.indirectSpecular += 0.26 * tears * (reflectedLight.directDiffuse + reflectedLight.indirectDiffuse) / max(diffuseColor.rgb, vec3(0.04)) / (lipShade * lipShade);
          reflectedLight.directSpecular *= lipShade * lipShade;
          reflectedLight.indirectSpecular *= lipShade * lipShade;
          #ifdef USE_CLEARCOAT
            clearcoatSpecularDirect *= lipShade * lipShade;
            clearcoatSpecularIndirect *= lipShade * lipShade;
          #endif
          // Seen along itself the thin rim of an ear caught the lamps as a hard white wire
          reflectedLight.directSpecular *= 1.0 - 0.8 * vEar.x * (1.0 - smoothstep(0.1, 0.5, dot(normal, geometryViewDir)));
          // No room is mirrored inside a mouth: a corner of it shone blue
          reflectedLight.directSpecular *= 1.0 - 0.7 * mouthS;
          reflectedLight.indirectSpecular *= 1.0 - 0.95 * mouthS;
          reflectedLight.directDiffuse *= mix(1.0, 0.18, nostrilS);
          reflectedLight.indirectDiffuse *= mix(1.0, 0.18, nostrilS);
          // Folds and hollows see less of the room, but skin shines back into them, red most of all
          // (the lids are shaded by themselves: the map has a scan's own lids there, half shut)
          float open = mix(mix(texture2D(uShineMap, vSkinUv).g, mix(mix(0.86, 0.50, max(vLid.x, 0.0)), 0.75, vLid.y) * texture2D(uShineMap, vLidSkin.xy).g, vLidSkin.z), 1.0, max(mouthS, 0.9 * lidShut));
          reflectedLight.indirectDiffuse *= open / (1.0 - min(diffuseColor.rgb * 1.25, vec3(0.9)) * (1.0 - open));
          reflectedLight.indirectSpecular *= open * open;
          // Test view: scalp well inside the hairline (the hairline itself is meant to be thin)
          if (uDebugScalpMagenta > 0.5 && hairOver.g > 0.6) {
            diffuseColor.rgb = vec3(1.0, 0.0, 1.0);
            reflectedLight.directDiffuse = vec3(1.0, 0.0, 1.0);
            reflectedLight.indirectDiffuse = vec3(0.0);
            reflectedLight.directSpecular = vec3(0.0);
            reflectedLight.indirectSpecular = vec3(0.0);
          }

          // View-space key light direction
          vec3 keyL = normalize((viewMatrix * vec4(uKeyLightDir, 0.0)).xyz);
          vec3 N = geometryNormal;
          vec3 V = geometryViewDir;

          // 1. Backlit forward translucency (ears, nose alae, lips glowing warmly when rim/backlit)
          vec3 backDir = normalize(keyL + N * 0.52);
          float backScatter = pow(clamp(dot(V, -backDir), 0.0, 1.0), 3.0);
          float thinMask = smoothstep(0.38, 0.82, sMaskS.b) * (0.35 + 0.65 * sMaskS.a) * (1.0 - vEar.x);
          reflectedLight.directDiffuse +=
            vec3(1.0, 0.26, 0.10) * uKeyLightColor * backScatter * thinMask * sssScale * 0.52;

          // An ear is a thin sheet full of blood: light that falls on one side comes out of the other, red. So much as the
          // ear is thin there, from every lamp on the far side that the head does not stand in the way of
          #if NUM_DIR_LIGHTS > 0
          if (vEar.y > 0.002) {
            vec3 n = inverseTransformDirection(geometryNormal, viewMatrix), aside = uHeadTurn[0] * sign(vSkinRestPos.x), through = vec3(0.0);
            for (int i = 0; i < NUM_DIR_LIGHTS; i++) {
              vec3 lamp = inverseTransformDirection(directionalLights[i].direction, viewMatrix);
              float lit = smoothstep(-0.45, 0.9, -dot(n, lamp));
              #if defined(USE_SHADOWMAP) && NUM_DIR_LIGHT_SHADOWS > 0
              // The key light casts shadows: how much of the far side is lit, within the few millimetres light spreads
              if (i == 0 && lit > 0.0) {
                vec4 far = vDirectionalShadowCoord[0] - directionalShadowMatrix[0] * vec4(n * 0.011, 0.0);
                float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))), reached = 0.0;
                for (int k = 0; k < 16; k++) {
                  float a = float(k) * 2.3999632 + turn;
                  reached += step(far.z - 0.0005, unpackRGBAToDepth(textureLod(directionalShadowMap[0], far.xy + 0.016 * sqrt((float(k) + 0.5) / 16.0) * vec2(cos(a), sin(a)), 0.0)));
                }
                lit *= reached / 16.0;
              }
              #endif
              if (i > 0) lit *= smoothstep(-0.15, 0.35, dot(lamp, aside));
              through += directionalLights[i].color * lit;
            }
            reflectedLight.directDiffuse += through * RECIPROCAL_PI * vEar.y * EAR_GLOW * pow(diffuseColor.rgb, vec3(0.75)) * uSSS * (1.0 - scalpUnder);
          }
          #endif

          // 2. Subtle warm bounce into deep ambient occlusion crevices (blood scattering in skin folds)
          float crevice = (1.0 - sMaskS.a) * (1.0 - smoothstep(0.2, 0.85, vMouthSock));
          reflectedLight.indirectDiffuse *= mix(vec3(1.0), vec3(1.14, 0.88, 0.80), crevice * sssScale * 0.45);
        }
        `
      );
  };

  let creased = 0.3; // `wrinkles` of the person
  function update(appearanceState = {}, exprState = null, keyLightDir = null, keyLightColor = null, keyLightPower = null) {
    if (keyLightPower !== null) uniforms.uKeyLightPower.value = keyLightPower;
    if (appearanceState.skinTone !== undefined) {
      uniforms.uSkinTone.value = THREE.MathUtils.clamp(appearanceState.skinTone, 0, 1);
    }
    if (appearanceState.moles !== undefined) {
      uniforms.uMoles.value = THREE.MathUtils.clamp(appearanceState.moles, 0, 1);
    }
    if (appearanceState.skinSeed !== undefined && Number.isFinite(Number(appearanceState.skinSeed))) {
      uniforms.uSkinSeed.value = Number(appearanceState.skinSeed);
    }
    if (appearanceState.birthmark !== undefined) {
      uniforms.uBirthmarkType.value = resolveBirthmarkType(appearanceState.birthmark);
    }
    if (appearanceState.birthmarkStrength !== undefined) {
      uniforms.uBirthmarkStrength.value = THREE.MathUtils.clamp(appearanceState.birthmarkStrength, 0, 1);
    }
    if (Array.isArray(appearanceState.skinMarks)) {
      setSkinMarks(appearanceState.skinMarks);
    }
    const sss = appearanceState.sss ?? appearanceState.sssStrength;
    if (sss !== undefined) {
      uniforms.uSSS.value = THREE.MathUtils.clamp(sss, 0, 1);
    }
    if (appearanceState.skinRoughness !== undefined) {
      // Allow UI roughness slider centered around 0.48
      uniforms.uRoughnessOffset.value = THREE.MathUtils.clamp(appearanceState.skinRoughness - 0.48, -0.25, 0.3);
    }
    const pores = appearanceState.pores ?? appearanceState.poreStrength;
    if (pores !== undefined) {
      uniforms.uPoreStrength.value = THREE.MathUtils.clamp(pores, 0, 1.5);
    }
    if (appearanceState.lipColor) {
      uniforms.uLipColor.value.set(appearanceState.lipColor);
    }
    if (appearanceState.lipOpacity !== undefined) {
      uniforms.uLipOpacity.value = THREE.MathUtils.clamp(appearanceState.lipOpacity, 0, 1);
    }
    if (appearanceState.lipGloss !== undefined) {
      uniforms.uLipGloss.value = THREE.MathUtils.clamp(appearanceState.lipGloss, 0, 1);
    }
    if (appearanceState.browTint !== undefined) {
      uniforms.uBrowTint.value = THREE.MathUtils.clamp(appearanceState.browTint, 0, 1);
    }
    appearanceState.browLine?.forEach((knot, k) => uniforms.uBrowLine.value[k].fromArray(knot));
    if (appearanceState.browShape) uniforms.uBrowShape.value.fromArray(appearanceState.browShape);
    if (appearanceState.browThickness !== undefined) {
      const t = appearanceState.browThickness;
      uniforms.uBrowFill.value = 0.42 + 0.43 * THREE.MathUtils.smoothstep(t, 0.9, 1.8);
      uniforms.uBrowHalf.value = t;
    }
    if (appearanceState.browColor || appearanceState.hairColor) {
      uniforms.uBrowColor.value.set(appearanceState.browColor || appearanceState.hairColor);
    }
    if (appearanceState.hairlineTint !== undefined) {
      uniforms.uHairlineTint.value = THREE.MathUtils.clamp(appearanceState.hairlineTint, 0, 1);
    }
    if (appearanceState.hairShade !== undefined) uniforms.uHairShade.value = appearanceState.hairShade ?? noShade;
    if (appearanceState.debugScalpMagenta !== undefined) {
      uniforms.uDebugScalpMagenta.value = appearanceState.debugScalpMagenta ? 1.0 : 0.0;
    }
    if (appearanceState.hairColor) {
      uniforms.uHairColor.value.set(appearanceState.hairColor);
    }
    if (appearanceState.hairGray !== undefined) {
      uniforms.uHairGray.value = THREE.MathUtils.clamp(appearanceState.hairGray, 0, 1);
    }
    if (appearanceState.beardStyle !== undefined) {
      const bs = appearanceState.beardStyle;
      if (bs === 'mustache') {
        uniforms.uBeardMaskWeights.value.set(0.0, 1.0, 0.0, 0.0);
      } else if (bs === 'goatee') {
        uniforms.uBeardMaskWeights.value.set(0.0, 0.0, 1.0, 0.0);
      } else if (bs === 'sideburns') {
        uniforms.uBeardMaskWeights.value.set(0.0, 0.0, 0.0, 1.0);
      } else {
        uniforms.uBeardMaskWeights.value.set(1.0, 0.0, 0.0, 0.0);
      }
    }
    if (appearanceState.stubble !== undefined) {
      uniforms.uStubble.value = THREE.MathUtils.clamp(appearanceState.stubble, 0, 1);
    }
    if (appearanceState.stubbleColor) {
      uniforms.uStubbleColor.value.set(appearanceState.stubbleColor);
    }
    if (appearanceState.blush !== undefined) {
      uniforms.uBlush.value = THREE.MathUtils.clamp(appearanceState.blush, 0, 1);
    }
    if (appearanceState.blushColor) {
      uniforms.uBlushColor.value.set(appearanceState.blushColor);
    }
    if (appearanceState.eyeshadow !== undefined) {
      uniforms.uEyeshadow.value = THREE.MathUtils.clamp(appearanceState.eyeshadow, 0, 1);
    }
    if (appearanceState.eyeshadowColor) {
      uniforms.uEyeshadowColor.value.set(appearanceState.eyeshadowColor);
    }
    if (appearanceState.eyeliner !== undefined) {
      uniforms.uEyeliner.value = THREE.MathUtils.clamp(appearanceState.eyeliner, 0, 1);
    }
    if (appearanceState.photoAlbedo !== undefined) {
      if (appearanceState.photoAlbedo) {
        appearanceState.photoAlbedo.colorSpace = THREE.SRGBColorSpace;
        uniforms.uPhotoAlbedo.value = appearanceState.photoAlbedo;
      } else {
        uniforms.uPhotoAlbedo.value = photoAlbedoFallback;
      }
    }
    if (appearanceState.photoAlbedoStrength !== undefined) {
      uniforms.uPhotoAlbedoStrength.value = THREE.MathUtils.clamp(appearanceState.photoAlbedoStrength, 0, 1);
    }

    if (appearanceState.wrinkles !== undefined) uniforms.uWrinkles.value = creased = THREE.MathUtils.clamp(appearanceState.wrinkles, 0, 1);

    // Dynamic OpenXR expression wrinkles & mouth socket lighting
    if (exprState) {
      const browRaise = 0.5 * (exprVal(exprState, 'inner_brow_raiser_l') + exprVal(exprState, 'inner_brow_raiser_r'));
      const browLower = 0.5 * (exprVal(exprState, 'brow_lowerer_l') + exprVal(exprState, 'brow_lowerer_r'));
      const smile = 0.5 * (exprVal(exprState, 'lip_corner_puller_l') + exprVal(exprState, 'lip_corner_puller_r'));
      const cheekRaise = 0.5 * (exprVal(exprState, 'cheek_raiser_l') + exprVal(exprState, 'cheek_raiser_r'));
      const lidTight = 0.5 * (exprVal(exprState, 'lid_tightener_l') + exprVal(exprState, 'lid_tightener_r'));
      const noseWrinkle = 0.5 * (exprVal(exprState, 'nose_wrinkler_l') + exprVal(exprState, 'nose_wrinkler_r'));

      uniforms.uWrinkleExpr.value.set(
        THREE.MathUtils.clamp(browRaise * 1.15, 0, 1.2) * THREE.MathUtils.lerp(0.55, 1.15, creased),
        // Crow's feet come with age: young skin only folds a little
        THREE.MathUtils.clamp(Math.max(cheekRaise, smile * 0.85, lidTight * 0.72), 0, 1.2) * THREE.MathUtils.lerp(0.15, 1.5, creased),
        // and so does the fold beside the nose
        THREE.MathUtils.clamp(Math.max(smile * 1.05, cheekRaise * 0.75, noseWrinkle * 0.55), 0, 1.2) * THREE.MathUtils.lerp(0.6, 1.3, creased),
        THREE.MathUtils.clamp(Math.max(browLower * 1.25, noseWrinkle * 0.45), 0, 1.2)
      );
      uniforms.uJawOpen.value = exprVal(exprState, 'jaw_drop');
    }

    if (keyLightDir) {
      uniforms.uKeyLightDir.value.copy(keyLightDir).normalize();
    }
    if (keyLightColor) {
      _tmpCol.set(keyLightColor);
      uniforms.uKeyLightColor.value.copy(_tmpCol);
    }
  }

  /** The maps of skinComposer.js. */
  function setSkinMaps(skin, shine, grain) {
    uniforms.uGrain.value = grain;
    uniforms.uSkinMap.value = skin;
    uniforms.uShineMap.value = shine;
  }

  /** The same colours without light, drawn flat in the UV map (for the GLB). */
  function createFlatMaterial() {
    const flat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, toneMapped: false, depthTest: false });
    flat.defines = { HAIR_PAINTED: '' };
    flat.customProgramCacheKey = () => `${material.customProgramCacheKey()}-flat`;
    flat.onBeforeCompile = (shader) => {
      material.onBeforeCompile(shader);
      shader.vertexShader = shader.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
        gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);`);
      shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `
        vec3 c = clamp(diffuseColor.rgb, 0.0, 1.0);
        gl_FragColor = vec4(mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)), 1.0);`)
        .replace('#include <colorspace_fragment>', '');
    };
    return flat;
  }

  function setPhotoAlbedo(texture, strength = 1.0) {
    if (texture) {
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.needsUpdate = true;
      uniforms.uPhotoAlbedo.value = texture;
      uniforms.uPhotoAlbedoStrength.value = THREE.MathUtils.clamp(strength, 0, 1);
    } else {
      uniforms.uPhotoAlbedo.value = photoAlbedoFallback;
      uniforms.uPhotoAlbedoStrength.value = 0.0;
    }
  }

  function clearPhotoAlbedo() {
    uniforms.uPhotoAlbedo.value = photoAlbedoFallback;
    uniforms.uPhotoAlbedoStrength.value = 0.0;
  }

  function getPhotoAlbedoState() {
    const tex = uniforms.uPhotoAlbedo.value;
    return {
      active: tex !== photoAlbedoFallback && uniforms.uPhotoAlbedoStrength.value > 0,
      texture: tex !== photoAlbedoFallback ? tex : null,
      strength: uniforms.uPhotoAlbedoStrength.value,
    };
  }

  function setSkinMarks(marks) {
    const list = Array.isArray(marks) ? marks : [];
    const count = Math.min(list.length, MAX_SKIN_MARKS);
    uniforms.uSkinMarkCount.value = count;
    for (let i = 0; i < MAX_SKIN_MARKS; i++) {
      if (i < count && list[i]) {
        const m = list[i];
        const p = Array.isArray(m.pos) ? m.pos : (Array.isArray(m.position) ? m.position : [m.x ?? 0, m.y ?? 0, m.z ?? 0]);
        const rad = THREE.MathUtils.clamp(Number(m.radius ?? m.size ?? 0.0018) || 0.0018, 0.0004, 0.08);
        skinMarkPosArr[i].set(Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0, rad);
        if (Array.isArray(m.color)) {
          _tmpCol.setRGB(Number(m.color[0]) || 0, Number(m.color[1]) || 0, Number(m.color[2]) || 0);
        } else if (m.color && m.color.isColor) {
          _tmpCol.copy(m.color);
        } else {
          _tmpCol.set(m.color || '#2b1810');
        }
        const opacity = THREE.MathUtils.clamp(Number(m.opacity ?? 0.85), 0, 1);
        skinMarkColArr[i].set(_tmpCol.r, _tmpCol.g, _tmpCol.b, opacity);
      } else {
        skinMarkPosArr[i].set(0, 0, 0, 0.001);
        skinMarkColArr[i].set(0, 0, 0, 0);
      }
    }
  }

  function getSkinMarks() {
    const out = [];
    for (let i = 0; i < uniforms.uSkinMarkCount.value; i++) {
      const p = skinMarkPosArr[i];
      const c = skinMarkColArr[i];
      out.push({
        pos: [p.x, p.y, p.z],
        radius: p.w,
        color: `#${_tmpCol.setRGB(c.r, c.g, c.b).getHexString()}`,
        opacity: c.a,
      });
    }
    return out;
  }

  return {
    material,
    uniforms,
    update,
    setSkinMaps,
    createFlatMaterial,
    setSkinMarks,
    getSkinMarks,
    setPhotoAlbedo,
    clearPhotoAlbedo,
    getPhotoAlbedoState,
  };
}

/**
 * Rich matte tailored studio fabric/pedestal material for the lower bust base.
 */
export function createBustPedestalMaterial(initialColor = '#2d333e') {
  const uniforms = {
    uWeaveScale: { value: 64.0 },
  };

  const material = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(initialColor),
    roughness: 0.86,
    metalness: 0.02,
    sheen: 0.48,
    sheenRoughness: 0.72,
    sheenColor: new THREE.Color('#788296'),
    envMapIntensity: 0.72,
  });

  material.customProgramCacheKey = () => 'avatar-studio-pedestal-v1';

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        varying vec2 vPedUv;
        varying float vPedY;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vPedUv = uv;
        vPedY = transformed.y;
        `
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform float uWeaveScale;
        varying vec2 vPedUv;
        varying float vPedY;
        `
      )
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
        #include <color_fragment>
        // Subtle tailored twill weave & vertical pedestal grounding shadow
        float wx = sin(vPedUv.x * uWeaveScale * 6.28318);
        float wy = sin((vPedUv.y * uWeaveScale * 0.65 + vPedUv.x * 16.0) * 6.28318);
        float weave = (wx * wy) * 0.045;
        float baseGrad = smoothstep(0.055, 0.145, vPedY);
        diffuseColor.rgb *= mix(0.68, 1.0, baseGrad) * (1.0 + weave);
        `
      );
  };

  function update(colorHex) {
    if (!colorHex) return;
    material.color.set(colorHex);
    const hsl = { h: 0, s: 0, l: 0 };
    material.color.getHSL(hsl);
    material.sheenColor.setHSL(hsl.h, Math.min(0.32, hsl.s), Math.min(0.72, hsl.l + 0.24));
  }

  function setPhotoAlbedo(texture, strength = 1.0) {
    if (texture) {
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.needsUpdate = true;
      uniforms.uPhotoAlbedo.value = texture;
      uniforms.uPhotoAlbedoStrength.value = THREE.MathUtils.clamp(strength, 0, 1);
    } else {
      uniforms.uPhotoAlbedo.value = photoAlbedoFallback;
      uniforms.uPhotoAlbedoStrength.value = 0.0;
    }
  }

  function clearPhotoAlbedo() {
    uniforms.uPhotoAlbedo.value = photoAlbedoFallback;
    uniforms.uPhotoAlbedoStrength.value = 0.0;
  }

  function getPhotoAlbedoState() {
    const tex = uniforms.uPhotoAlbedo.value;
    return {
      active: tex !== photoAlbedoFallback && uniforms.uPhotoAlbedoStrength.value > 0,
      texture: tex !== photoAlbedoFallback ? tex : null,
      strength: uniforms.uPhotoAlbedoStrength.value,
    };
  }

  return { material, update, setPhotoAlbedo, clearPhotoAlbedo, getPhotoAlbedoState };
}
