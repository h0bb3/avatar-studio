/**
 * Photorealistic PBR skin shader & sculpted studio pedestal material.
 * Built on MeshPhysicalMaterial + onBeforeCompile (WebGL2 GLSL ES 3.00 safe).
 * Features Fitzpatrick I-VI melanin ramp, vascularity SSS, backlit translucency,
 * cotangent-free pore micro-normal, dynamic expression wrinkles, fwidth-antialiased
 * stubble, lip vermilion + gloss, brow/lash root tint, freckles, makeup, and
 * jaw-responsive mouth socket occlusion.
 */
import * as THREE from 'three';

// Perceptually calibrated Fitzpatrick I-VI skin tone stops (sRGB hex).
// Genuine melanin hue progression: cool-rose porcelain -> warm golden -> olive-tan -> rich espresso.
const SKIN_STOPS = [
  { t: 0.0, col: new THREE.Color('#f2ddd3') },
  { t: 0.2, col: new THREE.Color('#e6c0aa') },
  { t: 0.4, col: new THREE.Color('#d09f80') },
  { t: 0.6, col: new THREE.Color('#af7a57') },
  { t: 0.8, col: new THREE.Color('#7a4d34') },
  { t: 1.0, col: new THREE.Color('#45291c') },
];

const _tmpCol = new THREE.Color();

function sampleSkinTone(tone, undertone, out = new THREE.Color()) {
  const t = THREE.MathUtils.clamp(tone ?? 0.36, 0, 1);
  let i = 0;
  while (i < SKIN_STOPS.length - 2 && t > SKIN_STOPS[i + 1].t) i++;
  const a = SKIN_STOPS[i];
  const b = SKIN_STOPS[i + 1];
  const f = THREE.MathUtils.clamp((t - a.t) / (b.t - a.t), 0, 1);
  // Interpolate in linear RGB (Three.js Color internal representation)
  out.copy(a.col).lerp(b.col, f);

  // Undertone shift preserving perceptual brightness
  if (undertone === 'warm') {
    out.r *= 1.055;
    out.g *= 1.01;
    out.b *= 0.89;
  } else if (undertone === 'cool') {
    out.r *= 1.01;
    out.g *= 0.965;
    out.b *= 1.07;
  } else if (undertone === 'olive') {
    out.r *= 0.96;
    out.g *= 1.035;
    out.b *= 0.885;
  }
  out.r = THREE.MathUtils.clamp(out.r, 0.01, 1.0);
  out.g = THREE.MathUtils.clamp(out.g, 0.01, 1.0);
  out.b = THREE.MathUtils.clamp(out.b, 0.01, 1.0);
  return out;
}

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

function resolveBirthmarkType(val) {
  if (typeof val === 'number' && Number.isFinite(val)) {
    return THREE.MathUtils.clamp(Math.round(val), 0, 4);
  }
  return BIRTHMARK_TYPES[val] ?? 0;
}

export function createSkinMaterial(textures = {}, opts = {}) {
  const skinMasksTex = configureDataTexture(textures.skinMasks || textures.skin_masks) || makeFallbackTex(0, 0, 72, 255);
  const wrinkleMasksTex = configureDataTexture(textures.wrinkleMasks || textures.wrinkle_masks) || makeFallbackTex(0, 0, 0, 0);
  const beardMasksTex = configureDataTexture(textures.beardMasks || textures.beard_masks) || makeFallbackTex(0, 0, 0, 0);
  const poreNormalTex = configureDataTexture(textures.poreNormal || textures.pore_normal, true) || makeFallbackTex(128, 128, 255, 128);
  const suppliedHairlineMask = textures.hairlineMask || textures.hairline_mask;
  const hairlineMaskTex = configureDataTexture(suppliedHairlineMask) || makeFallbackTex(0, 0, 0, 0);
  const photoAlbedoFallback = makeFallbackTex(0, 0, 0, 0, THREE.SRGBColorSpace);

  const skinMarkPosArr = Array.from({ length: MAX_SKIN_MARKS }, () => new THREE.Vector4(0, 0, 0, 0.001));
  const skinMarkColArr = Array.from({ length: MAX_SKIN_MARKS }, () => new THREE.Vector4(0, 0, 0, 0));

  const uniforms = {
    uSkinMasks: { value: skinMasksTex },
    uWrinkleMasks: { value: wrinkleMasksTex },
    uBeardMasks: { value: beardMasksTex },
    uPoreNormal: { value: poreNormalTex },
    uHairlineMask: { value: hairlineMaskTex },
    uPhotoAlbedo: { value: photoAlbedoFallback },
    uPhotoAlbedoStrength: { value: 0.0 },
    uSkinBaseColor: { value: sampleSkinTone(0.36, 'neutral') },
    uSkinTone: { value: 0.36 },
    uSkinVariation: { value: 0.45 },
    uSkinRedness: { value: 0.22 },
    uUnderEyeShadow: { value: 0.20 },
    uMoles: { value: 0.22 },
    uBlemishes: { value: 0.12 },
    uAgeSpots: { value: 0.0 },
    uSkinSeed: { value: 1.0 },
    uBirthmarkType: { value: 0 },
    uBirthmarkStrength: { value: 0.0 },
    uSkinMarkPos: { value: skinMarkPosArr },
    uSkinMarkCol: { value: skinMarkColArr },
    uSkinMarkCount: { value: 0 },
    uFreckles: { value: 0.14 },
    uSSS: { value: 0.62 },
    uRoughnessOffset: { value: 0.0 },
    uPoreStrength: { value: opts.poreStrength ?? 0.65 },
    uPoreTile: { value: opts.poreTile ?? 26.0 },
    uLipColor: { value: new THREE.Color('#b56468') },
    uLipOpacity: { value: 0.42 },
    uLipGloss: { value: 0.40 },
    uBrowTint: { value: 0.52 },
    uBrowLine: { value: Array.from({ length: 8 }, () => new THREE.Vector2()) },
    uBrowFill: { value: 0 },
    uBrowHalf: { value: 0.003 },
    uBrowShape: { value: new THREE.Vector3() },
    uBrowColor: { value: new THREE.Color('#34251d') },
    uHairlineTint: { value: 0.0 },
    uDebugScalpMagenta: { value: 0.0 },
    uHairColor: { value: new THREE.Color('#2d221a') },
    uHairGray: { value: 0.0 },
    uBuzzStrength: { value: 0.0 },
    uStubble: { value: 0.0 },
    uStubbleColor: { value: new THREE.Color('#2d221a') },
    uBeardMaskWeights: { value: new THREE.Vector4(1.0, 0.0, 0.0, 0.0) }, // x=full, y=mustache, z=goatee, w=sideburns
    uBlush: { value: 0.22 },
    uBlushColor: { value: new THREE.Color('#c86869') },
    uEyeshadow: { value: 0.0 },
    uEyeshadowColor: { value: new THREE.Color('#6b5059') },
    uEyeliner: { value: 0.0 },
    uWrinkleBase: { value: 0.28 },
    // Live expression weights driving wrinkles & mouth socket shadow
    uWrinkleExpr: { value: new THREE.Vector4(0, 0, 0, 0) }, // x=forehead, y=crows, z=nasolabial, w=glabella
    uJawOpen: { value: 0.0 },
    uKeyLightDir: { value: new THREE.Vector3(0.45, 0.35, 0.82).normalize() },
    uKeyLightColor: { value: new THREE.Color('#fff4e6') },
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

  material.customProgramCacheKey = () => 'avatar-studio-skin-v12';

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
        vMouthSock = mouthSock;
        `
      );

    // --- Fragment Shader declarations & helpers ---
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform sampler2D uSkinMasks;
        uniform sampler2D uWrinkleMasks;
        uniform sampler2D uBeardMasks;
        uniform sampler2D uPoreNormal;
        uniform sampler2D uHairlineMask;
        uniform sampler2D uPhotoAlbedo;
        uniform float uPhotoAlbedoStrength;
        uniform vec3 uSkinBaseColor;
        uniform float uSkinTone;
        uniform float uSkinVariation;
        uniform float uSkinRedness;
        uniform float uUnderEyeShadow;
        uniform float uMoles;
        uniform float uBlemishes;
        uniform float uAgeSpots;
        uniform float uSkinSeed;
        uniform int uBirthmarkType;
        uniform float uBirthmarkStrength;
        uniform vec4 uSkinMarkPos[8];
        uniform vec4 uSkinMarkCol[8];
        uniform int uSkinMarkCount;
        uniform float uFreckles;
        uniform float uSSS;
        uniform float uRoughnessOffset;
        uniform float uPoreStrength;
        uniform float uPoreTile;
        uniform vec3 uLipColor;
        uniform float uLipOpacity;
        uniform float uLipGloss;
        uniform float uBrowTint;
        uniform vec2 uBrowLine[8];
        uniform float uBrowFill;
        uniform float uBrowHalf;
        uniform vec3 uBrowShape;
        uniform vec3 uBrowColor;
        uniform float uHairlineTint;
        uniform float uDebugScalpMagenta;
        uniform vec3 uHairColor;
        uniform float uHairGray;
        uniform float uBuzzStrength;
        uniform float uStubble;
        uniform vec3 uStubbleColor;
        uniform vec4 uBeardMaskWeights;
        uniform float uBlush;
        uniform vec3 uBlushColor;
        uniform float uEyeshadow;
        uniform vec3 uEyeshadowColor;
        uniform float uEyeliner;
        uniform float uWrinkleBase;
        uniform vec4 uWrinkleExpr;
        uniform float uJawOpen;
        uniform vec3 uKeyLightDir;
        uniform vec3 uKeyLightColor;

        varying vec2 vSkinUv;
        varying vec3 vSkinRestPos;
        varying float vMouthSock;

        // Height of the brow hair against the head model, in metres
        float browLift(float u) {
          return 0.001 * (u < 0.5 ? mix(uBrowShape.x, uBrowShape.y, u * 2.0) : mix(uBrowShape.y, uBrowShape.z, u * 2.0 - 1.0));
        }

        // Compact deterministic 2D hash / value noise for freckles, mottled skin tone, stubble
        float hash21(vec2 p) {
          p = fract(p * vec2(123.34, 456.21));
          p += dot(p, p + 45.32);
          return fract(p.x * p.y);
        }

        float valueNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
            mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }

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

        // Cotangent-free tangent frame for seamless tileable normal maps (no tangent attr needed)
        mat3 buildCotangentFrame(vec3 N, vec3 p, vec2 uv) {
          vec3 dp1 = dFdx(p);
          vec3 dp2 = dFdy(p);
          vec2 duv1 = dFdx(uv);
          vec2 duv2 = dFdy(uv);
          vec3 dp2perp = cross(dp2, N);
          vec3 dp1perp = cross(N, dp1);
          vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
          vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
          float maxLen = max(dot(T, T), dot(B, B));
          // Pixel steps are around 1e-4 m here, so these squares are near 1e-12.
          float invmax = maxLen > 1e-24 ? inversesqrt(maxLen) : 0.0;
          return mat3(T * invmax, B * invmax, N);
        }

        // Height-gradient normal perturbation for dynamic wrinkle creases
        vec3 perturbByHeight(vec3 N, vec3 surfPos, float dHdx, float dHdy, float strength) {
          vec3 sigmaX = dFdx(surfPos);
          vec3 sigmaY = dFdy(surfPos);
          vec3 r1 = cross(sigmaY, N);
          vec3 r2 = cross(N, sigmaX);
          float det = dot(sigmaX, r1);
          if (abs(det) < 1e-10) return N;
          vec3 surfGrad = sign(det) * (dHdx * r1 + dHdy * r2);
          return normalize(abs(det) * N - strength * surfGrad);
        }

        // Smooth analytical facial wrinkle field (zero mesh-triangle faceting!)
        vec4 evalSmoothWrinkles(vec3 p, vec2 uv) {
          float ax = abs(p.x);
          float warp = (fbm2(uv * 16.0) - 0.5) * 0.0020;
          float front = smoothstep(0.072, 0.106, p.z);

          // x: forehead horizontal expression lines (soft undulating bands)
          float fhEnv = smoothstep(0.330, 0.342, p.y) * smoothstep(0.376, 0.358, p.y)
            * smoothstep(0.056, 0.026, ax) * front;
          float fhCurve = (p.y - 0.336 - 0.0018 * cos(ax * 68.0) + warp) * 320.0;
          float fh = fhEnv * pow(0.5 + 0.5 * cos(fhCurve), 2.2);

          // y: subtle radiating crow's feet outside outer eye corners
          float ox = ax - 0.046;
          float oy = p.y - 0.301 + warp * 0.6;
          float rCrow = length(vec2(ox, oy));
          float ang = atan(oy, max(ox, 0.0005));
          float cEnv = smoothstep(0.002, 0.009, ox) * smoothstep(0.026, 0.011, rCrow)
            * smoothstep(0.85, 0.35, abs(ang)) * smoothstep(0.062, 0.098, p.z);
          float crow = cEnv * pow(0.5 + 0.5 * cos(ang * 10.0), 1.8);

          // z: soft nasolabial folds sweeping smoothly from nose alae past mouth corners
          float nlX = 0.0175 + 0.0185 * smoothstep(0.268, 0.228, p.y) + 0.004 * smoothstep(0.228, 0.198, p.y);
          float nlEnv = smoothstep(0.272, 0.260, p.y) * smoothstep(0.204, 0.224, p.y) * smoothstep(0.088, 0.116, p.z);
          float nl = nlEnv * exp(-pow((ax - nlX + warp * 0.45) / 0.0052, 2.0));

          // w: glabella soft twin vertical frown creases between brows
          float glEnv = smoothstep(0.310, 0.318, p.y) * smoothstep(0.336, 0.326, p.y) * smoothstep(0.016, 0.008, ax) * front;
          float gl = glEnv * exp(-pow((ax - 0.0058 + warp * 0.3) / 0.0030, 2.0));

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

        // Smooth scalp under-tint factor with pulled-in hairline edge fade and
        // behind-the-ear profile softening (preserves full crown coverage on shortTextured).
        float evalScalpUnder(vec4 hMaskIn, vec3 restPos, float mouthMask, float tint) {
          float rootMask = max(hMaskIn.r, hMaskIn.g * 0.92) * (1.0 - mouthMask);
          float edgeNoise = (follicle3D(restPos, 520.0, 0.32, 0.24) - 0.5) * 0.28;
          float noisyRoot = rootMask + edgeNoise * (1.0 - smoothstep(0.65, 0.92, rootMask));
          float edgeMask = smoothstep(0.18, 0.74, noisyRoot);
          float earRearY = 1.0 - smoothstep(0.268, 0.312, restPos.y);
          float earRearZ = 1.0 - smoothstep(-0.045, 0.010, restPos.z);
          float earRearX = smoothstep(0.048, 0.068, abs(restPos.x));
          float earRearFade = 1.0 - 0.78 * earRearY * earRearZ * earRearX;
          return edgeMask * earRearFade * clamp(tint, 0.0, 1.0);
        }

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
      // --- Albedo composition: melanin, vascularity, variation, freckles, lips, brows, hairline/buzz, makeup, stubble, AO ---
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
        #include <color_fragment>

        vec4 sMask = texture2D(uSkinMasks, vSkinUv);
        vec4 wMask = texture2D(uWrinkleMasks, vSkinUv);
        vec4 bMask = texture2D(uBeardMasks, vSkinUv);
        vec4 hMask = texture2D(uHairlineMask, vSkinUv);
        vec4 poreTex = texture2D(uPoreNormal, vSkinUv * uPoreTile);

        float mouthSockMask = smoothstep(0.12, 0.78, vMouthSock);
        float lipMask = sMask.r * (1.0 - mouthSockMask * 0.85);
        float browLashMask = sMask.g * (1.0 - mouthSockMask);
        float vascMask = sMask.b;
        float bakedAO = mix(0.28, 1.0, sMask.a);

        // Gate vascularity & SSS warmth strictly above neck/collarbone to prevent rusty red neck blotch
        float headVascGate = smoothstep(0.198, 0.228, vSkinRestPos.y);

        // 1. Base calibrated skin tone
        vec3 baseCol = uSkinBaseColor;

        // 2. Organic multi-scale facial color zoning + melanin/hemoglobin mottling
        //    (golden forehead, warm cheeks/nose bridge, slightly cooler/olive lower jaw & eye hollows)
        vec2 seedOff = vec2(uSkinSeed * 1.73, uSkinSeed * 2.91);
        float foreheadZone = smoothstep(0.315, 0.355, vSkinRestPos.y) * smoothstep(0.03, 0.10, vSkinRestPos.z);
        float jawZone = smoothstep(0.245, 0.195, vSkinRestPos.y) * smoothstep(0.01, 0.08, vSkinRestPos.z);
        float templeZone = smoothstep(0.042, 0.068, abs(vSkinRestPos.x)) * smoothstep(0.295, 0.335, vSkinRestPos.y) * smoothstep(0.01, 0.08, vSkinRestPos.z);
        baseCol *= mix(vec3(1.0), vec3(1.042, 1.016, 0.935), foreheadZone * uSkinVariation * 0.62);
        baseCol *= mix(vec3(1.0), vec3(0.948, 0.986, 1.032), jawZone * uSkinVariation * 0.52);
        baseCol *= mix(vec3(1.0), vec3(0.96, 0.94, 0.93), templeZone * uSkinVariation * 0.32);

        // Multi-scale mottled melanin & hemoglobin variation (macro + mid patches + micro-capillary)
        float macroMottle = fbm2(vSkinUv * 7.5 + seedOff * 0.37) - 0.5;
        float mottle = fbm2(vSkinUv * 15.0 + seedOff) - 0.5;
        float microMottle = fbm2(vSkinUv * 42.0 + seedOff * 1.9 + 4.3) - 0.5;
        float capNoise = fbm2(vSkinUv * 96.0 + seedOff * 2.7 + 9.1) - 0.5;
        float varAmp = 0.25 + 0.95 * uSkinVariation;
        baseCol *= 1.0 + (macroMottle * 0.13 + mottle * 0.16 + microMottle * 0.13 + capNoise * 0.09) * varAmp;
        // Separate warm hemoglobin vs melanin shift across mid-scale mottling
        vec3 mottleHue = mix(vec3(1.045, 0.97, 0.94), vec3(0.955, 1.015, 1.025), smoothstep(-0.28, 0.28, mottle));
        baseCol *= mix(vec3(1.0), mottleHue, uSkinVariation * 0.58);
        // Very subtle micro-capillary pinkness on face
        float faceFrontGate = smoothstep(0.055, 0.105, vSkinRestPos.z) * headVascGate * (1.0 - lipMask) * (1.0 - mouthSockMask);
        baseCol = mix(baseCol, baseCol * vec3(1.08, 0.92, 0.90), clamp(capNoise * 1.8, 0.0, 1.0) * faceFrontGate * uSkinRedness * 0.28);

        // Subtle rosy subcutaneous vascularity on nose tip, ears, cheeks (gated above neck)
        vec3 vascTint = mix(vec3(0.86, 0.28, 0.24), vec3(0.55, 0.18, 0.14), uSkinTone);
        float vascAmt = clamp((vascMask - 0.24) * (0.28 + 0.30 * uSSS), 0.0, 0.38) * (1.0 - lipMask * 0.7) * headVascGate;
        baseCol = mix(baseCol, baseCol * mix(vec3(1.0), vec3(1.22, 0.80, 0.74), 0.85) + vascTint * 0.045, vascAmt);

        // 2b. Erythema / skinRedness (cheek apples, nose wings/tip, ear rims)
        if (uSkinRedness > 0.005) {
          float earZone = smoothstep(0.068, 0.088, abs(vSkinRestPos.x)) * smoothstep(0.245, 0.268, vSkinRestPos.y) * smoothstep(0.308, 0.288, vSkinRestPos.y);
          float noseWingL = length((vSkinRestPos.xy - vec2( 0.014, 0.263)) / vec2(0.013, 0.012));
          float noseWingR = length((vSkinRestPos.xy - vec2(-0.014, 0.263)) / vec2(0.013, 0.012));
          float noseRed = exp(-min(noseWingL, noseWingR) * min(noseWingL, noseWingR) * 1.35) * smoothstep(0.110, 0.132, vSkinRestPos.z);
          float ckRedL = length((vSkinRestPos.xy - vec2( 0.039, 0.273)) / vec2(0.028, 0.022));
          float ckRedR = length((vSkinRestPos.xy - vec2(-0.039, 0.273)) / vec2(0.028, 0.022));
          float ckRed = exp(-min(ckRedL, ckRedR) * min(ckRedL, ckRedR) * 1.3) * smoothstep(0.072, 0.106, vSkinRestPos.z);
          float redNoise = 0.72 + 0.56 * fbm2(vSkinUv * 28.0 + seedOff * 1.3);
          float redAmt = clamp((ckRed * 0.68 + noseRed * 0.78 + earZone * 0.52) * redNoise * uSkinRedness, 0.0, 0.72)
            * headVascGate * (1.0 - lipMask) * (1.0 - mouthSockMask);
          vec3 erythemaCol = mix(vec3(0.76, 0.24, 0.20), vec3(0.36, 0.11, 0.08), uSkinTone);
          baseCol = mix(baseCol, mix(baseCol * vec3(1.14, 0.78, 0.75), erythemaCol, 0.42), redAmt * 0.46);
        }

        // 2c. Infraorbital thin-skin under-eye shadow (subtle cool/violet translucency beneath lower lids)
        if (uUnderEyeShadow > 0.005) {
          float ueDx = abs(vSkinRestPos.x) - 0.03085;
          float ueDy = vSkinRestPos.y - 0.2925;
          float ueMask = exp(-pow(ueDx / 0.0155, 2.0) - pow(ueDy / 0.0068, 2.0))
            * smoothstep(0.2985, 0.2940, vSkinRestPos.y)
            * smoothstep(0.086, 0.108, vSkinRestPos.z)
            * (1.0 - mouthSockMask);
          vec3 ueTint = mix(vec3(0.42, 0.34, 0.42), vec3(0.14, 0.10, 0.13), uSkinTone);
          baseCol = mix(baseCol, baseCol * vec3(0.84, 0.79, 0.88) * 0.90 + ueTint * 0.08, ueMask * uUnderEyeShadow * 0.52);
        }

        // 3. Freckles anchored across nose bridge & upper cheeks (seed-shifted)
        if (uFreckles > 0.005) {
          float fRegion = smoothstep(0.255, 0.278, vSkinRestPos.y) * smoothstep(0.312, 0.285, vSkinRestPos.y)
            * smoothstep(0.075, 0.025, abs(vSkinRestPos.x)) * smoothstep(0.078, 0.118, vSkinRestPos.z)
            * (1.0 - lipMask) * (1.0 - mouthSockMask);
          float fn1 = smoothstep(0.68, 0.86, valueNoise(vSkinUv * 115.0 + seedOff * 3.1));
          float fn2 = smoothstep(0.72, 0.90, valueNoise(vSkinUv * 210.0 + seedOff * 5.7 + 11.7));
          float freckleMask = clamp((fn1 * 0.75 + fn2 * 0.65) * fRegion * uFreckles, 0.0, 0.85);
          vec3 freckleCol = mix(vec3(0.29, 0.13, 0.06), vec3(0.08, 0.03, 0.015), uSkinTone);
          baseCol = mix(baseCol, freckleCol, freckleMask * 0.62);
        }

        // 3b. Subtle asymmetric micro-blemishes / tiny capillary specks
        if (uBlemishes > 0.005) {
          float bRegion = smoothstep(0.205, 0.232, vSkinRestPos.y) * smoothstep(0.352, 0.328, vSkinRestPos.y)
            * smoothstep(0.068, 0.030, abs(vSkinRestPos.x)) * smoothstep(0.075, 0.110, vSkinRestPos.z)
            * (1.0 - lipMask) * (1.0 - mouthSockMask);
          float bn1 = smoothstep(0.84, 0.95, valueNoise(vSkinUv * 68.0 + seedOff * 4.7 + 23.1));
          float bn2 = smoothstep(0.86, 0.96, valueNoise(vSkinUv * 140.0 + seedOff * 6.3 + 5.9));
          float bSpot = clamp((bn1 * 0.75 + bn2 * 0.55) * bRegion * uBlemishes, 0.0, 0.78);
          vec3 blemCol = mix(vec3(0.62, 0.26, 0.22), vec3(0.24, 0.10, 0.07), uSkinTone);
          baseCol = mix(baseCol, blemCol, bSpot * 0.42);
        }

        // 3c. Asymmetric solar lentigines (age / sun spots on forehead, temples, cheeks)
        if (uAgeSpots > 0.005) {
          float aRegion = (smoothstep(0.312, 0.335, vSkinRestPos.y) * smoothstep(0.370, 0.348, vSkinRestPos.y)
            + smoothstep(0.245, 0.268, vSkinRestPos.y) * smoothstep(0.305, 0.285, vSkinRestPos.y) * smoothstep(0.025, 0.052, abs(vSkinRestPos.x)))
            * smoothstep(0.045, 0.095, vSkinRestPos.z) * (1.0 - lipMask) * (1.0 - mouthSockMask);
          float aPatch = fbm2(vSkinUv * 26.0 + seedOff * 2.1 + 17.4);
          float aFine = valueNoise(vSkinUv * 58.0 + seedOff * 3.9 + 41.2);
          float aMask = clamp(smoothstep(0.66, 0.84, aPatch * 0.6 + aFine * 0.55) * clamp(aRegion, 0.0, 1.0) * uAgeSpots, 0.0, 0.82);
          vec3 ageCol = mix(vec3(0.34, 0.20, 0.11), vec3(0.10, 0.055, 0.03), uSkinTone);
          baseCol = mix(baseCol, ageCol, aMask * 0.56);
        }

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
        // 6a. Short hairs and their shadow between the strands of a full brow
        if (uBrowFill > 0.01 && browLashMask + browZone > 0.0 && vSkinRestPos.z > 0.05) {
          vec2 bp = vec2(abs(vSkinRestPos.x), vSkinRestPos.y);
          float best = 1.0;
          float across = 0.0;
          float along = 0.0;
          for (int i = 0; i < 7; i++) {
            vec2 from = uBrowLine[i] + vec2(0.0, browLift(float(i) / 7.0));
            vec2 seg = uBrowLine[i + 1] + vec2(0.0, browLift(float(i + 1) / 7.0)) - from;
            float t = clamp(dot(bp - from, seg) / max(dot(seg, seg), 1e-9), 0.0, 1.0);
            vec2 off = bp - from - seg * t;
            float d = length(off);
            if (d < best) { best = d; across = off.y; along = (float(i) + t) / 7.0; }
          }
          float halfBand = uBrowHalf * max(0.24, smoothstep(0.0, 0.16, along) * (1.0 - smoothstep(0.46, 1.0, along) * 0.72));
          vec2 grain = vec2((bp.x - across * 0.9) * 2600.0, (bp.y + bp.x * 0.45) * 420.0);
          float hairs = valueNoise(grain) * 0.6 + valueNoise(grain * 2.1 + 7.0) * 0.4;
          float band = 1.0 - smoothstep(0.55, 1.18, best / halfBand + (hairs - 0.5) * 0.7);
          band *= smoothstep(-0.02, 0.10, along + hairs * 0.05) * (1.0 - smoothstep(0.93, 1.0, along));
          baseCol = mix(baseCol, uBrowColor * mix(0.42, 0.95, hairs), band * uBrowFill);
        }
        // Subtle baseline darkening along eyelids even with eyeliner = 0
        baseCol = mix(baseCol, uBrowColor * 0.42, lashMask * 0.36);

        // 6b. Smooth UV scalp root shadow (hairline_mask.r) & pure-shader Buzz Cut (hairline_mask.g)
        float hairLum = dot(uHairColor, vec3(0.2126, 0.7152, 0.0722));
        vec3 grayHairCol = vec3(mix(0.42, 0.78, hairLum));
        vec3 effHairCol = mix(uHairColor, grayHairCol, clamp(uHairGray, 0.0, 1.0));

        float scalpUnder = evalScalpUnder(hMask, vSkinRestPos, mouthSockMask, uHairlineTint);
        if (scalpUnder > 0.005) {
          float uNoise = 0.84 + 0.28 * follicle3D(vSkinRestPos, 560.0, 0.34, 0.16);
          float earRearColW = (1.0 - smoothstep(0.268, 0.312, vSkinRestPos.y))
            * (1.0 - smoothstep(-0.045, 0.010, vSkinRestPos.z))
            * smoothstep(0.048, 0.068, abs(vSkinRestPos.x));
          vec3 rootCol = effHairCol * mix(0.26, 0.44, earRearColW) * uNoise;
          if (uDebugScalpMagenta > 0.5) {
            rootCol = vec3(1.0, 0.0, 1.0);
          }
          baseCol = mix(baseCol, rootCol, scalpUnder);
        }

        float buzzMask = hMask.g * (1.0 - mouthSockMask);
        if (uBuzzStrength > 0.005) {
          // Rotated dual-octave 3D rest-space follicles (breaks square grid lattice on 3/4 view!)
          float f1 = follicle3D(vSkinRestPos, 540.0, 0.34, 0.14);
          float f2 = follicle3D(FOLLICLE_ROT * vSkinRestPos + vec3(0.011, 0.023, 0.037), 820.0, 0.30, 0.22);
          if (buzzMask > 0.005) {
            float scalpVar = 0.90 + 0.20 * fbm2(vSkinUv * 18.0);
            float buzzDensity = smoothstep(0.04, 0.92, buzzMask) * clamp(uBuzzStrength, 0.0, 1.0);
            float follicles = clamp(f1 * 0.65 + f2 * 0.60, 0.0, 1.0);
            vec3 scalpUnder = mix(baseCol * 0.62, effHairCol * 0.38, 0.58);
            vec3 hairTip = effHairCol * mix(0.62, 1.05, follicles) * scalpVar;
            vec3 buzzCol = mix(scalpUnder, hairTip, clamp(0.34 + follicles * 0.66, 0.0, 1.0));
            baseCol = mix(baseCol, buzzCol, buzzDensity * 0.92);
          }
        }

        // 7. Targeted 3D rest-space beard follicle bed & clearly visible stubble (opaque bMask.rgb!)
        float rawBeardMask = clamp(dot(bMask.rgb, uBeardMaskWeights.xyz), 0.0, 1.0);
        float stubbleMask = rawBeardMask * (1.0 - lipMask) * (1.0 - mouthSockMask);
        if (uStubble > 0.005) {
          float d1 = follicle3D(vSkinRestPos, 880.0, 0.31, 0.16);
          float d2 = follicle3D(FOLLICLE_ROT * vSkinRestPos + vec3(0.017, 0.009, 0.029), 1300.0, 0.28, 0.22);
          float dots = clamp(d1 * 0.65 + d2 * 0.60, 0.0, 1.0);
          if (stubbleMask > 0.01) {
            float isHeavyBeard = smoothstep(0.62, 0.72, uStubble);
            float beardToneDrop = mix(0.76, 0.88, uSkinTone);
            vec3 shadowTint = mix(uStubbleColor * vec3(0.84, 0.90, 1.02), uStubbleColor, 0.62);
            float bedMix = clamp(stubbleMask * uStubble * mix(0.72, 0.80, isHeavyBeard), 0.0, mix(0.82, 0.88, isHeavyBeard));
            baseCol = mix(baseCol, mix(baseCol * beardToneDrop, shadowTint, 0.48), bedMix);
            baseCol = mix(baseCol, uStubbleColor * 0.48, dots * stubbleMask * uStubble * mix(0.68, 0.76, isHeavyBeard));
          }
        }

        // 8. Lip vermilion (natural melanin-harmonized undertone + user lip tint)
        if (lipMask > 0.005) {
          // Natural lip color harmonizes smoothly across Fitzpatrick I-VI
          vec3 natLip = baseCol * vec3(1.06, 0.66, 0.64) + vec3(0.08, 0.012, 0.018) * (1.0 - uSkinTone * 0.65);
          // Subtle inner lip redness + lower lip fullness warmth
          float lowerCenter = smoothstep(0.025, 0.0, abs(vSkinRestPos.x)) * smoothstep(0.236, 0.222, vSkinRestPos.y);
          vec3 tintedLip = mix(natLip, uLipColor, uLipOpacity);
          tintedLip = mix(tintedLip, tintedLip * vec3(1.12, 0.92, 0.92), lowerCenter * 0.22);
          // Subtle fine lip vertical line darkening
          float lipLines = sin(vSkinRestPos.x * 980.0 + mottle * 6.0) * 0.5 + 0.5;
          tintedLip *= 1.0 - 0.07 * lipLines * lipMask;
          baseCol = mix(baseCol, tintedLip, lipMask);
        }

        // 9. Smooth analytical expression wrinkle weights & soft crease AO (zero lines at young settings)
        vec4 wSmooth = evalSmoothWrinkles(vSkinRestPos, vSkinUv);
        float wRest = smoothstep(0.18, 0.62, uWrinkleBase);
        vec4 wWeights = vec4(
          max(wRest * 0.26, uWrinkleExpr.x * 0.34),
          max(wRest * 0.18, uWrinkleExpr.y * 0.16),
          max(wRest * 0.36, uWrinkleExpr.z * 0.34),
          max(wRest * 0.20, uWrinkleExpr.w * 0.18)
        );
        float wrinkleDepth = dot(wSmooth, wWeights);
        baseCol *= 1.0 - clamp(wrinkleDepth * 0.09, 0.0, 0.13);

        // 10. Baked AO + whole nostril interior cavity darkness (opaque hairline_mask.b!)
        float nostrilDark = smoothstep(0.06, 0.55, hMask.b);

        // 10a. Optional delighted photo-projected UV albedo overlay (SRGBColorSpace decoded by WebGL2)
        if (uPhotoAlbedoStrength > 0.001) {
          vec4 photoCol = texture2D(uPhotoAlbedo, vSkinUv);
          float photoMask = (1.0 - mouthSockMask) * (1.0 - scalpUnder) * (1.0 - nostrilDark);
          float photoBlend = clamp(photoCol.a * uPhotoAlbedoStrength * photoMask, 0.0, 1.0);
          baseCol = mix(baseCol, photoCol.rgb, photoBlend);
        }

        baseCol *= mix(1.0, bakedAO, 0.78);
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
      // --- Roughness map: T-zone sheen, cheeks matte, wet glossy lips, matte buzz hair, micro pore roughness ---
      .replace(
        '#include <roughnessmap_fragment>',
        /* glsl */ `
        float roughnessFactor = roughness + uRoughnessOffset;
        vec4 sMaskR = texture2D(uSkinMasks, vSkinUv);
        vec4 hMaskR = texture2D(uHairlineMask, vSkinUv);
        vec4 poreR = texture2D(uPoreNormal, vSkinUv * uPoreTile);
        float mouthR = smoothstep(0.12, 0.78, vMouthSock);
        float lipR = sMaskR.r * (1.0 - mouthR * 0.85);

        // Subtle oilier sheen on nose tip/bridge & forehead T-zone (baseline 0.63 -> T-zone 0.51)
        float tZone = smoothstep(0.028, 0.0, abs(vSkinRestPos.x))
          * smoothstep(0.255, 0.278, vSkinRestPos.y)
          * smoothstep(0.365, 0.335, vSkinRestPos.y)
          * smoothstep(0.095, 0.135, vSkinRestPos.z);
        roughnessFactor -= tZone * 0.12;
        // Skin is a patchwork of drier and oilier areas
        roughnessFactor += (fbm2(vSkinUv * 34.0 + 3.7) - 0.45) * 0.22;

        // Micro roughness variation from pore_normal alpha channel
        roughnessFactor += (poreR.a - 0.50) * 0.24 * uPoreStrength;

        // Matte velvet hair roughness on Buzz Cut & root-shadowed scalp zone (zero glossy skin shine under hair)
        float scalpUnderR = evalScalpUnder(hMaskR, vSkinRestPos, mouthR, uHairlineTint);
        roughnessFactor = mix(roughnessFactor, 0.92, scalpUnderR);
        float buzzR = smoothstep(0.04, 0.88, hMaskR.g * (1.0 - mouthR)) * clamp(uBuzzStrength, 0.0, 1.0);
        roughnessFactor = mix(roughnessFactor, 0.82, buzzR);

        // Matte dark interior nostril cavity (zero shiny nostril skin!)
        float nostrilR = smoothstep(0.06, 0.55, hMaskR.b);
        roughnessFactor = mix(roughnessFactor, 0.98, nostrilR);

        // Smooth wet lower/upper lips driven by uLipGloss
        float targetLipRough = mix(0.46, 0.12, uLipGloss);
        roughnessFactor = mix(roughnessFactor, targetLipRough, lipR);

        // Moist inner mouth cavity
        roughnessFactor = mix(roughnessFactor, 0.24, smoothstep(0.15, 0.8, vMouthSock));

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
          float scalpUnderCc = evalScalpUnder(hMaskCc, vSkinRestPos, mouthCc, uHairlineTint);
          float lipGlossMask = texture2D(uSkinMasks, vSkinUv).r * (1.0 - mouthCc);
          float buzzCc = smoothstep(0.08, 0.85, hMaskCc.g * (1.0 - mouthCc)) * clamp(uBuzzStrength, 0.0, 1.0);
          float skinCc = mix(0.012, 0.006, uSkinTone) * (1.0 - buzzCc * 0.90) * (1.0 - nostrilCc) * (1.0 - scalpUnderCc);
          material.clearcoat = mix(skinCc, mix(0.12, 0.85, uLipGloss), lipGlossMask);
          float targetCcRough = mix(0.58, mix(0.38, 0.09, uLipGloss), lipGlossMask);
          material.clearcoatRoughness = clamp(targetCcRough + geometryRoughness, 0.0525, 1.0);
        #endif
        #ifdef USE_SHEEN
          {
            float mouthSh = smoothstep(0.12, 0.78, vMouthSock);
            vec4 hMaskSh = texture2D(uHairlineMask, vSkinUv);
            float scalpUnderSh = evalScalpUnder(hMaskSh, vSkinRestPos, mouthSh, uHairlineTint);
            material.sheenColor *= (1.0 - scalpUnderSh);
          }
        #endif
        `
      )
      // --- Cotangent-free pore normal + smooth analytical wrinkle gradient normal perturbation ---
      .replace(
        '#include <normal_fragment_maps>',
        /* glsl */ `
        #include <normal_fragment_maps>
        {
          vec4 sMaskN = texture2D(uSkinMasks, vSkinUv);
          vec4 hMaskN = texture2D(uHairlineMask, vSkinUv);
          float mouthM = smoothstep(0.12, 0.78, vMouthSock);
          float buzzN = smoothstep(0.05, 0.85, hMaskN.g * (1.0 - mouthM)) * clamp(uBuzzStrength, 0.0, 1.0);
          // Softer pores on lips, eyelids & buzz-cut scalp, crisp subtle relief on nose/cheeks/forehead
          float poreMask = (1.0 - sMaskN.r * 0.72) * (1.0 - mouthM * 0.90) * (1.0 - buzzN * 0.65) * (0.65 + 0.35 * sMaskN.a);
          vec3 mapN = texture2D(uPoreNormal, vSkinUv * uPoreTile).xyz * 2.0 - 1.0;
          mapN.xy *= uPoreStrength * 0.30 * poreMask;
          mapN = normalize(mapN);
          mat3 TBN = buildCotangentFrame(normal, -vViewPosition, vSkinUv * uPoreTile);
          // Coarser grain, turned so the two layers never line up. It is what
          // still shows of skin at portrait distance.
          vec2 grainUv = mat2(0.82, 0.57, -0.57, 0.82) * vSkinUv * uPoreTile * 0.38;
          vec3 grainN = texture2D(uPoreNormal, grainUv).xyz * 2.0 - 1.0;
          grainN.xy *= uPoreStrength * 0.15 * poreMask * smoothstep(0.17, 0.22, vSkinRestPos.y);
          mat3 grainTBN = buildCotangentFrame(normal, -vViewPosition, grainUv);
          normal = normalize(TBN * mapN + grainTBN * normalize(grainN) - normal);

          // Smooth analytical wrinkle height derivative (zero lines at young settings!)
          vec4 wSmoothN = evalSmoothWrinkles(vSkinRestPos, vSkinUv);
          float wRestN = smoothstep(0.18, 0.62, uWrinkleBase);
          vec4 wWeightsN = vec4(
            max(wRestN * 0.42, uWrinkleExpr.x * 0.40),
            max(wRestN * 0.34, uWrinkleExpr.y * 0.22),
            max(wRestN * 0.46, uWrinkleExpr.z * 0.38),
            max(wRestN * 0.28, uWrinkleExpr.w * 0.22)
          );
          float wH = -dot(wSmoothN, wWeightsN);
          if (uBuzzStrength > 0.005) {
            float bGrain = follicle3D(vSkinRestPos, 540.0, 0.34, 0.14) * 0.65 + follicle3D(vSkinRestPos + vec3(0.011, 0.023, 0.037), 820.0, 0.30, 0.22) * 0.35;
            wH += bGrain * buzzN * 0.18;
          }
          // Subtle lenticular raised bump on larger procedural moles & custom beauty marks
          float mBump = max(evalProceduralMoles(vSkinRestPos, uSkinSeed, uMoles).y, evalCustomMarkBump(vSkinRestPos));
          wH += mBump * 0.42 * (1.0 - mouthM);
          normal = perturbByHeight(normal, -vViewPosition, dFdx(wH), dFdy(wH), 0.014 * (1.0 - mouthM));
        }
        `
      )
      // --- Pre-integrated wrap SSS + warm backlit ear/nose translucency (gated above neck & out of nostrils) ---
      .replace(
        '#include <lights_fragment_end>',
        /* glsl */ `
        #include <lights_fragment_end>
        {
          vec4 sMaskS = texture2D(uSkinMasks, vSkinUv);
          vec4 hMaskS = texture2D(uHairlineMask, vSkinUv);
          float nostrilS = smoothstep(0.06, 0.55, hMaskS.b);
          float mouthS = smoothstep(0.2, 0.85, vMouthSock);
          float scalpUnderS = evalScalpUnder(hMaskS, vSkinRestPos, mouthS, uHairlineTint);
          float headSssGate = smoothstep(0.198, 0.228, vSkinRestPos.y);
          float sssScale = uSSS * (1.0 - mouthS) * headSssGate * (1.0 - nostrilS) * (1.0 - scalpUnderS);
          reflectedLight.directSpecular *= (1.0 - nostrilS) * (1.0 - scalpUnderS * 0.90);
          reflectedLight.indirectSpecular *= (1.0 - nostrilS) * (1.0 - scalpUnderS * 0.90);
          reflectedLight.directDiffuse *= mix(1.0, 0.18, nostrilS);
          reflectedLight.indirectDiffuse *= mix(1.0, 0.18, nostrilS);
          if (uDebugScalpMagenta > 0.5 && scalpUnderS > 0.35) {
            diffuseColor.rgb = vec3(1.0, 0.0, 1.0);
            reflectedLight.directDiffuse = vec3(1.0, 0.0, 1.0);
            reflectedLight.indirectDiffuse = vec3(0.0);
            reflectedLight.directSpecular = vec3(0.0);
            reflectedLight.indirectSpecular = vec3(0.0);
          }
          float thickness = clamp(0.28 + sMaskS.b * 0.95, 0.0, 1.35);

          // View-space key light direction
          vec3 keyL = normalize((viewMatrix * vec4(uKeyLightDir, 0.0)).xyz);
          vec3 N = geometryNormal;
          vec3 V = geometryViewDir;

          // 1. Soft hemoglobin wrap scatter along shadow terminator (subtle living tissue warmth)
          float ndl = dot(N, keyL);
          float wrapTerm = smoothstep(-0.48, 0.35, ndl) - max(0.0, ndl);
          float band = smoothstep(-0.52, 0.02, ndl) * (1.0 - smoothstep(0.02, 0.58, ndl));
          vec3 scatterCol = mix(vec3(1.0, 0.28, 0.14), vec3(0.88, 0.22, 0.08), uSkinTone);
          reflectedLight.directDiffuse +=
            diffuseColor.rgb * scatterCol * uKeyLightColor * (wrapTerm * 0.16 + band * 0.13) * thickness * sssScale;

          // 2. Backlit forward translucency (ears, nose alae, lips glowing warmly when rim/backlit)
          vec3 backDir = normalize(keyL + N * 0.52);
          float backScatter = pow(clamp(dot(V, -backDir), 0.0, 1.0), 3.0);
          float thinMask = smoothstep(0.38, 0.82, sMaskS.b) * (0.35 + 0.65 * sMaskS.a);
          reflectedLight.directDiffuse +=
            vec3(1.0, 0.26, 0.10) * uKeyLightColor * backScatter * thinMask * sssScale * 0.52;

          // 3. Subtle warm bounce into deep ambient occlusion crevices (blood scattering in skin folds)
          float crevice = (1.0 - sMaskS.a) * (1.0 - smoothstep(0.2, 0.85, vMouthSock));
          reflectedLight.indirectDiffuse *= mix(vec3(1.0), vec3(1.14, 0.88, 0.80), crevice * sssScale * 0.45);
        }
        `
      );
  };

  function update(appearanceState = {}, exprState = null, keyLightDir = null, keyLightColor = null) {
    const under = appearanceState.skinUndertone ?? appearanceState.undertone;
    if (appearanceState.skinTone !== undefined || under !== undefined) {
      const tone = appearanceState.skinTone ?? uniforms.uSkinTone.value;
      uniforms.uSkinTone.value = THREE.MathUtils.clamp(tone, 0, 1);
      sampleSkinTone(tone, under ?? 'neutral', uniforms.uSkinBaseColor.value);
    }
    if (appearanceState.skinVariation !== undefined) {
      uniforms.uSkinVariation.value = THREE.MathUtils.clamp(appearanceState.skinVariation, 0, 1);
    }
    if (appearanceState.skinRedness !== undefined) {
      uniforms.uSkinRedness.value = THREE.MathUtils.clamp(appearanceState.skinRedness, 0, 1);
    }
    if (appearanceState.underEyeShadow !== undefined) {
      uniforms.uUnderEyeShadow.value = THREE.MathUtils.clamp(appearanceState.underEyeShadow, 0, 1);
    }
    if (appearanceState.moles !== undefined) {
      uniforms.uMoles.value = THREE.MathUtils.clamp(appearanceState.moles, 0, 1);
    }
    if (appearanceState.blemishes !== undefined) {
      uniforms.uBlemishes.value = THREE.MathUtils.clamp(appearanceState.blemishes, 0, 1);
    }
    if (appearanceState.ageSpots !== undefined) {
      uniforms.uAgeSpots.value = THREE.MathUtils.clamp(appearanceState.ageSpots, 0, 1);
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
    if (appearanceState.freckles !== undefined) {
      uniforms.uFreckles.value = THREE.MathUtils.clamp(appearanceState.freckles, 0, 1);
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
    if (appearanceState.browShape) uniforms.uBrowShape.value.fromArray(appearanceState.browShape);
    if (appearanceState.browThickness !== undefined) {
      const t = appearanceState.browThickness;
      uniforms.uBrowFill.value = 0.25 + 0.6 * THREE.MathUtils.smoothstep(t, 0.9, 1.8);
      uniforms.uBrowHalf.value = 0.0029 * t;
    }
    if (appearanceState.browColor || appearanceState.hairColor) {
      uniforms.uBrowColor.value.set(appearanceState.browColor || appearanceState.hairColor);
    }
    if (appearanceState.hairlineTint !== undefined) {
      uniforms.uHairlineTint.value = THREE.MathUtils.clamp(appearanceState.hairlineTint, 0, 1);
    }
    if (appearanceState.debugScalpMagenta !== undefined) {
      uniforms.uDebugScalpMagenta.value = appearanceState.debugScalpMagenta ? 1.0 : 0.0;
    }
    if (appearanceState.buzzStrength !== undefined) {
      uniforms.uBuzzStrength.value = THREE.MathUtils.clamp(appearanceState.buzzStrength, 0, 1);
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
    if (appearanceState.wrinkles !== undefined) {
      uniforms.uWrinkleBase.value = THREE.MathUtils.clamp(appearanceState.wrinkles, 0, 1);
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

    // Dynamic OpenXR expression wrinkles & mouth socket lighting
    if (exprState) {
      const browRaise = 0.5 * (exprVal(exprState, 'inner_brow_raiser_l') + exprVal(exprState, 'inner_brow_raiser_r'));
      const browLower = 0.5 * (exprVal(exprState, 'brow_lowerer_l') + exprVal(exprState, 'brow_lowerer_r'));
      const smile = 0.5 * (exprVal(exprState, 'lip_corner_puller_l') + exprVal(exprState, 'lip_corner_puller_r'));
      const cheekRaise = 0.5 * (exprVal(exprState, 'cheek_raiser_l') + exprVal(exprState, 'cheek_raiser_r'));
      const lidTight = 0.5 * (exprVal(exprState, 'lid_tightener_l') + exprVal(exprState, 'lid_tightener_r'));
      const noseWrinkle = 0.5 * (exprVal(exprState, 'nose_wrinkler_l') + exprVal(exprState, 'nose_wrinkler_r'));

      uniforms.uWrinkleExpr.value.set(
        THREE.MathUtils.clamp(browRaise * 1.15, 0, 1.2),
        THREE.MathUtils.clamp(Math.max(cheekRaise, smile * 0.85, lidTight * 0.72), 0, 1.2),
        THREE.MathUtils.clamp(Math.max(smile * 1.05, cheekRaise * 0.75, noseWrinkle * 0.55), 0, 1.2),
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
