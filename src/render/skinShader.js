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
function makeFallbackTex(r, g, b, a) {
  const data = new Uint8Array([r, g, b, a]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function exprVal(expr, name) {
  if (!expr) return 0;
  const v = expr[name];
  return typeof v === 'number' && Number.isFinite(v) ? THREE.MathUtils.clamp(v, 0, 1) : 0;
}

export function createSkinMaterial(textures = {}, opts = {}) {
  const skinMasksTex = configureDataTexture(textures.skinMasks || textures.skin_masks) || makeFallbackTex(0, 0, 72, 255);
  const wrinkleMasksTex = configureDataTexture(textures.wrinkleMasks || textures.wrinkle_masks) || makeFallbackTex(0, 0, 0, 0);
  const beardMasksTex = configureDataTexture(textures.beardMasks || textures.beard_masks) || makeFallbackTex(0, 0, 0, 0);
  const poreNormalTex = configureDataTexture(textures.poreNormal || textures.pore_normal, true) || makeFallbackTex(128, 128, 255, 128);

  const uniforms = {
    uSkinMasks: { value: skinMasksTex },
    uWrinkleMasks: { value: wrinkleMasksTex },
    uBeardMasks: { value: beardMasksTex },
    uPoreNormal: { value: poreNormalTex },
    uSkinBaseColor: { value: sampleSkinTone(0.36, 'neutral') },
    uSkinTone: { value: 0.36 },
    uSkinVariation: { value: 0.45 },
    uFreckles: { value: 0.14 },
    uSSS: { value: 0.62 },
    uRoughnessOffset: { value: 0.0 },
    uPoreStrength: { value: opts.poreStrength ?? 0.65 },
    uPoreTile: { value: opts.poreTile ?? 20.0 },
    uLipColor: { value: new THREE.Color('#b56468') },
    uLipOpacity: { value: 0.42 },
    uLipGloss: { value: 0.40 },
    uBrowTint: { value: 0.52 },
    uBrowColor: { value: new THREE.Color('#34251d') },
    uStubble: { value: 0.0 },
    uStubbleColor: { value: new THREE.Color('#2d221a') },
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

  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.54,
    metalness: 0.0,
    sheen: 0.28,
    sheenRoughness: 0.72,
    sheenColor: new THREE.Color('#f7d8cc'),
    clearcoat: 0.05,
    clearcoatRoughness: 0.48,
    ior: 1.4,
    envMapIntensity: 0.78,
  });

  material.customProgramCacheKey = () => 'avatar-studio-skin-v3';

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    // --- Vertex Shader ---
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        attribute float mouthSock;
        varying vec2 vSkinUv;
        varying vec3 vSkinObjPos;
        varying float vMouthSock;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vSkinUv = uv;
        vSkinObjPos = transformed;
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
        uniform vec3 uSkinBaseColor;
        uniform float uSkinTone;
        uniform float uSkinVariation;
        uniform float uFreckles;
        uniform float uSSS;
        uniform float uRoughnessOffset;
        uniform float uPoreStrength;
        uniform float uPoreTile;
        uniform vec3 uLipColor;
        uniform float uLipOpacity;
        uniform float uLipGloss;
        uniform float uBrowTint;
        uniform vec3 uBrowColor;
        uniform float uStubble;
        uniform vec3 uStubbleColor;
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
        varying vec3 vSkinObjPos;
        varying float vMouthSock;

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
          float invmax = maxLen > 1e-10 ? inversesqrt(maxLen) : 0.0;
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

        // Distance-antialiased procedural beard follicle dots (zero shimmer on orbit/zoom)
        float stubbleLayer(vec2 uv, float freq, float radius) {
          vec2 p = uv * freq;
          vec2 cell = floor(p);
          vec2 f = fract(p) - 0.5;
          vec2 jitter = vec2(hash21(cell), hash21(cell + 17.3)) - 0.5;
          float d = length(f - jitter * 0.58);
          float aa = max(fwidth(p.x), 0.025);
          float present = step(0.18, hash21(cell + 91.7));
          return present * (1.0 - smoothstep(radius - aa * 0.5, radius + aa * 0.75, d));
        }
        `
      )
      // --- Albedo composition: melanin, vascularity, variation, freckles, lips, brows, makeup, stubble, AO ---
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
        #include <color_fragment>

        vec4 sMask = texture2D(uSkinMasks, vSkinUv);
        vec4 wMask = texture2D(uWrinkleMasks, vSkinUv);
        vec4 bMask = texture2D(uBeardMasks, vSkinUv);
        vec4 poreTex = texture2D(uPoreNormal, vSkinUv * uPoreTile);

        float mouthSockMask = smoothstep(0.12, 0.78, vMouthSock);
        float lipMask = sMask.r * (1.0 - mouthSockMask * 0.85);
        float browLashMask = sMask.g * (1.0 - mouthSockMask);
        float vascMask = sMask.b;
        float bakedAO = mix(0.28, 1.0, sMask.a);

        // 1. Base calibrated skin tone
        vec3 baseCol = uSkinBaseColor;

        // 2. Subtle regional facial warmth/coolness zones (classic portrait color zoning:
        //    golden forehead, rosy cheeks/nose, slightly cooler/olive lower jaw)
        float foreheadZone = smoothstep(0.315, 0.355, vSkinObjPos.y) * smoothstep(0.03, 0.10, vSkinObjPos.z);
        float jawZone = smoothstep(0.245, 0.195, vSkinObjPos.y) * smoothstep(0.01, 0.08, vSkinObjPos.z);
        baseCol *= mix(vec3(1.0), vec3(1.035, 1.015, 0.945), foreheadZone * uSkinVariation * 0.55);
        baseCol *= mix(vec3(1.0), vec3(0.955, 0.985, 1.025), jawZone * uSkinVariation * 0.45);

        // Fine organic mottled melanin & capillary variation (breaks up CG plastic uniformity)
        float mottle = fbm2(vSkinUv * 14.0) - 0.5;
        float microMottle = fbm2(vSkinUv * 38.0 + 4.3) - 0.5;
        baseCol *= 1.0 + (mottle * 0.11 + microMottle * 0.045) * uSkinVariation;

        // Subtle rosy subcutaneous vascularity on nose tip, ears, cheeks
        vec3 vascTint = mix(vec3(0.86, 0.28, 0.24), vec3(0.55, 0.18, 0.14), uSkinTone);
        float vascAmt = clamp((vascMask - 0.24) * (0.28 + 0.30 * uSSS), 0.0, 0.38) * (1.0 - lipMask * 0.7);
        baseCol = mix(baseCol, baseCol * mix(vec3(1.0), vec3(1.22, 0.80, 0.74), 0.85) + vascTint * 0.045, vascAmt);

        // 3. Freckles anchored across nose bridge & upper cheeks
        if (uFreckles > 0.005) {
          float fRegion = smoothstep(0.255, 0.278, vSkinObjPos.y) * smoothstep(0.312, 0.285, vSkinObjPos.y)
            * smoothstep(0.075, 0.025, abs(vSkinObjPos.x)) * smoothstep(0.078, 0.118, vSkinObjPos.z)
            * (1.0 - lipMask) * (1.0 - mouthSockMask);
          float fn1 = smoothstep(0.68, 0.86, valueNoise(vSkinUv * 115.0));
          float fn2 = smoothstep(0.72, 0.90, valueNoise(vSkinUv * 210.0 + 11.7));
          float freckleMask = clamp((fn1 * 0.75 + fn2 * 0.65) * fRegion * uFreckles, 0.0, 0.85);
          vec3 freckleCol = mix(vec3(0.29, 0.13, 0.06), vec3(0.08, 0.03, 0.015), uSkinTone);
          baseCol = mix(baseCol, freckleCol, freckleMask * 0.62);
        }

        // 4. Cheek blush makeup
        if (uBlush > 0.005) {
          float ckL = length((vSkinObjPos.xy - vec2( 0.045, 0.270)) / vec2(0.034, 0.026));
          float ckR = length((vSkinObjPos.xy - vec2(-0.045, 0.270)) / vec2(0.034, 0.026));
          float ckMask = exp(-min(ckL, ckR) * min(ckL, ckR) * 1.45) * smoothstep(0.065, 0.105, vSkinObjPos.z);
          baseCol = mix(baseCol, uBlushColor, ckMask * uBlush * 0.52 * (1.0 - lipMask));
        }

        // 5. Upper eyelid eyeshadow & lash-line eyeliner
        float eyeDx = abs(vSkinObjPos.x) - 0.03085;
        float eyeDy = vSkinObjPos.y - 0.30314;
        float eyeFront = smoothstep(0.085, 0.106, vSkinObjPos.z) * (1.0 - mouthSockMask);
        if (uEyeshadow > 0.005) {
          float lidEnv = exp(-pow(eyeDx / 0.017, 2.0))
            * smoothstep(0.001, 0.006, eyeDy) * smoothstep(0.021, 0.010, eyeDy) * eyeFront;
          baseCol = mix(baseCol, uEyeshadowColor, lidEnv * uEyeshadow * 0.68);
        }
        // Dark crisp eyeliner along the baked lash-line border around eyes
        float lashZone = smoothstep(0.290, 0.296, vSkinObjPos.y) * smoothstep(0.317, 0.311, vSkinObjPos.y) * eyeFront;
        float lashMask = browLashMask * lashZone;
        if (uEyeliner > 0.005) {
          baseCol = mix(baseCol, vec3(0.018, 0.015, 0.016), lashMask * uEyeliner * 0.88);
        }

        // 6. Eyebrow & lash root pigment shadow (underneath hair cards for dense natural roots)
        float browZone = smoothstep(0.315, 0.320, vSkinObjPos.y);
        baseCol = mix(baseCol, uBrowColor * 0.82, browLashMask * browZone * uBrowTint * 0.72);
        // Subtle baseline darkening along eyelids even with eyeliner = 0
        baseCol = mix(baseCol, uBrowColor * 0.42, lashMask * 0.36);

        // 7. Distance-antialiased facial stubble (fine natural follicles + subtle cool under-shadow)
        float stubbleMask = bMask.r * (1.0 - lipMask) * (1.0 - mouthSockMask);
        if (uStubble > 0.005 && stubbleMask > 0.01) {
          float beardToneDrop = mix(0.89, 0.95, uSkinTone);
          vec3 shadowTint = mix(uStubbleColor * vec3(0.88, 0.94, 1.06), uStubbleColor, 0.48);
          baseCol = mix(baseCol, mix(baseCol * beardToneDrop, shadowTint, 0.26), stubbleMask * uStubble * 0.48);
          float dots = max(
            stubbleLayer(vSkinUv, 540.0, 0.13),
            stubbleLayer(vSkinUv + vec2(0.37, 0.61), 820.0, 0.12) * 0.80
          );
          baseCol = mix(baseCol, uStubbleColor * 0.56, dots * stubbleMask * uStubble * 0.42);
        }

        // 8. Lip vermilion (natural melanin-harmonized undertone + user lip tint)
        if (lipMask > 0.005) {
          // Natural lip color harmonizes smoothly across Fitzpatrick I-VI
          vec3 natLip = baseCol * vec3(1.06, 0.66, 0.64) + vec3(0.08, 0.012, 0.018) * (1.0 - uSkinTone * 0.65);
          // Subtle inner lip redness + lower lip fullness warmth
          float lowerCenter = smoothstep(0.025, 0.0, abs(vSkinObjPos.x)) * smoothstep(0.236, 0.222, vSkinObjPos.y);
          vec3 tintedLip = mix(natLip, uLipColor, uLipOpacity);
          tintedLip = mix(tintedLip, tintedLip * vec3(1.12, 0.92, 0.92), lowerCenter * 0.22);
          // Subtle fine lip vertical line darkening
          float lipLines = sin(vSkinObjPos.x * 980.0 + mottle * 6.0) * 0.5 + 0.5;
          tintedLip *= 1.0 - 0.07 * lipLines * lipMask;
          baseCol = mix(baseCol, tintedLip, lipMask);
        }

        // 9. Smooth analytical expression wrinkle weights & soft crease AO (zero lines at young settings)
        vec4 wSmooth = evalSmoothWrinkles(vSkinObjPos, vSkinUv);
        float wRest = smoothstep(0.18, 0.62, uWrinkleBase);
        vec4 wWeights = vec4(
          max(wRest * 0.42, uWrinkleExpr.x * 0.40),
          max(wRest * 0.34, uWrinkleExpr.y * 0.22),
          max(wRest * 0.46, uWrinkleExpr.z * 0.38),
          max(wRest * 0.28, uWrinkleExpr.w * 0.22)
        );
        float wrinkleDepth = dot(wSmooth, wWeights);
        baseCol *= 1.0 - clamp(wrinkleDepth * 0.09, 0.0, 0.13);

        // 10. Baked AO + nostril/eye-corner depth
        baseCol *= mix(1.0, bakedAO, 0.72);

        // 11. Inner mouth socket (deep warm oral mucosa that opens naturally with jaw_drop)
        if (mouthSockMask > 0.005) {
          float depthFade = smoothstep(0.125, 0.095, vSkinObjPos.z);
          float openLift = mix(0.22, 0.85, smoothstep(0.0, 0.65, uJawOpen));
          vec3 mucosaCol = vec3(0.085, 0.016, 0.018) * mix(1.0, 0.28, depthFade * (1.0 - openLift * 0.55));
          baseCol = mix(baseCol, mucosaCol, mouthSockMask);
        }

        diffuseColor.rgb = baseCol;
        `
      )
      // --- Roughness map: T-zone sheen, cheeks matte, wet glossy lips, micro pore roughness ---
      .replace(
        '#include <roughnessmap_fragment>',
        /* glsl */ `
        float roughnessFactor = roughness + uRoughnessOffset;
        vec4 sMaskR = texture2D(uSkinMasks, vSkinUv);
        vec4 poreR = texture2D(uPoreNormal, vSkinUv * uPoreTile);
        float lipR = sMaskR.r * (1.0 - smoothstep(0.12, 0.78, vMouthSock) * 0.85);

        // Subtle oilier sheen on nose tip/bridge & forehead T-zone (photorealistic!)
        float tZone = smoothstep(0.028, 0.0, abs(vSkinObjPos.x))
          * smoothstep(0.255, 0.278, vSkinObjPos.y)
          * smoothstep(0.365, 0.335, vSkinObjPos.y)
          * smoothstep(0.095, 0.135, vSkinObjPos.z);
        roughnessFactor -= tZone * 0.09;

        // Micro roughness variation from pore_normal alpha channel
        roughnessFactor += (poreR.a - 0.50) * 0.16 * uPoreStrength;

        // Smooth wet lower/upper lips driven by uLipGloss
        float targetLipRough = mix(0.46, 0.12, uLipGloss);
        roughnessFactor = mix(roughnessFactor, targetLipRough, lipR);

        // Moist inner mouth cavity
        roughnessFactor = mix(roughnessFactor, 0.24, smoothstep(0.15, 0.8, vMouthSock));

        roughnessFactor = clamp(roughnessFactor, 0.10, 0.90);
        `
      )
      // --- Clearcoat roughness boost on glossy lips (MUST run after lights_physical_fragment declares `material`) ---
      .replace(
        '#include <lights_physical_fragment>',
        /* glsl */ `
        #include <lights_physical_fragment>
        #ifdef USE_CLEARCOAT
          float lipGlossMask = texture2D(uSkinMasks, vSkinUv).r * (1.0 - smoothstep(0.12, 0.78, vMouthSock));
          float skinCc = mix(0.045, 0.022, uSkinTone);
          material.clearcoat = mix(skinCc, mix(0.12, 0.85, uLipGloss), lipGlossMask);
          float targetCcRough = mix(0.50, mix(0.38, 0.09, uLipGloss), lipGlossMask);
          material.clearcoatRoughness = clamp(targetCcRough + geometryRoughness, 0.0525, 1.0);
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
          float mouthM = smoothstep(0.12, 0.78, vMouthSock);
          // Softer pores on lips & eyelids, richer pores on nose/cheeks/forehead
          float poreMask = (1.0 - sMaskN.r * 0.72) * (1.0 - mouthM * 0.90) * (0.65 + 0.35 * sMaskN.a);
          vec3 mapN = texture2D(uPoreNormal, vSkinUv * uPoreTile).xyz * 2.0 - 1.0;
          mapN.xy *= uPoreStrength * 0.38 * poreMask;
          mapN = normalize(mapN);
          mat3 TBN = buildCotangentFrame(normal, -vViewPosition, vSkinUv * uPoreTile);
          normal = normalize(TBN * mapN);

          // Smooth analytical wrinkle height derivative (zero lines at young settings!)
          vec4 wSmoothN = evalSmoothWrinkles(vSkinObjPos, vSkinUv);
          float wRestN = smoothstep(0.18, 0.62, uWrinkleBase);
          vec4 wWeightsN = vec4(
            max(wRestN * 0.42, uWrinkleExpr.x * 0.40),
            max(wRestN * 0.34, uWrinkleExpr.y * 0.22),
            max(wRestN * 0.46, uWrinkleExpr.z * 0.38),
            max(wRestN * 0.28, uWrinkleExpr.w * 0.22)
          );
          float wH = -dot(wSmoothN, wWeightsN);
          normal = perturbByHeight(normal, -vViewPosition, dFdx(wH), dFdy(wH), 0.014 * (1.0 - mouthM));
        }
        `
      )
      // --- Pre-integrated wrap SSS + warm backlit ear/nose translucency ---
      .replace(
        '#include <lights_fragment_end>',
        /* glsl */ `
        #include <lights_fragment_end>
        {
          vec4 sMaskS = texture2D(uSkinMasks, vSkinUv);
          float sssScale = uSSS * (1.0 - smoothstep(0.2, 0.85, vMouthSock));
          float thickness = clamp(0.28 + sMaskS.b * 0.95, 0.0, 1.35);

          // View-space key light direction
          vec3 keyL = normalize((viewMatrix * vec4(uKeyLightDir, 0.0)).xyz);
          vec3 N = geometryNormal;
          vec3 V = geometryViewDir;

          // 1. Soft hemoglobin wrap scatter along shadow terminator (kills dead gray shadows!)
          float ndl = dot(N, keyL);
          float wrapTerm = smoothstep(-0.48, 0.35, ndl) - max(0.0, ndl);
          float band = smoothstep(-0.52, 0.02, ndl) * (1.0 - smoothstep(0.02, 0.58, ndl));
          vec3 scatterCol = mix(vec3(1.0, 0.28, 0.14), vec3(0.88, 0.22, 0.08), uSkinTone);
          reflectedLight.directDiffuse +=
            diffuseColor.rgb * scatterCol * uKeyLightColor * (wrapTerm * 0.26 + band * 0.22) * thickness * sssScale;

          // 2. Backlit forward translucency (ears, nose alae, lips glowing warmly when rim/backlit)
          vec3 backDir = normalize(keyL + N * 0.52);
          float backScatter = pow(clamp(dot(V, -backDir), 0.0, 1.0), 3.0);
          float thinMask = smoothstep(0.38, 0.82, sMaskS.b) * (0.35 + 0.65 * sMaskS.a);
          reflectedLight.directDiffuse +=
            vec3(1.0, 0.26, 0.10) * uKeyLightColor * backScatter * thinMask * sssScale * 0.65;

          // 3. Subtle warm bounce into deep ambient occlusion crevices (blood scattering in skin folds)
          float crevice = (1.0 - sMaskS.a) * (1.0 - smoothstep(0.2, 0.85, vMouthSock));
          reflectedLight.indirectDiffuse *= mix(vec3(1.0), vec3(1.16, 0.86, 0.78), crevice * sssScale * 0.55);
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
    if (appearanceState.browColor || appearanceState.hairColor) {
      uniforms.uBrowColor.value.set(appearanceState.browColor || appearanceState.hairColor);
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

  return { material, update };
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

  return { material, update };
}
