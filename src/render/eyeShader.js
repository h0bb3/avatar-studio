/**
 * Photorealistic eye shaders:
 * - Eye inner: radial iris stroma, collarette warm shift, limbal dark ring, dynamic pupil,
 *   off-white sclera with delicate corner vascularity, and eyelid ambient shadow responding
 *   to blinkAmount. Works in eyeball local space (+Z front) so gaze rotations stay locked.
 * - Eye outer: crystal-clear refractive cornea dome with Fresnel softbox catchlights.
 */
import * as THREE from 'three';

function configureIrisTex(tex) {
  if (!tex) {
    const data = new Uint8Array([150, 128, 128, 255]);
    const fb = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
    fb.colorSpace = THREE.NoColorSpace;
    fb.needsUpdate = true;
    return fb;
  }
  tex.colorSpace = THREE.NoColorSpace;
  tex.flipY = true;
  tex.premultiplyAlpha = false;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

export function createEyeInnerMaterial(textures = {}, side = 'left') {
  const irisTex = configureIrisTex(textures.eyeIris || textures.eye_iris);
  const sideSign = side === 'right' ? -1.0 : 1.0;

  const uniforms = {
    uIrisTex: { value: irisTex },
    uEyeColor: { value: new THREE.Color('#4f7386') },
    uEyeCenter: { value: new THREE.Color('#4f7386') },
    uPupilSize: { value: 0.44 },
    uLimbalRing: { value: 0.55 },
    uSclera: { value: 0.9 },
    uBlink: { value: 0.0 },
    uSideSign: { value: sideSign },
    uKeyLightDir: { value: new THREE.Vector3(0.45, 0.35, 0.82).normalize() },
    uKeyLightColor: { value: new THREE.Color('#fff4e6') },
  };

  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.32,
    metalness: 0.0,
    clearcoat: 0.0,
    clearcoatRoughness: 0.25,
    envMapIntensity: 0.38,
  });

  material.customProgramCacheKey = () => `avatar-studio-eye-inner-v3-${side}`;

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform vec3 uKeyLightDir;
        varying vec3 vEyeLocalPos;
        varying vec2 vEyeUv;
        varying vec3 vKeyLocalDir;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vEyeLocalPos = transformed;
        vEyeUv = uv;
        vKeyLocalDir = normalize(transpose(mat3(modelMatrix)) * uKeyLightDir);
        `
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform sampler2D uIrisTex;
        uniform vec3 uEyeColor;
        uniform vec3 uEyeCenter;
        uniform float uPupilSize;
        uniform float uSclera;
        uniform float uLimbalRing;
        uniform float uBlink;
        uniform float uSideSign;
        uniform vec3 uKeyLightDir;
        uniform vec3 uKeyLightColor;
        varying vec3 vEyeLocalPos;
        varying vec2 vEyeUv;
        varying vec3 vKeyLocalDir;

        float eyeHash(vec2 p) {
          p = fract(p * vec2(127.1, 311.7));
          p += dot(p, p + 34.5);
          return fract(p.x * p.y);
        }

        float eyeNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(eyeHash(i), eyeHash(i + vec2(1.0, 0.0)), u.x),
            mix(eyeHash(i + vec2(0.0, 1.0)), eyeHash(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }
        `
      )
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
        #include <color_fragment>

        // Centered eyeball sphere direction (+Z is straight ahead through pupil)
        vec3 eyeDir = normalize(vEyeLocalPos);
        // Fallback safety if geometry is not centered at origin
        if (length(vEyeLocalPos) > 0.05) {
          vec2 uvD = (vEyeUv - 0.5) * 2.15;
          eyeDir = normalize(vec3(uvD, sqrt(max(0.01, 1.0 - dot(uvD, uvD)))));
        }

        // Iris radius in sin(theta): GNM iris disc sits at rho ~0.0055m on r ~0.0142m => sin ~0.39
        const float IRIS_SIN = 0.405;
        vec2 irisVec = eyeDir.xy / IRIS_SIN;
        // Subtle inward corneal refraction parallax for deep glassy iris illusion
        irisVec += eyeDir.xy * 0.03 * (1.0 - smoothstep(0.0, 1.0, length(irisVec)));

        float r = length(irisVec);
        float front = smoothstep(-0.05, 0.12, eyeDir.z);

        // Soft feathered iris-to-sclera transition (limbal ring sits at r ~0.88..1.03)
        float irisMask = front * (1.0 - smoothstep(0.95, 1.06, r));

        // Sample baked radial iris texture (R=stroma lum, G=collarette, B=relief, A=limbal)
        vec2 irisUv = vec2(0.5) + irisVec * 0.5;
        vec4 irisData = texture2D(uIrisTex, clamp(irisUv, 0.0, 1.0));
        float stroma = irisData.r;
        float collarette = irisData.g;
        float limbalTex = irisData.a;

        // Dynamic pupil radius inside iris (scaled cleanly from user pupilSize 0..1)
        float pupilRad = mix(0.22, 0.52, clamp(uPupilSize, 0.0, 1.0));
        float pupilMask = 1.0 - smoothstep(pupilRad - 0.035, pupilRad + 0.025, r);

        // Subtle radial color shift inside the iris (darker deep outer ring, brighter mid-stroma,
        // natural warm amber/hazel collarette around the pupil)
        float midRing = smoothstep(pupilRad, pupilRad + 0.18, r) * (1.0 - smoothstep(0.68, 0.96, r));
        // Many irises are another colour around the pupil than at the rim
        vec3 ownEye = mix(uEyeCenter, uEyeColor, smoothstep(0.42, 0.72, r + (stroma - 0.5) * 0.25));
        vec3 deepEye = ownEye * 0.38;
        vec3 brightEye = ownEye * 1.42 + vec3(0.03, 0.035, 0.04);
        vec3 irisCol = mix(deepEye, brightEye, clamp(stroma * 1.15, 0.0, 1.0));
        irisCol = mix(irisCol, irisCol * 1.18, midRing * 0.35);

        // Collarette warm-amber melanin fleck ring
        vec3 amberCol = mix(vec3(0.42, 0.24, 0.08), ownEye * vec3(1.35, 1.05, 0.65), 0.45);
        irisCol = mix(irisCol, amberCol, collarette * 0.48);

        // Crisp dark limbal ring framing the iris (signature of youthful lifelike eyes!)
        float limbalRing = smoothstep(0.78, 0.95, r);
        vec3 limbalCol = uEyeColor * 0.11 + vec3(0.010, 0.013, 0.018);
        float limbalAmt = clamp((limbalRing * 1.05 + (1.0 - limbalTex) * 0.42) * (0.30 + uLimbalRing * 1.20), 0.0, 1.0);
        irisCol = mix(irisCol, limbalCol, limbalAmt);

        // Subtle upper-iris refraction darkening from cornea overhang
        irisCol *= mix(1.0, 0.72, smoothstep(0.05, 0.75, eyeDir.y));

        // Pure jet-black pupil with delicate dark pupillary ruff rim
        float ruff = smoothstep(pupilRad - 0.01, pupilRad + 0.03, r) * (1.0 - smoothstep(pupilRad + 0.03, pupilRad + 0.09, r));
        irisCol *= 1.0 - ruff * 0.42;
        irisCol = mix(irisCol, vec3(0.002, 0.002, 0.003), pupilMask);

        // --- Sclera (warm organic off-white ivory, never pure bleached white!) ---
        vec3 scleraCol = vec3(0.84, 0.80, 0.76);
        // Subtle blue-gray tint right at the outer edge of the sclera
        float outerTint = smoothstep(0.48, 0.86, abs(eyeDir.x));
        scleraCol = mix(scleraCol, vec3(0.76, 0.68, 0.65), outerTint * 0.48);

        // Soft vascular pink warmth near nasal & temporal corners + delicate procedural capillaries
        float cornerMask = smoothstep(0.40, 0.88, length(vec2(eyeDir.x * 1.15, eyeDir.y * 0.65)));
        // Slightly stronger rose tint on nasal inner corner
        float nasalMask = smoothstep(-0.25, -0.78, eyeDir.x * uSideSign);
        float ang = atan(eyeDir.y, eyeDir.x);
        float vein = pow(eyeNoise(vec2(ang * 9.0, length(eyeDir.xy) * 14.0)), 3.2);
        float vein2 = pow(eyeNoise(vec2(ang * 17.0 + 3.1, length(eyeDir.xy) * 22.0)), 4.0);
        float vessel = clamp((vein + vein2 * 0.7) * cornerMask, 0.0, 1.0);
        // Subtle warm pink lacrimal caruncle tint at inner nasal corner & delicate wet lower tear line
        float caruncleMask = smoothstep(-0.42, -0.78, eyeDir.x * uSideSign) * smoothstep(0.32, 0.0, abs(eyeDir.y));
        scleraCol = mix(scleraCol, vec3(0.68, 0.25, 0.23), vessel * 0.38 + nasalMask * 0.14);
        scleraCol = mix(scleraCol, vec3(0.76, 0.30, 0.28), caruncleMask * 0.34);

        // Subtle soft shadow collar where sclera transitions into limbal edge
        float limbalBleed = smoothstep(1.22, 0.96, r) * (1.0 - irisMask) * front;
        scleraCol = mix(scleraCol, vec3(0.50, 0.46, 0.45), limbalBleed * 0.32);

        // The white of an eye is a wet, slightly grey tissue in the shade of its lids.
        scleraCol *= 0.74 * uSclera / 0.9;
        vec3 finalCol = mix(scleraCol, irisCol, irisMask);
        // Delicate wet lower eyelid meniscus tear-line shimmer
        float tearLine = exp(-pow((eyeDir.y + 0.33) / 0.032, 2.0)) * smoothstep(0.78, 0.18, abs(eyeDir.x)) * front * (1.0 - clamp(uBlink, 0.0, 1.0));
        finalCol += vec3(0.14, 0.15, 0.17) * tearLine * 0.32;

        // Soft upper/lower eyelid ambient occlusion shadow (tracks blinkAmount dynamically!)
        float lidTopEdge = mix(0.28, -0.35, clamp(uBlink, 0.0, 1.0));
        float upperShadow = 1.0 - 0.56 * smoothstep(lidTopEdge - 0.18, lidTopEdge + 0.32, eyeDir.y);
        float lowerShadow = 1.0 - 0.24 * smoothstep(-0.18, -0.56, eyeDir.y);
        float sideShadow = 1.0 - 0.22 * smoothstep(0.56, 0.92, abs(eyeDir.x));
        finalCol *= upperShadow * lowerShadow * sideShadow;

        diffuseColor.rgb = finalCol;
        `
      )
      // Keep iris stroma & pupil matte so outer cornea dome owns specular (prevents up-gaze iris washout!)
      .replace(
        '#include <roughnessmap_fragment>',
        /* glsl */ `
        float roughnessFactor = roughness;
        {
          vec3 eDirR = normalize(vEyeLocalPos);
          float rPup = length(eDirR.xy) / 0.405;
          float frontR = smoothstep(-0.05, 0.12, eDirR.z);
          float irisMaskR = frontR * (1.0 - smoothstep(0.95, 1.06, rPup));
          float pRad = mix(0.22, 0.52, clamp(uPupilSize, 0.0, 1.0));
          float pMaskR = (1.0 - smoothstep(pRad - 0.035, pRad + 0.025, rPup)) * frontR;
          roughnessFactor = mix(roughnessFactor, 0.68, irisMaskR);
          roughnessFactor = mix(roughnessFactor, 0.96, pMaskR);
        }
        `
      )
      // Give the iris subtle caustic bounce opposite the key light (clamped so up-gaze never washes out!)
      .replace(
        '#include <lights_fragment_end>',
        /* glsl */ `
        #include <lights_fragment_end>
        {
          vec3 eyeDirL = normalize(vEyeLocalPos);
          float irisR = length(eyeDirL.xy) / 0.405;
          float irisRing = smoothstep(0.24, 0.42, irisR) * (1.0 - smoothstep(0.84, 1.0, irisR)) * step(0.0, eyeDirL.z);
          vec3 kDir = normalize(vKeyLocalDir);
          float caustic = smoothstep(-0.15, 0.65, -dot(normalize(vec2(eyeDirL.x, eyeDirL.y) + 1e-4), normalize(kDir.xy + 1e-4)));
          float lift = (1.0 - clamp(uBlink, 0.0, 1.0)) * irisRing;
          reflectedLight.directDiffuse += min(uEyeColor * uKeyLightColor * caustic * lift * 0.22, uEyeColor * 0.35);
          // Suppress inner iris specular sheet so cornea catchlights stay crisp over deep iris color
          reflectedLight.directSpecular *= mix(1.0, 0.28, irisRing);
        }
        `
      );
  };

  function update(appearanceState = {}, blinkAmount = 0, keyLightDir = null, keyLightColor = null) {
    if (Number.isFinite(appearanceState.scleraBrightness)) {
      uniforms.uSclera.value = THREE.MathUtils.clamp(appearanceState.scleraBrightness, 0.3, 1.2);
    }
    if (appearanceState.eyeColor) {
      uniforms.uEyeColor.value.set(appearanceState.eyeColor);
      uniforms.uEyeCenter.value.set(appearanceState.eyeCenterColor || appearanceState.eyeColor);
    }
    if (appearanceState.pupilSize !== undefined) {
      uniforms.uPupilSize.value = THREE.MathUtils.clamp(appearanceState.pupilSize, 0.05, 0.95);
    }
    if (appearanceState.limbalRing !== undefined) {
      uniforms.uLimbalRing.value = THREE.MathUtils.clamp(appearanceState.limbalRing, 0, 1);
    }
    if (typeof blinkAmount === 'number' && Number.isFinite(blinkAmount)) {
      uniforms.uBlink.value = THREE.MathUtils.clamp(blinkAmount, 0, 1);
    }
    if (keyLightDir) {
      uniforms.uKeyLightDir.value.copy(keyLightDir).normalize();
    }
    if (keyLightColor) {
      uniforms.uKeyLightColor.value.set(keyLightColor);
    }
  }

  return { material, update };
}

/**
 * Crystal-clear refractive cornea outer dome:
 * Pure black base color so ZERO diffuse veil ever clouds the pupil;
 * Schlick Fresnel alpha + premultiplied-free custom blending keeps straight-on
 * pupil razor jet-black while preserving crisp softbox catchlights and glossy rim.
 */
export function createEyeOuterMaterial() {
  const material = new THREE.MeshPhysicalMaterial({
    color: 0x000000,
    transparent: true,
    opacity: 1.0,
    premultipliedAlpha: false,
    blending: THREE.CustomBlending,
    blendSrc: THREE.OneFactor,
    blendDst: THREE.OneMinusSrcAlphaFactor,
    blendSrcAlpha: THREE.OneFactor,
    blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
    depthWrite: false,
    roughness: 0.015,
    metalness: 0.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.015,
    ior: 1.376,
    reflectivity: 1.0,
    envMapIntensity: 1.15,
  });

  material.customProgramCacheKey = () => 'avatar-studio-eye-outer-v3';

  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <opaque_fragment>',
      /* glsl */ `
      // Specular-only dielectric cornea (base color is #000000 => zero diffuse veil)
      vec3 Nv = normalize(normal);
      vec3 Vv = normalize(vViewPosition);
      float ndv = clamp(dot(Nv, Vv), 0.0, 1.0);
      float fres = pow(1.0 - ndv, 5.0);
      // Clean Schlick Fresnel alpha: ~0.015 straight-on over pupil/iris, rising to 0.52 at grazing rim
      float alphaOut = mix(0.015, 0.52, fres);
      vec3 specOnly = outgoingLight;
      // Suppress faint broad room-ambient glaze over the center of the pupil while keeping crisp catchlights full strength
      float specPeak = max(specOnly.r, max(specOnly.g, specOnly.b));
      float catchlightGate = smoothstep(0.02, 0.24, specPeak + fres * 0.45);
      specOnly *= mix(0.08, 1.0, catchlightGate);
      gl_FragColor = vec4(specOnly, alphaOut);
      `
    );
  };

  function update() {
    // Reserved for future wetness/tearline tuning
  }

  return { material, update };
}
