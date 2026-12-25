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
    uPupilSize: { value: 0.44 },
    uLimbalRing: { value: 0.55 },
    uBlink: { value: 0.0 },
    uSideSign: { value: sideSign },
    uKeyLightDir: { value: new THREE.Vector3(0.45, 0.35, 0.82).normalize() },
    uKeyLightColor: { value: new THREE.Color('#fff4e6') },
  };

  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.28,
    metalness: 0.0,
    clearcoat: 0.2,
    clearcoatRoughness: 0.18,
    envMapIntensity: 0.65,
  });

  material.customProgramCacheKey = () => `avatar-studio-eye-inner-v2-${side}`;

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
        uniform float uPupilSize;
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
        vec3 deepEye = uEyeColor * 0.38;
        vec3 brightEye = uEyeColor * 1.42 + vec3(0.03, 0.035, 0.04);
        vec3 irisCol = mix(deepEye, brightEye, clamp(stroma * 1.15, 0.0, 1.0));
        irisCol = mix(irisCol, irisCol * 1.18, midRing * 0.35);

        // Collarette warm-amber melanin fleck ring
        vec3 amberCol = mix(vec3(0.42, 0.24, 0.08), uEyeColor * vec3(1.35, 1.05, 0.65), 0.45);
        irisCol = mix(irisCol, amberCol, collarette * 0.48);

        // Crisp dark limbal ring framing the iris (signature of youthful lifelike eyes!)
        float limbalRing = smoothstep(0.76, 0.95, r);
        vec3 limbalCol = uEyeColor * 0.14 + vec3(0.015, 0.020, 0.026);
        float limbalAmt = clamp((limbalRing * 0.95 + (1.0 - limbalTex) * 0.36) * (0.25 + uLimbalRing * 1.15), 0.0, 1.0);
        irisCol = mix(irisCol, limbalCol, limbalAmt);

        // Subtle upper-iris refraction darkening from cornea overhang
        irisCol *= mix(1.0, 0.72, smoothstep(0.05, 0.75, eyeDir.y));

        // Deep glossy-black pupil with delicate dark pupillary ruff rim
        float ruff = smoothstep(pupilRad - 0.01, pupilRad + 0.03, r) * (1.0 - smoothstep(pupilRad + 0.03, pupilRad + 0.09, r));
        irisCol *= 1.0 - ruff * 0.38;
        irisCol = mix(irisCol, vec3(0.008, 0.009, 0.011), pupilMask);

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
        scleraCol = mix(scleraCol, vec3(0.68, 0.25, 0.23), vessel * 0.38 + nasalMask * 0.14);

        // Subtle soft shadow collar where sclera transitions into limbal edge
        float limbalBleed = smoothstep(1.22, 0.96, r) * (1.0 - irisMask) * front;
        scleraCol = mix(scleraCol, vec3(0.50, 0.46, 0.45), limbalBleed * 0.32);

        vec3 finalCol = mix(scleraCol, irisCol, irisMask);

        // Soft upper/lower eyelid ambient occlusion shadow (tracks blinkAmount dynamically!)
        float lidTopEdge = mix(0.28, -0.35, clamp(uBlink, 0.0, 1.0));
        float upperShadow = 1.0 - 0.56 * smoothstep(lidTopEdge - 0.18, lidTopEdge + 0.32, eyeDir.y);
        float lowerShadow = 1.0 - 0.24 * smoothstep(-0.18, -0.56, eyeDir.y);
        float sideShadow = 1.0 - 0.22 * smoothstep(0.56, 0.92, abs(eyeDir.x));
        finalCol *= upperShadow * lowerShadow * sideShadow;

        diffuseColor.rgb = finalCol;
        `
      )
      // Give the iris subtle caustic bounce opposite the key light (classic cinematic eye life!)
      .replace(
        '#include <lights_fragment_end>',
        /* glsl */ `
        #include <lights_fragment_end>
        {
          vec3 eyeDirL = normalize(vEyeLocalPos);
          float irisR = length(eyeDirL.xy) / 0.405;
          float irisRing = smoothstep(0.24, 0.42, irisR) * (1.0 - smoothstep(0.84, 1.0, irisR)) * step(0.0, eyeDirL.z);
          // Opposite side of iris catches bright internal caustic reflection from the cornea!
          vec3 kDir = normalize(vKeyLocalDir);
          float caustic = smoothstep(-0.15, 0.65, -dot(normalize(vec2(eyeDirL.x, eyeDirL.y) + 1e-4), normalize(kDir.xy + 1e-4)));
          float lift = (1.0 - clamp(uBlink, 0.0, 1.0)) * irisRing;
          reflectedLight.directDiffuse += uEyeColor * uKeyLightColor * caustic * lift * 0.45;
        }
        `
      );
  };

  function update(appearanceState = {}, blinkAmount = 0, keyLightDir = null, keyLightColor = null) {
    if (appearanceState.eyeColor) {
      uniforms.uEyeColor.value.set(appearanceState.eyeColor);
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
 * ultra-sharp studio softbox catchlights, minimal haze so iris stays razor crisp.
 */
export function createEyeOuterMaterial() {
  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.07,
    depthWrite: false,
    roughness: 0.025,
    metalness: 0.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.015,
    ior: 1.376,
    reflectivity: 1.0,
    envMapIntensity: 2.0,
  });

  material.customProgramCacheKey = () => 'avatar-studio-eye-outer-v2';

  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <opaque_fragment>',
      /* glsl */ `
      // Schlick Fresnel transparency: razor clear straight-on, crisp glossy edge reflections
      vec3 Nv = normalize(normal);
      vec3 Vv = normalize(vViewPosition);
      float fres = pow(1.0 - max(0.0, dot(Nv, Vv)), 4.0);
      float alphaOut = clamp(0.03 + fres * 0.42 + length(outgoingLight) * 0.35, 0.03, 0.92);
      gl_FragColor = vec4(outgoingLight, alphaOut);
      `
    );
  };

  function update() {
    // Reserved for future wetness/tearline tuning
  }

  return { material, update };
}
