/**
 * Photorealistic eye shaders:
 * - Eye inner: radial iris stroma, collarette warm shift, limbal dark ring, dynamic pupil,
 *   off-white sclera with delicate corner vascularity, and eyelid ambient shadow responding
 *   to blinkAmount. Works in eyeball local space (+Z front) so gaze rotations stay locked.
 * - Eye outer: crystal-clear refractive cornea dome with Fresnel softbox catchlights.
 */
import * as THREE from 'three';
import { NOISE } from './noise.js';

/** The lids are followed this far to each side of straight ahead (radians). */
export const LID_REACH = 1.0;
const LID_KNOTS = 9;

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
    uTurn: { value: 0.0 },
    uSideSign: { value: sideSign },
    uLidUp: { value: new Float32Array(LID_KNOTS).fill(0.3) },
    uLidLow: { value: new Float32Array(LID_KNOTS).fill(-0.35) },
    uGaze: { value: new THREE.Matrix3() },
    uKeyLightDir: { value: new THREE.Vector3(0.45, 0.35, 0.82).normalize() },
    uKeyLightColor: { value: new THREE.Color('#fff4e6') },
  };

  const gazeMatrix = new THREE.Matrix4();
  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.32,
    metalness: 0.0,
    clearcoat: 0.0,
    clearcoatRoughness: 0.25,
    envMapIntensity: 0.38,
  });

  material.customProgramCacheKey = () => `avatar-studio-eye-inner-v11-${side}`;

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
        uniform float uTurn;
        uniform float uSideSign;
        uniform float uLidUp[9];
        uniform float uLidLow[9];
        uniform mat3 uGaze;
        uniform vec3 uKeyLightDir;
        uniform vec3 uKeyLightColor;
        varying vec3 vEyeLocalPos;
        varying vec2 vEyeUv;
        varying vec3 vKeyLocalDir;

        ${NOISE}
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
        float irisMask = front * (1.0 - smoothstep(0.90, 1.09, r));

        // Sample baked radial iris texture (R=stroma lum, G=collarette, B=relief, A=limbal)
        // Turned its own way in each eye and each person
        vec2 irisUv = vec2(0.5) + mat2(cos(uTurn), sin(uTurn), -sin(uTurn), cos(uTurn)) * irisVec * 0.5;
        vec4 irisData = texture2D(uIrisTex, clamp(irisUv, 0.0, 1.0));
        float stroma = irisData.r;
        float limbalTex = irisData.a;

        // Dynamic pupil radius inside iris (scaled cleanly from user pupilSize 0..1)
        float pupilRad = mix(0.22, 0.52, clamp(uPupilSize, 0.0, 1.0));
        float pupilMask = 1.0 - smoothstep(pupilRad - 0.045, pupilRad + 0.035, r + 0.030 * (valueNoise(vec2(atan(irisVec.y, irisVec.x) * 4.0 + 20.0, uTurn)) - 0.5));

        // The ring around the pupil: uneven, without an edge
        float irisAng = atan(irisVec.y, irisVec.x);
        float collar = r - pupilRad - 0.07 - 0.10 * valueNoise(vec2(irisAng * 3.0 + 9.0, 1.7));
        float collarette = exp(-collar * collar / 0.012) * (0.35 + 0.65 * valueNoise(vec2(irisAng * 22.0, r * 3.0)));

        // Subtle radial color shift inside the iris (darker deep outer ring, brighter mid-stroma,
        // natural warm amber/hazel collarette around the pupil)
        float midRing = smoothstep(pupilRad, pupilRad + 0.18, r) * (1.0 - smoothstep(0.68, 0.96, r));
        // Many irises are another colour around the pupil than at the rim
        vec3 ownEye = mix(uEyeCenter, uEyeColor, smoothstep(0.42, 0.72, r + (stroma - 0.5) * 0.25));
        // Real irises are duller than the colour we give them a name for
        ownEye = mix(vec3(dot(ownEye, vec3(0.30, 0.55, 0.15))), ownEye, 0.60) * 0.36;
        vec3 deepEye = ownEye * 0.34;
        vec3 brightEye = ownEye * 1.45 + vec3(0.012);
        vec3 irisCol = mix(deepEye, brightEye, clamp(mix(0.48, stroma * 1.15, 0.72), 0.0, 1.0));
        irisCol = mix(irisCol, irisCol * 1.18, midRing * 0.35);

        // Collarette warm-amber melanin fleck ring
        vec3 amberCol = mix(vec3(0.42, 0.24, 0.08), ownEye * vec3(1.35, 1.05, 0.65), 0.45);
        irisCol = mix(irisCol, amberCol, collarette * 0.22);

        // Crisp dark limbal ring framing the iris (signature of youthful lifelike eyes!)
        float limbalRing = smoothstep(0.80, 1.02, r);
        vec3 limbalCol = uEyeColor * 0.11 + vec3(0.012);
        float limbalAmt = clamp((limbalRing * 0.45 + (1.0 - limbalTex) * 0.55) * (0.25 + uLimbalRing * 0.95), 0.0, 1.0);
        irisCol = mix(irisCol, limbalCol, limbalAmt);

        // Subtle upper-iris refraction darkening from cornea overhang
        irisCol *= mix(1.0, 0.72, smoothstep(0.05, 0.75, eyeDir.y));

        // Pure jet-black pupil with delicate dark pupillary ruff rim
        float ruff = smoothstep(pupilRad - 0.01, pupilRad + 0.03, r) * (1.0 - smoothstep(pupilRad + 0.03, pupilRad + 0.09, r));
        irisCol *= 1.0 - ruff * 0.42;
        irisCol = mix(irisCol, vec3(0.002, 0.002, 0.003), pupilMask);

        // --- Sclera (warm organic off-white ivory, never pure bleached white!) ---
        vec3 scleraCol = vec3(0.80, 0.755, 0.71);
        // Subtle blue-gray tint right at the outer edge of the sclera
        float outerTint = smoothstep(0.48, 0.86, abs(eyeDir.x));
        scleraCol = mix(scleraCol, vec3(0.76, 0.68, 0.65), outerTint * 0.48);

        // Soft vascular pink warmth near nasal & temporal corners + delicate procedural capillaries
        float cornerMask = smoothstep(0.40, 0.88, length(vec2(eyeDir.x * 1.15, eyeDir.y * 0.65)));
        // Slightly stronger rose tint on nasal inner corner
        float nasalMask = smoothstep(-0.25, -0.78, eyeDir.x * uSideSign);
        float ang = atan(eyeDir.y, eyeDir.x);
        // Fine red vessels run from both corners towards the iris, wind, part and fade out before they reach it. At the
        // eyeball's 12 mm one unit of eyeDir is 12 mm: the lines are 0.1 to 0.2 mm wide
        vec2 onWhite = vec2(abs(eyeDir.x), eyeDir.y) * 12.0 + (eyeDir.x > 0.0 ? 0.0 : 37.0) + uTurn * 5.0;
        vec2 wound = onWhite * vec2(0.34, 0.95) + 1.1 * (vec2(valueNoise(onWhite * 0.55), valueNoise(onWhite * 0.55 + 21.0)) - 0.5) + 0.35 * (vec2(valueNoise(onWhite * 1.9 + 4.0), valueNoise(onWhite * 1.9 + 33.0)) - 0.5);
        float web1 = abs(valueNoise(wound) - 0.5), web2 = abs(valueNoise(wound * 1.9 + 11.0) - 0.5);
        float vesselPx = 12.0 * length(fwidth(eyeDir.xy));      // mm: from afar only their pink is left
        float vessel = ((1.0 - smoothstep(0.0, 0.050 + 0.6 * vesselPx, web1)) + 0.6 * (1.0 - smoothstep(0.0, 0.055 + 1.0 * vesselPx, web2)) * smoothstep(0.35, 0.65, valueNoise(onWhite * 0.4 + 8.0)))
          * smoothstep(0.44, 0.86, abs(eyeDir.x) + 0.25 * abs(eyeDir.y)) * (1.0 - smoothstep(0.03, 0.25, vesselPx) * 0.6);
        // Subtle warm pink lacrimal caruncle tint at inner nasal corner & delicate wet lower tear line
        float caruncleMask = smoothstep(-0.42, -0.78, eyeDir.x * uSideSign) * smoothstep(0.32, 0.0, abs(eyeDir.y));
        scleraCol = mix(scleraCol, vec3(0.68, 0.25, 0.23), min(vessel, 1.0) * 0.42 + nasalMask * 0.05 + cornerMask * 0.03);
        scleraCol = mix(scleraCol, vec3(0.76, 0.30, 0.28), caruncleMask * 0.12);

        // Subtle soft shadow collar where sclera transitions into limbal edge
        float limbalBleed = smoothstep(1.22, 0.96, r) * (1.0 - irisMask) * front;
        scleraCol = mix(scleraCol, vec3(0.50, 0.46, 0.45), limbalBleed * 0.32);

        // The white of an eye is a wet, slightly grey tissue in the shade of its lids.
        scleraCol *= vec3(0.36, 0.33, 0.305) * uSclera / 0.9;
        vec3 finalCol = mix(scleraCol, irisCol, irisMask);

        // The shade of the lids and lashes where they lie on the eyeball, and the line of tears along the lower one
        vec3 headDir = uGaze * eyeDir;
        float knot = clamp((atan(headDir.x, headDir.z) / 1.0 + 1.0) * 4.0, 0.0, 7.999);
        int k0 = int(knot);
        float kf = smoothstep(0.0, 1.0, fract(knot));
        float elevation = asin(clamp(headDir.y, -1.0, 1.0));
        float below = mix(uLidUp[k0], uLidUp[k0 + 1], kf) - elevation;
        float above = elevation - mix(uLidLow[k0], uLidLow[k0 + 1], kf);
        float upperShadow = 1.0 - 0.50 * exp(-max(below, 0.0) / 0.20) - 0.38 * exp(-max(below, 0.0) / 0.085);
        float lowerShadow = 1.0 - 0.42 * exp(-max(above, 0.0) / 0.055);
        float sideShadow = 1.0 - 0.45 * smoothstep(0.46, 0.88, abs(eyeDir.x));
        // The brow and the lid stand between the white and the light from above: on photos it is darker the higher up
        finalCol *= mix(mix(1.10, 0.84, smoothstep(0.0, 1.0, above / max(above + below, 0.05))), 1.0, irisMask);
        // Light spreads inside the white, so even its darkest corner stays warm and never turns charcoal
        float lidShade = upperShadow * lowerShadow * sideShadow;
        finalCol *= mix(vec3(lidShade), mix(vec3(0.42, 0.35, 0.315), vec3(1.0), lidShade), 1.0 - irisMask);
        // Close to the lids the white is pink with fine vessels, and by the nose it passes into the red tissue
        finalCol *= mix(vec3(1.0), vec3(0.94, 0.82, 0.80), (1.0 - irisMask) * smoothstep(0.42, 0.78, -headDir.x * uSideSign));
        finalCol *= mix(vec3(1.0), vec3(1.0, 0.87, 0.84), (1.0 - irisMask) * exp(-max(min(above, below), 0.0) / 0.07));
        float tearLine = exp(-pow((above - 0.006) / 0.010, 2.0)) * front * smoothstep(0.70, 0.45, abs(eyeDir.x)) * (1.0 - irisMask);
        finalCol += vec3(0.110, 0.105, 0.102) * tearLine;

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
          reflectedLight.directDiffuse += min(uEyeColor * uKeyLightColor * caustic * lift * 0.11, uEyeColor * 0.22);
          // The wet film above mirrors the lamps; the white itself is dull, and the corners see lids instead of the room
          reflectedLight.directSpecular *= mix(0.60, 0.30, irisMask) * lidShade;
          // The skin of the white is loose and wet, most of all by the corners. Its small folds catch the lamp here and there
          vec2 fold = eyeDir.xy * 12.0 + uTurn * 3.0;
          vec2 tilt = vec2(valueNoise(fold * 2.0), valueNoise(fold * 2.0 + 51.0)) + 0.30 * vec2(valueNoise(fold * 4.2 + 13.0), valueNoise(fold * 4.2 + 71.0)) - 0.65;
          tilt *= mix(0.05, 1.5, smoothstep(0.44, 0.72, abs(eyeDir.x)));
          vec3 toKey = normalize((viewMatrix * vec4(uKeyLightDir, 0.0)).xyz + normalize(vViewPosition) + 1e-5);
          // A fold that leans at least as far as the lamp needs shines all over its top: lit only where it leans just so, it
          // was a small ring, like a bubble. Where the white itself nearly mirrors the lamp they would all shine at once
          vec2 need = (toKey - normal).xy;
          float far = max(length(need), 0.02), leans = dot(tilt, need) / (far * far), aside = (tilt.x * need.y - tilt.y * need.x) / far;
          float glint = smoothstep(0.72, 1.15, leans) * exp(-aside * aside / 0.05) * smoothstep(0.10, 0.30, far);
          float finePx = 1.0 - smoothstep(0.05, 0.16, vesselPx);
          reflectedLight.directSpecular += uKeyLightColor * 0.42 * glint * smoothstep(0.35, 0.75, lidShade) * finePx * smoothstep(0.50, 0.60, abs(eyeDir.x));
          reflectedLight.indirectSpecular *= 0.6 * lidShade * lidShade * (1.0 - 0.92 * irisMask);       // the iris lies behind the clear front, which does the mirroring
          // The eye lies back between the lids and sees half of the room: on photos in even light the white is about as
          // bright as the cheek
          reflectedLight.indirectDiffuse *= mix(vec3(0.84, 0.81, 0.76), vec3(0.62), irisMask);
          reflectedLight.indirectDiffuse += diffuseColor.rgb * vec3(0.27, 0.235, 0.215) * (1.0 - lidShade) * (1.0 - irisMask);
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
    uniforms.uTurn.value = (appearanceState.skinSeed ?? 0) * 1.7 + sideSign * 1.1;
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

  return {
    material,
    update,
    lids: { upper: uniforms.uLidUp.value, lower: uniforms.uLidLow.value },
    upperLid: { uGaze: uniforms.uGaze, uLidUp: uniforms.uLidUp },
    setGaze: (quat) => uniforms.uGaze.value.setFromMatrix4(gazeMatrix.makeRotationFromQuaternion(quat)),
  };
}

/**
 * Crystal-clear refractive cornea outer dome:
 * Pure black base color so ZERO diffuse veil ever clouds the pupil;
 * Schlick Fresnel alpha + premultiplied-free custom blending keeps straight-on
 * pupil razor jet-black while preserving crisp softbox catchlights and glossy rim.
 * `upperLid`: where the upper lid lies, from the eyeball inside.
 */
export function createEyeOuterMaterial(upperLid) {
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
    roughness: 0.07,
    metalness: 0.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05,
    ior: 1.376,
    reflectivity: 1.0,
    envMapIntensity: 0.75,
  });

  material.customProgramCacheKey = () => 'avatar-studio-eye-outer-v10';

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, upperLid);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vEyeLocalPos;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvEyeLocalPos = transformed;');
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform mat3 uGaze;
        uniform float uLidUp[9];
        varying vec3 vEyeLocalPos;
        // The studio's lamps are square screens of cloth, brighter in the middle, and the lashes hang into their picture
        float screenIn(vec3 r, vec3 l, vec2 size) {
          vec3 a = normalize(cross(vec3(0.12, 1.0, 0.0), l)), b = cross(l, a);
          vec2 q = vec2(dot(r, a), dot(r, b)) / size;
          vec2 e = 1.0 - smoothstep(vec2(0.72), vec2(1.12), abs(q));
          float lashes = 1.0 - 0.45 * smoothstep(-0.1, 1.0, q.y) * (0.5 + 0.5 * sin(q.x * 9.0 + q.y * 2.0 + sin(q.x * 4.0)));
          return e.x * e.y * step(0.0, dot(r, l)) * (1.0 - 0.35 * dot(q, q) * 0.5) * lashes;
        }
        `
      )
      .replace(
        '#include <lights_fragment_end>',
        /* glsl */ `
        #include <lights_fragment_end>
        {
          // A lamp without size gives a round white dot, like paint on glass
          vec3 seen = reflect(-geometryViewDir, geometryNormal);
          vec3 lamps = vec3(0.0);
          #if NUM_DIR_LIGHTS > 0
            lamps += screenIn(seen, directionalLights[0].direction, vec2(0.115, 0.165)) * vec3(0.62, 0.60, 0.57);
          #endif
          #if NUM_DIR_LIGHTS > 1
            lamps += screenIn(seen, directionalLights[1].direction, vec2(0.050, 0.145)) * vec3(0.135, 0.148, 0.168);
          #endif
          // The pale table below the face: under heavy lids it is all that shines in the eye
          lamps += screenIn(seen, normalize((viewMatrix * vec4(0.10, -0.30, 0.95, 0.0)).xyz), vec2(0.17, 0.055)) * vec3(0.23, 0.219, 0.203);
          // Close under the upper lid its edge and the lashes stand in front of the lamps: cut off by the lid instead,
          // the reflection was a hard white wedge
          vec3 headDir = uGaze * normalize(vEyeLocalPos);
          float knot = clamp((atan(headDir.x, headDir.z) / 1.0 + 1.0) * 4.0, 0.0, 7.999);
          int k0 = int(knot);
          float below = mix(uLidUp[k0], uLidUp[k0 + 1], smoothstep(0.0, 1.0, fract(knot))) - asin(clamp(headDir.y, -1.0, 1.0));
          // Round the iris the clear front bends over into the white, and a lamp there was drawn as a crooked bolt
          float away = acos(clamp(normalize(vEyeLocalPos).z, -1.0, 1.0));
          lamps *= 1.0 - 0.88 * smoothstep(0.30, 0.37, away) * (1.0 - smoothstep(0.46, 0.56, away));
          reflectedLight.directSpecular = lamps * smoothstep(0.02, 0.13, below);
          clearcoatSpecularDirect = vec3(0.0);
          // The same lamps stand in the picture of the room, too coarse to be seen this sharply
          reflectedLight.indirectSpecular = min(reflectedLight.indirectSpecular, vec3(0.05));
          clearcoatSpecularIndirect = min(clearcoatSpecularIndirect, vec3(0.05));
        }
        `
      )
      .replace(
        '#include <opaque_fragment>',
        /* glsl */ `
        // Only what the wet surface mirrors, no light of its own
        float ndv = clamp(dot(normalize(normal), normalize(vViewPosition)), 0.0, 1.0);
        float fres = pow(1.0 - ndv, 5.0);
        float peak = max(outgoingLight.r, max(outgoingLight.g, outgoingLight.b));
        // The room is a faint veil, the lamps are clear
        vec3 mirrored = outgoingLight * mix(0.08, 1.0, smoothstep(0.08, 0.45, peak));
        // In the corners the lids stand between the eye and the room
        mirrored *= 1.0 - 0.92 * smoothstep(0.30, 0.62, 1.0 - ndv);
        // Hardly dark at all: a stronger rim turned the white of the eye charcoal towards the corners
        gl_FragColor = vec4(mirrored, mix(0.015, 0.10, fres));
        `
      );
  };

  function update() {}

  return { material, update };
}
