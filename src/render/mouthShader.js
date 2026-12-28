/**
 * Photorealistic teeth, gums, and tongue shaders.
 * Teeth/gums material blends via GNM vertex attribute `toothMask` (1.0 = enamel, 0.0 = gums).
 * Tongue material provides moist organic papillae micro-relief and midline groove.
 */
import * as THREE from 'three';

function exprVal(expr, name) {
  if (!expr) return 0;
  const v = expr[name];
  return typeof v === 'number' && Number.isFinite(v) ? THREE.MathUtils.clamp(v, 0, 1) : 0;
}

const WHITE = new THREE.Color('#c6bfb1'), YELLOW = new THREE.Color('#a0855c');

export function createTeethGumsMaterial(opts = {}) {
  const uniforms = {
    uEnamelColor: { value: new THREE.Color() },
    uGumColor: { value: new THREE.Color(opts.gumColor || '#9c5552') },
    uJawOpen: { value: 0.0 },
    uLipShade: { value: 1.0 },
  };

  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.28,
    metalness: 0.0,
    clearcoat: 0.42,
    clearcoatRoughness: 0.18,
    ior: 1.56,
    envMapIntensity: 0.72,
  });

  material.customProgramCacheKey = () => 'avatar-studio-teeth-gums-v6';

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        attribute float toothMask;
        attribute vec3 aTooth; // across the tooth, from gum to edge, which tooth
        varying vec3 vTooth;
        attribute vec3 aRestPos;
        varying float vToothMask;
        varying vec3 vRestPos;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vToothMask = toothMask;
        vTooth = aTooth;
        vRestPos = aRestPos;
        `
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform vec3 uEnamelColor;
        uniform vec3 uGumColor;
        uniform float uJawOpen;
        uniform float uLipShade;
        varying float vToothMask;
        varying vec3 vRestPos;
        varying vec3 vTooth;

        // The mesh ends each tooth in a few straight edges; the gum is drawn over them in an arch
        float enamelMask() {
          float line = 0.07 + 0.30 * pow(min(abs(vTooth.x), 1.1), 2.6);
          return smoothstep(0.25, 0.75, vToothMask) * smoothstep(-0.03, 0.03, vTooth.y - line);
        }

        float toothHash(vec2 p) {
          p = fract(p * vec2(123.34, 456.21));
          p += dot(p, p + 45.32);
          return fract(p.x * p.y);
        }

        float toothNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(toothHash(i), toothHash(i + vec2(1.0, 0.0)), u.x),
            mix(toothHash(i + vec2(0.0, 1.0)), toothHash(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }
        `
      )
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
        #include <color_fragment>
        float tm = enamelMask();
        float frontVis = smoothstep(0.088, 0.118, vRestPos.z);

        // Subtle enamel warmth near gumline & cool translucent ivory at incisal edges
        float cervical = smoothstep(0.75, 0.05, vTooth.y);
        float own = floor(vTooth.z + 0.5);
        float cloud = toothNoise(vec2(vTooth.x * 1.7 + own * 7.3, vTooth.y * 3.1)) - 0.5;
        vec3 enamel = mix(
          uEnamelColor * vec3(0.96, 0.97, 1.01),
          uEnamelColor * vec3(1.02, 0.94, 0.80),
          cervical * 0.52
        );
        enamel *= 1.0 + cloud * 0.08;
        // The edge lets light through into the dark mouth
        enamel = mix(enamel, enamel * vec3(0.74, 0.78, 0.84), smoothstep(0.80, 1.0, vTooth.y) * 0.7);
        // Teeth shade each other where they meet
        enamel *= mix(vec3(1.0), vec3(0.42, 0.33, 0.27), smoothstep(0.78, 1.04, abs(vTooth.x)) * 0.75);
        // Subtle crevice darkening where tooth meets gum
        float gumSeam = 1.0 - smoothstep(0.0, 0.22, abs(tm - 0.5));
        enamel *= 1.0 - gumSeam * 0.18;

        // Healthy stippled wet oral mucosa gums (smoothly filtered to avoid shimmer)
        vec2 stipUv = vRestPos.xz * 420.0 + vRestPos.y * 280.0;
        float stipFw = max(fwidth(stipUv.x), fwidth(stipUv.y));
        float stipple = mix(toothNoise(stipUv) - 0.5, 0.0, smoothstep(0.3, 0.85, stipFw));
        vec3 gum = uGumColor * (1.0 + stipple * 0.10);
        gum = mix(gum, gum * vec3(0.76, 0.58, 0.62), gumSeam * 0.35);

        vec3 col = mix(gum, enamel, tm);

        // Seat teeth naturally inside deep warm oral cavity (front incisors lit, molars shaded — never metallic!)
        float openLift = mix(0.22, 0.88, smoothstep(0.0, 0.6, uJawOpen));
        vec3 cavityTint = mix(vec3(0.16, 0.07, 0.06), vec3(0.44, 0.30, 0.26), openLift);
        col = mix(col * cavityTint, col, mix(0.20, 1.0, frontVis));
        // Every tooth is its own shade, and the row darkens towards the corners of the mouth
        col *= mix(vec3(1.0), mix(vec3(0.88, 0.85, 0.79), vec3(1.03), toothHash(vec2(own * 0.37, 3.1))), tm);
        col *= 1.0 - 0.45 * smoothstep(0.010, 0.026, abs(vRestPos.x));
        // Slight upper-lip cast shadow darkening upper tooth crowns subtly
        float upperShade = smoothstep(0.232, 0.244, vRestPos.y);
        col *= 1.0 - upperShade * (1.0 - openLift * 0.65) * 0.22;

        diffuseColor.rgb = col;
        `
      )
      .replace(
        '#include <roughnessmap_fragment>',
        /* glsl */ `
        float frontVisR = smoothstep(0.088, 0.118, vRestPos.z);
        float tmR = enamelMask();
        float roughnessFactor = mix(0.38, 0.34, tmR);
        roughnessFactor = mix(0.78, roughnessFactor, frontVisR);
        `
      )
      .replace(
        '#include <lights_fragment_begin>',
        // Light spreads inside enamel: the lip's cast shadow is no hard line across the teeth
        THREE.ShaderChunk.lights_fragment_begin.replaceAll('LightShadow.shadowIntensity', 'LightShadow.shadowIntensity * 0.35'),
      )
      .replace(
        '#include <lights_physical_fragment>',
        /* glsl */ `
        #include <lights_physical_fragment>
        {
          float frontVisL = smoothstep(0.088, 0.118, vRestPos.z);
          float tmL = enamelMask();
          #ifdef USE_CLEARCOAT
            material.clearcoat = mix(0.22, 0.42, tmL) * frontVisL;
            material.clearcoatRoughness = clamp(mix(0.32, 0.18, tmL) + (1.0 - frontVisL) * 0.45 + geometryRoughness, 0.0525, 1.0);
          #endif
        }
        `
      )
      .replace(
        '#include <lights_fragment_end>',
        /* glsl */ `
        #include <lights_fragment_end>
        {
          float frontVisS = smoothstep(0.088, 0.118, vRestPos.z);
          float tmS = enamelMask();
          // Gate specular/env reflections behind premolars so molars look like shaded wet enamel, never chrome
          reflectedLight.directSpecular *= frontVisS;
          reflectedLight.indirectSpecular *= frontVisS * frontVisS;
          // Behind lips that hardly part there is almost no light
          reflectedLight.directDiffuse *= uLipShade;
          reflectedLight.indirectDiffuse *= uLipShade;
          reflectedLight.directSpecular *= uLipShade * uLipShade;
          reflectedLight.indirectSpecular *= uLipShade * uLipShade;
          // Light bounces about in the wet mouth, so no side of a tooth is black
          reflectedLight.indirectDiffuse += diffuseColor.rgb * vec3(0.13, 0.092, 0.080) * uLipShade * mix(0.45, 1.0, frontVisS);
          // Subtle ivory subsurface warmth on front enamel
          float openLiftS = mix(0.35, 1.0, smoothstep(0.0, 0.6, uJawOpen));
          reflectedLight.directDiffuse += diffuseColor.rgb * vec3(1.0, 0.76, 0.58) * tmS * frontVisS * 0.065 * openLiftS * uLipShade;
        }
        `
      );
  };

  /** `lipsApart`: how much further apart the lips are than at rest, in metres. `shade`: white 0 to yellow 1. */
  function update(exprState = null, lipsApart = 1, shade = 0.4) {
    uniforms.uEnamelColor.value.copy(WHITE).lerp(YELLOW, THREE.MathUtils.clamp(shade, 0, 1));
    uniforms.uLipShade.value = THREE.MathUtils.lerp(0.10, 1, THREE.MathUtils.smoothstep(lipsApart, 0.0015, 0.009));
    if (exprState) {
      uniforms.uJawOpen.value = exprVal(exprState, 'jaw_drop');
    }
  }

  return { material, update, enamel: () => uniforms.uEnamelColor.value.clone() };
}

export function createTongueMaterial(opts = {}) {
  const uniforms = {
    uTongueColor: { value: new THREE.Color(opts.tongueColor || '#7d4540') },
  };

  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.54,
    metalness: 0.0,
    clearcoat: 0.22,
    clearcoatRoughness: 0.48,
    sheen: 0.18,
    sheenRoughness: 0.65,
    sheenColor: new THREE.Color('#df9095'),
    envMapIntensity: 0.45,
  });

  material.customProgramCacheKey = () => 'avatar-studio-tongue-v4';

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        attribute vec3 aRestPos;
        varying vec3 vRestPos;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vRestPos = aRestPos;
        `
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform vec3 uTongueColor;
        varying vec3 vRestPos;

        float tHash(vec2 p) {
          p = fract(p * vec2(127.1, 311.7));
          p += dot(p, p + 34.5);
          return fract(p.x * p.y);
        }

        float tNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(tHash(i), tHash(i + vec2(1.0, 0.0)), u.x),
            mix(tHash(i + vec2(0.0, 1.0)), tHash(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }

        // Smooth fwidth-antialiased papillae noise (zero pixel shimmer at any distance)
        float aaPapillae(vec2 p, float freq) {
          vec2 sp = p * freq;
          float fw = max(fwidth(sp.x), fwidth(sp.y));
          float n = tNoise(sp);
          return mix(n, 0.5, smoothstep(0.25, 0.85, fw));
        }
        `
      )
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
        #include <color_fragment>
        // Dorsal midline groove & smooth antialiased organic papillae variation
        float groove = exp(-pow(vRestPos.x / 0.0045, 2.0)) * smoothstep(0.065, 0.105, vRestPos.z);
        float pap = aaPapillae(vRestPos.xz, 280.0) * 0.62 + aaPapillae(vRestPos.xz + vec2(0.13, 0.27), 520.0) * 0.38;
        float depthDark = smoothstep(0.114, 0.062, vRestPos.z);

        vec3 col = uTongueColor * (0.72 + pap * 0.50);
        // Thin pale coating on the back, darker towards the edges where the teeth shade it
        col = mix(col, vec3(0.42, 0.27, 0.25), 0.28 * tNoise(vRestPos.xz * 160.0) * smoothstep(0.014, 0.004, abs(vRestPos.x)));
        col *= 1.0 - 0.72 * smoothstep(0.005, 0.020, abs(vRestPos.x));
        // Slightly paler pink dorsal surface, deeper ruby underside/groove
        col = mix(col, col * vec3(1.12, 0.98, 1.0), smoothstep(0.224, 0.236, vRestPos.y) * 0.35);
        col *= 1.0 - groove * 0.28;
        col *= mix(1.0, 0.26, depthDark * 0.85);
        diffuseColor.rgb = col;
        `
      )
      .replace(
        '#include <normal_fragment_maps>',
        /* glsl */ `
        #include <normal_fragment_maps>
        {
          // Smooth fwidth-antialiased moist papillae micro-bump via screen-space derivatives
          float pH = aaPapillae(vRestPos.xz, 320.0) * 0.60 + aaPapillae(vRestPos.xz + vec2(0.19, 0.41), 580.0) * 0.40;
          vec3 sx = dFdx(-vViewPosition);
          vec3 sy = dFdy(-vViewPosition);
          vec3 r1 = cross(sy, normal);
          vec3 r2 = cross(normal, sx);
          float det = dot(sx, r1);
          if (abs(det) > 1e-10) {
            vec3 grad = sign(det) * (dFdx(pH) * r1 + dFdy(pH) * r2);
            normal = normalize(abs(det) * normal - 0.00035 * grad);
          }
        }
        `
      )
      .replace(
        '#include <lights_fragment_end>',
        /* glsl */ `
        #include <lights_fragment_end>
        {
          // Gate tongue specular by oral cavity depth to kill hard white specular streaks inside mouth
          float tFront = smoothstep(0.088, 0.128, vRestPos.z);
          reflectedLight.directSpecular *= tFront;
          reflectedLight.indirectSpecular *= tFront * 0.65;
        }
        `
      );
  };

  function update() {
    // Reserved for future tongue moisture/color controls
  }

  return { material, update };
}
