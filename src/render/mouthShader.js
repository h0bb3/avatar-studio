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

export function createTeethGumsMaterial(opts = {}) {
  const uniforms = {
    uEnamelColor: { value: new THREE.Color(opts.enamelColor || '#e4dcd0') },
    uGumColor: { value: new THREE.Color(opts.gumColor || '#b0565c') },
    uJawOpen: { value: 0.0 },
  };

  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.24,
    metalness: 0.0,
    clearcoat: 0.85,
    clearcoatRoughness: 0.14,
    ior: 1.62,
    envMapIntensity: 0.95,
  });

  material.customProgramCacheKey = () => 'avatar-studio-teeth-gums-v1';

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        attribute float toothMask;
        varying float vToothMask;
        varying vec3 vToothObjPos;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vToothMask = toothMask;
        vToothObjPos = transformed;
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
        varying float vToothMask;
        varying vec3 vToothObjPos;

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
        float tm = smoothstep(0.25, 0.75, vToothMask);

        // Subtle enamel warmth near gumline & cool translucent ivory at incisal edges
        float distFromEdge = abs(vToothObjPos.y - 0.2315);
        float cervical = smoothstep(0.002, 0.011, distFromEdge);
        float perikymata = sin(vToothObjPos.y * 2200.0) * 0.018;
        float ridge = sin(vToothObjPos.x * 1650.0) * 0.025;
        vec3 enamel = mix(
          uEnamelColor * vec3(0.95, 0.97, 1.02),
          uEnamelColor * vec3(1.02, 0.94, 0.80),
          cervical * 0.52
        );
        enamel *= 1.0 + perikymata + ridge;
        // Subtle crevice darkening where tooth meets gum
        float gumSeam = 1.0 - smoothstep(0.0, 0.22, abs(vToothMask - 0.5));
        enamel *= 1.0 - gumSeam * 0.18;

        // Healthy stippled wet oral mucosa gums
        float stipple = toothNoise(vToothObjPos.xz * 780.0 + vToothObjPos.y * 500.0) - 0.5;
        vec3 gum = uGumColor * (1.0 + stipple * 0.12);
        gum = mix(gum, gum * vec3(0.76, 0.58, 0.62), gumSeam * 0.35);

        vec3 col = mix(gum, enamel, tm);

        // Seat teeth naturally inside dark mouth cavity (front incisors brighter, molars deeper shadow)
        float cavityDepth = smoothstep(0.122, 0.088, vToothObjPos.z);
        float openLift = mix(0.25, 0.92, smoothstep(0.0, 0.6, uJawOpen));
        col *= mix(1.0, mix(0.16, 0.36, openLift), cavityDepth * 0.88);
        // Very slight upper-lip cast shadow darkening upper tooth crowns subtly
        float upperShade = smoothstep(0.232, 0.244, vToothObjPos.y);
        col *= 1.0 - upperShade * (1.0 - openLift * 0.65) * 0.22;

        diffuseColor.rgb = col;
        `
      )
      .replace(
        '#include <roughnessmap_fragment>',
        /* glsl */ `
        float roughnessFactor = mix(0.36, 0.20, smoothstep(0.25, 0.75, vToothMask));
        `
      );
  };

  function update(exprState = null) {
    if (exprState) {
      uniforms.uJawOpen.value = exprVal(exprState, 'jaw_drop');
    }
  }

  return { material, update };
}

export function createTongueMaterial(opts = {}) {
  const uniforms = {
    uTongueColor: { value: new THREE.Color(opts.tongueColor || '#ae555a') },
  };

  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.36,
    metalness: 0.0,
    clearcoat: 0.55,
    clearcoatRoughness: 0.28,
    sheen: 0.18,
    sheenRoughness: 0.6,
    sheenColor: new THREE.Color('#df9095'),
    envMapIntensity: 0.8,
  });

  material.customProgramCacheKey = () => 'avatar-studio-tongue-v1';

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        varying vec3 vTonguePos;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vTonguePos = transformed;
        `
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform vec3 uTongueColor;
        varying vec3 vTonguePos;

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
        `
      )
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
        #include <color_fragment>
        // Dorsal midline groove & organic papillae variation
        float groove = exp(-pow(vTonguePos.x / 0.0045, 2.0)) * smoothstep(0.065, 0.105, vTonguePos.z);
        float pap = tNoise(vTonguePos.xz * 650.0) * 0.6 + tNoise(vTonguePos.xz * 1450.0) * 0.4;
        float depthDark = smoothstep(0.114, 0.062, vTonguePos.z);

        vec3 col = uTongueColor * (0.86 + pap * 0.28);
        // Slightly paler pink dorsal surface, deeper ruby underside/groove
        col = mix(col, col * vec3(1.12, 0.98, 1.0), smoothstep(0.224, 0.236, vTonguePos.y) * 0.35);
        col *= 1.0 - groove * 0.30;
        col *= mix(1.0, 0.28, depthDark * 0.85);
        diffuseColor.rgb = col;
        `
      )
      .replace(
        '#include <normal_fragment_maps>',
        /* glsl */ `
        #include <normal_fragment_maps>
        {
          // Subtle moist papillae micro-bump via screen-space derivatives
          float pH = tNoise(vTonguePos.xz * 1100.0) * 0.55 + tNoise(vTonguePos.xz * 2200.0) * 0.45;
          vec3 sx = dFdx(-vViewPosition);
          vec3 sy = dFdy(-vViewPosition);
          vec3 r1 = cross(sy, normal);
          vec3 r2 = cross(normal, sx);
          float det = dot(sx, r1);
          if (abs(det) > 1e-10) {
            vec3 grad = sign(det) * (dFdx(pH) * r1 + dFdy(pH) * r2);
            normal = normalize(abs(det) * normal - 0.0005 * grad);
          }
        }
        `
      );
  };

  function update() {
    // Reserved for future tongue moisture/color controls
  }

  return { material, update };
}
