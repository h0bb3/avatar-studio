/**
 * Studio lighting, procedural softbox HDRI environment, shadow rig, and WebGL2 renderer.
 * Designed for crisp skin/eye catchlights and clean SwiftShader WebGL2 compatibility.
 */
import * as THREE from 'three';

// The key is a softbox, not a point: a shadow is sharp where it touches its
// caster and widens with the distance to it. three.js ignores shadow.radius for
// PCFSoftShadowMap, so its lookup is replaced here. `shadowRadius` is the size of
// the softbox seen from the head (its tangent) times 100.
THREE.ShaderChunk.shadowmap_pars_fragment = THREE.ShaderChunk.shadowmap_pars_fragment.replace(
  'float getShadow(',
  /* glsl */ `
  #ifdef SHADOW_LEANS
    uniform mat4 directionalShadowMatrix[ NUM_DIR_LIGHT_SHADOWS ];
  #endif
  float softboxShadow( sampler2D map, vec2 mapSize, float bias, float softbox, vec4 coord ) {
    vec3 p = coord.xyz / coord.w;
    if ( p.z > 1.0 || any( lessThan( p.xy, vec2( 0.0 ) ) ) || any( greaterThan( p.xy, vec2( 1.0 ) ) ) ) return 1.0;
    p.z += bias;
    // Depth range over map width, both set in createStudioScene.
    float deep = SHADOW_DEPTH / SHADOW_WIDTH;
    // Skin that leans away from the lamp lies deeper on one side of the disc looked up below. Measured against one
    // depth it shaded itself there, and a cheek got a dark edge from cheekbone to jaw, like one that sags.
    // The lean comes from the smooth normal: measured on the triangles it jumps from one to the next where the skin
    // turns past the lamp, and the shadow under the jaw got a ragged edge with pale spots.
    vec2 lean = vec2( 0.0 ), aside = vec2( 0.0 );
    #ifdef SHADOW_LEANS
      // Across, up and into the lamp's map, each as long as a metre is in the map; and the normal along them
      mat3 axes = transpose( mat3( directionalShadowMatrix[ 0 ] ) );
      vec3 size = vec3( length( axes[ 0 ] ), length( axes[ 1 ] ), length( axes[ 2 ] ) );
      vec3 n = inverseTransformDirection( vNormal, viewMatrix );
      vec2 away = vec2( dot( n, axes[ 0 ] ), dot( n, axes[ 1 ] ) );
      float facing = - dot( n, axes[ 2 ] ) / size.z;
      lean = away / ( size.xy * size.xy ) * size.z / max( facing, 0.25 );
      // The light that still reaches skin turned away (litSkin) comes in over its own horizon, so look past that
      aside = away / size.z * 0.18 * max( 0.3 - facing, 0.0 );
    #endif
    float turn = 6.2831853 * fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) );
    float spread = softbox * 0.01 * deep;
    float reach = clamp( spread * 0.03, 2.0 / mapSize.x, 0.013 );
    float sum = 0.0;
    float hits = 0.0;
    for ( int i = 0; i < 32; i ++ ) {
      float a = float( i ) * 2.3999632 + turn;
      vec2 to = reach * sqrt( ( float( i ) + 0.5 ) / 32.0 ) * vec2( cos( a ), sin( a ) );
      float over = p.z + min( dot( lean, to ), 0.0 ) - unpackRGBAToDepth( texture2D( map, p.xy + to ) );
      if ( over > 0.0 ) { sum += over; hits += 1.0; }
    }
    if ( hits < 0.5 ) return 1.0;
    float gap = sum / hits;
    float width = clamp( gap * spread, 1.5 / mapSize.x, 0.02 );
    vec2 middle = gap * aside;
    middle *= min( 1.0, 0.6 * width / max( length( middle ), 1e-6 ) ); // or light leaks in far behind the jaw
    float lit = 0.0;
    for ( int i = 0; i < 24; i ++ ) {
      float a = float( i ) * 2.3999632 + turn;
      vec2 to = middle + width * sqrt( ( float( i ) + 0.5 ) / 24.0 ) * vec2( cos( a ), sin( a ) );
      lit += step( p.z + min( dot( lean, to ), 0.0 ), unpackRGBAToDepth( texture2D( map, p.xy + to ) ) );
    }
    // Few hits means a thin wire: fade it instead of leaving dots.
    return mix( 1.0, lit / 24.0, min( hits / 3.0, 1.0 ) );
  }

  float getShadow(`,
).replace(
  'float shadow = 1.0;',
  `#if defined( SHADOWMAP_TYPE_PCF_SOFT )
    return mix( 1.0, softboxShadow( shadowMap, shadowMapSize, shadowBias, shadowRadius, shadowCoord ), shadowIntensity );
  #endif
  float shadow = 1.0;`,
).replaceAll('SHADOW_DEPTH', '2.7').replaceAll('SHADOW_WIDTH', '0.52');

export const LIGHTING_PRESETS = {
  studioSoft: {
    label: 'Studio Soft',
    keyAzimuth: 32,
    keyElevation: 24,
    keyIntensity: 2.38,
    keyColor: '#fff4e6',
    fillIntensity: 1.02,
    fillColor: '#d4e3ff',
    rimIntensity: 1.55,
    rimColor: '#e2ecff',
    envIntensity: 0.85,
    exposure: 1.04,
    backdropColor: '#1d222b',
    backdropAccent: '#303949',
  },
  rembrandt: {
    label: 'Rembrandt',
    keyAzimuth: -48,
    keyElevation: 30,
    keyIntensity: 3.35,
    keyColor: '#ffe7c7',
    fillIntensity: 0.34,
    fillColor: '#9cb8e8',
    rimIntensity: 1.25,
    rimColor: '#ffdcb3',
    envIntensity: 0.52,
    exposure: 1.08,
    backdropColor: '#141214',
    backdropAccent: '#2b2421',
  },
  windowDaylight: {
    label: 'Window Daylight',
    keyAzimuth: 58,
    keyElevation: 20,
    keyIntensity: 2.85,
    keyColor: '#f5f9ff',
    fillIntensity: 0.92,
    fillColor: '#dbe9ff',
    rimIntensity: 0.85,
    rimColor: '#fff2df',
    envIntensity: 1.05,
    exposure: 0.98,
    backdropColor: '#252b34',
    backdropAccent: '#465264',
  },
  dramaticRim: {
    label: 'Dramatic Rim',
    keyAzimuth: 118,
    keyElevation: 16,
    keyIntensity: 2.4,
    keyColor: '#fff0dd',
    fillIntensity: 0.28,
    fillColor: '#8ba6d8',
    rimIntensity: 3.2,
    rimColor: '#bdd9ff',
    envIntensity: 0.42,
    exposure: 1.12,
    backdropColor: '#0e1015',
    backdropAccent: '#1f2836',
  },
  neutralFlat: {
    label: 'Neutral Flat',
    keyAzimuth: 12,
    keyElevation: 18,
    keyIntensity: 1.85,
    keyColor: '#ffffff',
    fillIntensity: 1.15,
    fillColor: '#f2f4f8',
    rimIntensity: 0.75,
    rimColor: '#f5f7fa',
    envIntensity: 0.95,
    exposure: 1.0,
    backdropColor: '#2a2d34',
    backdropAccent: '#3c404a',
  },
};

const BUST_CENTER = new THREE.Vector3(0, 0.255, 0.02);

function sphericalDir(azimuthDeg, elevationDeg, out = new THREE.Vector3()) {
  const az = THREE.MathUtils.degToRad(azimuthDeg);
  const el = THREE.MathUtils.degToRad(elevationDeg);
  const cosEl = Math.cos(el);
  return out.set(Math.sin(az) * cosEl, Math.sin(el), Math.cos(az) * cosEl).normalize();
}

/**
 * Create a smooth feathered softbox panel material with linear HDR intensity.
 */
function createSoftboxPanel(colorHex, intensity, width, height, feather = 0.28, round = false) {
  const col = new THREE.Color(colorHex).multiplyScalar(intensity);
  const mat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    depthWrite: false,
    toneMapped: false,
    uniforms: {
      uColor: { value: col },
      uFeather: { value: feather },
      uRound: { value: round ? 1 : 0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uFeather;
      uniform float uRound;
      varying vec2 vUv;
      void main() {
        vec2 d = abs(vUv - 0.5) * 2.0;
        float r = mix(max(d.x, d.y), length(d), uRound);
        float edge = 1.0 - smoothstep(1.0 - uFeather, 1.0, r);
        float core = 1.0 - 0.22 * dot(d, d);
        float corner = 1.0 - smoothstep(0.92, 1.38, length(d));
        gl_FragColor = vec4(uColor * edge * core * mix(0.65, 1.0, corner), 1.0);
      }
    `,
  });
  return new THREE.Mesh(new THREE.PlaneGeometry(width, height), mat);
}

/**
 * Generate a procedural studio softbox HDRI environment map using PMREMGenerator.
 * Gives sharp natural catchlights on cornea domes, wet lips, and skin sheen.
 */
function buildStudioEnvironment(pmrem) {
  const envScene = new THREE.Scene();

  // Subtle dark studio gradient room shell
  const roomGeo = new THREE.SphereGeometry(20, 32, 20);
  const roomMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    toneMapped: false,
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        float h = vDir.y * 0.5 + 0.5;
        vec3 floorCol = vec3(0.035, 0.038, 0.045);
        vec3 wallCol  = vec3(0.075, 0.082, 0.098);
        vec3 ceilCol  = vec3(0.145, 0.160, 0.190);
        vec3 col = mix(floorCol, wallCol, smoothstep(0.28, 0.54, h));
        col = mix(col, ceilCol, smoothstep(0.54, 0.96, h));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  envScene.add(new THREE.Mesh(roomGeo, roomMat));

  // Primary warm octabox key (upper front-right catchlight)
  const keyBox = createSoftboxPanel('#fff4e4', 6.4, 4.4, 4.4, 0.22, true); // an octabox: round in the eyes
  keyBox.position.set(4.5, 3.4, 6.2);
  keyBox.lookAt(0, 0, 0);
  envScene.add(keyBox);

  // Cool large window fill panel (left)
  const fillWindow = createSoftboxPanel('#dfe9fb', 1.5, 6.5, 5.2, 0.7);
  fillWindow.position.set(-6.5, 1.6, 4.2);
  fillWindow.lookAt(0, 0, 0);
  envScene.add(fillWindow);

  // Overhead soft silk diffuser strip
  const topStrip = createSoftboxPanel('#eef3ff', 2.2, 7.2, 2.6, 0.38);
  topStrip.position.set(0, 7.8, 1.5);
  topStrip.lookAt(0, 0, 0);
  envScene.add(topStrip);

  // Back-left crisp rim strip light
  const rimLeft = createSoftboxPanel('#dceaff', 4.4, 1.8, 6.0, 0.34);
  rimLeft.position.set(-5.2, 2.5, -5.2);
  rimLeft.lookAt(0, 0, 0);
  envScene.add(rimLeft);

  // Back-right subtle warm hair/edge kicker
  const rimRight = createSoftboxPanel('#ffe8cc', 2.6, 1.6, 5.0, 0.36);
  rimRight.position.set(5.6, 2.2, -5.5);
  rimRight.lookAt(0, 0, 0);
  envScene.add(rimRight);

  // Subtle neutral chin bounce card below to keep sub-nose/chin shadows alive
  const bounceCard = createSoftboxPanel('#dde0e6', 0.48, 5.5, 3.5, 0.45);
  bounceCard.position.set(0, -4.5, 3.5);
  bounceCard.lookAt(0, 0, 0);
  envScene.add(bounceCard);

  const renderTarget = pmrem.fromScene(envScene, 0.025);

  // Dispose temporary geometry/materials
  envScene.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
  });

  return renderTarget;
}

/**
 * Create a smooth radial studio backdrop dome with subtle anti-banding dithering.
 */
function createBackdropDome(colorHex, accentHex) {
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uBaseColor: { value: new THREE.Color(colorHex) },
      uAccentColor: { value: new THREE.Color(accentHex) },
      uKeyDir: { value: new THREE.Vector3(0.45, 0.35, 0.82).normalize() },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldDir = normalize(position);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uBaseColor;
      uniform vec3 uAccentColor;
      uniform vec3 uKeyDir;
      varying vec3 vWorldDir;

      // Subtle screen-space hash to prevent 8-bit dark studio banding
      float hash12(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
      }

      void main() {
        vec3 d = normalize(vWorldDir);
        // Gentle studio spotlight pool behind the subject regardless of orbit angle
        float horizon = exp(-pow((d.y - 0.06) * 2.15, 2.0));
        float backGlow = pow(max(0.0, dot(d, normalize(vec3(-uKeyDir.x * 0.45, 0.18, -0.88)))), 3.0);
        float vertical = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);

        vec3 darkEdge = uBaseColor * mix(0.62, 0.88, vertical);
        vec3 mid = mix(darkEdge, uBaseColor * 1.18, horizon * 0.65);
        vec3 col = mix(mid, uAccentColor, clamp(horizon * 0.52 + backGlow * 0.34, 0.0, 0.85));

        // Dither +/- 0.5/255
        col += (hash12(gl_FragCoord.xy) - 0.5) / 255.0;
        gl_FragColor = vec4(col, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(8, 32, 24), mat);
  mesh.name = 'StudioBackdropDome';
  mesh.renderOrder = -10;
  return mesh;
}

export function createStudioScene(canvas, opts = {}) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    preserveDrawingBuffer: true,
    powerPreference: 'high-performance',
    alpha: false,
  });

  const dpr = Math.min(window.devicePixelRatio || 1, opts.maxPixelRatio || 2);
  renderer.setPixelRatio(dpr);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = LIGHTING_PRESETS.studioSoft.exposure;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(LIGHTING_PRESETS.studioSoft.backdropColor);

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envTarget = buildStudioEnvironment(pmrem);
  scene.environment = envTarget.texture;
  // A lost graphics context takes the drawn surroundings with it, and the face goes dark and hard
  renderer.domElement.addEventListener('webglcontextrestored', () => {
    scene.environment = buildStudioEnvironment(new THREE.PMREMGenerator(renderer)).texture;
  });
  scene.environmentIntensity = LIGHTING_PRESETS.studioSoft.envIntensity;

  const backdropDome = createBackdropDome(
    LIGHTING_PRESETS.studioSoft.backdropColor,
    LIGHTING_PRESETS.studioSoft.backdropAccent
  );
  scene.add(backdropDome);

  // Key directional light with razor-tight shadow frustum fitted around the 0.4 m bust
  const keyLight = new THREE.DirectionalLight(
    LIGHTING_PRESETS.studioSoft.keyColor,
    LIGHTING_PRESETS.studioSoft.keyIntensity
  );
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 3.2;
  keyLight.shadow.camera.left = -0.26;
  keyLight.shadow.camera.right = 0.26;
  keyLight.shadow.camera.top = 0.28;
  keyLight.shadow.camera.bottom = -0.26;
  keyLight.shadow.bias = -0.00025;
  keyLight.shadow.normalBias = 0.0032;
  keyLight.shadow.radius = 16;
  keyLight.target.position.copy(BUST_CENTER);
  scene.add(keyLight);
  scene.add(keyLight.target);

  // Cool sky/window fill light (opposite front hemisphere, shadowless for velvety wrap)
  const fillLight = new THREE.DirectionalLight(
    LIGHTING_PRESETS.studioSoft.fillColor,
    LIGHTING_PRESETS.studioSoft.fillIntensity
  );
  fillLight.target.position.copy(BUST_CENTER);
  scene.add(fillLight);
  scene.add(fillLight.target);

  // Crisp studio rim/edge kicker separating head & hair silhouette from dark backdrop
  const rimLight = new THREE.DirectionalLight(
    LIGHTING_PRESETS.studioSoft.rimColor,
    LIGHTING_PRESETS.studioSoft.rimIntensity
  );
  rimLight.target.position.copy(BUST_CENTER);
  scene.add(rimLight);
  scene.add(rimLight.target);

  // Very gentle hemisphere ambient floor so shadow crevices never crush to pure black
  const hemiLight = new THREE.HemisphereLight('#dce6f5', '#2a2220', 0.30);
  scene.add(hemiLight);

  // Reusable scratch vector
  const _dir = new THREE.Vector3();
  const keyDir = new THREE.Vector3(0.45, 0.35, 0.82).normalize();

  function applyLighting(studioState = {}) {
    const presetName = studioState.lightingPreset || 'studioSoft';
    const base = LIGHTING_PRESETS[presetName] || LIGHTING_PRESETS.studioSoft;

    const keyAz = studioState.keyAzimuth ?? base.keyAzimuth;
    const keyEl = studioState.keyElevation ?? base.keyElevation;
    const keyInt = studioState.keyIntensity ?? base.keyIntensity;
    const keyCol = studioState.keyColor ?? base.keyColor;
    const fillInt = studioState.fillIntensity ?? base.fillIntensity;
    const fillCol = studioState.fillColor ?? base.fillColor;
    const rimInt = studioState.rimIntensity ?? base.rimIntensity;
    const rimCol = studioState.rimColor ?? base.rimColor;
    const envInt = studioState.envIntensity ?? base.envIntensity;
    const exposure = studioState.exposure ?? base.exposure;
    const bgHex = studioState.backdropColor ?? studioState.backdrop ?? base.backdropColor;
    // The accent of a lighting preset belongs to its own backdrop; any other gets one from its color
    const bgAccent = studioState.backdropAccent ?? (bgHex === base.backdropColor ? base.backdropAccent : null);

    // Position key light on unit-ish studio rig (distance = 1.6 m)
    sphericalDir(keyAz, keyEl, keyDir);
    keyLight.position.copy(BUST_CENTER).addScaledVector(keyDir, 1.6);
    keyLight.color.set(keyCol);
    keyLight.intensity = keyInt;

    // Fill sits roughly opposite key azimuth on the front side
    const fillAz = keyAz >= 0 ? keyAz - 82 : keyAz + 82;
    sphericalDir(fillAz, 8, _dir);
    fillLight.position.copy(BUST_CENTER).addScaledVector(_dir, 1.8);
    fillLight.color.set(fillCol);
    fillLight.intensity = fillInt;

    // Rim sits behind opposite the key to carve crisp silhouette separation
    const rimAz = keyAz >= 0 ? keyAz - 165 : keyAz + 165;
    sphericalDir(rimAz, 28, _dir);
    rimLight.position.copy(BUST_CENTER).addScaledVector(_dir, 1.7);
    rimLight.color.set(rimCol);
    rimLight.intensity = rimInt;

    // Slight hemisphere balance response
    hemiLight.intensity = 0.16 + envInt * 0.18;

    scene.environmentIntensity = envInt;
    renderer.toneMappingExposure = exposure;

    backdropDome.material.uniforms.uKeyDir.value.copy(keyDir);
    setBackdrop(bgHex, bgAccent);

    return keyDir;
  }

  function setBackdrop(hex, accentHex) {
    if (!hex) return;
    const baseCol = new THREE.Color(hex);
    scene.background.copy(baseCol);
    backdropDome.material.uniforms.uBaseColor.value.copy(baseCol);
    if (accentHex) {
      backdropDome.material.uniforms.uAccentColor.value.set(accentHex);
    } else {
      // Derive a tasteful lifted studio spotlight accent from base backdrop color
      const hsl = { h: 0, s: 0, l: 0 };
      baseCol.getHSL(hsl);
      const acc = new THREE.Color().setHSL(
        hsl.h,
        Math.min(0.42, hsl.s * 1.15),
        Math.min(0.55, hsl.l + 0.10)
      );
      backdropDome.material.uniforms.uAccentColor.value.copy(acc);
    }
  }

  function setExposure(val) {
    if (typeof val === 'number' && Number.isFinite(val)) {
      renderer.toneMappingExposure = THREE.MathUtils.clamp(val, 0.25, 2.5);
    }
  }

  function resize(w, h) {
    if (!w || !h) return;
    renderer.setSize(w, h, false);
  }

  function render(camera) {
    renderer.render(scene, camera);
  }

  function dispose() {
    envTarget.dispose();
    pmrem.dispose();
    backdropDome.geometry.dispose();
    backdropDome.material.dispose();
    renderer.dispose();
  }

  // Initialize default lighting rig
  applyLighting({ lightingPreset: opts.lightingPreset || 'studioSoft' });

  return {
    renderer,
    scene,
    pmrem,
    keyLight,
    fillLight,
    rimLight,
    get keyDir() {
      return keyDir;
    },
    applyLighting,
    setBackdrop,
    setExposure,
    render,
    resize,
    dispose,
  };
}
