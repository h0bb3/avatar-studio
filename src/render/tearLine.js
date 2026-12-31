import * as THREE from 'three';
import { FILM_ROW, LASH_ROW, WHITE_ROW } from '../rig/lids.js';

/**
 * The line of tears along the lower lid. Tears stand in the groove between the lid and the eyeball, and their surface is
 * hollow from the one to the other, so somewhere across it always mirrors a lamp: a thin bright line, broken where the lid
 * bends away. It is what tells a wet eye from a glass one. Drawn on the few rows the skin has there it was a blurred band,
 * so it is a ribbon of its own, never thinner than a pixel and then fainter instead.
 */
const WIDE = 0.00006;     // metres from its middle to where it ends
const SHUT = 0.75;        // how far the eye is shut when it is gone

const VERTEX = /* glsl */ `
  attribute vec3 aLid;       // the lid's side of the groove (the position is the eyeball's)
  attribute vec3 aAlong;     // along the lid
  attribute vec3 aOut;       // out from the eyeball
  attribute vec2 aShare;     // which edge of the ribbon (-1 or 1), and how much stands here
  uniform float uHigh;       // the picture's height in pixels
  varying vec3 vAlong;
  varying vec3 vOut;
  varying vec3 vPlace;
  varying vec2 vShare;
  #include <common>
  #include <lights_pars_begin>
  void main() {
    vec3 T = normalize(mat3(modelViewMatrix) * aAlong), O = normalize(mat3(modelViewMatrix) * aOut);
    vec3 onEye = (modelViewMatrix * vec4(position, 1.0)).xyz, onLid = (modelViewMatrix * vec4(aLid, 1.0)).xyz;
    vec3 V = normalize(-onEye), over = cross(T, O);
    over *= sign(dot(over, onEye - onLid));
    // The surface faces out by the eyeball and over the eye by the lid. The lamp stands where it leans halfway to it
    float at = 0.5;
    #if NUM_DIR_LIGHTS > 0
      vec3 halfway = V + directionalLights[0].direction;
      at = clamp(atan(dot(halfway, over), max(dot(halfway, O), 1e-3)) / 1.5708, 0.0, 1.0);
    #endif
    vec3 centre = mix(onEye, onLid, mix(0.35, 0.90, at)) + V * 0.00008;
    vec3 across = cross(T, V);
    across /= max(length(across), 0.05);      // (seen end on it is nothing)
    float pixel = 2.0 * max(-centre.z, 1e-4) / (projectionMatrix[1][1] * uHigh), wide = max(${WIDE.toFixed(6)}, 1.5 * pixel);
    vShare = vec2(aShare.x, aShare.y * ${WIDE.toFixed(6)} / wide);
    vAlong = T; vOut = O; vPlace = centre;
    gl_Position = projectionMatrix * vec4(centre + across * aShare.x * wide, 1.0);
  }
`;

const FRAGMENT = /* glsl */ `
  varying vec3 vAlong;
  varying vec3 vOut;
  varying vec3 vPlace;
  varying vec2 vShare;
  #include <common>
  #include <lights_pars_begin>
  // How much of a lamp of this size stands in the line here: all where the lid runs square to the way halfway to it
  float stands(vec3 toLamp, float size) {
    vec3 halfway = normalize(-vPlace) + toLamp;
    float along = dot(halfway, normalize(vAlong)) / (max(length(halfway), 0.1) * size);
    return exp(-along * along) * smoothstep(-0.05, 0.25, dot(toLamp, vOut));
  }
  void main() {
    vec3 lamps = vec3(0.0);
    #if NUM_HEMI_LIGHTS > 0
      lamps += 0.14 * hemisphereLights[0].skyColor;      // the room
    #endif
    #if NUM_DIR_LIGHTS > 0
      lamps += 0.62 * min(directionalLights[0].color, vec3(3.0)) * stands(directionalLights[0].direction, 0.095);
    #endif
    #if NUM_DIR_LIGHTS > 1
      lamps += 0.45 * min(directionalLights[1].color, vec3(1.5)) * stands(directionalLights[1].direction, 0.08);
    #endif
    gl_FragColor = vec4(lamps, 0.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
    // The picture holds coded colours when this is added to it, so the share is taken of the coded one: a line drawn four
    // times too wide is then a quarter as bright
    gl_FragColor.rgb *= vShare.y * exp(-3.5 * vShare.x * vShare.x);
  }
`;

export function createTearLine(columns) {
  const points = 2 * columns * 2, index = [];
  for (let eye = 0; eye < 2; eye++) for (let c = 0; c < columns - 1; c++) {
    const v = (eye * columns + c) * 2;
    index.push(v, v + 1, v + 2, v + 1, v + 3, v + 2);
  }
  const geom = new THREE.BufferGeometry();
  for (const [name, size] of [['position', 3], ['aLid', 3], ['aAlong', 3], ['aOut', 3], ['aShare', 2]]) {
    geom.setAttribute(name, new THREE.BufferAttribute(new Float32Array(points * size), size));
  }
  geom.setIndex(index);
  const material = new THREE.ShaderMaterial({
    name: 'tearLine', vertexShader: VERTEX, fragmentShader: FRAGMENT, lights: true,
    uniforms: THREE.UniformsUtils.merge([THREE.UniformsLib.lights, { uHigh: { value: 900 } }]),
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    // It only adds light
    blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
  });
  const mesh = new THREE.Mesh(geom, material), view = new THREE.Vector4();
  mesh.name = 'tearLine';
  mesh.renderOrder = 3;
  mesh.frustumCulled = false;
  mesh.userData.exportSkip = true;
  mesh.onBeforeRender = (renderer) => { material.uniforms.uHigh.value = Math.max(1, renderer.getCurrentViewport(view).w); };

  const { position, aLid, aAlong, aOut, aShare } = geom.attributes, out = new THREE.Vector3();
  /**
   * Lays the line in the groove. `eyes`: per eye the points of the lower lid's edge (`line`) and how far it is shut,
   * `points`: the drawn skin, `turned`: how the head is turned.
   */
  function place(eyes, points, turned) {
    mesh.visible = eyes.some(({ shut }) => shut < SHUT);
    if (!mesh.visible) return;
    eyes.forEach(({ line, shut }, eye) => {
      const at = (c, row, x) => points[(line[c].point - LASH_ROW + row) * 3 + x];
      for (let c = 0; c < columns; c++) {
        const v = (eye * columns + c) * 2, a = Math.max(0, c - 1), b = Math.min(columns - 1, c + 1), { s, e } = line[c];
        out.fromArray(e).applyQuaternion(turned);
        // Less of it towards both corners and none on a shut eye. It is not as high everywhere
        const ends = THREE.MathUtils.smoothstep(s, 0.10, 0.22) * (1 - THREE.MathUtils.smoothstep(s, 0.84, 0.96));
        const much = ends * (1 - THREE.MathUtils.smoothstep(shut, 0.35, SHUT)) * (0.55 + 0.45 * Math.sin(c * 1.7 + eye * 2.1) * Math.sin(c * 0.61 + 1 + eye));
        for (let k = 0; k < 2; k++) {
          position.setXYZ(v + k, at(c, WHITE_ROW, 0), at(c, WHITE_ROW, 1), at(c, WHITE_ROW, 2));
          aLid.setXYZ(v + k, at(c, FILM_ROW, 0), at(c, FILM_ROW, 1), at(c, FILM_ROW, 2));
          aAlong.setXYZ(v + k, at(b, FILM_ROW, 0) - at(a, FILM_ROW, 0), at(b, FILM_ROW, 1) - at(a, FILM_ROW, 1), at(b, FILM_ROW, 2) - at(a, FILM_ROW, 2));
          aOut.setXYZ(v + k, out.x, out.y, out.z);
          aShare.setXY(v + k, k * 2 - 1, much);
        }
      }
    });
    for (const attribute of [position, aLid, aAlong, aOut, aShare]) attribute.needsUpdate = true;
  }

  return { mesh, place, dispose: () => { geom.dispose(); material.dispose(); } };
}
