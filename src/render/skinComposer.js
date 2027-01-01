/**
 * Paints the skin from its controls. The colour model and the fine layers are learned from scans of
 * some 240 people (scripts/scans/), so every setting is a mix of how real skin varies and never one person.
 *
 * Two passes, run only when a control changes:
 *   1. colour: mean + a map per control + maps of how people otherwise differ, in log space (512 px)
 *   2. skin:   colour x fine layers (wrinkles, freckles, stubble) (2048 px, the relief of the wrinkles in alpha)
 *   3. grain:  a square of pores and fine lines that repeats, as slopes and height, for this person's strength of pores
 *
 * The grain is not in the map: every head draws the map out in its own way, most round the eyes (at the outer corner
 * three times as long as wide), and pores became strokes like fur. skinShader.js lays the square on the skin itself.
 *
 * The colour maps have a texel per millimetre, so the red of the lips ended in a blur three millimetres wide: lips
 * without an edge, and thin lips without any red, which look sucked in. The mesh knows where the red ends (the scans
 * are registered to it within a third of a millimetre), so the second pass draws that edge anew: skin colour from
 * outside the blur on one side, lip colour from inside it on the other. As soft as on people: clearest at the bow of
 * the upper lip, softer under the lower lip, fading out at the corners. Half a texel all round looked painted on.
 */
import * as THREE from 'three';

const DIR = './assets/skin';
const COLOR_SIZE = 512;
const AGE_SKIN = 0.35;                // log colour at the ends of age.webp (SKIN in learn_age.py)
const GRAIN_SIZE = 1024;
const GRAIN_LINES = 0.35;              // how much of the net of fine lines is seen beside the pores
/** The slope of the grain is stored this many times as steep. */
export const GRAIN_SLOPE = 4;
const LIP_POINTS = 58;                 // round the red of both lips
// Measured across the lip edge on 120 scanned people's own maps (four texels a millimetre): about half of the change
// in colour lies within a millimetre at the edge, the rest comes gradually over the next three. So the lip colour is
// taken from close inside the edge, and the red keeps deepening inwards as the map has it. Taken from 2.5 texels in,
// the whole change sat in the edge: lipstick.
const LIP_BLUR = 1.5 / COLOR_SIZE;     // how far the blurred edge reaches to either side, in the map
const LIP_SOFT = { upper: 0.6, lower: 1.0, corner: 1.5 };   // and how soft the drawn one is, in texels to either side

const QUAD_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

const COLOR_FRAG = (k, cols, rows) => /* glsl */ `
  precision highp float;
  uniform sampler2D uMean;
  uniform sampler2D uMaps;
  uniform float uCoef[${k}];
  varying vec2 vUv;
  void main() {
    vec3 v = vec3(0.0);
    vec2 cell = vec2(${cols}.0, ${rows}.0);
    vec2 inner = clamp(vUv, 0.5 / ${COLOR_SIZE}.0, 1.0 - 0.5 / ${COLOR_SIZE}.0);
    for (int i = 0; i < ${k}; i++) {
      vec2 at = vec2(float(i % ${cols}), float(${rows} - 1 - i / ${cols}));
      v += uCoef[i] * (texture2D(uMaps, (at + inner) / cell).rgb * 2.0 - 1.0);
    }
    vec3 mean = texture2D(uMean, vUv).rgb;
    gl_FragColor = vec4(mean + v, 1.0);
  }
`;

const SKIN_FRAG = /* glsl */ `
  precision highp float;
  uniform sampler2D uColor;
  uniform sampler2D uCreases;
  uniform sampler2D uSpots;     // r: freckles, g: sun spots, b: blotches
  uniform sampler2D uStubbleMap;
  uniform sampler2D uZones;     // r: beard zone, g: lips, b: scalp
  uniform sampler2D uUneven;
  uniform sampler2D uAging;     // what a step of age does to the colour
  uniform float uAge;
  uniform float uMottling;
  uniform float uFlip;
  uniform float uWrinkles;
  uniform float uFreckles;
  uniform float uAgeSpots;
  uniform float uBlemishes;
  uniform float uStubble;
  uniform vec3 uStubbleColor;
  uniform vec2 uLipEdge[${LIP_POINTS}];   // where the red of the lips ends, round both lips
  uniform vec4 uLipBox;                   // the part of the map that lies near it
  varying vec2 vUv;

  // How far inside the red of the lips a point lies (negative outside), the way further in, and how soft the edge is there
  vec4 lipEdge(vec2 p) {
    float best = 1e9, at = 0.0;
    vec2 from = vec2(0.0);
    bool inside = false;
    for (int i = 0; i < ${LIP_POINTS}; i++) {
      vec2 a = uLipEdge[i];
      vec2 ab = uLipEdge[i + 1 == ${LIP_POINTS} ? 0 : i + 1] - a;
      float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
      vec2 q = p - a - ab * t;
      if (dot(q, q) < best) { best = dot(q, q); from = q; at = float(i) + t; }
      if ((a.y > p.y) != (a.y + ab.y > p.y) && p.x < a.x + ab.x * (p.y - a.y) / ab.y) inside = !inside;
    }
    float d = sqrt(best);
    vec2 way = from / max(d, 1e-7);
    // The points run along the upper lip from corner to corner and back along the lower one
    float last = ${(LIP_POINTS / 2 - 1).toFixed(1)};
    float along = clamp((at > last + 0.5 ? at - last - 1.0 : at) / last, 0.0, 1.0);
    float soft = mix(at > last + 0.5 ? ${LIP_SOFT.lower.toFixed(2)} : ${LIP_SOFT.upper.toFixed(2)}, ${LIP_SOFT.corner.toFixed(2)}, smoothstep(0.5, 1.0, abs(2.0 * along - 1.0))) / ${COLOR_SIZE.toFixed(1)};
    return inside ? vec4(d, way, soft) : vec4(-d, -way, soft);
  }

  vec3 toSRGB(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
  }

  void main() {
    // Half of the people have the fine layers the other way round, so faces do not share their marks
    vec2 at = vec2(uFlip > 0.5 ? 1.0 - vUv.x : vUv.x, vUv.y);
    vec3 zones = texture2D(uZones, vUv).rgb;
    float relief = (texture2D(uCreases, at).r - 0.5) * uWrinkles * mix(0.85, 1.6, smoothstep(0.57, 0.66, vUv.y));

    vec3 spots = texture2D(uSpots, at).rgb;
    vec3 logCol = texture2D(uColor, vUv).rgb;
    if (all(greaterThan(vUv, uLipBox.xy)) && all(lessThan(vUv, uLipBox.zw))) {
      vec4 edge = lipEdge(vUv);
      if (abs(edge.x) < ${LIP_BLUR.toFixed(6)}) {
        vec3 skin = texture2D(uColor, vUv - edge.yz * (edge.x + ${LIP_BLUR.toFixed(6)})).rgb;
        vec3 lip = texture2D(uColor, vUv + edge.yz * (${LIP_BLUR.toFixed(6)} - edge.x)).rgb;
        logCol = mix(skin, lip, smoothstep(-edge.w, edge.w, edge.x));
      }
    }
    logCol += (texture2D(uAging, vUv).rgb - 0.5) * ${(2 * AGE_SKIN).toFixed(2)} * uAge;
    vec3 uneven = texture2D(uUneven, at).rgb - 0.5;
    logCol += mix(vec3(dot(uneven, vec3(0.3, 0.6, 0.1))), uneven, 0.6) * 0.75 * uMottling;
    logCol += vec3(0.80, 1.10, 1.22) * relief;
    // Melanin takes blue before red; blood takes green
    logCol -= vec3(0.55, 1.0, 1.45) * (spots.r * uFreckles + spots.g * uAgeSpots);
    logCol -= vec3(0.10, 0.75, 0.60) * spots.b * uBlemishes;
    vec3 col = exp(logCol);

    float hair = texture2D(uStubbleMap, vUv).r * zones.r * uStubble;
    col = mix(col, uStubbleColor, clamp(hair, 0.0, 0.92));

    gl_FragColor = vec4(toSRGB(col), clamp(0.5 + relief, 0.0, 1.0));
  }
`;

// The square of grain: how it slopes (rg, over one texel) and how high it lies (b)
const GRAIN_FRAG = /* glsl */ `
  precision highp float;
  uniform sampler2D uGrain;     // below each other: the pores of fine skin, those of coarse skin, and the net of fine lines
  uniform float uPores;
  varying vec2 vUv;

  float height(vec2 at) {
    at = fract(at);
    // Half a texel in from the edge, or the pictures above and below come along
    float y = clamp(at.y, 0.5 / ${GRAIN_SIZE}.0, 1.0 - 0.5 / ${GRAIN_SIZE}.0);
    vec3 g = vec3(texture2D(uGrain, vec2(at.x, (2.0 + y) / 3.0)).r, texture2D(uGrain, vec2(at.x, (1.0 + y) / 3.0)).r, texture2D(uGrain, vec2(at.x, y / 3.0)).r) - 0.5;
    // Uncorrelated grain adds in energy: keep the contrast while blending
    float p = clamp(uPores, 0.0, 1.0);
    // As uneven as on the photos it comes from
    return (g.r * (1.0 - p) + g.g * p) / sqrt((1.0 - p) * (1.0 - p) + p * p) * (1.05 + 0.55 * uPores) + g.b * ${GRAIN_LINES.toFixed(2)};
  }

  void main() {
    vec2 e = vec2(1.0 / ${GRAIN_SIZE}.0, 0.0);
    vec2 slope = 0.5 * vec2(height(vUv + e.xy) - height(vUv - e.xy), height(vUv + e.yx) - height(vUv - e.yx));
    gl_FragColor = vec4(0.5 + ${GRAIN_SLOPE.toFixed(1)} * slope, 0.5 + height(vUv), 1.0);
  }
`;

function loadMap(name) {
  return new THREE.TextureLoader().loadAsync(`${DIR}/${name}`).then((t) => {
    t.colorSpace = THREE.NoColorSpace;
    t.generateMipmaps = false;
    t.minFilter = THREE.LinearFilter;
    return t;
  });
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const WARMTH = { neutral: 0, warm: 1.1, cool: -1.1, olive: 0.7 };

/** Log brightness of the face at a tone from 0 (lightest) to 1 (darkest). */
export const toneBrightness = (tone) => -0.72 - 0.95 * tone - 1.45 * tone * tone;

/** The tone that has this brightness. */
export const toneFromBrightness = (b) => clamp((-0.95 + Math.sqrt(Math.max(0, 0.95 ** 2 - 4 * 1.45 * (0.72 + b)))) / 2.9, 0, 1);

// The scans hold some shade from the dome's light, which the scene adds again
const SHADE_TWICE = { underEye: 0.4, lidShade: 1.6 };

// Lips of light people are darker and redder than their skin, those of dark people hardly are (`together` in skin.json)
const LIPS_BY_TONE = { depth: -0.51, red: 0.59 };

/**
 * The appearance at an age (steps of the slider: 0 is 35 years, 1 is 72). Measured on the scanned people: young skin has
 * finer pores and is a little more even, creases and sun spots come after 35. They add to those set by hand.
 */
export function agedSkin(a, age = 0) {
  const old = Math.max(0, age);
  return {
    ...a,
    skinAge: age,
    wrinkles: Math.min(1, Math.hypot(a.wrinkles ?? 0, old)),
    ageSpots: Math.min(1, Math.hypot(a.ageSpots ?? 0, 0.35 * old)),
    poreStrength: Math.min(1, (a.poreStrength ?? 0.35) * (1 + 0.6 * age)),
    mottling: (a.mottling ?? 1) * (1 + 0.3 * old),
  };
}

/** The appearance controls as settings for `render`. Zero redness, shadow and so on is less than people usually have. */
export function skinSettings(a, stats) {
  const under = a.undertone ?? 'neutral';
  const red = a.skinRedness ?? 0.3;
  const tone = (toneBrightness(clamp(a.skinTone ?? 0.3, 0, 1)) - stats.tone.mean) / stats.tone.sd;
  return {
    controls: {
      tone,
      warmth: (WARMTH[under] ?? 0) + 2 * (a.skinWarmth ?? 0),
      rosy: 2 * (red - 0.3) - (under === 'olive' ? 1.2 : 0),
      redness: 3.2 * (red - 0.3),
      underEye: SHADE_TWICE.underEye + 3.2 * (0.35 - (a.underEyeShadow ?? 0.35)),
      lidShade: SHADE_TWICE.lidShade + 1.6 * (0.35 - (a.underEyeShadow ?? 0.35)),
      // Clean-shaven men still have a shadow; most women have none
      beardShadow: 1.1 - 2.2 * (a.beardShadow ?? 0.3),
      lipDepth: LIPS_BY_TONE.depth * tone - 2 * (a.lipDarkness ?? 0),
      lipRed: LIPS_BY_TONE.red * tone + 2 * (a.lipRedness ?? 0),
    },
    seed: a.skinSeed ?? 1,
    variation: 0.9 * (a.skinVariation ?? 0.6),
    detail: a.skinDetail ?? null,
    age: a.skinAge ?? 0,
    mottling: a.mottling ?? 1,
    pores: a.poreStrength ?? 0.35,
    wrinkles: a.wrinkles ?? 0,
    freckles: a.freckles ?? 0,
    ageSpots: a.ageSpots ?? 0,
    blemishes: a.blemishes ?? 0,
    stubble: a.stubble ?? 0,
    stubbleColor: a.stubbleColor,
  };
}

/**
 * The appearance controls that give these properties, in standard deviations by name. What the controls
 * cannot say goes last in skinDetail: a list with the strength of each variation, then a rest per property.
 */
export function skinFromControls(want, variation, stats) {
  const round = (v, d = 3) => Number(v.toFixed(d));
  const a = {
    undertone: 'neutral', skinVariation: 0,
    skinTone: round(toneFromBrightness(stats.tone.mean + stats.tone.sd * want.tone)),
    skinWarmth: round(clamp(want.warmth / 2, -1, 1)),
    skinRedness: round(clamp(0.3 + (2 * want.rosy + 3.2 * want.redness) / 14.24, 0, 1)),
    underEyeShadow: round(clamp(0.35 - want.underEye / 3.2, 0, 1)),
    beardShadow: round(clamp(0.5 - want.beardShadow / 2.2, 0, 1)),
    lipDarkness: round(clamp((LIPS_BY_TONE.depth * want.tone - want.lipDepth) / 2, -1, 1)),
    lipRedness: round(clamp((want.lipRed - LIPS_BY_TONE.red * want.tone) / 2, -1, 1)),
  };
  const got = skinSettings(a, stats).controls;
  const rest = Object.keys(stats).map((n) => (n === 'tone' ? 0 : want[n] - ((got[n] ?? 0) - (SHADE_TWICE[n] ?? 0))));
  a.skinDetail = [...variation, ...rest].map((v) => round(clamp(v, -4, 4), 2));
  return a;
}

/** Linear colour of the face, between cheek and forehead, with these settings. */
export function faceColor({ controls }, stats) {
  const [light, yellow, red] = ['tone', 'warmth', 'rosy'].map((k) => stats[k].mean + stats[k].sd * controls[k]);
  const g = light - 0.3 * red + 0.2 * yellow; // light is 0.3 r + 0.5 g + 0.2 b, all in logarithms
  return [g + red, g, g - yellow].map(Math.exp);
}

export async function createSkinComposer(renderer, size = 2048) {
  const meta = await fetch(`${DIR}/skin.json`).then((r) => {
    if (!r.ok) throw new Error(`Failed to fetch ${DIR}/skin.json: ${r.status}`);
    return r.json();
  });
  const [mean, maps, grain, wrinkles, spots, stubble, zones, shine, uneven, aging] = await Promise.all(
    ['mean.webp', 'maps.webp', 'grain.webp', 'wrinkles.webp', 'spots.webp', 'stubble.webp', 'zones.webp', 'shine.webp', 'uneven.webp', 'age.webp'].map((n) => loadMap(n)));
  const k = meta.scales.length;
  const names = Object.keys(meta.controls);
  const coef = new Float32Array(k);

  const colorTarget = new THREE.WebGLRenderTarget(COLOR_SIZE, COLOR_SIZE, { type: THREE.HalfFloatType, depthBuffer: false });
  const target = new THREE.WebGLRenderTarget(size, size, {
    depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 8,
  });
  const colorMat = new THREE.ShaderMaterial({
    vertexShader: QUAD_VERT, fragmentShader: COLOR_FRAG(k, meta.cols, meta.rows), depthTest: false, toneMapped: false,
    uniforms: { uMean: { value: mean }, uMaps: { value: maps }, uCoef: { value: new Float32Array(k) } },
  });
  // The mean is stored as a picture; the shader wants its logarithm
  colorMat.fragmentShader = colorMat.fragmentShader.replace(
    'vec3 mean = texture2D(uMean, vUv).rgb;',
    `vec3 mean = texture2D(uMean, vUv).rgb;
    mean = log(max(mix(mean / 12.92, pow((mean + 0.055) / 1.055, vec3(2.4)), step(0.04045, mean)), 1e-3));`);
  const skinMat = new THREE.ShaderMaterial({
    vertexShader: QUAD_VERT, fragmentShader: SKIN_FRAG, depthTest: false, toneMapped: false, blending: THREE.NoBlending,
    uniforms: {
      uColor: { value: colorTarget.texture }, uCreases: { value: wrinkles }, uSpots: { value: spots },
      uStubbleMap: { value: stubble }, uZones: { value: zones }, uUneven: { value: uneven }, uAging: { value: aging }, uAge: { value: 0 }, uMottling: { value: 1 }, uFlip: { value: 0 },
      uWrinkles: { value: 0 }, uFreckles: { value: 0 }, uAgeSpots: { value: 0 },
      uBlemishes: { value: 0 }, uStubble: { value: 0 }, uStubbleColor: { value: new THREE.Color('#2d221a') },
      uLipEdge: { value: Array.from({ length: LIP_POINTS }, () => new THREE.Vector2()) }, uLipBox: { value: new THREE.Vector4() },
    },
  });
  const grainTarget = new THREE.WebGLRenderTarget(GRAIN_SIZE, GRAIN_SIZE, {
    depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 4,
    wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping,
  });
  const grainMat = new THREE.ShaderMaterial({
    vertexShader: QUAD_VERT, fragmentShader: GRAIN_FRAG, depthTest: false, toneMapped: false, blending: THREE.NoBlending,
    uniforms: { uGrain: { value: grain }, uPores: { value: 0.3 } },
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), colorMat);
  quad.frustumCulled = false;
  const scene = new THREE.Scene().add(quad);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  /** How much of each map: the named controls in standard deviations, then the variation. */
  function solve(controls, seed, variation, detail) {
    // What makes two people with the same settings differ
    let s = (Math.floor((Number(seed) || 0) * 9973) ^ 0x9e3779b9) >>> 0;
    const rnd = () => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    for (let i = 0; i < k; i++) {
      if (i < names.length) coef[i] = (controls[names[i]] ?? 0) + (Number(detail?.[k - names.length + i]) || 0);
      else {
        const j = i - names.length;
        coef[i] = variation * Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd()) + (Number(detail?.[j]) || 0);
      }
    }
  }

  let lastKey = '', grainDrawn = null;
  renderer.domElement.addEventListener('webglcontextrestored', () => { lastKey = ''; grainDrawn = null; });

  /** Where the red of the lips ends in the map: points round both lips, as [u, v]. */
  function setLipEdge(points) {
    if (points.length !== LIP_POINTS) throw new Error(`The edge of the lips has ${points.length} points, not ${LIP_POINTS}`);
    const { uLipEdge, uLipBox } = skinMat.uniforms;
    points.forEach(([u, v], i) => uLipEdge.value[i].set(u, v));
    const [us, vs] = [0, 1].map((a) => points.map((q) => q[a]));
    uLipBox.value.set(Math.min(...us) - LIP_BLUR, Math.min(...vs) - LIP_BLUR, Math.max(...us) + LIP_BLUR, Math.max(...vs) + LIP_BLUR);
    lastKey = '';
  }

  /** Repaints when something changed. fine: {pores, wrinkles, freckles, ageSpots, blemishes, stubble, stubbleColor} */
  function render({ controls = {}, seed = 1, variation = 0, detail = null, ...f }) {
    const key = JSON.stringify([controls, seed, variation, detail, f]);
    if (key === lastKey) return false;
    lastKey = key;
    solve(controls, seed, variation, detail);
    const u = colorMat.uniforms.uCoef.value;
    for (let i = 0; i < k; i++) u[i] = coef[i] * meta.scales[i];
    const s = skinMat.uniforms;
    s.uFlip.value = Math.round(Number(seed) || 0) % 2;
    s.uAge.value = f.age ?? 0;
    s.uMottling.value = f.mottling ?? 1;
    grainMat.uniforms.uPores.value = f.pores ?? 0.3;
    s.uWrinkles.value = f.wrinkles ?? 0;
    s.uFreckles.value = f.freckles ?? 0;
    s.uAgeSpots.value = f.ageSpots ?? 0;
    s.uBlemishes.value = f.blemishes ?? 0;
    s.uStubble.value = f.stubble ?? 0;
    if (f.stubbleColor) s.uStubbleColor.value.set(f.stubbleColor);

    const keep = renderer.getRenderTarget();
    const tone = renderer.toneMapping;
    renderer.toneMapping = THREE.NoToneMapping;
    quad.material = colorMat;
    renderer.setRenderTarget(colorTarget);
    renderer.render(scene, camera);
    quad.material = skinMat;
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    if (grainDrawn !== grainMat.uniforms.uPores.value) {
      quad.material = grainMat;
      renderer.setRenderTarget(grainTarget);
      renderer.render(scene, camera);
      grainDrawn = grainMat.uniforms.uPores.value;
    }
    renderer.setRenderTarget(keep);
    renderer.toneMapping = tone;
    return true;
  }

  /** Draws a mesh laid out in the UV map on top of the skin, and gives the picture back as RGBA bytes, top row first. */
  function bake(mesh, outSize) {
    const out = new THREE.WebGLRenderTarget(outSize, outSize, { depthBuffer: false });
    const show = new THREE.ShaderMaterial({
      vertexShader: QUAD_VERT, depthTest: false, toneMapped: false, uniforms: { t: { value: target.texture } },
      fragmentShader: 'uniform sampler2D t; varying vec2 vUv; void main() { gl_FragColor = vec4(texture2D(t, vUv).rgb, 1.0); }',
    });
    const keep = renderer.getRenderTarget();
    const autoClear = renderer.autoClear;
    const line = outSize * 4;
    const px = new Uint8Array(line * outSize);
    quad.material = show;
    renderer.setRenderTarget(out);
    renderer.render(scene, camera);
    renderer.autoClear = false;
    renderer.render(new THREE.Scene().add(mesh), camera);
    renderer.autoClear = autoClear;
    renderer.readRenderTargetPixels(out, 0, 0, outSize, outSize, px);
    renderer.setRenderTarget(keep);
    show.dispose();
    out.dispose();
    const flipped = new Uint8ClampedArray(px.length);
    for (let y = 0; y < outSize; y++) flipped.set(px.subarray(y * line, (y + 1) * line), (outSize - 1 - y) * line);
    return flipped;
  }

  /** The colour model at points of the UV map, for the photo fit: log colour of the mean, and of every map. */
  function sampleModel(uvs) {
    const read = (img, w, h) => {
      const c = new OffscreenCanvas(w, h);
      const g = c.getContext('2d', { willReadFrequently: true });
      g.imageSmoothingQuality = 'high';
      g.drawImage(img, 0, 0, w, h);
      return g.getImageData(0, 0, w, h).data;
    };
    const s = 128;
    const n = uvs.length / 2;
    const [W, H] = [meta.cols * s, meta.rows * s];
    const a = read(mean.image, s, s);
    const m = read(maps.image, W, H);
    const o1 = read(shine.image, s, s);
    const lin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const out = { names, scales: meta.scales, stats: meta.controls, together: meta.together, k, mean: new Float32Array(n * 3), maps: new Float32Array(n * k * 3), open: new Float32Array(n) };
    for (let i = 0; i < n; i++) {
      const x = clamp(Math.floor(uvs[i * 2] * s), 0, s - 1);
      const y = clamp(Math.floor((1 - uvs[i * 2 + 1]) * s), 0, s - 1);
      out.open[i] = Math.max(o1[(y * s + x) * 4 + 1] / 255, 0.15);
      for (let q = 0; q < 3; q++) {
        out.mean[i * 3 + q] = Math.log(Math.max(lin(a[(y * s + x) * 4 + q] / 255), 1e-3));
        for (let j = 0; j < k; j++) {
          const o = ((Math.floor(j / meta.cols) * s + y) * W + (j % meta.cols) * s + x) * 4;
          out.maps[(i * k + j) * 3 + q] = m[o + q] / 127.5 - 1;
        }
      }
    }
    return out;
  }

  return { texture: target.texture, grain: grainTarget.texture, shine, sampleModel, meta, render, bake, setLipEdge };
}
