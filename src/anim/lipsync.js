/**
 * Universal lip-sync engine for Avatar Studio.
 *
 * Works on any avatar identity & expression using exact GNM OpenXR keys:
 * - English / Swedish-friendly grapheme-to-viseme timeline generator with
 *   overlapping raised-cosine coarticulation and crisp bilabial (`p/b/m`) closure
 *   that suppresses `jaw_drop` through the closure burst.
 * - Text-to-speech playback via Web Speech API with automatic silent visual
 *   pacing fallback for headless / no-TTS environments.
 * - Live microphone & decoded audio-file lip-sync via Web Audio 50 Hz spectral
 *   envelope analysis with rapid energy-dip bilabial closure detection.
 */

function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

function raisedCosine(u) {
  if (u <= 0) return 0;
  if (u >= 1) return 1;
  return 0.5 * (1 - Math.cos(Math.PI * u));
}

/**
 * Exact GNM OpenXR viseme shapes.
 * Calibrated against `gnm_meta.json` physical displacement scales.
 */
const VISEME_SHAPES = Object.freeze({
  rest: {},
  bilabial: {
    lips_toward: 0.92,
    lip_pressor_l: 0.56,
    lip_pressor_r: 0.56,
    lip_tightener_l: 0.24,
    lip_tightener_r: 0.24,
    chin_raiser_b: 0.14,
  },
  labiodental: {
    lip_suck_lb: 0.62,
    lip_suck_rb: 0.62,
    upper_lip_raiser_l: 0.26,
    upper_lip_raiser_r: 0.26,
    lip_tightener_l: 0.26,
    lip_tightener_r: 0.26,
    lower_lip_depressor_l: 0.10,
    lower_lip_depressor_r: 0.10,
    jaw_drop: 0.09,
  },
  rounded: {
    lip_funneler_lt: 0.68,
    lip_funneler_rt: 0.68,
    lip_funneler_lb: 0.56,
    lip_funneler_rb: 0.56,
    lip_pucker_l: 0.56,
    lip_pucker_r: 0.56,
    jaw_drop: 0.22,
    tongue_down: 0.10,
  },
  wide: {
    lip_stretcher_l: 0.56,
    lip_stretcher_r: 0.56,
    lip_corner_puller_l: 0.24,
    lip_corner_puller_r: 0.24,
    upper_lip_raiser_l: 0.12,
    upper_lip_raiser_r: 0.12,
    lower_lip_depressor_l: 0.10,
    lower_lip_depressor_r: 0.10,
    jaw_drop: 0.18,
  },
  open: {
    jaw_drop: 0.54,
    lower_lip_depressor_l: 0.22,
    lower_lip_depressor_r: 0.22,
    upper_lip_raiser_l: 0.16,
    upper_lip_raiser_r: 0.16,
    tongue_down: 0.26,
  },
  alveolar: {
    jaw_drop: 0.22,
    tongue_up: 0.56,
    lip_stretcher_l: 0.14,
    lip_stretcher_r: 0.14,
  },
  sibilant: {
    jaw_drop: 0.11,
    lip_stretcher_l: 0.34,
    lip_stretcher_r: 0.34,
    lip_tightener_l: 0.22,
    lip_tightener_r: 0.22,
    upper_lip_raiser_l: 0.10,
    upper_lip_raiser_r: 0.10,
  },
  velar: {
    jaw_drop: 0.22,
    tongue_down: 0.16,
  },
});

const VISEME_DURATION_SEC = Object.freeze({
  bilabial: 0.088,
  labiodental: 0.090,
  rounded: 0.118,
  wide: 0.104,
  open: 0.124,
  alveolar: 0.068,
  sibilant: 0.088,
  velar: 0.072,
  rest: 0.070,
});

const DIGRAPH_RULES = [
  ['ph', 'labiodental', 0.95],
  ['sh', 'sibilant', 1.0],
  ['ch', 'sibilant', 1.0],
  ['sj', 'sibilant', 0.95],
  ['tj', 'sibilant', 0.95],
  ['kj', 'sibilant', 0.90],
  ['th', 'alveolar', 0.85],
  ['ng', 'velar', 0.72],
  ['qu', 'rounded', 0.92],
  ['ee', 'wide', 1.0],
  ['ea', 'wide', 0.92],
  ['ie', 'wide', 0.90],
  ['ey', 'wide', 0.88],
  ['oo', 'rounded', 1.0],
  ['ou', 'rounded', 0.92],
  ['ow', 'rounded', 0.90],
  ['aa', 'open', 1.0],
  ['ae', 'open', 0.92],
  ['ai', 'open', 0.92],
  ['au', 'open', 0.88],
];

const CHAR_VISEME_MAP = Object.freeze({
  p: ['bilabial', 1.0],
  b: ['bilabial', 1.0],
  m: ['bilabial', 0.96],
  f: ['labiodental', 0.96],
  v: ['labiodental', 0.90],
  o: ['rounded', 0.94],
  u: ['rounded', 0.88],
  w: ['rounded', 0.92],
  å: ['rounded', 0.94],
  ö: ['rounded', 0.88],
  ø: ['rounded', 0.88],
  i: ['wide', 0.96],
  e: ['wide', 0.82],
  ä: ['wide', 0.88],
  æ: ['wide', 0.88],
  y: ['wide', 0.84],
  é: ['wide', 0.86],
  è: ['wide', 0.82],
  a: ['open', 0.98],
  à: ['open', 0.92],
  á: ['open', 0.92],
  ü: ['rounded', 0.88],
  l: ['alveolar', 0.90],
  t: ['alveolar', 0.86],
  d: ['alveolar', 0.86],
  n: ['alveolar', 0.82],
  r: ['alveolar', 0.78],
  s: ['sibilant', 0.92],
  z: ['sibilant', 0.88],
  c: ['sibilant', 0.78],
  j: ['sibilant', 0.82],
  x: ['sibilant', 0.90],
  k: ['velar', 0.65],
  g: ['velar', 0.62],
  q: ['velar', 0.65],
  h: ['velar', 0.45],
});

/**
 * Convert text (English / Swedish friendly) into a timed viseme sequence with
 * natural syllable cadence and stress emphasis markers.
 *
 * @param {string} text
 * @param {number} [rate=1.0]
 */
export function buildVisemeTimeline(text, rate = 1.0) {
  const safeRate = clamp(Number.isFinite(rate) ? rate : 1.0, 0.4, 2.5);
  const raw = String(text ?? '').trim();
  if (!raw) {
    return { text: '', rate: safeRate, duration: 0, segments: [] };
  }

  const lower = raw.toLowerCase();
  /** @type {Array<{ viseme: string, start: number, end: number, duration: number, weight: number, emphasis: number, token: string, isBilabial: boolean }>} */
  const segments = [];
  let cursor = 0.04;
  let lastViseme = '';
  let syllableIndex = 0;

  let i = 0;
  while (i < lower.length) {
    const ch = lower[i];

    // Spaces and punctuation produce natural breathing/prosody pauses
    if (/\s/.test(ch)) {
      const pauseDur = 0.058 / safeRate;
      if (lastViseme !== 'rest') {
        segments.push({
          viseme: 'rest',
          start: cursor,
          end: cursor + pauseDur,
          duration: pauseDur,
          weight: 0,
          emphasis: 0,
          token: ' ',
          isBilabial: false,
        });
        lastViseme = 'rest';
      }
      cursor += pauseDur;
      syllableIndex = 0;
      i += 1;
      continue;
    }

    if (/[.,;:!?—–\-]/.test(ch)) {
      const basePause = /[.!?]/.test(ch) ? 0.26 : /[,;:]/.test(ch) ? 0.16 : 0.10;
      const pauseDur = basePause / safeRate;
      segments.push({
        viseme: 'rest',
        start: cursor,
        end: cursor + pauseDur,
        duration: pauseDur,
        weight: 0,
        emphasis: 0,
        token: ch,
        isBilabial: false,
      });
      cursor += pauseDur;
      lastViseme = 'rest';
      syllableIndex = 0;
      i += 1;
      continue;
    }

    // Match 2-char digraphs first
    let matched = null;
    if (i + 1 < lower.length) {
      const pair = lower.slice(i, i + 2);
      for (const [digraph, viseme, weight] of DIGRAPH_RULES) {
        if (pair === digraph) {
          matched = { token: pair, viseme, weight, advance: 2, isDigraph: true };
          break;
        }
      }
    }

    if (!matched) {
      const entry = CHAR_VISEME_MAP[ch];
      if (!entry) {
        i += 1;
        continue;
      }
      // Collapse doubled identical letters into a slightly lengthened single hit
      if (i + 1 < lower.length && lower[i + 1] === ch) {
        matched = { token: ch + ch, viseme: entry[0], weight: entry[1], advance: 2, isDoubled: true };
      } else {
        matched = { token: ch, viseme: entry[0], weight: entry[1], advance: 1 };
      }
    }

    const baseDur = (VISEME_DURATION_SEC[matched.viseme] ?? 0.08) / safeRate;
    const lengthMul = matched.isDigraph ? 1.18 : matched.isDoubled ? 1.24 : 1.0;
    const dur = baseDur * lengthMul;
    const isVowel =
      matched.viseme === 'open' || matched.viseme === 'wide' || matched.viseme === 'rounded';
    const emphasis = isVowel && syllableIndex === 0 ? 0.65 : isVowel ? 0.28 : 0.0;
    if (isVowel) syllableIndex += 1;

    segments.push({
      viseme: matched.viseme,
      start: cursor,
      end: cursor + dur,
      duration: dur,
      weight: matched.weight,
      emphasis,
      token: matched.token,
      isBilabial: matched.viseme === 'bilabial',
    });

    cursor += dur;
    lastViseme = matched.viseme;
    i += matched.advance;
  }

  // Soft trailing close back to rest
  const tailDur = 0.14 / safeRate;
  segments.push({
    viseme: 'rest',
    start: cursor,
    end: cursor + tailDur,
    duration: tailDur,
    weight: 0,
    emphasis: 0,
    token: '',
    isBilabial: false,
  });
  cursor += tailDur;

  return {
    text: raw,
    rate: safeRate,
    duration: cursor,
    segments,
  };
}

/**
 * Evaluate a viseme timeline at absolute time `t` seconds using overlapping
 * raised-cosine coarticulation envelopes, preserving crisp bilabial closures.
 */
function sampleTimelineAtTime(timeline, t) {
  /** @type {Record<string, number>} */
  const expressions = {};
  if (!timeline || !timeline.segments.length || timeline.duration <= 0) {
    return { expressions, viseme: 'rest', energy: 0, emphasis: 0 };
  }

  const time = clamp(t, 0, timeline.duration);
  let totalWeight = 0;
  let bilabialClosure = 0;
  let dominantViseme = 'rest';
  let dominantWeight = 0;
  let energy = 0;
  let emphasis = 0;

  for (const seg of timeline.segments) {
    // Coarticulation bleed window (tighter on bilabials so p/b/m snap crisply)
    const pad = seg.isBilabial ? 0.028 : 0.048;
    const winStart = seg.start - pad;
    const winEnd = seg.end + pad;
    if (time < winStart || time > winEnd) continue;

    let env = 0;
    if (time < seg.start) {
      env = raisedCosine((time - winStart) / pad);
    } else if (time > seg.end) {
      env = 1 - raisedCosine((time - seg.end) / pad);
    } else {
      // Sustain plateau with slight raised-cosine peak for organic motion
      const u = (time - seg.start) / Math.max(0.001, seg.duration);
      env = seg.isBilabial ? 0.88 + 0.12 * Math.sin(Math.PI * u) : 0.82 + 0.18 * Math.sin(Math.PI * u);
    }

    const w = env * seg.weight;
    if (w <= 0.005) continue;

    if (w > dominantWeight) {
      dominantWeight = w;
      dominantViseme = seg.viseme;
    }

    if (seg.viseme === 'rest') continue;

    totalWeight += w;
    if (seg.isBilabial) {
      bilabialClosure = Math.max(bilabialClosure, env * seg.weight);
    }

    const shape = VISEME_SHAPES[seg.viseme];
    if (shape) {
      for (const [k, val] of Object.entries(shape)) {
        expressions[k] = (expressions[k] || 0) + val * w;
      }
    }

    if (seg.viseme === 'open' || seg.viseme === 'rounded' || seg.viseme === 'wide') {
      energy = Math.max(energy, env * seg.weight);
    } else {
      energy = Math.max(energy, env * seg.weight * 0.45);
    }
    emphasis = Math.max(emphasis, env * seg.emphasis);
  }

  // Normalize overlapping blends gently so stacked vowels never double-open the jaw
  if (totalWeight > 1.05) {
    const norm = 1.0 / (0.35 + 0.65 * totalWeight);
    for (const k of Object.keys(expressions)) {
      expressions[k] *= norm;
    }
  }

  // Bilabial closure priority: suppress jaw_drop & lip parting right through p/b/m burst
  if (bilabialClosure > 0.18) {
    const suppress = clamp((bilabialClosure - 0.18) / 0.55, 0, 1);
    const keepJaw = 1 - suppress;
    if (expressions.jaw_drop) expressions.jaw_drop *= keepJaw;
    if (expressions.lower_lip_depressor_l) expressions.lower_lip_depressor_l *= keepJaw;
    if (expressions.lower_lip_depressor_r) expressions.lower_lip_depressor_r *= keepJaw;
    if (expressions.upper_lip_raiser_l) expressions.upper_lip_raiser_l *= keepJaw;
    if (expressions.upper_lip_raiser_r) expressions.upper_lip_raiser_r *= keepJaw;
    if (expressions.tongue_down) expressions.tongue_down *= keepJaw;

    expressions.lips_toward = Math.max(expressions.lips_toward || 0, 0.92 * bilabialClosure);
    expressions.lip_pressor_l = Math.max(expressions.lip_pressor_l || 0, 0.56 * bilabialClosure);
    expressions.lip_pressor_r = Math.max(expressions.lip_pressor_r || 0, 0.56 * bilabialClosure);
    expressions.lip_tightener_l = Math.max(expressions.lip_tightener_l || 0, 0.24 * bilabialClosure);
    expressions.lip_tightener_r = Math.max(expressions.lip_tightener_r || 0, 0.24 * bilabialClosure);
    expressions.chin_raiser_b = Math.max(expressions.chin_raiser_b || 0, 0.14 * bilabialClosure);
    dominantViseme = 'bilabial';
  }

  for (const k of Object.keys(expressions)) {
    const val = clamp(expressions[k], 0, 1);
    if (val < 0.005) delete expressions[k];
    else expressions[k] = val;
  }

  return {
    expressions,
    viseme: dominantViseme,
    energy: clamp(energy, 0, 1),
    emphasis: clamp(emphasis, 0, 1),
  };
}

/**
 * Create a universal lip-sync engine supporting text-to-viseme speech,
 * live microphone input, and decoded audio file playback.
 */
export function createLipSyncEngine() {
  /** @type {'idle' | 'text' | 'audio' | 'mic'} */
  let mode = 'idle';
  let active = false;
  let viseme = 'rest';
  let energy = 0;
  let emphasis = 0;
  let progress = 0;
  /** @type {Record<string, number>} */
  let expressions = {};

  // Text timeline playback state
  let timeline = null;
  let timelineTime = 0;
  let textOnEnd = null;
  let ttsActive = false;
  let ttsFinished = false;
  let activeUtterance = null;

  // Web Audio analysis state (shared by mic & audio file)
  let audioCtx = null;
  let analyser = null;
  let freqData = null;
  let mediaStream = null;
  let mediaSource = null;
  let bufferSource = null;
  let audioStartTime = 0;
  let audioDuration = 0;
  let audioOnEnd = null;

  // 50 Hz spectral envelope tracker
  const ENVELOPE_STEP = 0.02;
  let envelopeAccum = 0;
  let smoothedLow = 0;
  let smoothedMid = 0;
  let smoothedHigh = 0;
  let prevTotalEnergy = 0;
  let prevSpectralCentroid = 0;
  let bilabialPulse = 0;
  let recentActiveTime = 0;

  /** @type {Set<(state: { active: boolean, mode: string }) => void>} */
  const listeners = new Set();

  function emitState() {
    const snapshot = { active, mode };
    for (const cb of listeners) {
      try {
        cb(snapshot);
      } catch {
        // Keep engine resilient if a subscriber throws
      }
    }
  }

  function resetPose() {
    expressions = {};
    viseme = 'rest';
    energy = 0;
    emphasis = 0;
    progress = 0;
  }

  function ensureAudioContext() {
    if (typeof window === 'undefined') {
      throw new Error('Web Audio API is not available in this environment.');
    }
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) {
      throw new Error('Web Audio API is not supported in this browser.');
    }
    if (!audioCtx || audioCtx.state === 'closed') {
      audioCtx = new Ctx();
    }
    if (!analyser) {
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.35;
      freqData = new Uint8Array(analyser.frequencyBinCount);
    }
    return audioCtx;
  }

  function cleanupAudioNodes() {
    if (bufferSource) {
      try {
        bufferSource.onended = null;
        bufferSource.stop();
      } catch {
        // Ignore if already stopped
      }
      try {
        bufferSource.disconnect();
      } catch {
        // Ignore disconnect error
      }
      bufferSource = null;
    }
    if (mediaSource) {
      try {
        mediaSource.disconnect();
      } catch {
        // Ignore disconnect error
      }
      mediaSource = null;
    }
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore track stop error
        }
      }
      mediaStream = null;
    }
    audioOnEnd = null;
    smoothedLow = 0;
    smoothedMid = 0;
    smoothedHigh = 0;
    prevTotalEnergy = 0;
    prevSpectralCentroid = 0;
    bilabialPulse = 0;
    recentActiveTime = 0;
    envelopeAccum = 0;
  }

  function cleanupSpeech() {
    if (typeof window !== 'undefined' && window.speechSynthesis && activeUtterance) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore synthesis cancel failures
      }
    }
    activeUtterance = null;
    ttsActive = false;
    ttsFinished = false;
    textOnEnd = null;
  }

  function stopInternal(resetTimeline = false) {
    const wasActive = active || mode !== 'idle';
    cleanupSpeech();
    cleanupAudioNodes();
    active = false;
    mode = 'idle';
    if (resetTimeline) {
      timeline = null;
    }
    timelineTime = 0;
    resetPose();
    if (wasActive) emitState();
  }

  function analyzeSpectrumStep() {
    if (!analyser || !freqData || !audioCtx) return;
    analyser.getByteFrequencyData(freqData);

    const nyquist = audioCtx.sampleRate * 0.5;
    const binHz = nyquist / freqData.length;

    let lowSum = 0;
    let lowCount = 0;
    let midSum = 0;
    let midCount = 0;
    let highSum = 0;
    let highCount = 0;
    let weightedHz = 0;
    let weightTotal = 0;

    for (let i = 0; i < freqData.length; i++) {
      const hz = i * binHz;
      if (hz < 90 || hz > 7000) continue;
      const v = freqData[i] / 255;
      weightedHz += hz * v;
      weightTotal += v;

      if (hz < 650) {
        lowSum += v;
        lowCount += 1;
      } else if (hz < 2200) {
        midSum += v;
        midCount += 1;
      } else {
        highSum += v;
        highCount += 1;
      }
    }

    const rawLow = lowCount ? lowSum / lowCount : 0;
    const rawMid = midCount ? midSum / midCount : 0;
    const rawHigh = highCount ? highSum / highCount : 0;

    // Gentle noise floor gating
    const low = clamp((rawLow - 0.05) * 2.4, 0, 1);
    const mid = clamp((rawMid - 0.04) * 2.8, 0, 1);
    const high = clamp((rawHigh - 0.03) * 3.1, 0, 1);

    const totalEnergy = clamp(low * 0.55 + mid * 0.30 + high * 0.15, 0, 1);
    const centroid = weightTotal > 0.01 ? weightedHz / weightTotal : prevSpectralCentroid;

    // Track continuous speech presence for bilabial dip detection
    if (totalEnergy > 0.16) {
      recentActiveTime = Math.min(0.4, recentActiveTime + ENVELOPE_STEP);
    } else {
      recentActiveTime = Math.max(0, recentActiveTime - ENVELOPE_STEP * 1.4);
    }

    // Rapid energy-dip bilabial closure detection (sharp voiced drop mid-phrase)
    const energyDrop = prevTotalEnergy - totalEnergy;
    if (recentActiveTime > 0.06 && prevTotalEnergy > 0.22 && energyDrop > 0.14 && totalEnergy < 0.24) {
      bilabialPulse = Math.max(bilabialPulse, clamp(energyDrop * 2.8, 0.55, 0.96));
    } else {
      bilabialPulse *= 0.62;
    }

    // Pitch / centroid-change emphasis for brow & head nod beats
    const centroidDelta = Math.abs(centroid - prevSpectralCentroid) / 900;
    const onset = Math.max(0, totalEnergy - prevTotalEnergy) * 2.4;
    emphasis = clamp(Math.max(emphasis * 0.78, onset * 0.65 + centroidDelta * 0.35 * totalEnergy), 0, 1);

    smoothedLow += (low - smoothedLow) * 0.55;
    smoothedMid += (mid - smoothedMid) * 0.50;
    smoothedHigh += (high - smoothedHigh) * 0.45;
    prevTotalEnergy = totalEnergy;
    prevSpectralCentroid = centroid;

    energy = totalEnergy;

    /** @type {Record<string, number>} */
    const next = {};
    const closure = bilabialPulse;
    const openScale = 1 - clamp((closure - 0.15) / 0.55, 0, 1);

    if (closure > 0.22) {
      next.lips_toward = clamp(closure * 0.92, 0, 1);
      next.lip_pressor_l = clamp(closure * 0.56, 0, 1);
      next.lip_pressor_r = clamp(closure * 0.56, 0, 1);
      next.lip_tightener_l = clamp(closure * 0.24, 0, 1);
      next.lip_tightener_r = clamp(closure * 0.24, 0, 1);
      next.chin_raiser_b = clamp(closure * 0.14, 0, 1);
      viseme = 'bilabial';
    } else if (totalEnergy < 0.04) {
      viseme = 'rest';
    } else if (smoothedHigh > smoothedLow * 0.9 && smoothedHigh > 0.20) {
      viseme = 'sibilant';
    } else if (smoothedLow > smoothedMid * 1.15 && smoothedLow > 0.25) {
      viseme = smoothedMid < 0.28 ? 'rounded' : 'open';
    } else {
      viseme = 'wide';
    }

    const jaw = clamp(smoothedLow * 0.68 + smoothedMid * 0.16, 0, 0.72) * openScale;
    const roundness = clamp(smoothedLow * 0.72 - smoothedMid * 0.35 - smoothedHigh * 0.2, 0, 0.72) * openScale;
    const spread = clamp(smoothedMid * 0.62 + smoothedHigh * 0.42 - roundness * 0.4, 0, 0.68) * openScale;
    const fricative = clamp(smoothedHigh * 0.55, 0, 0.55) * openScale;

    if (jaw > 0.01) {
      next.jaw_drop = jaw;
      next.lower_lip_depressor_l = jaw * 0.32;
      next.lower_lip_depressor_r = jaw * 0.32;
      next.tongue_down = jaw * 0.30;
    }
    if (roundness > 0.02) {
      next.lip_funneler_lt = roundness * 0.72;
      next.lip_funneler_rt = roundness * 0.72;
      next.lip_funneler_lb = roundness * 0.58;
      next.lip_funneler_rb = roundness * 0.58;
      next.lip_pucker_l = roundness * 0.52;
      next.lip_pucker_r = roundness * 0.52;
    }
    if (spread > 0.02) {
      next.lip_stretcher_l = spread * 0.68;
      next.lip_stretcher_r = spread * 0.68;
      next.lip_corner_puller_l = spread * 0.24;
      next.lip_corner_puller_r = spread * 0.24;
    }
    if (fricative > 0.02) {
      next.upper_lip_raiser_l = fricative * 0.36;
      next.upper_lip_raiser_r = fricative * 0.36;
      next.lip_tightener_l = Math.max(next.lip_tightener_l || 0, fricative * 0.30);
      next.lip_tightener_r = Math.max(next.lip_tightener_r || 0, fricative * 0.30);
    }

    expressions = next;
  }

  return {
    buildVisemeTimeline,

    speakText(text, opts = {}) {
      const { useWebSpeech = true, rate = 1.0, lang, pitch, onEnd } = opts;
      stopInternal(false);

      timeline = buildVisemeTimeline(text, rate);
      if (!timeline.duration) {
        if (typeof onEnd === 'function') onEnd();
        return timeline;
      }

      mode = 'text';
      active = true;
      timelineTime = 0;
      progress = 0;
      textOnEnd = typeof onEnd === 'function' ? onEnd : null;

      // Use Web Speech API when available; fall back smoothly to visual timer otherwise
      const hasSpeech =
        useWebSpeech &&
        typeof window !== 'undefined' &&
        'speechSynthesis' in window &&
        typeof SpeechSynthesisUtterance !== 'undefined';

      if (hasSpeech) {
        try {
          window.speechSynthesis.cancel();
          const utter = new SpeechSynthesisUtterance(timeline.text);
          utter.rate = timeline.rate;
          if (lang) utter.lang = lang;
          if (Number.isFinite(pitch)) utter.pitch = pitch;

          activeUtterance = utter;
          ttsActive = true;
          ttsFinished = false;

          utter.onend = () => {
            if (activeUtterance === utter) ttsFinished = true;
          };
          utter.onerror = () => {
            if (activeUtterance === utter) {
              ttsActive = false;
              ttsFinished = false;
            }
          };

          window.speechSynthesis.speak(utter);
        } catch {
          ttsActive = false;
          activeUtterance = null;
        }
      }

      emitState();
      return timeline;
    },

    async playAudioFile(file, opts = {}) {
      const { onEnd } = opts;
      stopInternal(false);

      const ctx = ensureAudioContext();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      const arrayBuffer = file instanceof ArrayBuffer ? file : await file.arrayBuffer();
      const audioBuffer = await ctx.decodeAudioData(arrayBuffer.slice(0));

      const src = ctx.createBufferSource();
      src.buffer = audioBuffer;
      src.connect(analyser);
      analyser.connect(ctx.destination);

      bufferSource = src;
      audioDuration = Math.max(0.001, audioBuffer.duration);
      audioStartTime = ctx.currentTime;
      audioOnEnd = typeof onEnd === 'function' ? onEnd : null;
      mode = 'audio';
      active = true;
      progress = 0;

      src.onended = () => {
        if (bufferSource === src && mode === 'audio') {
          const done = audioOnEnd;
          stopInternal(false);
          if (done) done();
        }
      };

      src.start(0);
      emitState();
      return { duration: audioDuration };
    },

    async startMic() {
      stopInternal(false);

      if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
        throw new Error('Microphone capture is not available in this environment.');
      }

      const ctx = ensureAudioContext();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const src = ctx.createMediaStreamSource(stream);
      // Connect only to analyser (do NOT route mic to speakers to prevent feedback)
      src.connect(analyser);
      try {
        analyser.disconnect(ctx.destination);
      } catch {
        // Not connected to destination
      }

      mediaStream = stream;
      mediaSource = src;
      mode = 'mic';
      active = true;
      progress = 0;
      emitState();
    },

    stopMic() {
      if (mode === 'mic') {
        stopInternal(false);
      }
    },

    stop() {
      stopInternal(false);
    },

    setPoseAtProgress(p) {
      if (!timeline || !timeline.duration) return this.getPose();
      const clampedP = clamp(Number.isFinite(p) ? p : 0, 0, 1);
      progress = clampedP;
      timelineTime = clampedP * timeline.duration;
      const sample = sampleTimelineAtTime(timeline, timelineTime);
      expressions = sample.expressions;
      viseme = sample.viseme;
      energy = sample.energy;
      emphasis = sample.emphasis;
      active = clampedP > 0 && clampedP < 1;
      mode = active ? 'text' : 'idle';
      return this.getPose();
    },

    update(dt) {
      const safeDt = Number.isFinite(dt) ? clamp(dt, 0, 0.1) : 0;
      if (!active) return this.getPose();

      if (mode === 'text' && timeline) {
        timelineTime += safeDt;
        progress = clamp(timelineTime / Math.max(0.001, timeline.duration), 0, 1);
        const sample = sampleTimelineAtTime(timeline, timelineTime);
        expressions = sample.expressions;
        viseme = sample.viseme;
        energy = sample.energy;
        emphasis = sample.emphasis;

        // Finish once visual timeline ends (or slightly after TTS finishes if shorter)
        const shouldEnd =
          timelineTime >= timeline.duration && (!ttsActive || ttsFinished || timelineTime >= timeline.duration + 0.45);
        if (shouldEnd) {
          const done = textOnEnd;
          stopInternal(false);
          if (done) done();
        }
      } else if (mode === 'audio' || mode === 'mic') {
        if (mode === 'audio' && audioCtx) {
          progress = clamp((audioCtx.currentTime - audioStartTime) / audioDuration, 0, 1);
        }
        envelopeAccum += safeDt;
        if (envelopeAccum >= ENVELOPE_STEP) {
          while (envelopeAccum >= ENVELOPE_STEP) {
            envelopeAccum -= ENVELOPE_STEP;
          }
          analyzeSpectrumStep();
        }
      }

      return this.getPose();
    },

    getPose() {
      return {
        expressions: { ...expressions },
        active,
        viseme,
        energy,
        emphasis,
        progress,
        mode,
      };
    },

    isActive() {
      return active;
    },

    getMode() {
      return mode;
    },

    onStateChange(cb) {
      if (typeof cb !== 'function') return () => {};
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
  };
}
