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
    jaw_drop: 0.08,
    lips_toward: 0.16,
    lip_pressor_l: 0.44,
    lip_pressor_r: 0.44,
    lip_tightener_l: 0.22,
    lip_tightener_r: 0.22,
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
    lip_funneler_lt: 0.34,
    lip_funneler_rt: 0.34,
    lip_funneler_lb: 0.30,
    lip_funneler_rb: 0.30,
    lip_pucker_l: 0.60,
    lip_pucker_r: 0.60,
    jaw_drop: 0.22,
    tongue_down: 0.10,
  },
  // oo, u, w: a small round opening. The funnel shapes bare the teeth.
  puckered: {
    lip_funneler_lt: 0.08,
    lip_funneler_rt: 0.08,
    lip_funneler_lb: 0.08,
    lip_funneler_rb: 0.08,
    lip_pucker_l: 0.92,
    lip_pucker_r: 0.92,
    jaw_drop: 0.08,
    lips_toward: 0.10,
    tongue_down: 0.06,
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
    jaw_drop: 0.42,
    lower_lip_depressor_l: 0.16,
    lower_lip_depressor_r: 0.16,
    upper_lip_raiser_l: 0.07,
    upper_lip_raiser_r: 0.07,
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
  puckered: 0.118,
  wide: 0.104,
  open: 0.124,
  alveolar: 0.068,
  sibilant: 0.088,
  velar: 0.072,
  rest: 0.070,
});

// How early the lips start on a sound, and how late they let go, in seconds.
// Rounding begins already in the sound before it.
const VISEME_LEAD_SEC = Object.freeze({ bilabial: 0.042, labiodental: 0.045, rounded: 0.085, puckered: 0.095 });

const DIGRAPH_RULES = [
  ['ph', 'labiodental', 0.95],
  ['sh', 'sibilant', 1.0],
  ['ch', 'sibilant', 1.0],
  ['sj', 'sibilant', 0.95],
  ['tj', 'sibilant', 0.95],
  ['kj', 'sibilant', 0.90],
  ['th', 'alveolar', 0.85],
  ['ng', 'velar', 0.72],
  ['qu', 'puckered', 0.92],
  ['ee', 'wide', 1.0],
  ['ea', 'wide', 0.92],
  ['ie', 'wide', 0.90],
  ['ey', 'wide', 0.88],
  ['oo', 'puckered', 1.0],
  ['ou', 'puckered', 0.92],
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
  u: ['puckered', 0.88],
  w: ['puckered', 0.92],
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
 * Enforce Google GNM OpenXR Head v4 invariant for `lips_toward`:
 * `lips_toward` is a jaw-compensation blendshape, so driving it high at closed
 * jaw pushes the lower lip over the upper lip.
 *
 * @param {Record<string, number>} expressions
 */
function enforceLipsTowardInvariant(expressions) {
  const finalJawDrop = clamp(expressions.jaw_drop || 0, 0, 1);
  if (expressions.lips_toward !== undefined) {
    expressions.lips_toward = clamp(
      expressions.lips_toward,
      0,
      Math.min(0.95, finalJawDrop * 1.1 + 0.14),
    );
  }
  return expressions;
}

const ONES_WORDS = [
  'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
  'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
  'seventeen', 'eighteen', 'nineteen',
];
const TENS_WORDS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];

function intUnder1000ToWords(n) {
  const parts = [];
  const hundreds = Math.floor(n / 100);
  const rem = n % 100;
  if (hundreds > 0) {
    parts.push(`${ONES_WORDS[hundreds]} hundred`);
  }
  if (rem >= 20) {
    parts.push(TENS_WORDS[Math.floor(rem / 10)]);
    if (rem % 10 > 0) parts.push(ONES_WORDS[rem % 10]);
  } else if (rem > 0) {
    parts.push(ONES_WORDS[rem]);
  }
  return parts.join(' ');
}

function integerToWords(digits, allowYearHeuristic = true) {
  // Preserve leading zeros (e.g., "007" -> "zero zero seven")
  if (digits.length > 1 && digits.startsWith('0')) {
    return digits.split('').map((d) => ONES_WORDS[Number(d)]).join(' ');
  }

  // Spoken year heuristic for 1100-2099 (e.g., "2026" -> "twenty twenty six")
  if (allowYearHeuristic && digits.length === 4) {
    const num = Number(digits);
    if (num === 2000) return 'two thousand';
    if (num > 2000 && num < 2010) return `two thousand ${ONES_WORDS[num - 2000]}`;
    if (num >= 1100 && num <= 2099) {
      const hi = Math.floor(num / 100);
      const lo = num % 100;
      if (lo === 0) return `${intUnder1000ToWords(hi)} hundred`;
      if (lo < 10) return `${intUnder1000ToWords(hi)} oh ${ONES_WORDS[lo]}`;
      return `${intUnder1000ToWords(hi)} ${intUnder1000ToWords(lo)}`;
    }
  }

  const num = Number(digits);
  if (!Number.isFinite(num) || digits.length > 9) {
    return digits.split('').map((d) => ONES_WORDS[Number(d)]).join(' ');
  }
  if (num === 0) return 'zero';

  const parts = [];
  const millions = Math.floor(num / 1000000);
  const thousands = Math.floor((num % 1000000) / 1000);
  const rest = num % 1000;
  if (millions > 0) parts.push(`${intUnder1000ToWords(millions)} million`);
  if (thousands > 0) parts.push(`${intUnder1000ToWords(thousands)} thousand`);
  if (rest > 0) parts.push(intUnder1000ToWords(rest));
  return parts.join(' ');
}

const SV_ONES = [
  'noll', 'ett', 'två', 'tre', 'fyra', 'fem', 'sex', 'sju', 'åtta', 'nio',
  'tio', 'elva', 'tolv', 'tretton', 'fjorton', 'femton', 'sexton',
  'sjutton', 'arton', 'nitton',
];
const SV_TENS = ['', '', 'tjugo', 'trettio', 'fyrtio', 'femtio', 'sextio', 'sjuttio', 'åttio', 'nittio'];

function isSwedishText(text, lang) {
  if (typeof lang === 'string' && lang.length > 0) {
    return lang.toLowerCase().startsWith('sv');
  }
  const s = String(text ?? '');
  return /[åäöÅÄÖ]/.test(s) || /\b(och|är|jag|du|vi|det|som|att|på|av|för|med|till|inte|har|kan|hej|ett|en)\b/i.test(s);
}

function svUnder100(n) {
  if (n < 20) return SV_ONES[n];
  const t = Math.floor(n / 10);
  const r = n % 10;
  return r === 0 ? SV_TENS[t] : `${SV_TENS[t]}${SV_ONES[r]}`;
}

function svUnder1000(n) {
  const h = Math.floor(n / 100);
  const r = n % 100;
  const hWord = h === 0 ? '' : h === 1 ? 'hundra' : `${SV_ONES[h]}hundra`;
  return r === 0 ? hWord : `${hWord}${svUnder100(r)}`;
}

function svIntegerToWords(digits, allowYearHeuristic = true) {
  if (digits.length > 1 && digits.startsWith('0')) {
    return digits.split('').map((d) => SV_ONES[Number(d)]).join(' ');
  }
  const num = Number(digits);
  if (!Number.isFinite(num) || digits.length > 9) {
    return digits.split('').map((d) => SV_ONES[Number(d)]).join(' ');
  }
  if (num === 0) return 'noll';
  if (allowYearHeuristic && num >= 1100 && num <= 2099) {
    const hi = Math.floor(num / 100);
    const lo = num % 100;
    if (lo === 0) return `${svUnder100(hi)}hundra`;
    return `${svUnder100(hi)}hundra${svUnder100(lo)}`;
  }
  const parts = [];
  const millions = Math.floor(num / 1000000);
  const thousands = Math.floor((num % 1000000) / 1000);
  const rest = num % 1000;
  if (millions > 0) parts.push(millions === 1 ? 'en miljon' : `${svUnder1000(millions)} miljoner`);
  if (thousands > 0) parts.push(thousands === 1 ? 'tusen' : `${svUnder1000(thousands)}tusen`);
  if (rest > 0) parts.push(svUnder1000(rest));
  return parts.join(' ');
}

/**
 * Expand numeric tokens into spoken English or Swedish words (auto-detecting Swedish
 * when `lang` is omitted) so digit-heavy strings (e.g. "2026") produce realistic visemes.
 *
 * @param {string} text
 * @param {string} [lang]
 * @returns {string}
 */
export function expandNumbersToWords(text, lang) {
  const raw = String(text ?? '');
  const sv = isSwedishText(raw, lang);
  const re = sv
    ? /\d{1,3}(?: \d{3})+(?:,\d{1,2}(?!\d))?|\d+(?:,\d{1,2}(?!\d))|\d+(?:\.\d+)?/g
    : /\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?/g;
  return raw.replace(re, (match) => {
    if (sv) {
      const noSpaces = match.replace(/ /g, '');
      const commaIdx = noSpaces.indexOf(',');
      if (commaIdx !== -1) {
        const intPart = noSpaces.slice(0, commaIdx);
        const fracPart = noSpaces.slice(commaIdx + 1);
        const fracWords = fracPart.split('').map((d) => SV_ONES[Number(d)]).join(' ');
        return `${svIntegerToWords(intPart, false)} komma ${fracWords}`;
      }
      const dotIdx = noSpaces.indexOf('.');
      if (dotIdx !== -1) {
        const intPart = noSpaces.slice(0, dotIdx);
        const fracPart = noSpaces.slice(dotIdx + 1);
        const fracWords = fracPart.split('').map((d) => SV_ONES[Number(d)]).join(' ');
        return `${svIntegerToWords(intPart, false)} komma ${fracWords}`;
      }
      return svIntegerToWords(noSpaces, !match.includes(' '));
    }
    const hasComma = match.includes(',');
    const clean = match.replace(/,/g, '');
    const dotIdx = clean.indexOf('.');
    if (dotIdx !== -1) {
      const intPart = clean.slice(0, dotIdx);
      const fracPart = clean.slice(dotIdx + 1);
      const fracWords = fracPart.split('').map((d) => ONES_WORDS[Number(d)]).join(' ');
      return `${integerToWords(intPart, false)} point ${fracWords}`;
    }
    return integerToWords(clean, !hasComma);
  });
}

/**
 * Expand numbers while keeping a mapping from original `raw` character indices
 * to expanded string offsets so Web Speech `onboundary` events resync accurately.
 *
 * @param {string} raw
 * @param {string} [lang]
 */
function expandNumbersWithMap(raw, lang) {
  const effLang = isSwedishText(raw, lang) ? 'sv' : 'en';
  const regex = effLang === 'sv'
    ? /\d{1,3}(?: \d{3})+(?:,\d{1,2}(?!\d))?|\d+(?:,\d{1,2}(?!\d))|\d+(?:\.\d+)?/g
    : /\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?/g;
  let expanded = '';
  /** @type {Array<{ rawIndex: number, expIndex: number }>} */
  const anchors = [];
  let lastEnd = 0;
  let m;
  while ((m = regex.exec(raw)) !== null) {
    if (m.index > lastEnd) {
      anchors.push({ rawIndex: lastEnd, expIndex: expanded.length });
      expanded += raw.slice(lastEnd, m.index);
    }
    anchors.push({ rawIndex: m.index, expIndex: expanded.length });
    expanded += expandNumbersToWords(m[0], effLang);
    lastEnd = m.index + m[0].length;
  }
  if (lastEnd < raw.length) {
    anchors.push({ rawIndex: lastEnd, expIndex: expanded.length });
    expanded += raw.slice(lastEnd);
  }
  anchors.push({ rawIndex: raw.length, expIndex: expanded.length });
  return { expanded, anchors };
}

/**
 * Convert text (English / Swedish friendly) into a timed viseme sequence with
 * natural syllable cadence and stress emphasis markers.
 *
 * @param {string} text
 * @param {number} [rate=1.0]
 */
export function buildVisemeTimeline(text, rate = 1.0, lang) {
  const safeRate = clamp(Number.isFinite(rate) ? rate : 1.0, 0.4, 2.5);
  const raw = String(text ?? '').trim();
  if (!raw) {
    return { text: '', expandedText: '', rate: safeRate, duration: 0, segments: [], charOffsets: [] };
  }

  const { expanded, anchors } = expandNumbersWithMap(raw, lang);
  const lower = expanded.toLowerCase();
  /** @type {Array<{ viseme: string, start: number, end: number, duration: number, weight: number, emphasis: number, token: string, isBilabial: boolean, expIndex: number }>} */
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
          expIndex: i,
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
        expIndex: i,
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
      matched.viseme === 'open' || matched.viseme === 'wide' || matched.viseme === 'rounded' || matched.viseme === 'puckered';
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
      expIndex: i,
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
    expIndex: lower.length,
  });
  cursor += tailDur;

  // Build compact raw-char -> timeline-time lookup for Web Speech onboundary resync
  const charOffsets = anchors.map((anchor) => {
    let time = 0;
    for (let s = 0; s < segments.length; s++) {
      if (segments[s].expIndex >= anchor.expIndex) {
        time = segments[s].start;
        break;
      }
      time = segments[s].end;
    }
    return { rawIndex: anchor.rawIndex, expIndex: anchor.expIndex, time };
  });

  return {
    text: raw,
    expandedText: expanded,
    rate: safeRate,
    duration: cursor,
    segments,
    charOffsets,
  };
}

function lookupTimelineTimeForChar(timeline, rawCharIndex) {
  if (!timeline || !timeline.segments?.length) return null;
  const rawLen = Math.max(1, timeline.text?.length || 1);
  const clampedRaw = clamp(rawCharIndex, 0, rawLen);
  const anchors = timeline.charOffsets;
  let expIndex = (clampedRaw / rawLen) * (timeline.expandedText?.length || rawLen);
  if (anchors && anchors.length >= 2) {
    for (let i = 0; i < anchors.length - 1; i++) {
      const a = anchors[i];
      const b = anchors[i + 1];
      if (clampedRaw >= a.rawIndex && clampedRaw <= b.rawIndex) {
        const span = Math.max(1, b.rawIndex - a.rawIndex);
        const u = (clampedRaw - a.rawIndex) / span;
        expIndex = a.expIndex + (b.expIndex - a.expIndex) * u;
        break;
      }
    }
  }
  for (let s = 0; s < timeline.segments.length; s++) {
    const seg = timeline.segments[s];
    if (seg.expIndex >= expIndex) return seg.start;
  }
  return timeline.duration;
}

/**
 * Evaluate a viseme timeline at absolute time `t` seconds using overlapping
 * raised-cosine coarticulation envelopes, preserving crisp bilabial closures.
 */
function sampleTimelineAtTime(timeline, t) {
  /** @type {Record<string, number>} */
  const expressions = {};
  if (!timeline || !timeline.segments.length || timeline.duration <= 0) {
    return { expressions, viseme: 'rest', bilabial: 0, energy: 0, emphasis: 0 };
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
    const pad = VISEME_LEAD_SEC[seg.viseme] ?? 0.062;
    const winStart = seg.start - pad;
    const fade = Math.min(pad, Math.max(0.001, timeline.duration - seg.end)); // back at rest when the line ends
    const winEnd = seg.end + fade;
    if (time < winStart || time > winEnd) continue;

    let env = 0;
    const edge = seg.isBilabial ? 0.88 : 0.68;
    if (time < seg.start) {
      env = edge * raisedCosine((time - winStart) / pad);
    } else if (time > seg.end) {
      env = edge * (1 - raisedCosine((time - seg.end) / fade));
    } else {
      // A vowel opens towards its middle instead of standing still
      const u = (time - seg.start) / Math.max(0.001, seg.duration);
      env = seg.isBilabial ? 0.88 + 0.12 * Math.sin(Math.PI * u) : 0.68 + 0.32 * Math.sin(Math.PI * u);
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

    if (seg.viseme === 'open' || seg.viseme === 'rounded' || seg.viseme === 'puckered' || seg.viseme === 'wide') {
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

  // Bilabial closure priority: keep jaw low (0.08-0.12 scaled) and derive
  // jaw-compensated `lips_toward` so the lower lip never inverts over the upper lip.
  if (bilabialClosure > 0.18) {
    const suppress = clamp((bilabialClosure - 0.18) / 0.55, 0, 1);
    const keepJaw = 1 - suppress;

    const rawJaw = expressions.jaw_drop || 0;
    const targetSealJaw = 0.09 * bilabialClosure;
    const dampedJaw = rawJaw * keepJaw;
    const maxJaw = 0.12 + 0.55 * keepJaw;
    expressions.jaw_drop = clamp(Math.max(dampedJaw, targetSealJaw), 0, maxJaw);

    if (expressions.lower_lip_depressor_l) expressions.lower_lip_depressor_l *= keepJaw;
    if (expressions.lower_lip_depressor_r) expressions.lower_lip_depressor_r *= keepJaw;
    if (expressions.upper_lip_raiser_l) expressions.upper_lip_raiser_l *= keepJaw;
    if (expressions.upper_lip_raiser_r) expressions.upper_lip_raiser_r *= keepJaw;
    if (expressions.lip_funneler_lt) expressions.lip_funneler_lt *= keepJaw;
    if (expressions.lip_funneler_rt) expressions.lip_funneler_rt *= keepJaw;
    if (expressions.lip_funneler_lb) expressions.lip_funneler_lb *= keepJaw;
    if (expressions.lip_funneler_rb) expressions.lip_funneler_rb *= keepJaw;
    if (expressions.lip_stretcher_l) expressions.lip_stretcher_l *= keepJaw;
    if (expressions.lip_stretcher_r) expressions.lip_stretcher_r *= keepJaw;
    if (expressions.tongue_down) expressions.tongue_down *= keepJaw;

    const finalJawDrop = clamp(expressions.jaw_drop || 0, 0, 1);
    const sealedLipsToward = clamp(finalJawDrop * 1.05 + 0.08, 0.0, 0.36);
    expressions.lips_toward = (expressions.lips_toward || 0) * keepJaw + sealedLipsToward * suppress;
    expressions.lip_pressor_l = Math.max(expressions.lip_pressor_l || 0, 0.44 * bilabialClosure);
    expressions.lip_pressor_r = Math.max(expressions.lip_pressor_r || 0, 0.44 * bilabialClosure);
    expressions.lip_tightener_l = Math.max(expressions.lip_tightener_l || 0, 0.22 * bilabialClosure);
    expressions.lip_tightener_r = Math.max(expressions.lip_tightener_r || 0, 0.22 * bilabialClosure);
    expressions.chin_raiser_b = Math.max(expressions.chin_raiser_b || 0, 0.14 * bilabialClosure);
    dominantViseme = 'bilabial';
  }

  for (const k of Object.keys(expressions)) {
    const val = clamp(expressions[k], 0, 1);
    if (val < 0.005) delete expressions[k];
    else expressions[k] = val;
  }

  enforceLipsTowardInvariant(expressions);

  return {
    expressions,
    viseme: dominantViseme,
    bilabial: clamp(bilabialClosure, 0, 1),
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
  let bilabial = 0;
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
  let ttsStarted = false;
  let ttsFinished = false;
  let ttsElapsed = 0;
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
    bilabial = 0;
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

  function cleanupSpeech(forceCancel = true) {
    if (
      forceCancel &&
      typeof window !== 'undefined' &&
      window.speechSynthesis &&
      activeUtterance &&
      !ttsFinished
    ) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore synthesis cancel failures
      }
    }
    activeUtterance = null;
    ttsActive = false;
    ttsStarted = false;
    ttsFinished = false;
    ttsElapsed = 0;
    textOnEnd = null;
  }

  function stopInternal(resetTimeline = false, cancelSpeech = true) {
    const wasActive = active || mode !== 'idle';
    cleanupSpeech(cancelSpeech);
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
    const bilabialSuppress = closure > 0.18 ? clamp((closure - 0.18) / 0.55, 0, 1) : 0;
    const bilabialKeep = 1 - bilabialSuppress;
    bilabial = clamp(closure, 0, 1);

    const baseJaw = clamp(smoothedLow * 0.68 + smoothedMid * 0.16, 0, 0.72) * openScale;
    const jaw =
      closure > 0.22
        ? clamp(Math.max(baseJaw, 0.09 * closure), 0, 0.12 + 0.55 * bilabialKeep)
        : baseJaw;
    const roundness =
      clamp(smoothedLow * 0.72 - smoothedMid * 0.35 - smoothedHigh * 0.2, 0, 0.72) *
      openScale *
      bilabialKeep;
    const spread =
      clamp(smoothedMid * 0.62 + smoothedHigh * 0.42 - roundness * 0.4, 0, 0.68) *
      openScale *
      bilabialKeep;
    const fricative = clamp(smoothedHigh * 0.55, 0, 0.55) * openScale * bilabialKeep;

    if (jaw > 0.01) {
      next.jaw_drop = jaw;
      if (jaw * bilabialKeep > 0.01) {
        next.lower_lip_depressor_l = jaw * 0.32 * bilabialKeep;
        next.lower_lip_depressor_r = jaw * 0.32 * bilabialKeep;
        next.tongue_down = jaw * 0.30 * bilabialKeep;
      }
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

    if (closure > 0.22) {
      const finalJawDrop = clamp(next.jaw_drop || 0, 0, 1);
      const sealedLipsToward = clamp(finalJawDrop * 1.05 + 0.08, 0.0, 0.36);
      next.lips_toward = sealedLipsToward * clamp(closure / 0.65, 0, 1);
      next.lip_pressor_l = clamp(closure * 0.44, 0, 0.46);
      next.lip_pressor_r = clamp(closure * 0.44, 0, 0.46);
      next.lip_tightener_l = Math.max(next.lip_tightener_l || 0, clamp(closure * 0.22, 0, 1));
      next.lip_tightener_r = Math.max(next.lip_tightener_r || 0, clamp(closure * 0.22, 0, 1));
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

    enforceLipsTowardInvariant(next);
    expressions = next;
  }

  return {
    buildVisemeTimeline,
    expandNumbersToWords,

    speakText(text, opts = {}) {
      const { useWebSpeech = true, rate = 1.0, lang, pitch, onEnd } = opts;
      stopInternal(false, true);

      const effLang = lang || (isSwedishText(text) ? 'sv-SE' : undefined);
      timeline = buildVisemeTimeline(text, rate, effLang);
      if (!timeline.duration) {
        if (typeof onEnd === 'function') onEnd();
        return timeline;
      }

      mode = 'text';
      active = true;
      timelineTime = 0;
      ttsElapsed = 0;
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
          if (effLang) utter.lang = effLang;
          if (Number.isFinite(pitch)) utter.pitch = pitch;

          activeUtterance = utter;
          ttsActive = true;
          ttsStarted = false;
          ttsFinished = false;

          utter.onstart = () => {
            if (activeUtterance === utter) ttsStarted = true;
          };
          utter.onboundary = (ev) => {
            if (activeUtterance !== utter) return;
            ttsStarted = true;
            if (typeof ev?.charIndex === 'number' && timeline) {
              const mapped = lookupTimelineTimeForChar(timeline, ev.charIndex);
              if (Number.isFinite(mapped)) {
                const delta = mapped - timelineTime;
                if (Math.abs(delta) > 0.04) {
                  timelineTime = clamp(timelineTime + delta * 0.65, 0, timeline.duration);
                }
              }
            }
          };
          utter.onend = () => {
            if (activeUtterance === utter) ttsFinished = true;
          };
          utter.onerror = () => {
            if (activeUtterance === utter) {
              ttsActive = false;
              ttsFinished = true;
            }
          };

          window.speechSynthesis.speak(utter);
        } catch {
          ttsActive = false;
          ttsStarted = false;
          ttsFinished = false;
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
      bilabial = sample.bilabial;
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
        ttsElapsed += safeDt;
        const pastTimeline = timelineTime >= timeline.duration;
        progress = clamp(timelineTime / Math.max(0.001, timeline.duration), 0, 1);

        if (!pastTimeline) {
          const sample = sampleTimelineAtTime(timeline, timelineTime);
          expressions = sample.expressions;
          viseme = sample.viseme;
          bilabial = sample.bilabial;
          energy = sample.energy;
          emphasis = sample.emphasis;
        } else if (ttsActive && !ttsFinished) {
          // Hold subtle speech cadence if Web Speech runs past the estimated
          // timeline end — never cancel live speech mid-sentence!
          const overT = timelineTime - timeline.duration;
          const pulse = 0.5 + 0.5 * Math.sin(overT * 7.2);
          const wave = 0.5 + 0.5 * Math.sin(overT * 4.1 + 1.1);
          const holdJaw = 0.08 + 0.10 * pulse * wave;
          const holdExpr = {
            jaw_drop: holdJaw,
            lip_stretcher_l: 0.06 + 0.08 * (1 - pulse),
            lip_stretcher_r: 0.06 + 0.08 * (1 - pulse),
            lower_lip_depressor_l: holdJaw * 0.28,
            lower_lip_depressor_r: holdJaw * 0.28,
          };
          enforceLipsTowardInvariant(holdExpr);
          expressions = holdExpr;
          viseme = pulse > 0.5 ? 'open' : 'wide';
          bilabial = 0;
          energy = 0.16 + 0.14 * pulse;
          emphasis = 0.10 * wave;
        }

        // Only finish once TTS actually ended/errored (or wasn't used), or if
        // Web Speech silently never started after a generous fallback timeout.
        const synth = typeof window !== 'undefined' ? window.speechSynthesis : null;
        const synthIdle =
          Boolean(synth) && !synth.speaking && !synth.pending && ttsElapsed > timeline.duration + 0.5;
        const neverStartedTimeout =
          ttsActive && !ttsStarted && ttsElapsed > Math.max(5.0, timeline.duration + 3.5);
        const shouldEnd =
          pastTimeline && (!ttsActive || ttsFinished || synthIdle || neverStartedTimeout);

        if (shouldEnd) {
          const done = textOnEnd;
          stopInternal(false, false);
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
      const out = { ...expressions };
      enforceLipsTowardInvariant(out);
      return {
        expressions: out,
        active,
        viseme,
        bilabial: clamp(bilabial, 0, 1),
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
