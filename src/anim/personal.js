/**
 * Nobody makes a face quite like anybody else. This turns the weights of an expression preset into one person's:
 * some muscles pull more than others, one side a little more than the other, and a smile is carried by the corners
 * of the mouth, by the upper lip, or by both lips. The seed decides, so a person keeps the same way.
 */

// Eyelids and lips must meet, and the gaze has its own way
const FIXED = /^(eyes_|lips_toward|tongue_)/;

function rnd(seed, name) {
  let h = 2166136261 ^ Math.floor(seed * 131071);
  for (let i = 0; i < name.length; i++) h = Math.imul(h ^ name.charCodeAt(i), 16777619);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b); h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (((h ^ (h >>> 16)) >>> 0) / 4294967296) * 2 - 1;
}

/** @param amount 0 (as the preset says) to 1 */
export function personalExpression(weights, seed, amount) {
  if (!(amount > 0)) return { ...weights };
  const own = (name) => amount * rnd(seed, name);
  const out = {};
  const add = (key, v) => { out[key] = Math.min(1, Math.max(0, (out[key] ?? weights[key] ?? 0) + v)); };
  for (const [key, w] of Object.entries(weights)) {
    const [, muscle, side] = key.match(/^(.*?)(?:_(l|r)[tb]?)?$/);
    const lean = side ? (side === 'l' ? 1 : -1) * own(`${muscle} side`) * 0.14 : 0;
    out[key] = FIXED.test(key) ? w : Math.min(1, w * (1 + own(muscle) * (key === 'jaw_drop' ? 0.30 : 0.38) + lean));
  }
  const smile = ((weights.lip_corner_puller_l ?? 0) + (weights.lip_corner_puller_r ?? 0)) / 2;
  for (const s of ['l', 'r']) {
    add(`upper_lip_raiser_${s}`, smile * own('smile lip') * 0.30);
    add(`lip_stretcher_${s}`, smile * own('smile wide') * 0.28);
    add(`lower_lip_depressor_${s}`, smile * own('smile lower') * 0.22);
    add(`cheek_raiser_${s}`, smile * own('smile cheeks') * 0.25);
    add(`chin_raiser_b`, smile * Math.max(0, own('smile chin')) * 0.12);
  }
  return out;
}
