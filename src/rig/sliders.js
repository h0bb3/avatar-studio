/**
 * From named sliders to identity modes, the same way for the rig and for the photo fit.
 *
 * Every slider is one direction, except the lips. Mouths of thin-lipped, ordinary and full-lipped people lie on a
 * curve: thin lips are narrow but as far out as ordinary ones, and only full ones come forward. The slider moves a
 * head along that curve from where it is, in steps that shrink towards the thinnest and fullest lips people have.
 */

/** Height of the lips in mm, less that of the average head. */
export function lipHeight(raw, lips) {
  let h = 0;
  for (let k = 0; k < lips.height.length; k++) h += lips.height[k] * (raw[k] || 0);
  return h;
}

/** Moves `raw` in place; moving back by `-steps` returns to the same head. */
export function moveLips(raw, steps, sliderVectors, lips) {
  if (!steps) return;
  const a = lipHeight(raw, lips);
  const [thin, full] = lips.reach;
  const spread = (h) => { const r = h < 0 ? thin : full; return r * Math.sinh(h / r); };
  const gather = (s) => { const r = s < 0 ? thin : full; return r * Math.asinh(s / r); };
  const b = gather(spread(a) + steps * lips.step);
  const rise = sliderVectors.lipFullness;
  for (let k = 0; k < rise.length; k++) raw[k] += (rise[k] / lips.step) * (b - a) + lips.bend[k] * (b * b - a * a);
}

/** Adds the sliders to `raw`. The lips come last, since they start from the head the others make. */
export function addSliders(raw, values, { sliderDefs, sliderVectors, lips }) {
  for (const { id } of sliderDefs) {
    const v = Number(values[id]) || 0;
    const vec = sliderVectors[id];
    if (!v || !vec || id === 'lipFullness') continue;
    for (let k = 0; k < Math.min(raw.length, vec.length); k++) raw[k] += v * vec[k];
  }
  moveLips(raw, Number(values.lipFullness) || 0, sliderVectors, lips);
}
