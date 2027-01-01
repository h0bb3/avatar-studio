/**
 * From named sliders to identity modes, the same way for the rig and for the photo fit.
 *
 * Every slider is one direction, except the lips. The slider moves a head along a curve from where it is, in steps
 * that shrink towards the thinnest and fullest lips people have. The curve lives in four modes of the lips' own, after
 * the learned ones: the height of the lips and three measures of the mouth from the side, one mm each. Thin lips stay
 * as far out as ordinary ones and keep a round lower lip, and only full ones come forward. The learned modes cannot
 * do that, since the thin-lipped people among the scanned are older and their whole mouth lies further back, so thin
 * lips looked sucked in.
 *
 * A head keeps its mouth (`keepLips`): a random face and every slider but the lips and the sex leave the lips as
 * high and as far out as they were (age thins them, along the same curve). Left to chance and to the age slider, half of the start avatars had a mouth
 * further in than most people's, and the same Lip Fullness meant other lips on every face.
 *
 * Age bends: people grow heavier until fifty and thinner after it (`scripts/scans/learn_age.py`). It is counted in
 * steps: 0 is 35 years, -1 is 17 and 1 is 72.
 */

/** Height of the lips in mm, less that of the average head. */
export function lipHeight(raw, lips) {
  let h = 0;
  for (let k = 0; k < lips.height.length; k++) h += lips.height[k] * (raw[k] || 0);
  return h;
}

/** How many steps of the slider the lips of `raw` are from ordinary ones. */
export function lipSteps(raw, lips) {
  const h = lipHeight(raw, lips);
  const r = lips.reach[h < 0 ? 0 : 1];
  return (r * Math.sinh(h / r)) / lips.step;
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

/** Adds `change`, in the learned modes, to `raw` and takes back what it does to the lips (`lips.keep`, mm a mode). */
export function keepLips(raw, change, lips) {
  for (let k = 0; k < change.length; k++) raw[k] += change[k];
  lips.keep.forEach((row, i) => {
    let mm = 0;
    for (let k = 0; k < row.length; k++) mm += row[k] * (change[k] || 0);
    raw[lips.modes[i]] += mm;
  });
}

/**
 * What the sliders but the lips add to a head. Women and men differ in their lips, so the sex is not taken back.
 * Without `age` (the photo fit) that slider does nothing.
 */
export function plainSliders(values, { sliderDefs, sliderVectors, lips, age }) {
  const out = new Float64Array(lips.height.length);
  const change = new Float64Array(lips.modes[0]);
  for (const { id } of sliderDefs) {
    const v = Number(values[id]) || 0;
    const vec = sliderVectors[id];
    if (!v || !vec || id === 'lipFullness' || (id === 'age' && !age)) continue;
    const to = id === 'gender' ? out : change;
    for (let k = 0; k < Math.min(to.length, vec.length); k++) to[k] += v * vec[k] + (id === 'age' ? v * v * age.bend[k] : 0);
  }
  keepLips(out, change, lips);
  return out;
}

/** Adds the sliders to `raw`. The lips come last, since they start from the head the others make. */
export function addSliders(raw, values, data) {
  const plain = plainSliders(values, data);
  for (let k = 0; k < Math.min(raw.length, plain.length); k++) raw[k] += plain[k];
  const aged = data.age ? (Number(values.age) || 0) * data.age.lips : 0; // lips grow thinner with age
  moveLips(raw, (Number(values.lipFullness) || 0) + aged, data.sliderVectors, data.lips);
}
