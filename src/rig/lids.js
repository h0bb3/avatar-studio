/**
 * The eyelids: the wet edge that lies on the eyeball, the thickness of the lid, the fold of the upper one, and the
 * line the lashes grow from.
 *
 * GNM's own lids are 1-2 mm between points, without an edge or a fold. Here a fine ring of points round each eye takes
 * their place (public/assets/lids.bin, scripts/build_lids.py). Each column of the ring runs from the eyeball outwards.
 * From the head it takes where the lid touches the eyeball and how the skin lies towards brow and cheek. What is in
 * between is drawn as a profile: along the eyeball (`a`) and out from it (`h`), in millimetres. So the lids are whole
 * on every head and in every expression, and closed lids meet instead of crossing.
 */
import * as THREE from 'three';

const { clamp, lerp, smoothstep } = THREE.MathUtils;

// Rows of a column, from the eyeball outwards
const INSIDE = 2;    // behind the lid, seen only through the cornea
const TEARS = 3;     // the film of tears between eyeball and lid
const EDGE = 5;      // the edge of the lid, about as wide as the lid is thick
const TURN = 4;      // round the front corner, where the lashes grow
const SKIN = 22;     // the lid's skin with the fold, up to where the head's own skin takes over
const OUTER = 6;     // the head's own skin
const FIRST_SKIN = INSIDE + TEARS + EDGE + TURN;
export const LID_ROWS = FIRST_SKIN + SKIN + OUTER;
const EVEN = 8;      // rounds that even out the skin between the lid and the head's own
const EASE = 30;       // and how many the step below a shut lower lid is
const POLYGON = 14;  // corners of the curve that the rows of the skin are drawn along
// Where the corners lie on a lid without a fold, as a share of the way
const PLAIN = [0, 0.09, 0.18, 0.26, 0.32, 0.37, 0.41, 0.45, 0.50, 0.57, 0.66, 0.77, 0.88, 1];
export const LASH_ROW = INSIDE + TEARS + EDGE + 1;
/** Rows without a place of their own on the picture of the skin. */
export const BARE_ROWS = INSIDE + TEARS;
/** The first row of the film of tears, on the eyeball. */
export const WHITE_ROW = INSIDE;
/** The last row of the film of tears, where one stops seeing the eyeball. */
export const FILM_ROW = INSIDE + TEARS - 1;

const THICK = { upper: 1.7, lower: 1.3, nose: 0.9, temple: 1.1 };   // mm; anatomy says about 2 at the middle
const ROUND = 0.6;    // mm: radius of the lid's front corner
const FILM = 0.02;   // mm the lids lie outside the eyeball
// mm from the middle of the pupil up to the resting upper lid: people have 2.5 to 5.5. Some learned heads have less than
// one, since the scans' lashes hide the edge; below this the lid is lifted, more the further down it is
const OPEN = 3.4;

/**
 * The corners of the eye. By the temple the lids meet on the eyeball itself: on front photos of scanned people the white
 * runs out in a sharp point 10 to 11 mm from the pupil, and what goes on beyond it is a crease and the lashes. By the
 * nose the corner lies 15 to 16 mm from the pupil, on the skin in front of the eyeball, and a little red tissue fills the
 * way down to it. Each corner lies on the ring's first column or its middle one, at a row, moved by `shift` (mm: towards
 * the temple, up, forward), and `leaves` is the angle where the lids leave the eyeball. `upper`, `lower`: where the lid
 * begins to run on to the corner (0 nose, 1 temple), and how much of the way to the corner's height is left along the way.
 * `shut`: closed lids need no room for the red tissue. They run almost straight from the front of the eyeball to a corner
 * further forward. Along the eyeball they made a valley before the corner and a ledge beyond it that caught the lamp.
 */
const CORNERS = [
  { row: 6.6, shift: [0.4, 0, -2.0], leaves: 0.80, shut: { forward: 1.0, leaves: 0.42 }, upper: [0.32, (q) => 1 - q ** 1.1], lower: [0.32, (q) => (1 - q) ** 1.5] },
  { row: 0, shift: [-2.8, -1.4, 3.0], leaves: null, upper: [0.58, (q) => 1 - q ** 1.15], lower: [0.46, (q) => 1 - q ** 2.1] },
];

// The shade of the fold along the skin of the lid: just under its lip, on the hanging skin (-1 before it), and on that skin under a heavy brow
const along = Array.from({ length: SKIN }, (_, n) => ((n + 1) / SKIN) * (POLYGON - 1));
const HANGS = along.map((q) => (q < 5 ? -1 : 1 - smoothstep(q, 5.5, 8.9)));
const ROOFED = along.map((q) => 0.9 - 0.6 * smoothstep(q, 5.5, 8.5));

// How far down the lid a lamp from above throws the shadow of the fold, in mm
const CAST = 3.6;

/** The same number between -0.5 and 0.5 every time for the same place on the ring. */
const chance = (c, r, side) => { const x = Math.sin(c * 12.9898 + r * 78.233 + side * 37.7) * 43758.5453; return x - Math.floor(x) - 0.5; };

/** What the slider means: how much skin is folded, how much of the lid shows below the fold, and so on. */
function foldShape(v) {
  const at = (low, mid, high) => (v < 0 ? lerp(mid, low, -v) : lerp(mid, high, v));
  return {
    amount: smoothstep(v, -0.95, -0.45),            // 0: the skin runs smoothly down to the lashes
    shows: v < -0.5 ? 1.0 : v < 0 ? lerp(1.0, 3.6, (v + 0.5) * 2) : lerp(3.6, 4.7, v),
    nose: at(0.15, 0.85, 0.9),                      // how much of that is left towards the nose
    over: at(0.7, 0.6, 0.8),                        // mm the fold hangs over the crease
    full: at(0.8, 0.85, 0.8),                       // mm the fold stands out from the lid
    deep: at(0.3, 0.45, 0.7),                        // mm the crease goes in
    hollow: Math.max(0, v) * 1.3,                   // mm the skin above sinks in under the brow
    puffy: smoothstep(-v, 0.2, 1) * 0.9,            // mm the skin of a lid without a fold is rounder
    corner: smoothstep(-v, 0.25, 1),                // the skin covers the red corner by the nose (epicanthus)
  };
}

function read(buffer) {
  const length = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  let at = 4 + length;
  for (const [name, count] of Object.entries(head.counts)) { head[name] = new Uint16Array(buffer.slice(at, at + count * 2)); at += count * 2; }
  return head;
}

export function createLids(buffer, { basePos, renderToOrig, indices, eyes }) {
  const data = read(buffer);
  const { cols: COLS, base: BASE } = data;
  const POINTS = COLS * LID_ROWS;
  const first = renderToOrig.length;           // the ring's points come after the skin's own
  const drawn = new Map();
  renderToOrig.forEach((o, i) => { if (!drawn.has(o)) drawn.set(o, i); });

  // Along the columns: 0 at the corner by the nose, 1 at the outer one. `up` is 1 on the upper lid and 0 on the lower
  const col = data.turns.map((t, c) => {
    const upper = c <= COLS / 2, temple = data.turns[COLS / 2];
    const s = upper ? t / temple : (1 - t) / (1 - temple);
    const side = Math.sin(Math.min(1, s) * Math.PI);
    const thick = lerp(lerp(THICK.nose, THICK.temple, s), upper ? THICK.upper : THICK.lower, Math.pow(side, 0.6));
    // The fold begins beside the nose, runs along the lid and fades out beyond the outer corner
    const fold = upper ? smoothstep(s, 0.02, 0.18) * (1 - smoothstep(s, 0.76, 1)) : 0;
    const height = upper ? 0.80 + 0.20 * side + 0.45 * smoothstep(s, 0.8, 1) : 1.25;
    const mid = smoothstep(side, 0.15, 0.85);
    const joins = lerp(s < 0.5 ? 10.2 : 7.4, upper ? 9 : 4.6, mid);
    const epicanthus = 1 - (upper ? smoothstep(s, 0.12, 0.40) : smoothstep(s, 0, 0.14));
    const nose = 1 - smoothstep(s, 0.10, 0.34);
    return { upper, s, side, thick, nose, tilt: lerp(-0.12, upper ? -0.22 : 0.12, mid), fold, height, joins, epicanthus };
  });

  // The share of the way from the front corner of the lid to where the head's own skin takes over, for the texture
  const skinRow = (r) => (r - FIRST_SKIN + 1) / SKIN;
  /** Which row of places a row of the ring takes its colour from. */
  const station = (r, c) => {
    if (r < INSIDE + TEARS) return 0;
    if (r < INSIDE + TEARS + EDGE) return ((r - INSIDE - TEARS + 1) / EDGE) * 1.5;
    if (r < FIRST_SKIN) return 1.5 + ((r - FIRST_SKIN + TURN + 1) / TURN) * 0.6;
    if (r < FIRST_SKIN + SKIN) return lerp(2.1, col[c].joins, skinRow(r));
    return lerp(col[c].joins, BASE - 1, (r - FIRST_SKIN - SKIN + 1) / OUTER);
  };

  // Which points each place is a mix of
  const start = new Uint32Array(COLS * BASE + 1);
  data.mixCount.forEach((n, i) => { start[i + 1] = start[i] + n; });
  const share = Float32Array.from(data.share, (v) => v / 65535);
  const sides = ['left', 'right'].map((side, k) => {
    const right = k === 1;
    const mix = right ? data.mixRight : data.mixLeft;
    const eye = eyes[side];
    const from = (part) => [...new Set(part)];
    const c = eye.centre;
    // How far out the eyeball reaches, by the angle from straight ahead: the cornea stands out from the white
    const reach = new Float32Array(33);
    for (const i of from(eye.ball)) {
      const x = basePos[i * 3] - c[0], y = basePos[i * 3 + 1] - c[1], z = basePos[i * 3 + 2] - c[2];
      const r = Math.hypot(x, y, z), bin = Math.round((Math.acos(clamp(z / r, -1, 1)) / 1.2) * 32);
      if (bin <= 32) reach[bin] = Math.max(reach[bin], r);
    }
    for (let i = 0; i <= 32; i++) if (!reach[i]) { let n = i; while (n <= 32 && !reach[n]) n++; reach[i] = i ? reach[i - 1] : reach[n]; if (n <= 32 && i) reach[i] = lerp(reach[i - 1], reach[n], 1 / (n - i + 1)); }
    for (let round = 0; round < 3; round++) { const was = reach.slice(); for (let i = 1; i < 32; i++) reach[i] = (was[i - 1] + 2 * was[i] + was[i + 1]) / 4; }
    return {
      right, mix, reach, joint: 2 + k, first: first + k * POINTS, white: eye.white,
      ball: from(eye.ball), centre: c,
      border: right ? data.borderRight : data.borderLeft,
      gone: right ? data.goneRight : data.goneLeft,
      places: new Float32Array(COLS * BASE * 3), rest: new Float32Array(COLS * 3),
      edge: { upper: [], lower: [] }, line: { upper: [], lower: [] },
      shutting: 0,      // how far the lids are together, as last shaped
    };
  });

  /** The places of one eye in the head as it is now. */
  function mixPlaces(side, p, out, rows = BASE) {
    for (let c = 0; c < COLS; c++) for (let r = 0; r < rows; r++) {
      const i = c * BASE + r, o = (rows === 1 ? c : i) * 3;
      let x = 0, y = 0, z = 0;
      for (let k = start[i]; k < start[i + 1]; k++) { const v = side.mix[k] * 3, w = share[k]; x += w * p[v]; y += w * p[v + 1]; z += w * p[v + 2]; }
      out[o] = x; out[o + 1] = y; out[o + 2] = z;
    }
    return out;
  }

  /** Any value the skin has per point, spread over the ring. */
  function spread(values, size, out) {
    for (const side of sides) for (let c = 0; c < COLS; c++) for (let r = 0; r < LID_ROWS; r++) {
      const at = clamp(station(r, c), 0, BASE - 1), lo = Math.min(BASE - 2, Math.floor(at)), o = (side.first + c * LID_ROWS + r) * size;
      for (let a = 0; a < size; a++) out[o + a] = 0;
      for (const [row, w] of [[lo, 1 - (at - lo)], [lo + 1, at - lo]]) {
        const i = c * BASE + row;
        for (let k = start[i]; k < start[i + 1]; k++) { const v = drawn.get(side.mix[k]) * size; for (let a = 0; a < size; a++) out[o + a] += w * share[k] * values[v + a]; }
      }
    }
    return out;
  }

  // The skin without what the ring replaces, the ring itself, and the seam between the two
  const gone = new Set(sides.flatMap((s) => [...s.gone]));
  const tris = [];
  for (let t = 0; t < indices.length; t += 3) if (!gone.has(t / 3)) tris.push(indices[t], indices[t + 1], indices[t + 2]);
  const own = sides.map((side) => {
    const list = [];
    const add = (a, b, c) => (side.right ? list.push(a, b, c) : list.push(a, c, b));
    const at = (c, r) => side.first + (c % COLS) * LID_ROWS + r;
    for (let c = 0; c < COLS; c++) for (let r = 0; r < LID_ROWS - 1; r++) {
      add(at(c, r), at(c, r + 1), at(c + 1, r));
      add(at(c + 1, r), at(c, r + 1), at(c + 1, r + 1));
    }
    const N = side.border.length, border = (i) => drawn.get(side.border[i % N]);
    const turnOf = (i) => data.borderTurns[i % N] + Math.floor(i / N), colTurn = (c) => data.turns[c % COLS] + Math.floor(c / COLS);
    for (let c = 0, i = 0; c < COLS || i < N;) {
      if (i >= N || (c < COLS && colTurn(c + 1) <= turnOf(i + 1))) { add(at(c, LID_ROWS - 1), border(i), at(c + 1, LID_ROWS - 1)); c++; }
      else { add(at(c, LID_ROWS - 1), border(i), border(i + 1)); i++; }
    }
    return Uint32Array.from(list);
  });
  const index = new Uint32Array(tris.length + own[0].length + own[1].length);
  index.set(tris); index.set(own[0], tris.length); index.set(own[1], tris.length + own[0].length);

  // How the ring is painted: x = wet (the edge and the film of tears), y = the red corner, z = in the shade of the fold
  const paint = new Float32Array((first + 2 * POINTS) * 3);

  // How much each point of the ring is evened out (0 to 1): the skin between the lid and the head's own, and all of it
  // beyond the outer corner, where the fold ends. Not the edge of the lid, nor the seam to the head. The fold is evened
  // only from the nose to the temple (`along`), so that it keeps its shape: its line swung to and fro near the temple,
  // since the columns there lean different ways, and that looked like a corner
  // A shut eye pushes the lower lid out over the cheek towards the temple, and the step between them was a sharp crease.
  // There the skin is evened out once more, as far as the eye is shut
  const evened = [], eased = [];
  for (let c = 0; c < COLS; c++) for (let n = 0; n < SKIN + OUTER - 1; n++) {
    const k = col[c], q = ((n + 1) / SKIN) * (POLYGON - 1);
    const beyond = smoothstep(k.s, k.upper ? 0.76 : 0.72, 0.94) * smoothstep(n, 0, 7);
    const soft = Math.max(beyond, k.upper ? smoothstep(q, 8.5, 11) : smoothstep(q, 2, 7)) * (n === SKIN + OUTER - 2 ? 0.5 : 1);
    const along = k.upper ? smoothstep(k.s, 0.30, 0.50) * smoothstep(n, 0, 5) * (1 - soft) : 0;
    const at = (column, row) => (((column + COLS) % COLS) * LID_ROWS + FIRST_SKIN + row) * 3;
    const here = [at(c, n), at(c + 1, n), at(c - 1, n), at(c, n - 1), at(c, n + 1)];
    if (soft + along) evened.push({ at: here, across: soft * 0.1875, along: soft * 0.1875 + along * 0.3 });
    const step = k.upper ? 0 : 0.24 * smoothstep(k.s, 0.40, 0.62) * (1 - smoothstep(k.s, 0.90, 1)) * smoothstep(n, 1, 6) * (n === SKIN + OUTER - 2 ? 0.5 : 1);
    if (step) eased.push({ at: here, across: step, along: step });
  }
  // Those points, each with its four neighbours, as places in the list of numbers
  const lists = [evened, eased].map((points) => ({
    cells: Uint32Array.from(points.flatMap((e) => e.at)), much: Float32Array.from(points.flatMap((e) => [e.along, e.across])), moved: new Float32Array(points.length * 3),
  }));
  /** Lets every point of the ring lie as its neighbours do, as far as it is evened out. */
  function even(out, base, { cells, much, moved }, rounds, share = 1) {
    const p = out.subarray(base * 3, (base + POINTS) * 3), points = moved.length / 3;
    for (let round = 0; round < rounds; round++) {
      for (let k = 0, o = 0; k < points; k++) {
        const i = cells[k * 5], a = cells[k * 5 + 1], b = cells[k * 5 + 2], c = cells[k * 5 + 3], d = cells[k * 5 + 4], v = much[k * 2] * share, w = much[k * 2 + 1] * share, own = 1 - 2 * (v + w);
        moved[o++] = p[i] * own + v * (p[a] + p[b]) + w * (p[c] + p[d]);
        moved[o++] = p[i + 1] * own + v * (p[a + 1] + p[b + 1]) + w * (p[c + 1] + p[d + 1]);
        moved[o++] = p[i + 2] * own + v * (p[a + 2] + p[b + 2]) + w * (p[c + 2] + p[d + 2]);
      }
      for (let k = 0, o = 0; k < points; k++) { const i = cells[k * 5]; p[i] = moved[o++]; p[i + 1] = moved[o++]; p[i + 2] = moved[o++]; }
    }
  }

  const dir = new THREE.Vector3(), E = new THREE.Vector3(), U = new THREE.Vector3(), L = new THREE.Vector3();
  const v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), ahead = new THREE.Vector3();
  const pa = new Float32Array(LID_ROWS), ph = new Float32Array(LID_ROWS);
  const qa = new Float32Array(POLYGON), qh = new Float32Array(POLYGON);
  const roll = new Float32Array(COLS);
  let creased = 0;     // of the last profile: how many mm of the lid show below the crease
  let roofed = 0;      // of the last profile: how far a heavy brow lies over the skin after its fold (0 to 1)

  /**
   * The profile of one column into pa, ph. `join`: where the head's own skin takes over and its direction there.
   * `[C, S]` turns the profile into what is seen from straight ahead: a * C + h * S lies across the view, h * C - a * S along it.
   */
  function profile(k, join, fold, closed, drawn, restless, [C, S]) {
    const th = k.thick, half = th - ROUND;
    let r = 0;
    const put = (a, h) => { pa[r] = a; ph[r++] = h; };
    // Behind the lid
    put(3.2, -3.4); put(1.0, -1.3);
    // The film of tears
    put(-0.26, -0.03); put(-0.13, 0.05); put(-0.03, 0.19);
    // The skin that covers the corner by the nose leans out over the edge
    // (closed lids lie flat against each other, so the upper one's edge leans the way the lower one's does)
    const lean = 0.8 * fold.corner * k.epicanthus * (1 - closed), tilt = (k.upper ? lerp(k.tilt, 0.40 * k.side, smoothstep(closed, 0.5, 1)) : lerp(k.tilt, -0.12 - 0.28 * k.side, drawn)) - lean;
    for (let i = 1; i <= EDGE; i++) { const t = i / EDGE; put(tilt * t * t, lerp(0.22, half, t) + 0.3 * lean * t * t); }
    const top = 0.3 * lean;
    for (let i = 1; i <= TURN; i++) { const t = (i / TURN) * Math.PI * 0.5; put(tilt + ROUND * (1 - Math.cos(t)), half + top + ROUND * Math.sin(t)); }

    // Straight on to the head's own skin, as a lid without a fold
    const a0 = tilt + ROUND, h0 = th + top;
    const [aj, hj, da, dh] = join;
    const reach = Math.hypot(aj - a0, hj - h0) || 1;
    // (it leaves along the eyeball, but by the nose straight for the skin there, which lies further out: else a trench ran round the corner)
    const sa = lerp(0.95, (0.95 * (aj - a0)) / reach, k.nose), sh = lerp(0.12, (0.95 * (hj - h0)) / reach, k.nose);
    const plain = (t) => {
      const t2 = t * t, t3 = t2 * t, m0 = t3 - 2 * t2 + t, m1 = t3 - t2, b1 = 3 * t2 - 2 * t3;
      const puff = k.upper ? fold.puffy * Math.sin(Math.PI * t) * (1 - closed * 0.6) : 0;
      return [a0 + (aj - a0) * b1 + reach * (sa * m0 + da * m1), h0 + (hj - h0) * b1 + reach * (sh * m0 + dh * m1) + puff];
    };
    for (let i = 0; i < POLYGON; i++) [qa[i], qh[i]] = plain(PLAIN[i]);

    // With the fold: the lid's own skin up to the crease, back under the hanging skin, and out over its lip
    // (a lid that shuts draws it out: on photos shut lids are smooth domes)
    const amount = fold.amount * k.fold * (1 - drawn);
    roofed = 0;
    creased = Math.max(0.6, fold.shows * k.height * lerp(fold.nose, 1, smoothstep(k.s, 0.02, 0.50)) + restless);
    if (amount > 0) {
      const open = 1 - 0.85 * closed;
      const deep = fold.deep * (1 - 0.6 * closed);
      // How much of the lid shows. Near the brow it gives way softly
      const y0 = a0 * C + h0 * S, yj = aj * C + hj * S, zj = hj * C - aj * S;
      const room = Math.max(1.1, yj - y0 - 0.7), shows = (creased * room) / (creased ** 4 + room ** 4) ** 0.25;
      const aC = a0 + shows;
      creased = lerp(creased, shows, amount);
      // The skin above stands out from the lid. Under a heavy brow it hangs down from it, instead of running in under it
      const hangs = C * (zj - 0.7 * Math.max(0, yj - y0 - shows) + aC * S + (h0 * S * S) / C) - h0;
      const least = fold.full * (0.35 + 0.65 * open), full = (least + hangs * open + Math.hypot(least - hangs * open, 0.9)) / 2, aK = aC + 0.45 * open;
      // Seen from straight ahead its lip hides the crease
      const over = Math.max(fold.over, 0.45 + full * (S / C)) * open, aF = aK - over;
      // Under a heavy brow the head's own skin lies straight ahead of the lid, lower than the lip turns up. The lip then
      // ends short of it and turns up no further than that skin: the step back down was a black pocket, seen from the
      // side as a hook
      const past = aF + 0.55 - aj, a9 = aF + 0.45 - (past + Math.hypot(past, 0.25)) / 2;
      roofed = smoothstep(past, -1.1, 0.1);
      const lip = full - smoothstep(past, -0.6, 0.6) * clamp(h0 + full + 0.45 - hj, 0, Math.max(0, full - 0.4)), out = h0 + lip;
      const set = (i, a, h) => { qa[i] = lerp(qa[i], a, amount); qh[i] = lerp(qh[i], h, amount); };
      const bulge = 0.12;
      set(1, lerp(a0, aK, 0.28), h0 + bulge); set(2, lerp(a0, aK, 0.58), h0 + bulge); set(3, aK - 0.28 * (aK - a0) * 0.6, h0 - 0.10 * deep);
      set(4, aK + 0.10, h0 - 0.75 * deep); set(5, aK + 0.12, h0 - 0.35 * deep);
      set(6, aF + 0.40 * over, h0 + 0.10 * lip); set(7, aF - 0.12, h0 + 0.12 * lip); set(8, aF - 0.30, h0 + 0.60 * lip);
      const far = Math.hypot(aj - a9, hj - out);
      for (let i = 9; i < POLYGON - 1; i++) {
        const t = (i - 9) / (POLYGON - 10), t2 = t * t, t3 = t2 * t, m0 = t3 - 2 * t2 + t, m1 = t3 - t2, b1 = 3 * t2 - 2 * t3;
        set(i, a9 + (aj - a9) * b1 + far * (0.75 * m0 + da * m1), out + (hj - out) * b1 + far * (0.55 * m0 + dh * m1) - fold.hollow * Math.sin(Math.PI * Math.min(1, t * 1.15)) * open);
      }
    }
    // Rows along a smooth curve near the corners of the polygon, passing through both ends
    const at = (q, i) => (i < 0 ? 2 * q[0] - q[1] : i >= POLYGON ? 2 * q[POLYGON - 1] - q[POLYGON - 2] : q[i]);
    for (let n = 1; n <= SKIN; n++) {
      const t = (n / SKIN) * (POLYGON - 1), i = Math.min(POLYGON - 2, Math.floor(t)), f = t - i;
      const b0 = (1 - f) ** 3 / 6, b1 = (3 * f ** 3 - 6 * f * f + 4) / 6, b2 = (-3 * f ** 3 + 3 * f * f + 3 * f + 1) / 6, b3 = f ** 3 / 6;
      put(b0 * at(qa, i - 1) + b1 * at(qa, i) + b2 * at(qa, i + 1) + b3 * at(qa, i + 2), b0 * at(qh, i - 1) + b1 * at(qh, i) + b2 * at(qh, i + 1) + b3 * at(qh, i + 2));
    }
    return amount;
  }

  /**
   * Shapes both eyes' lids. `now` and `rest` are the head's points with and without the expression, `out` gets the
   * positions of the ring (after the skin's own), in the head's own axes. `shut`: how closed the left and the right eye
   * are meant to be (0 to 1).
   */
  function shape({ now, rest, joints, gaze, fold: value, shut, out, restChanged }) {
    const fold = foldShape(value);
    for (const side of sides) {
      const { places } = side, j = side.joint * 3;
      const cx = joints[j], cy = joints[j + 1], cz = joints[j + 2];
      if (restChanged) {
        mixPlaces(side, rest, side.rest, 1);
        const top = COLS / 4 * 3, high = (side.rest[top + 1] - cy) * 1000 - 0.8;
        side.lift = high < OPEN ? 0.62 * (Math.hypot(OPEN - high, 0.5) - 0.5) : 0;
        side.size = 0;
        const [bx, by, bz] = side.centre;
        for (const i of side.ball) side.size += Math.hypot(rest[i * 3] - cx, rest[i * 3 + 1] - cy, rest[i * 3 + 2] - cz) / Math.hypot(basePos[i * 3] - bx, basePos[i * 3 + 1] - by, basePos[i * 3 + 2] - bz) / side.ball.length;
      }
      mixPlaces(side, now, places);
      ahead.set(0, 0, 1).applyQuaternion(gaze);
      const mm = 1000, radius = side.white * side.size * mm;
      side.ballNow = [cx, cy, cz, radius / mm];
      /** Millimetres from the middle of the eyeball to its surface in this direction. */
      const ballAt = (d) => {
        const t = clamp(Math.acos(clamp(d.dot(ahead), -1, 1)) / 1.2, 0, 1) * 32, i = Math.min(31, Math.floor(t));
        return lerp(side.reach[i], side.reach[i + 1], t - i) * side.size * mm;
      };
      const place = (c, r, target) => { const o = (c * BASE + r) * 3; return target.set((places[o] - cx) * mm, (places[o + 1] - cy) * mm, (places[o + 2] - cz) * mm); };

      // Where the lids touch the eyeball. The upper lid stops at the lower one
      const touch = [], lower = [];
      for (let c = 0; c < COLS; c++) {
        const d = place(c, 0, new THREE.Vector3()).normalize();
        const t = { az: Math.atan2(d.x, d.z), el: Math.asin(d.y), raw: Math.asin(d.y), stop: 0 };
        // GNM's lids roll over their edge, so what one sees of the eye ends a little before the place they touch it
        let over = 0;
        for (let r = 1; r < 4; r++) over = Math.max(over, (t.el - Math.asin(place(c, r, v1).normalize().y)) * (col[c].upper ? 1 : -1));
        roll[c] = Math.min(over, 0.10) * Math.sin(Math.PI * Math.min(1, col[c].s)) ** 0.5;
        touch.push(t);
        if (!col[c].upper) lower.push(t);
      }
      for (let c = 0; c < COLS; c++) {
        const even = (roll[(c + COLS - 1) % COLS] + 2 * roll[c] + roll[(c + 1) % COLS]) / 4;
        const k = col[c];
        touch[c].el -= k.upper ? even * 0.65 + 0.050 * k.side : -even - 0.085 * k.side;
        if (k.upper) {
          const o = c * 3, down = Math.asin(v2.set(side.rest[o] - cx, side.rest[o + 1] - cy, side.rest[o + 2] - cz).normalize().y) - touch[c].raw;
          touch[c].el += (side.lift / radius) * k.side * (1 - smoothstep(down * radius, 0, 5));
        }
      }
      // Out to the corners
      const shutting = side.shutting = smoothstep(shut[side.right ? 1 : 0], 0.10, 0.85);
      const tissue = CORNERS.map(({ row, shift, leaves: open, shut: closing, ...course }, e) => {
        const usual = closing ? lerp(open, closing.leaves, shutting) : open;
        const end = e ? COLS / 2 : 0, r0 = Math.floor(row), out = side.right ? -1 : 1, way = e ? out : -out;
        place(end, r0, v1).lerp(place(end, r0 + 1, v2), row - r0);
        const cover = e ? 0 : fold.corner;       // an epicanthus: the corner one sees is where the skin meets the lower lid
        v1.x += (shift[0] + 3.4 * cover) * out * side.size; v1.y += (shift[1] - 1.3 * cover) * side.size; v1.z += (shift[2] + 1.2 * cover + (closing ? closing.forward * shutting : 0)) * side.size;
        const goal = { az: Math.atan2(v1.x, v1.z), el: Math.atan2(v1.y, Math.hypot(v1.x, v1.z)) };
        // Seen from above the tissue is a straight line from the eyeball to the corner. How far it lies off the eyeball:
        // (a corner that has come nearer, by an epicanthus or a hard squint, lets it leave earlier: else the lid turned back)
        const far = goal.az * way, leaves = usual ? Math.min(usual, far - 0.08) : far;
        const x0 = Math.sin(leaves) * radius, z0 = Math.cos(leaves) * radius, x1 = usual ? Math.abs(v1.x) : x0, z1 = usual ? v1.z : z0;
        const nx = z0 - z1, nz = x1 - x0;
        const lift = (az) => {
          const t = Math.min(far, az * way);
          return t <= leaves ? 0 : Math.max(0, (nx * x0 + nz * z0) / (nx * Math.sin(t) + nz * Math.cos(t)) - radius);
        };
        const chord = Math.hypot(x1 - x0, z1 - z0);
        for (const upper of [true, false]) {
          // From the first column that is moved to the one in the corner, evenly spread between the two
          const [from, left] = course[upper ? 'upper' : 'lower'], list = [touch[end]], step = (e === 0) === upper ? 1 : -1;
          for (let c = end + step; (e ? col[(c + COLS) % COLS].s >= from : col[(c + COLS) % COLS].s <= from); c += step) list.unshift(touch[(c + COLS) % COLS]);
          const [s0] = list, az0 = s0.az, el0 = s0.el, n = list.length - 1, arc = Math.max(0, leaves - az0 * way) * radius, was = list.map((t) => [(t.az - az0) / (touch[end].az - az0), t.el]);
          // (a first column that already stands past where the lid leaves the eyeball begins as far out along the tissue, or the next one turned back)
          const steep = Math.tan(az0 * way), f0 = usual && az0 * way > leaves ? clamp((z0 * steep - x0) / (x1 - x0 - (z1 - z0) * steep), 0, 0.9) : 0;
          for (let i = 1; i < n; i++) {
            const x = i / n, q = x * (1 + 0.5 * (1 - x));
            let m = 1;
            while (m < n && was[m][0] < q) m++;
            const [q0, a] = was[m - 1], [q1, b] = was[m];
            // Along the eyeball, then along the tissue
            const run = q * (arc + chord * (1 - f0)), f = usual ? f0 + (run - arc) / chord : 0;
            list[i].az = f <= 0 ? az0 + (way * run) / radius : way * Math.atan2(lerp(x0, x1, f), lerp(z0, z1, f));
            list[i].el = lerp(lerp(a, b, clamp((q - q0) / (q1 - q0 || 1), 0, 1)), goal.el + (el0 - goal.el) * left(q), smoothstep(q, 0, 0.75));
          }
        }
        Object.assign(touch[end], goal);
        return { lift, leaves, way, wide: usual ? far - leaves : 0 };
      });
      const ends = [touch[0], touch[COLS / 2]], round = [ends[0], ...lower.slice().reverse(), ends[1]];
      const crossing = (list, az, none) => {
        for (let i = 1; i < list.length; i++) {
          const a = list[i - 1], b = list[i];
          if ((a.az - az) * (b.az - az) <= 0 && a.az !== b.az) return lerp(a.el, b.el, (az - a.az) / (b.az - a.az));
        }
        return none;
      };
      const SEAM = 0.004;
      for (let c = 1; c < COLS / 2; c++) {
        const under = crossing(round, touch[c].az, null);
        if (under === null) continue;            // beyond the corner there is no lower lid to meet
        const gap = touch[c].el - under - SEAM;
        if (gap < 0.05) touch[c].stop = gap < -0.05 ? -gap : (0.05 - gap) ** 2 / 0.2;
        // GNM's shape for a closed eye leaves large eyes open: the rest of the way
        touch[c].stop -= Math.max(0, gap + touch[c].stop) * smoothstep(shut[side.right ? 1 : 0], 0.3, 1);
        touch[c].el += touch[c].stop;
      }
      const over = touch.slice(0, COLS / 2 + 1);
      side.edge.upper.length = side.edge.lower.length = side.line.upper.length = side.line.lower.length = 0;
      const base = side.first;
      for (let c = 0; c < COLS; c++) {
        const k = col[c], { az, el, raw, stop } = touch[c], corner = tissue[k.s < 0.5 ? 0 : 1], lift = corner.lift(az);
        E.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
        // The column stands on the eyeball and leans towards where the head's own skin takes over
        const lo = Math.min(BASE - 2, Math.floor(k.joins)), f = k.joins - lo;
        place(c, lo, v1).lerp(place(c, lo + 1, v2), f);
        // (when that lies straight out from the edge, as under a heavy brow: away from the middle of the eye)
        U.copy(v1).addScaledVector(E, -v1.dot(E));
        v2.set((side.right ? 5 : -5) * Math.cos(Math.PI * k.s), (k.upper ? 6 : -6) * k.side, 0);
        U.add(v2.addScaledVector(E, -v2.dot(E))).normalize();
        L.crossVectors(U, E);
        const aside = v1.dot(L);
        const flat = (p) => { const e = p.dot(E), u = p.dot(U); const t = Math.atan2(u, e); dir.copy(E).multiplyScalar(Math.cos(t)).addScaledVector(U, Math.sin(t)); return [t * radius, Math.hypot(e, u) - ballAt(dir) - lift]; };
        const J = flat(v1);
        place(c, Math.min(BASE - 1, lo + 2), v2);
        const J2 = flat(v2), way = Math.hypot(J2[0] - J[0], J2[1] - J[1]) || 1;
        const o = c * 3;
        v2.set(side.rest[o] - cx, side.rest[o + 1] - cy, side.rest[o + 2] - cz).normalize();
        const went = k.upper ? (Math.asin(v2.y) - raw - stop) * radius : 0;      // how far the lid has come down
        const closed = clamp(went / 9, 0, 1);
        // How far the fold is drawn out: as far as this bit of the lid has come, and by the corners, where it hardly moves, as the whole eye
        const drawn = Math.max(smoothstep(closed, 0.40, 0.95), smoothstep(shut[side.right ? 1 : 0], 0.55, 1));
        const across = [E.z, clamp(-U.z, 0, 0.6 * E.z)].map((v, i, all) => v / Math.hypot(...all));
        const amount = profile(k, [J[0], J[1], (J2[0] - J[0]) / way, (J2[1] - J[1]) / way], fold, closed, drawn, went > 0 ? 0.55 * went : 0.5 * went, across);

        for (let r = 0; r < LID_ROWS - OUTER; r++) {
          const t = pa[r] / radius, i = (base + c * LID_ROWS + r) * 3;
          dir.copy(E).multiplyScalar(Math.cos(t)).addScaledVector(U, Math.sin(t));
          const d = (ballAt(dir) + ph[r] + lift + FILM) / mm, w = (aside * smoothstep(r, FIRST_SKIN, FIRST_SKIN + SKIN - 1)) / mm;
          out[i] = cx + dir.x * d + L.x * w; out[i + 1] = cy + dir.y * d + L.y * w; out[i + 2] = cz + dir.z * d + L.z * w;
        }
        // By the nose the film of tears becomes red tissue, from each lid to the middle between them (a little past it, or
        // a slit shows): first a pale fold with a round edge that lies on the white, then the caruncle, a small lumpy
        // mound, and a flat bit in the corner. What lies next to a lid is in its shade
        const past = az * corner.way - corner.leaves, red = corner.wide ? smoothstep(past, -0.16, -0.12) : 0;
        if (red > 0) {
          const x = past / corner.wide, mound = smoothstep(x, 0.10, 0.38) * (1 - 0.8 * smoothstep(x, 0.55, 0.90));
          const middle = (el + crossing(k.upper ? round : over, az, el)) / 2, reach = 1 - (1 - clamp((past + 0.16) / 0.16, 0, 1) ** 2) ** 0.6;
          const whole = smoothstep(past, 0.01, 0.04), spread = smoothstep(past, 0.04, 0.07);
          for (let r = 0; r < INSIDE + TEARS; r++) {
            const i = base + c * LID_ROWS + r, t = lerp([1.24, 1.15, 1.06, 0.70, 0.34][r], [1.08, 0.86, 0.64, 0.42, 0.20][r], spread) * reach, y = lerp(el, middle, t);
            // The edge of the fold turns in under it, or its back is seen when the eye looks this way
            const under = r < INSIDE ? 1 - whole : 0, turn = az + corner.way * [0.30, 0.13][r < INSIDE ? r : 1] * under;
            dir.set(Math.sin(turn) * Math.cos(y), Math.sin(y), Math.cos(turn) * Math.cos(y));
            const d = (Math.max(ballAt(dir), radius + lift) + FILM + 0.15 * (1 - t) + mound * (0.60 * (1 - (1 - t) ** 2) + (r < INSIDE ? 0 : 0.14 * spread * chance(c, r, side.joint))) - under * (r ? 1.3 : 3.4)) / mm;
            out[i * 3] = lerp(out[i * 3], cx + dir.x * d, red); out[i * 3 + 1] = lerp(out[i * 3 + 1], cy + dir.y * d, red); out[i * 3 + 2] = lerp(out[i * 3 + 2], cz + dir.z * d, red);
            paint[i * 3 + 1] = red * lerp(0.3, 1, smoothstep(x, 0.05, 0.40));
            paint[i * 3 + 2] = Math.max(under, red * 0.35 * (1 - smoothstep(t, 0.1, 0.7)));
          }
        } else for (let r = 0; r < INSIDE + TEARS; r++) {
          // (the back of a lid can be seen through the clear front of the eye, and it shone white there)
          paint[(base + c * LID_ROWS + r) * 3 + 1] = 0; paint[(base + c * LID_ROWS + r) * 3 + 2] = r <= INSIDE ? 1 : k.upper ? 0.9 : 0;
        }
        for (let n = 1; n <= OUTER; n++) {
          const t = lerp(k.joins, BASE - 1, n / OUTER), a = Math.min(BASE - 2, Math.floor(t)), i = (base + c * LID_ROWS + LID_ROWS - OUTER + n - 1) * 3;
          for (let x = 0; x < 3; x++) out[i + x] = lerp(places[(c * BASE + a) * 3 + x], places[(c * BASE + a + 1) * 3 + x], t - a);
        }
        // The skin between the roots of the upper lashes is dark, by the hairs in it and beside it
        // Shut lids meet in a dark line, and nothing of their wet edges shows. The upper one's lies in the shade of its lashes
        const met = smoothstep(shut[side.right ? 1 : 0], 0.75, 1);
        // The skin round the corner by the nose lies in a soft hollow then
        const nook = 0.40 * met * (1 - smoothstep(k.s, k.upper ? 0.04 : 0, k.upper ? 0.30 : 0.12));
        const hollow = (n) => nook * Math.exp(-((Math.max(0, pa[FIRST_SKIN + n] - pa[FIRST_SKIN - 1]) / 2.4) ** 2)) * (1 - smoothstep(n / SKIN, 0.45, 1));
        if (k.upper) for (let n = 0; n < TURN; n++) paint[(base + c * LID_ROWS + FIRST_SKIN - TURN + n) * 3 + 2] = lerp(0.72 * smoothstep(k.s, 0.08, 0.35), Math.max(1.5 * nook, [0.95, 0.7, 0.3, 0][n]), met);
        for (let n = 0; n < EDGE; n++) paint[(base + c * LID_ROWS + INSIDE + TEARS + n) * 3 + 2] = Math.max(met, k.upper ? 0.9 * smoothstep(k.s, 0.05, 0.3) * (1 - 0.45 * smoothstep(k.s, 0.62, 0.92)) : 0);
        // Under the lip of the fold it is dark, and the lid below it is in its shade. Beyond both ends of the hanging skin
        // its line goes on as a fine crease, on photos from the red corner to a few millimetres past the outer one
        const dome = k.upper ? smoothstep(closed, 0.45, 1) * smoothstep(k.s, 0.05, 0.35) * (1 - smoothstep(k.s, 0.80, 0.98)) : 0;
        const dim = 1 - 0.65 * closed, faint = 1 - 0.45 * smoothstep(closed, 0.05, 0.6), end = smoothstep(k.s, 0.78, 0.92);
        const line = k.upper ? lerp(0.85, 0.45, end) * fold.amount * (1 - k.fold) * (1 - drawn) * smoothstep(k.s, 0.02, 0.10) * (1 - smoothstep(k.s, 0.93, 1)) : 0;
        const wide = lerp(0.42, 0.95, end), further = 2.4 * smoothstep(k.s, 0.84, 1);
        // It goes softly over into the skin on both sides of the lip: measured on photos, twice as far above it as below
        // Under a heavy brow the whole lid lies in its shade
        const deep = lerp(0.62, 2.2, roofed);
        let brim = Infinity;
        for (let n = 0; amount > 0 && n < SKIN; n++) if (HANGS[n] >= 0) brim = Math.min(brim, pa[FIRST_SKIN + n]);
        for (let n = 0; n < SKIN; n++) {
          const below = creased - pa[FIRST_SKIN + n] + pa[FIRST_SKIN - 1];      // mm to the crease
          const off = pa[FIRST_SKIN + n] - brim, dark = amount > 0 && Math.abs(off) < 3 ? 0.72 * Math.exp(-(off > 0 ? (off / 0.85) ** 1.15 : (-off / deep) ** 1.2)) : 0;
          const shade = amount <= 0 ? 0 : HANGS[n] < 0 ? (off > 0 ? lerp(0.72, 0.9, smoothstep(off, 0, 0.6)) : dark) : lerp(Math.max(HANGS[n], dark), ROOFED[n], roofed);
          const crease = line > 0 ? line * Math.exp(-(((below + further) / wide) ** 2)) : 0;
          // A lamp from above throws the shadow of the lip further down the lid than light from all round does (x below 0)
          paint[(base + c * LID_ROWS + FIRST_SKIN + n) * 3] = amount > 0 && HANGS[n] < 0 ? -amount * faint * dim * Math.exp(-((Math.max(-off, 0) / CAST) ** 1.5)) : 0;
          paint[(base + c * LID_ROWS + FIRST_SKIN + n) * 3 + 2] = Math.max(amount * shade * faint, crease) * dim + hollow(n) - dome * (1 - smoothstep(n, SKIN * 0.25, SKIN));
        }
        // The lashes of a shut lid lie over the skin below it and keep the light from it: on photos their band is half as
        // bright as the lid above it
        if (!k.upper) for (let n = -TURN; n < SKIN; n++) paint[(base + c * LID_ROWS + FIRST_SKIN + n) * 3 + 2] = Math.max(met * ([0.95, 0.7, 0.3, 0][n + TURN] ?? 0), hollow(n), 0.72 * met * smoothstep(k.s, 0.10, 0.30) * (1 - smoothstep(k.s, 0.90, 1)) * Math.exp(-((Math.max(0, pa[FIRST_SKIN + n] - pa[FIRST_SKIN - 1]) / 3.0) ** 2)));
        // Under a heavy brow all of the skin out to the head's own is shaded so, or its rim is a dark line
        for (let n = 1; n <= OUTER; n++) paint[(base + c * LID_ROWS + LID_ROWS - OUTER + n - 1) * 3 + 2] = amount * roofed * 0.30 * (1 - smoothstep(n / OUTER, 0, 1)) * (1 - 0.65 * closed);
        side.line[k.upper ? 'upper' : 'lower'].push([az, el]);
        side.edge[k.upper ? 'upper' : 'lower'].push({ s: k.s, point: base + c * LID_ROWS + LASH_ROW, e: E.toArray(), u: U.toArray(), closed });
      }
      even(out, base, lists[0], EVEN);
      if (side.shutting > 0) even(out, base, lists[1], EASE, side.shutting);
      side.edge.lower.reverse(); side.line.lower.reverse();
    }
  }

  for (const side of sides) for (let c = 0; c < COLS; c++) for (let r = 0; r < LID_ROWS; r++) {
    const i = (side.first + c * LID_ROWS + r) * 3, turn = r - INSIDE - TEARS - EDGE;
    paint[i] = turn < 0 ? lerp(1, 0.75, Math.max(0, turn + EDGE) / EDGE) : Math.max(0, 0.75 - (turn + 1) * 0.15);
  }

  // The learned skin is dark round the eyes, since a scan's lashes and its lids run into each other there. The lid takes
  // its colour from further out: where on the map that is, and how much of it. Last how many mm the point lies above (or
  // below) the line that goes on outwards from the outer corner, where a shut eye has a crease
  function skinFrom(uv) {
    const from = new Float32Array((first + 2 * POINTS) * 4);
    for (const side of sides) {
      const places = mixPlaces(side, basePos, new Float32Array(COLS * BASE * 3)), at = (c, r, target) => target.fromArray(places, (c * BASE + r) * 3);
      const aside = new Float32Array(COLS * BASE);
      for (let r = 0; r < BASE; r++) for (const step of [1, -1]) for (let n = 1; n < COLS / 2; n++) {
        const c = COLS / 2 + step * n;
        aside[c * BASE + r] = aside[(c - step) * BASE + r] - step * at(c, r, v1).distanceTo(at(c - step, r, v2)) * 1000;
      }
      for (let c = 0; c < COLS; c++) for (let r = 0; r < LID_ROWS; r++) {
        const i = side.first + c * LID_ROWS + r, edge = side.first + c * LID_ROWS + LID_ROWS - 1, q = clamp(station(r, c), 0, BASE - 1), lo = Math.min(BASE - 2, Math.floor(q));
        from[i * 4] = uv[edge * 2]; from[i * 4 + 1] = uv[edge * 2 + 1];
        from[i * 4 + 2] = 1 - smoothstep(q, 4, BASE - 1);
        from[i * 4 + 3] = lerp(aside[c * BASE + lo], aside[c * BASE + lo + 1], q - lo);
      }
    }
    return from;
  }

  /** Lets the normals of the outermost rows run into those of the skin round the ring, so that no seam shows. */
  function blendNormals(n, skinNormals) {
    // The halves of the red tissue by the nose lie edge over edge. Their inner rows, some of them folded in, take the direction
    // of the row outside them, or a black line shows down the middle. Small lumps make it glint
    for (const side of sides) for (let c = 0; c < COLS; c++) {
      const i = (side.first + c * LID_ROWS + INSIDE + 1) * 3;
      if (!(paint[i + 1] > 0)) continue;
      for (let r = 1; r < INSIDE + TEARS - 1; r++) n.copyWithin(i - r * 3, i, i + 3);
      const lumps = 0.45 * smoothstep(paint[i + 1], 0.5, 1);
      for (let r = INSIDE + 1; r < INSIDE + TEARS; r++) for (let a = 0; a < 2; a++) n[i + (r - INSIDE - 1) * 3 + a] += lumps * chance(c, r + a * 7, side.joint);
    }
    for (const side of sides) for (let c = 0; c < COLS; c++) for (let q = 1; q <= OUTER; q++) {
      const r = LID_ROWS - OUTER + q - 1, i = (side.first + c * LID_ROWS + r) * 3, w = smoothstep(q / OUTER, 0, 0.9);
      const at = Math.min(BASE - 1.001, station(r, c)), lo = Math.floor(at);
      let x = 0, y = 0, z = 0;
      for (const [row, f] of [[lo, 1 - (at - lo)], [lo + 1, at - lo]]) {
        const m = c * BASE + row;
        for (let k = start[m]; k < start[m + 1]; k++) { const v = side.mix[k] * 3, g = f * share[k]; x += g * skinNormals[v]; y += g * skinNormals[v + 1]; z += g * skinNormals[v + 2]; }
      }
      v1.set(lerp(n[i], x, w), lerp(n[i + 1], y, w), lerp(n[i + 2], z, w)).normalize().toArray(n, i);
    }
  }

  return { count: 2 * POINTS, blendNormals, skinFrom, index, own, paint, sides, spread, shape };
}
