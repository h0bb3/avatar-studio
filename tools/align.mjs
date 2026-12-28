/**
 * Root mean square distance in mm between two heads over the given vertices, after the best translation, turn and scale.
 * The turn matters: people carry their heads differently, so a head's pitch against its neck is not part of the face.
 * Self-contained, so a verifier can also run it inside the page.
 */
export function alignedRmsMm(a, b, verts) {
  const centred = (p) => {
    const m = [0, 1, 2].map((q) => verts.reduce((s, v) => s + p[v * 3 + q], 0) / verts.length);
    return verts.map((v) => [0, 1, 2].map((q) => p[v * 3 + q] - m[q]));
  };
  let P = centred(a);
  const Q = centred(b);
  for (let it = 0; it < 12; it++) {
    const t = [0, 0, 0];
    let num = 0;
    let den = 0;
    P.forEach((p, i) => {
      const q = Q[i];
      t[0] += p[1] * q[2] - p[2] * q[1];
      t[1] += p[2] * q[0] - p[0] * q[2];
      t[2] += p[0] * q[1] - p[1] * q[0];
      num += p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
      den += p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    });
    const s = num / den;
    const w = t.map((v) => (v / den) * 1.5);
    P = P.map(([x, y, z]) => [x + w[1] * z - w[2] * y, y + w[2] * x - w[0] * z, z + w[0] * y - w[1] * x].map((v) => v * s));
  }
  return 1000 * Math.sqrt(P.reduce((s, p, i) => s + (p[0] - Q[i][0]) ** 2 + (p[1] - Q[i][1]) ** 2 + (p[2] - Q[i][2]) ** 2, 0) / P.length);
}
