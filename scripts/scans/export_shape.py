#!/usr/bin/env python3
"""Turns the learned head shapes into the identity asset and derives the named sliders from them.

  .venv/bin/python scripts/scans/export_shape.py     after learn_shape.py

The rig, masks and anchors stay on GNM's template; the file carries the way from it to the average person.
"""
import json
import struct
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized

import ava
import shape
from learn_shape import HELD_OUT, people

sys.path.insert(0, str(ava.ROOT / 'scripts'))
from build_gnm_assets import NUM_ID_MODES, build_semantic_sliders, compute_vertex_normals  # noqa: E402

OUT = ava.ROOT / 'public' / 'assets'


def group(m, name):
    return m['vertex_groups'][[str(g) for g in m['vertex_group_names']].index(name)] > .5


def seat_teeth(m, T, fields):
    """No camera sees the teeth either, and the registration sets them against the lips, so they came through the chin
    in a smile. Teeth and tongue follow the skin around the mouth as one piece, which also keeps the bite of the template."""
    skin = group(m, 'skin') & group(m, 'skin_exterior') & (np.abs(T[:, 0]) < .030) & (T[:, 1] > .212) & (T[:, 1] < .258) & (T[:, 2] > .09)
    mouth = np.unique(m['triangles'][~group(m, 'skin')[m['triangles']].any(1)])
    mouth = mouth[T[mouth, 1] < .275]  # above are the eyes
    c = T[skin].mean(0)
    X = lambda p: np.c_[np.ones(len(p)), (p - c)[:, :2] / .015]
    A = X(T[skin])
    fit = np.linalg.solve(A.T @ A + np.diag([0, .3, .3]) * len(A), A.T)
    print('teeth and tongue:', len(mouth), 'vertices')
    for f in fields:
        f[mouth] = X(T[mouth]) @ (fit @ f[skin])
    fields[0][mouth, 2] -= .0032  # thinner lips than the template's leave less room when they are drawn over the teeth
    return mouth


def fill_inside(m, T, fields, inside, rings, what):
    """The inside, and the `rings` of skin nearest to it, follow the way the skin around them moves.
    Linear, so it holds for the mean and each mode."""
    tri = m['triangles'].astype(int); tri = tri[group(m, 'skin')[tri].all(1)]
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    for _ in range(rings):
        hit = inside[e].any(1); inside = inside.copy(); inside[e[hit].ravel()] = True
    w = 1 / np.maximum(np.linalg.norm(T[e[:, 0]] - T[e[:, 1]], axis=1), 1e-5)
    W = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(T),) * 2).tocsr()
    A = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    solve = factorized(A[inside][:, inside].tocsc())
    print(what, int(inside.sum()), 'vertices filled')
    for f in fields:
        rhs = -(A[inside][:, ~inside] @ f[~inside])
        f[inside] = np.stack([solve(rhs[:, q]) for q in range(3)], 1)


# Down the middle of the lips on the outside: from the edge of the upper lip to where they meet, and on to the lower edge
UPPER, LOWER = [12279, 12276, 12272, 12285, 12282], [12280, 12271, 12284, 12270]
ALONG = .6      # how far the teeth follow the lips: 0 lets them through thin lips, 1 through the chin below full ones
STEP = 7.0      # mm of lip height for one step of the slider on ordinary lips
REACH = 2.5, 6.5  # mm: so fast the steps shrink towards thin and towards full, or people pass what anybody has
# Thin lips are not sucked-in lips. Among the scanned, thin-lipped people are older and their whole mouth lies further
# back, the lower lip flat against the teeth, and a slider that follows them looks toothless. So the slider says how
# a mouth looks from the side at each lip height: mm more or less than on ordinary lips, at the thin end and the full.
# The full end is the fullest fifth of people. The thin end is the third of the thinnest fifth whose lower lip stands
# out most (16 people): their upper lip stands as far out as an ordinary one, their lower lip half a millimetre
# further (it is 0.5 mm behind the upper one, on ordinary mouths 1.1), and it is nearly as round. With the lower lip
# only as far out as on ordinary mouths, the thin upper lip stood over it like a beak, and that too looked sucked in.
ENDS = -6.3, 7.0                    # mm of lip height from ordinary: the thinnest and the fullest fifth of people
SIDE = {'upper': (-.15, 2.7),       # how far the upper lip stands in front of the line from under the nose to the chin
        'lower': (.5, 3.3),         # and the lower lip
        'round': (-.45, 1.1)}       # how far the lower lip bulges over the chord from where the lips meet to the fold above the chin


def from_the_side(m, T):
    """Measures a mouth from the side, down the middle of the face: `upper`, `lower` and `round` as in SIDE, in mm.
    Only what shows from the side counts: the skin from under the nose to the lip, the red of both lips to where they
    meet, and on to the chin. The points where the lips lie against each other are 2 mm further in, and with them in
    the line, the deepest point below the lip was between the lips on three people of four."""
    mid = group(m, 'skin_exterior') & (np.abs(T[:, 0]) < .0005) & (T[:, 2] > .09)
    c = np.flatnonzero(mid & group(m, 'chin_region')); chin = c[np.argmax(T[c, 2])]
    c = np.flatnonzero(mid & (T[:, 1] > .25) & (T[:, 1] < .262) & (T[:, 2] > .11)); nose = c[np.argmin(T[c, 2])]

    def down(sel):
        i = np.flatnonzero(mid & sel)
        return i[np.argsort(-T[i, 1])]
    above = np.r_[down((T[:, 1] <= T[nose, 1] + 1e-4) & (T[:, 1] > T[UPPER[0], 1] + 1e-4)), UPPER]
    below = np.r_[UPPER[-1:], LOWER, down((T[:, 1] < T[LOWER[-1], 1] - 1e-4) & (T[:, 1] >= T[chin, 1] - 1e-4))]

    def before(P, a, b):
        """mm that the points P lie in front of the straight line from a to b"""
        d = b - a; n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        return (P - a) @ (n if n[1] > 0 else -n) * 1000

    def seen(V):
        P = V[:, 1:]
        up, low = before(P[above], P[nose], P[chin]), before(P[below], P[nose], P[chin])
        front = np.argmax(low[:len(LOWER) + 4]); fold = front + np.argmin(low[front:])
        return {'upper': up.max(), 'lower': low[front], 'round': before(P[below[:fold + 1]], P[below[0]], P[below[fold]]).max()}
    return seen


def lip_height(V):
    return (V[UPPER[0], 1] - V[LOWER[-1], 1]) * 1000


def round_the_mouth(m, T):
    """1 near the mouth and 0 from 42 mm away, and the ring of skin where that begins to fall."""
    far = np.hypot(T[:, 0] / 1.3, T[:, 1] - .233) + 9 * (T[:, 2] < .07)
    near = 1 - np.clip((far - .026) / .016, 0, 1)
    return (near * near * (3 - 2 * near))[:, None], group(m, 'skin_exterior') & (far > .024) & (far < .030)


def lip_curve(m, T, X):
    """How the mouth changes with its lips: `rise` per mm of lip height and `bend` per mm squared, both only round the
    mouth, and how many mm people's lip heights spread. The scanned people `X` show how heads differ with lip height
    and with each measure of SIDE. The curve takes the lip height where the slider goes and the measures where SIDE says."""
    high = np.array([lip_height(x) for x in X])
    seen = from_the_side(m, T)
    F = np.array([[v[k] for k in SIDE] for v in map(seen, X)])
    A = np.concatenate([np.ones((len(X), 1)), (high - high.mean())[:, None], F - F.mean(0)], 1)
    per = np.linalg.lstsq(A, X.reshape(len(X), -1), rcond=None)[0][1:].reshape(A.shape[1] - 1, -1, 3)
    # Each measure as a parabola through ordinary lips and its two ends
    ends = np.array([[d, d * d] for d in ENDS])
    line, curve = np.linalg.solve(ends, np.array([SIDE[k] for k in SIDE]).T)
    rise, bend = per[0] + np.tensordot(line, per[1:], 1), np.tensordot(curve, per[1:], 1)
    # What the whole lower face does along with it belongs to other sliders
    near, ring = round_the_mouth(m, T)
    print(f'lips: height {high.mean():.1f} mm, 2 to 98 %: {np.percentile(high, [2, 98]).round(1)}; from the side', {k: round(float(v), 2) for k, v in zip(SIDE, F.mean(0))})
    for name, sel in (('thinnest fifth', high < np.percentile(high, 20)), ('fullest fifth', high > np.percentile(high, 80))):
        print(f'  {name}: height {high[sel].mean():.1f}', {k: round(float(v), 2) for k, v in zip(SIDE, F[sel].mean(0))})
    return np.float32(near * (rise - rise[ring].mean(0))), np.float32(near * (bend - bend[ring].mean(0))), float(high.std())


def lip_rows(m, T):
    """The red of each lip as rows of points from the inside out, each from one corner of the mouth to the other.
    The rig lays the lips against each other with them (`seatLips` in gnmModel.js)."""
    tri = m['triangles'].astype(int); tri = tri[group(m, 'skin')[tri].all(1)]
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    inside = group(m, 'mouth_sock') & ~group(m, 'skin_exterior')
    rows = {}
    for lip in ('upper', 'lower'):
        red = group(m, lip + '_lip'); done = inside.copy(); rows[lip] = []
        while (red & ~done).any():
            hit = done[e]
            row = np.unique(np.r_[e[hit[:, 0], 1], e[hit[:, 1], 0]]); row = row[red[row] & ~done[row]]
            assert len(row), f'the red of the {lip} lip is not in one piece'
            rows[lip].append([int(v) for v in row[np.argsort(T[row, 0])]]); done[row] = True
    assert {len(r) for r in rows['upper'] + rows['lower']} == {29} and len(rows['upper']) == len(rows['lower']) == 5
    return rows


def sexes(m, basis, mean, X, ids):
    """One step of the gender slider in the modes: from the middle between the average woman and the average man to
    the average man. And how much people of one sex differ along it, against how much everybody does: a random face
    must not change sex. Who is a woman and who a man is sorted by eye from the front photos, in tmp/ava/looks.json;
    that list says something about each person, so it stays out of the repo."""
    looks = json.loads((ava.CACHE / 'looks.json').read_text())
    skin = group(m, 'skin_exterior')
    b = basis[:, skin].reshape(len(basis), -1).T
    coef = np.linalg.solve(b.T @ b + 1e-6 * np.eye(len(basis)), b.T @ (X - mean)[:, skin].reshape(len(X), -1).T).T
    women, men = (coef[[i in looks[k] for i in ids]] for k in ('women', 'men'))
    way = (men.mean(0) - women.mean(0)) / 2
    along = lambda c: c @ way / (way @ way)
    same = float(np.sqrt((along(women).var() + along(men).var()) / 2) * np.linalg.norm(way))
    print(f'gender: {len(women)} women at {along(women).mean():+.2f} ± {along(women).std():.2f}, {len(men)} men at {along(men).mean():+.2f} ± {along(men).std():.2f}'
          f' steps; a step is {np.linalg.norm(way):.2f} sd; on the wrong side {(along(women) > 0).sum() + (along(men) < 0).sum()}; one sex spreads {same:.2f}')
    return way, same


def mend_midline(rows, fields):
    """The registrations set the points down the middle of the lips up to a millimetre off, the same way in everybody:
    a notch in the line between the lips. They follow the points beside them instead, as on the template."""
    for row in rows['upper'] + rows['lower']:
        k = len(row) // 2
        for f in fields:
            f[row[k]] = (f[row[k - 1]] + f[row[k + 1]]) / 2


CORNER = .0025, .006   # metres from a corner of the mouth: wholly evened out within the first, untouched beyond the second
ROUNDS = 16           # fewer leave folds, more make smiles millimetres narrower


def calm_corners(m, T, fields):
    """In the corners of the mouth the points lie tenths of a millimetre apart, and the registrations place each a little
    off. Fuller lips then laid the edge of the lip on the row beside it, and in a smile those flat triangles turned
    over: a thin dotted line below the corner. Near a corner every point now differs from the template more like its
    neighbours do, the nearest counting most."""
    tri = m['triangles'].astype(int); tri = tri[group(m, 'skin')[tri].all(1)]
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    red = np.flatnonzero((group(m, 'upper_lip') | group(m, 'lower_lip')) & group(m, 'skin_exterior'))
    for side in (-1, 1):
        far = np.linalg.norm(T - T[red[np.argmax(side * T[red, 0])]], axis=1)
        w = np.clip((CORNER[1] - far) / (CORNER[1] - CORNER[0]), 0, 1); w = (w * w * (3 - 2 * w))[:, None]
        a, b = e[(w[e, 0] > 0).any(1)].T
        near = 1 / np.maximum(np.linalg.norm(T[a] - T[b], axis=1), 2e-4)[:, None]
        total = np.zeros((len(T), 1)); np.add.at(total, a, near); np.add.at(total, b, near)
        for f in fields:
            for _ in range(ROUNDS):
                s = np.zeros_like(f); np.add.at(s, a, near * f[b]); np.add.at(s, b, near * f[a])
                f += w * (total > 0) * (s / np.maximum(total, 1e-9) - f)


def main():
    m = shape.load_model(); z = np.load(ava.CACHE / 'shape_model.npz')
    T = m['template_vertex_positions'].astype(np.float32); K = min(NUM_ID_MODES, len(z['basis']))
    basis, jbasis = z['basis'][:K], z['jbasis'][:K]
    offset, basis = z['mean'] - T, basis.copy()
    rows = lip_rows(m, T)
    X, _, ids = people(m)
    X = np.array([x for x, i in zip(X, ids) if i not in HELD_OUT]); ids = [i for i in ids if i not in HELD_OUT]
    X = (X + X[:, m['mirror_indices']] * [-1, 1, 1]) / 2
    rise, bend, spread = lip_curve(m, T, X)
    gender, same_sex = sexes(m, basis, z['mean'], X, ids)
    fields = [offset, *basis, rise, bend]
    mend_midline(rows, fields)
    hidden = group(m, 'skin') & ~group(m, 'skin_exterior') & (T[:, 2] > .03)
    # No camera sees into a nostril, and the registration pinches it shut
    nostril = hidden & (T[:, 1] > .2512) & (T[:, 1] < .29) & (np.abs(T[:, 0]) < .02) & (T[:, 2] > .09) & ~group(m, 'mouth_sock')
    fill_inside(m, T, fields, nostril, 2, 'nostrils:')
    fill_inside(m, T, fields, group(m, 'mouth_sock') & hidden, 0, 'inside of the mouth:')
    calm_corners(m, T, fields)
    mouth = seat_teeth(m, T, fields)
    groups = {str(n): g > .5 for n, g in zip(m['vertex_group_names'], m['vertex_groups'])}
    normals = compute_vertex_normals(T, m['triangles'].astype(np.int32))
    meta, vectors = build_semantic_sliders(T, normals, basis, m['mirror_indices'].astype(np.int32), groups)
    vectors['gender'] = [round(float(c), 6) for c in gender]
    # The lips get two modes of their own after the learned ones: the learned ones cannot thin the lips without drawing
    # the mouth back, since that is what thin-lipped people have. One unit is as much as people's lip heights differ.
    rise[mouth] *= ALONG; bend[mouth] *= ALONG
    rise /= lip_height(rise); bend -= rise * lip_height(bend)
    basis = np.concatenate([basis, [rise * spread, bend * spread ** 2]]); jbasis = np.concatenate([jbasis, np.zeros_like(jbasis[:2])])
    mir = m['mirror_indices']
    height = [lip_height((b + b[mir] * [-1, 1, 1]) / 2) for b in basis]
    vectors['lipFullness'] = [0.] * K + [round(STEP / spread, 6), 0.]
    mean = T + offset
    lips = {'mean': round(float(lip_height(mean)), 3), 'step': STEP, 'reach': REACH, 'modes': [K, K + 1],
            'height': [round(float(c), 6) for c in height], 'bend': [0.] * (K + 1) + [round(1 / spread ** 2, 7)], **rows}
    K = len(basis)
    q = lambda x, s: np.clip(np.round(x / s * 32767), -32767, 32767).astype(np.int16)
    scales = np.abs(basis).max((1, 2)).astype(np.float32); ms = np.float32(np.abs(offset).max())
    pad = b'\0' * (2 * (offset.size % 2))
    (OUT / 'gnm_identity.bin').write_bytes(b''.join([
        struct.pack('<II', K, len(T)), scales.tobytes(), jbasis.astype(np.float32).tobytes(),
        z['joints'].astype(np.float32).tobytes(), ms.tobytes(), q(offset, ms).tobytes(), pad, q(basis, scales[:, None, None]).tobytes()]))
    (OUT / 'semantic_sliders.json').write_text(json.dumps({'sliders': meta, 'vectors': vectors, 'lips': lips, 'sameSex': round(same_sex, 3)}, indent=2))
    print(K, 'modes;', (OUT / 'gnm_identity.bin').stat().st_size // 1024, 'kB')
    for s in meta:
        print(f"{s['id']:16s}", {k: v for k, v in s.items() if k in ('stats', 'target_p90_mm', 'other_med_mm', 'l2_sigma')})


if __name__ == '__main__':
    main()
