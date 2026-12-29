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
from learn_shape import HELD_OUT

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
SOFT = .004
FAR = 2.0       # how firmly the rest of the head stays, against 14 round the mouth
PRESSED = 80    # percent of the thin-lipped to leave out
HELD_IN = 70    # and of the full-lipped


def lip_curve(m, T):
    """The mouths of thin-lipped, ordinary and full-lipped people lie on a curve: `rise` per mm of lip height, and `bend`
    per mm squared. Thin lips are narrow but lie as far out as ordinary ones; only full ones come forward."""
    X = np.stack([np.load(f)['rest'] for f in sorted((ava.CACHE / 'people').glob('??????.npz')) if f.stem not in HELD_OUT])
    mir = m['mirror_indices']; X = (X + X[:, mir] * [-1, 1, 1]) / 2
    high = (X[:, UPPER[0], 1] - X[:, LOWER[-1], 1]) * 1000
    d = high - high.mean()
    A = np.stack([np.ones_like(d), d, d * d], 1)
    # Some press their lips together, and pressed lips look sucked in rather than thin: below the average, only the
    # fifth whose lips lie furthest out for their height counts
    out = X[:, UPPER[2:] + LOWER[:3], 2].mean(1) - (X[:, 12291, 2] + X[:, 12263, 2]) / 2
    out -= A @ np.linalg.lstsq(A, out, rcond=None)[0]
    # And above it many hold the lower lip in against the teeth: those count whose lower lip rolls out most
    roll = X[:, LOWER[0], 2] + X[:, LOWER[1], 2] - 2 * X[:, 12266, 2] + (X[:, LOWER[0], 2] - X[:, LOWER[-1], 2])
    roll -= A @ np.linalg.lstsq(A, roll, rcond=None)[0]
    use = np.where(d > 0, roll > np.percentile(roll[d > 0], HELD_IN), out > np.percentile(out[d < 0], PRESSED))
    print('learned from', int((use & (d < 0)).sum()), 'thinner and', int((use & (d > 0)).sum()), 'fuller mouths')
    rise, bend = np.linalg.lstsq(A[use], X[use].reshape(use.sum(), -1), rcond=None)[0][1:].reshape(2, -1, 3)
    # What the whole lower face does along with it belongs to other sliders
    far = np.hypot(T[:, 0] / 1.3, T[:, 1] - .233)
    ring = group(m, 'skin_exterior') & (T[:, 2] > .09) & (far > .024) & (far < .030)
    print(f'lips: height {high.mean():.1f} mm, 2 to 98 %: {np.percentile(high, [2, 98]).round(1)}')
    return rise - rise[ring].mean(0), bend - bend[ring].mean(0)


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


def solve_lips(m, T, basis, fields):
    """The curve in the modes. `height` tells how high the lips of any head are; the bend must not change that."""
    mir = m['mirror_indices']
    B = (basis + basis[:, mir] * [-1, 1, 1]) / 2
    skin = group(m, 'skin_exterior')
    height = (B[:, UPPER[0], 1] - B[:, LOWER[-1], 1]) * 1000
    far = np.hypot(T[:, 0] / 1.3, T[:, 1] - .233) + 9 * (T[:, 2] < .07)
    near = 1 - np.clip((far - .022) / .016, 0, 1); near = near * near * (3 - 2 * near)
    w = np.sqrt(np.where(skin, FAR + 14 * near, 0))[:, None]
    A = (B * w).reshape(len(B), -1).T
    G = A.T @ A; G += SOFT * np.diag(G).mean() * np.eye(len(G))
    rise, bend = (np.linalg.solve(G, A.T @ (f * near[:, None] * w).ravel()) for f in fields)
    rise /= height @ rise
    return height, rise, bend - rise * (height @ bend)


def calm_teeth(m, T, basis, *ways):
    """Teeth only partly come along when lips change. Only those directions of the modes change for them."""
    mouth = np.unique(m['triangles'][~group(m, 'skin')[m['triangles']].any(1)]); mouth = mouth[T[mouth, 1] < .275]
    V = np.stack(ways)
    moves = (1 - ALONG) * np.tensordot(V, basis[:, mouth], 1)
    basis[:, mouth] -= np.tensordot(np.linalg.pinv(V), moves, 1)


def main():
    m = shape.load_model(); z = np.load(ava.CACHE / 'shape_model.npz')
    T = m['template_vertex_positions'].astype(np.float32); K = min(NUM_ID_MODES, len(z['basis']))
    basis, jbasis = z['basis'][:K], z['jbasis'][:K]
    offset, basis = z['mean'] - T, basis.copy()
    fields = [offset, *basis]
    rows = lip_rows(m, T)
    mend_midline(rows, fields)
    hidden = group(m, 'skin') & ~group(m, 'skin_exterior') & (T[:, 2] > .03)
    # No camera sees into a nostril, and the registration pinches it shut
    nostril = hidden & (T[:, 1] > .2512) & (T[:, 1] < .29) & (np.abs(T[:, 0]) < .02) & (T[:, 2] > .09) & ~group(m, 'mouth_sock')
    fill_inside(m, T, fields, nostril, 2, 'nostrils:')
    fill_inside(m, T, fields, group(m, 'mouth_sock') & hidden, 0, 'inside of the mouth:')
    calm_corners(m, T, fields)
    seat_teeth(m, T, fields)
    groups = {str(n): g > .5 for n, g in zip(m['vertex_group_names'], m['vertex_groups'])}
    normals = compute_vertex_normals(T, m['triangles'].astype(np.int32))
    meta, vectors = build_semantic_sliders(T, normals, basis, m['mirror_indices'].astype(np.int32), groups)
    height, rise, bend = solve_lips(m, T, basis, lip_curve(m, T))
    calm_teeth(m, T, basis, rise, bend)
    vectors['lipFullness'] = [round(float(c), 6) for c in rise * STEP]
    mean = T + offset
    lips = {'mean': round(float(mean[UPPER[0], 1] - mean[LOWER[-1], 1]) * 1000, 3), 'step': STEP, 'reach': REACH,
            'height': [round(float(c), 6) for c in height], 'bend': [round(float(c), 7) for c in bend], **rows}
    q = lambda x, s: np.clip(np.round(x / s * 32767), -32767, 32767).astype(np.int16)
    scales = np.abs(basis).max((1, 2)).astype(np.float32); ms = np.float32(np.abs(offset).max())
    pad = b'\0' * (2 * (offset.size % 2))
    (OUT / 'gnm_identity.bin').write_bytes(b''.join([
        struct.pack('<II', K, len(T)), scales.tobytes(), jbasis.astype(np.float32).tobytes(),
        z['joints'].astype(np.float32).tobytes(), ms.tobytes(), q(offset, ms).tobytes(), pad, q(basis, scales[:, None, None]).tobytes()]))
    (OUT / 'semantic_sliders.json').write_text(json.dumps({'sliders': meta, 'vectors': vectors, 'lips': lips, 'numModes': K}, indent=2))
    print(K, 'modes;', (OUT / 'gnm_identity.bin').stat().st_size // 1024, 'kB')
    for s in meta:
        print(f"{s['id']:16s}", {k: v for k, v in s.items() if k in ('stats', 'target_p90_mm', 'other_med_mm', 'l2_sigma')})


if __name__ == '__main__':
    main()
