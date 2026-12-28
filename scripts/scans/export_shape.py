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
STEP = 6.0      # mm of lip height for one step of the slider


def fuller_lips(m, T):
    """How faces with fuller lips differ around the mouth. Moving the lips as they are up, down and out only looks pursed."""
    X = np.stack([np.load(f)['rest'] for f in sorted((ava.CACHE / 'people').glob('??????.npz')) if f.stem not in HELD_OUT])
    high = (X[:, UPPER[0], 1] - X[:, LOWER[-1], 1]) * 1000
    out = (X[:, UPPER[2], 2] + X[:, LOWER[2], 2] - 2 * X[:, 12291, 2]) * 500       # against the skin under the nose
    norm = lambda v: (v - v.mean()) / v.std()
    full = norm(norm(high) + .6 * norm(out))
    slope = np.tensordot(full, X - X.mean(0), 1) / len(X)
    mir = m['mirror_indices']; slope = (slope + slope[mir] * [-1, 1, 1]) / 2
    # What the whole lower face does along with it belongs to other sliders
    ring = group(m, 'skin_exterior') & (T[:, 2] > .09) & (np.hypot(T[:, 0] / 1.3, T[:, 1] - .233) > .024) & (np.hypot(T[:, 0] / 1.3, T[:, 1] - .233) < .030)
    slope -= slope[ring].mean(0)
    grow = (slope[UPPER[0], 1] - slope[LOWER[-1], 1]) * 1000
    print(f'lips: height {high.mean():.1f} +- {high.std():.1f} mm; one sd of fuller gives {grow:.1f} mm')
    return slope * STEP / grow


def calm_teeth(m, T, basis, lips):
    """Teeth only partly come along when lips grow. Only that one direction of the modes changes for them."""
    mouth = np.unique(m['triangles'][~group(m, 'skin')[m['triangles']].any(1)]); mouth = mouth[T[mouth, 1] < .275]
    moves = (1 - ALONG) * np.tensordot(lips, basis[:, mouth], 1)
    basis[:, mouth] -= (lips / (lips @ lips))[:, None, None] * moves


def main():
    m = shape.load_model(); z = np.load(ava.CACHE / 'shape_model.npz')
    T = m['template_vertex_positions'].astype(np.float32); K = min(NUM_ID_MODES, len(z['basis']))
    basis, jbasis = z['basis'][:K], z['jbasis'][:K]
    offset, basis = z['mean'] - T, basis.copy()
    fields = [offset, *basis]
    hidden = group(m, 'skin') & ~group(m, 'skin_exterior') & (T[:, 2] > .03)
    # No camera sees into a nostril, and the registration pinches it shut
    nostril = hidden & (T[:, 1] > .2512) & (T[:, 1] < .29) & (np.abs(T[:, 0]) < .02) & (T[:, 2] > .09) & ~group(m, 'mouth_sock')
    fill_inside(m, T, fields, nostril, 2, 'nostrils:')
    fill_inside(m, T, fields, group(m, 'mouth_sock') & hidden, 0, 'inside of the mouth:')
    seat_teeth(m, T, fields)
    groups = {str(n): g > .5 for n, g in zip(m['vertex_group_names'], m['vertex_groups'])}
    normals = compute_vertex_normals(T, m['triangles'].astype(np.int32))
    meta, vectors = build_semantic_sliders(T, normals, basis, m['mirror_indices'].astype(np.int32), groups, fuller_lips(m, T))
    calm_teeth(m, T, basis, np.array(vectors['lipFullness']))
    q = lambda x, s: np.clip(np.round(x / s * 32767), -32767, 32767).astype(np.int16)
    scales = np.abs(basis).max((1, 2)).astype(np.float32); ms = np.float32(np.abs(offset).max())
    pad = b'\0' * (2 * (offset.size % 2))
    (OUT / 'gnm_identity.bin').write_bytes(b''.join([
        struct.pack('<II', K, len(T)), scales.tobytes(), jbasis.astype(np.float32).tobytes(),
        z['joints'].astype(np.float32).tobytes(), ms.tobytes(), q(offset, ms).tobytes(), pad, q(basis, scales[:, None, None]).tobytes()]))
    (OUT / 'semantic_sliders.json').write_text(json.dumps({'sliders': meta, 'vectors': vectors, 'numModes': K}, indent=2))
    print(K, 'modes;', (OUT / 'gnm_identity.bin').stat().st_size // 1024, 'kB')
    for s in meta:
        print(f"{s['id']:16s}", {k: v for k, v in s.items() if k in ('stats', 'target_p90_mm', 'other_med_mm', 'l2_sigma')})


if __name__ == '__main__':
    main()
