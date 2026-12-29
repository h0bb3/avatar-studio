#!/usr/bin/env python3
"""Writes the learned expressions into the rig's asset.

  .venv/bin/python scripts/scans/export_moves.py     after learn_moves.py and learn_poses.py

The eyelids and the tongue keep GNM's movement: the lids must meet exactly, and no camera sees the tongue. Only
`cheek_raiser` moves the lids as real smiles do; `gnmModel.js` lets a blink stop where the raised lid is.
"""
import json

import numpy as np
from scipy.spatial import cKDTree

import ava
import shape
from export_shape import OUT, calm_corners, fill_inside, group  # noqa: E402, also finds the module below
from build_gnm_assets import pack_expressions  # noqa: E402
from learn_poses import LOWER_LIP, UPPER_LIP


# The muscles of a full smile besides the cheeks. What they leave of the real movement round the eyes is `cheek_raiser`
SMILE = dict(lip_corner_puller=.78, dimpler=.42, upper_lip_raiser=.16, lower_lip_depressor=.30, lip_stretcher=.12)


ease = lambda a, b, t: (lambda u: u * u * (3 - 2 * u))(np.clip((t - a) / (b - a), 0, 1))


def smiling_eyes(m, T, E, names):
    z = np.load(ava.CACHE / 'poses.npz')
    v, real = z['vertices'], z['smile']
    x, y = T[v, 0], T[v, 1]
    # From the cheek to the brow; the mouth has its own muscles, and the temples and the hairline stay
    where = ease(.247, .266, y) * ease(.352, .334, y) * ease(.040, .062, T[v, 2]) * ease(.070, .058, np.abs(x))
    for side in 'lr':
        k = names.index(f'cheek_raiser_{side}')
        sign = np.sign((np.abs(E[k][v]).sum(1) * x).sum())  # which side of the face it moves
        others = sum(w * E[names.index(f'{n}_{s}')][v] for n, w in SMILE.items() for s in 'lr')
        half = ease(-.010, .010, x * sign)
        now = E[k][v]
        E[k][v] = now * (1 - where)[:, None] + (real - others) * (where * half)[:, None]


def open_mouth(T, E, D, names):
    """The jaw as people drop it. A weight opens the mouth as far as before; brows and lids stay out of it."""
    z = np.load(ava.CACHE / 'poses.npz')
    v, k = z['vertices'], names.index('jaw_drop')
    now = E[k] + D[k]
    real = z['open'] * (now[UPPER_LIP, 1] - now[LOWER_LIP, 1])
    where = ease(.285, .262, T[v, 1])[:, None]
    D[k][v] = D[k][v] * (1 - where) + (real - E[k][v]) * where


def still_chin(E, D, names, chin):
    """Only the jaw moves the chin. People drop it a little in most faces, so every muscle learned to carry it along, and
    together they pulled the chin back three times as far as a laugh does. What rides on the jaw follows it here too."""
    k = names.index('jaw_drop')
    jaw = (E[k] + D[k])[:, 1]
    rides = np.clip(jaw / jaw[chin].mean(), 0, 1)
    rides = (rides / rides[chin].mean())[:, None]
    for j, n in enumerate(names):
        if not n.startswith(('jaw_', 'chin_')):
            D[j] -= rides * D[j][chin].mean(0)


def pucker(m, T, E, names, sock):
    """Both halves of `lip_pucker` together are the real thing round the mouth. People often say «oo» in those frames, with
    the lips three millimetres apart. That belongs to the jaw, so `lips_toward` closes it again, without its pull inwards."""
    z = np.load(ava.CACHE / 'poses.npz')
    v = z['vertices']
    x = T[v, 0]
    where = ease(.056, .034, np.hypot(x, T[v, 1] - .233)) * ease(.040, .062, T[v, 2]) * ease(.262, .250, T[v, 1])
    real = z['pucker'] + .13 * E[names.index('lips_toward')][v] * [1, 1, 0]
    for side in 'lr':
        k = names.index(f'lip_pucker_{side}')
        sign = np.sign((np.abs(E[k][v]).sum(1) * x).sum())
        E[k][v] = E[k][v] * (1 - where)[:, None] + real * (where * ease(-.010, .010, x * sign))[:, None]
    fill_inside(m, T, [E[names.index(f'lip_pucker_{s}')] for s in 'lr'], sock, 0, 'inside of the mouth, pucker:')


def main():
    m = shape.load_model(); z = np.load(ava.CACHE / 'moves_model.npz')
    T, names = m['template_vertex_positions'].astype(np.float64), [str(n) for n in m['expression_names']]
    known = z['vertices']
    D = np.zeros((len(names), len(T), 3)); D[:, known] = z['mean'].reshape(len(names), -1, 3)
    skin = group(m, 'skin') & group(m, 'skin_exterior')
    chin = skin & (np.abs(T[:, 0]) < .012) & (T[:, 1] > .196) & (T[:, 1] < .212) & (T[:, 2] > .10)
    open_mouth(T, m['expression_basis'], D, names)
    still_chin(m['expression_basis'], D, names, chin)
    # Fades out towards the edge of the learned face and towards the eyelids
    beyond = np.flatnonzero(skin & ~np.isin(np.arange(len(T)), known))
    fade = np.clip(cKDTree(T[beyond]).query(T)[0] / .018, 0, 1)
    near = cKDTree(T[group(m, 'eyes')]).query(T)[0]
    fade *= np.clip((near - .002) / .008, 0, 1)
    D *= (fade * fade * (3 - 2 * fade))[:, None]
    for j, n in enumerate(names):
        if n.startswith(('eyes_', 'tongue_', 'upper_lid')):
            D[j] = 0
    hidden = group(m, 'skin') & ~group(m, 'skin_exterior') & (T[:, 2] > .03)
    fill_inside(m, T, D, group(m, 'mouth_sock') & hidden, 0, 'inside of the mouth:')
    nostril = hidden & (T[:, 1] > .2512) & (T[:, 1] < .29) & (np.abs(T[:, 0]) < .02) & (T[:, 2] > .09) & ~group(m, 'mouth_sock')
    fill_inside(m, T, D, nostril, 1, 'nostrils:')
    # The lower teeth go with the chin
    low = group(m, 'lower_teeth_and_gums') | group(m, 'tongue')
    drop = D[:, chin].mean(1)
    drop[np.linalg.norm(drop, axis=1) < 2e-4] = 0
    D[:, low] = drop[:, None]
    E = m['expression_basis'] + D
    smiling_eyes(m, T, E, names)
    pucker(m, T, E, names, group(m, 'mouth_sock') & hidden)
    calm_corners(m, T, E)  # as for the head shapes: near a corner of the mouth neighbours move alike, or its triangles turn over
    header, data = pack_expressions(names, E, 8e-5)
    (OUT / 'gnm_expressions.bin').write_bytes(data)
    meta = json.loads((OUT / 'gnm_meta.json').read_text()); meta['expressions'] = header
    (OUT / 'gnm_meta.json').write_text(json.dumps(meta, indent=2))
    print(len(data) // 1024, 'kB,', sum(h['count'] for h in header), 'movements')


if __name__ == '__main__':
    main()
