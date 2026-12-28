#!/usr/bin/env python3
"""What two faces really do, as the mean movement of many people -> tmp/ava/poses.npz

The weights of single muscles are too mixed up to find these by, so the corners of the mouth decide. In a smile they
are far out and up: the upper lid sinks two millimetres and the lower one is pushed up and forward. Without that a
face laughs with its mouth alone. In a pucker they are far in while the jaw stays up: the lips go eleven millimetres
forward and swell, twice as far as GNM's.

  .venv/bin/python scripts/scans/learn_poses.py       (seconds; export_moves.py then uses it)
"""
import numpy as np

import ava
import shape
from learn_shape import HELD_OUT

CORNER, UPPER, LOWER = (.0245, .2355), (.0315, .3090), (.0315, .2985)  # x and y on the template


def main():
    m = shape.load_model()
    grp = {str(n): g > .5 for n, g in zip(m['vertex_group_names'], m['vertex_groups'])}
    skin = np.flatnonzero(grp['skin_exterior'])
    T = m['template_vertex_positions'][skin]
    back = {v: i for i, v in enumerate(skin)}
    mir = np.array([back.get(v, i) for i, v in enumerate(m['mirror_indices'][skin])])
    corner = np.flatnonzero((np.hypot(T[:, 0] - CORNER[0], T[:, 1] - CORNER[1]) < .003) & (T[:, 2] > .05))
    upper = np.flatnonzero((np.hypot(T[:, 0] - UPPER[0], T[:, 1] - UPPER[1]) < .004) & (T[:, 2] > .05))
    chin = np.flatnonzero((np.abs(T[:, 0]) < .012) & (T[:, 1] > .196) & (T[:, 1] < .212) & (T[:, 2] > .10))
    total, people, frames = np.zeros((2, len(skin), 3)), np.zeros(2, int), np.zeros(2, int)
    for f in sorted((ava.CACHE / 'moves').glob('*.npz')):
        if 'part' in f.name or f.stem in HELD_OUT:
            continue
        x = np.load(f)['moves'].astype(np.float32)
        x = x[np.isfinite(x).all((1, 2))]
        a, b = x[:, corner].mean(1), x[:, mir[corner]].mean(1) * [-1, 1, 1]
        both, alike = (a + b) / 2, np.linalg.norm(a - b, axis=1) < 3
        smile = (both[:, 0] > 4) & (both[:, 1] > 4) & (x[:, upper, 1].mean(1) > -5)
        pucker = (both[:, 0] < -5.5) & (x[:, chin, 1].mean(1) > -4)
        for k, s in enumerate((smile & alike, pucker & alike)):
            if s.any():  # everybody counts once, however often they did it
                total[k] += x[s].mean(0); people[k] += 1; frames[k] += int(s.sum())
    F = total / people[:, None, None]
    F = (F + F[:, mir] * [-1, 1, 1]) / 2
    np.savez(ava.CACHE / 'poses.npz', vertices=skin, smile=F[0] / 1000, pucker=F[1] / 1000)
    for k, name in enumerate(('smiles', 'puckers')):
        print(frames[k], name, 'of', people[k], 'people; corner of the mouth', F[k][corner].mean(0).round(1), 'upper lid', F[k][upper].mean(0).round(2), 'mm')


if __name__ == '__main__':
    main()
