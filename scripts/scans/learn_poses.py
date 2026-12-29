#!/usr/bin/env python3
"""What three faces really do, as the mean movement of many people -> tmp/ava/poses.npz

The weights of single muscles are too mixed up to find these by, so the corners of the mouth decide. In a smile they
are far out and up: the upper lid sinks two millimetres and the lower one is pushed up and forward. Without that a
face laughs with its mouth alone. In a pucker they are far in while the jaw stays up: the lips go eleven millimetres
forward and swell, twice as far as GNM's. When a mouth opens, the jaw glides forward as it drops, so the chin goes back
eight millimetres where GNM's, which only turns, goes fifteen and pulls the lower lip in under the upper one.

  .venv/bin/python scripts/scans/learn_poses.py       (seconds; export_moves.py then uses it)
"""
import numpy as np

import ava
import shape
from learn_shape import HELD_OUT

UPPER_LIP, LOWER_LIP = 12285, 12280  # where the lips meet, in the middle
OTHER = 'lip_corner_puller', 'lip_stretcher', 'lip_pucker', 'nose_wrinkler', 'upper_lip_raiser', 'lower_lip_depressor', 'lip_funneler'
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
    names = [str(n) for n in m['expression_names']]
    other = [i for i, n in enumerate(names) if n.startswith(OTHER)]
    total, people, frames = np.zeros((3, len(skin), 3)), np.zeros(3, int), np.zeros(3, int)
    for f in sorted((ava.CACHE / 'moves').glob('*.npz')):
        if 'part' in f.name or f.stem in HELD_OUT:
            continue
        d = np.load(f)
        x = d['moves'].astype(np.float32)
        ok = np.isfinite(x).all((1, 2))
        x, w = x[ok], d['weights'][ok]
        a, b = x[:, corner].mean(1), x[:, mir[corner]].mean(1) * [-1, 1, 1]
        both, alike = (a + b) / 2, np.linalg.norm(a - b, axis=1) < 3
        smile = (both[:, 0] > 4) & (both[:, 1] > 4) & (x[:, upper, 1].mean(1) > -5)
        pucker = (both[:, 0] < -5.5) & (x[:, chin, 1].mean(1) > -4)
        for k, s in enumerate((smile & alike, pucker & alike)):
            if s.any():  # everybody counts once, however often they did it
                total[k] += x[s].mean(0); people[k] += 1; frames[k] += int(s.sum())
        # An open mouth and little else: the movement per millimetre between the lips
        gap = x[:, back[UPPER_LIP], 1] - x[:, back[LOWER_LIP], 1]
        s = (gap > 3) & (gap < 26) & (w[:, other].max(1) < .3)
        if s.sum() > 1:
            total[2] += np.tensordot(gap[s], x[s], 1) / (gap[s] ** 2).sum(); people[2] += 1; frames[2] += int(s.sum())
    F = total / people[:, None, None]
    F = (F + F[:, mir] * [-1, 1, 1]) / 2
    np.savez(ava.CACHE / 'poses.npz', vertices=skin, smile=F[0] / 1000, pucker=F[1] / 1000, open=F[2])
    for k, name in enumerate(('smiles', 'puckers')):
        print(frames[k], name, 'of', people[k], 'people; corner of the mouth', F[k][corner].mean(0).round(1), 'upper lid', F[k][upper].mean(0).round(2), 'mm')
    print(frames[2], 'open mouths of', people[2], 'people; chin per 20 mm', (20 * F[2][chin].mean(0)).round(1), 'mm')


if __name__ == '__main__':
    main()
