#!/usr/bin/env python3
"""Real faces to learn how the face detector sees people (tools/calibrate-landmarks.mjs): photos from seven directions with the head model laid over them.

  .venv/bin/python scripts/scans/face_photos.py [people]     -> tmp/ava/faces/<id>_<yaw>.{jpg,bin}
The .bin holds x, y (pixels) and nearness per vertex. The people kept for tests are left out.
"""
import concurrent.futures as cf
import sys

import cv2
import numpy as np
from PIL import Image

import ava
import bake
import shape
from learn_shape import HELD_OUT

OUT = ava.CACHE / 'faces'
OUT.mkdir(exist_ok=True)
YAWS = (-60, -40, -20, 0, 20, 40, 60)
T = shape.load_model()['template_vertex_positions']
core = np.flatnonzero((T[:, 2] > .05) & (T[:, 1] > .24))


def one(f):
    if all((OUT / f'{f.stem}_{y}.bin').exists() for y in (-40, 0, 40)):
        return f.stem, 0
    z = np.load(f)
    subject, frame, rest = str(z['subject']), int(z['frame']), z['rest'].astype(float)
    d = np.load(ava.mesh(subject))
    V = d['vertices_world'][[int(i) for i in d['frame_ids']].index(frame)].astype(float)
    a, b = V[core] - V[core].mean(0), rest[core] - rest[core].mean(0)
    U, _, W = np.linalg.svd(a.T @ b)
    R = W.T @ np.diag([1, 1, np.sign(np.linalg.det(W.T @ U.T))]) @ U.T      # world to head
    cams = ava.cameras(subject, '4TB')
    at = {}      # how the head looks turned, as in the photo fitter: positive when it faces the right of the picture
    for c, v in cams.items():
        _, Rc, t, _, _ = bake.camera(v, 1)
        n = R @ (-Rc.T @ t - V[core].mean(0))
        at[c] = np.degrees([-np.arctan2(n[0], n[2]), np.arcsin(n[1] / np.linalg.norm(n))])
    pick = {y: min(at, key=lambda c: np.hypot(at[c][0] - y, .7 * at[c][1])) for y in YAWS}
    got = ava.photos(subject, frame, '4TB', list(set(pick.values())), workers=4)
    n = 0
    for y, c in pick.items():
        if c not in got or abs(at[c][0] - y) > 14:
            continue
        im = np.asarray(Image.open(got[c]).convert('RGB'))
        full = cams[c]
        w0 = 2 * np.array(full['K'], float).T[0, 2]
        s = 640 / im.shape[1]
        cam = bake.camera(full, round(im.shape[1] / w0 * 8) / 8 if w0 else 1)
        p, depth, _ = bake.project(V, cam)
        im = cv2.resize(im, (640, round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        im = bake.srgb(bake.to_linear(im.astype(np.float32) / 255) * 2.2)
        Image.fromarray((im * 255).clip(0, 255).astype(np.uint8)).save(OUT / f'{f.stem}_{y}.jpg', quality=93)
        np.concatenate([p * s, -depth[:, None]], 1).astype(np.float32).tofile(OUT / f'{f.stem}_{y}.bin')
        n += 1
    return f.stem, n


if __name__ == '__main__':
    files = [f for f in sorted((ava.CACHE / 'people').glob('??????.npz')) if f.stem not in HELD_OUT]
    files = files[:: max(1, len(files) // int((sys.argv[1:] or [999])[0]))]
    with cf.ThreadPoolExecutor(8) as ex:
        for name, n in ex.map(one, files):
            print(name, n, flush=True)
