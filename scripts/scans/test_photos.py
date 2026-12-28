#!/usr/bin/env python3
"""Photos of people the models never saw, to test the photo fit with (tools/likeness.mjs): tmp/ava/test/<id>-{0,1,2}.jpg

  .venv/bin/python scripts/scans/test_photos.py [id ...]
"""
import json
import sys

import cv2
import numpy as np
from PIL import Image

import ava
import bake
import shape
from learn_shape import HELD_OUT
from learn_skin import GAIN, measure, zones

OUT = ava.CACHE / 'test'
OUT.mkdir(exist_ok=True)
model = shape.load_model()
Z = zones()[0]
stats = json.loads((ava.ROOT / 'public' / 'assets' / 'skin' / 'skin.json').read_text())['controls']
truth = {}
shade = np.exp(-np.load(ava.CACHE / 'shade.npz')['shade'])
for f in sorted((ava.CACHE / 'people').glob('??????.npz')):
    if f.stem not in (sys.argv[1:] or HELD_OUT):
        continue
    z = np.load(f)
    subject, frame = str(z['subject']), int(z['frame'])
    d = np.load(ava.mesh(subject))
    V = d['vertices_world'][[int(i) for i in d['frame_ids']].index(frame)].astype(float)
    pose = shape.rest_shape(model, V / 1000)[2]['pose']
    R = shape.rodrigues(pose[:3]) @ shape.rodrigues(pose[3:6])
    cams = ava.cameras(subject)
    at = {}
    for c, v in cams.items():
        _, Rc, t, _, _ = bake.camera(v, 1)
        n = R.T @ (-Rc.T @ t - V.mean(0))
        at[c] = np.degrees([np.arctan2(n[0], n[2]), np.arcsin(n[1] / np.linalg.norm(n))])
    pick = [min(at, key=lambda c: np.hypot(at[c][0] - yaw, at[c][1])) for yaw in (0, 42, -42)]
    # What the scan itself says about the skin, on the scale of the controls
    X = np.log(np.clip(np.load(f)['low'].astype(np.float32) / np.maximum(z['seen'].astype(np.float32), 1e-3)[..., None] * GAIN * shade, 2e-3, 1.5))
    m = measure(X, Z)
    truth[f.stem] = {k: round((v - stats[k]['mean']) / stats[k]['sd'], 2) for k, v in m.items() if k in stats}
    b = m['tone']
    truth[f.stem]['skinTone'] = round(float(np.clip((-.95 + np.sqrt(max(0, .95 ** 2 - 5.8 * (.72 + b)))) / 2.9, 0, 1)), 3)
    photos = ava.photos(subject, frame, '16TB', pick)
    for k, c in enumerate(pick):
        if c not in photos:
            print(f.stem, 'no photo', c); continue
        im = np.asarray(Image.open(photos[c]).convert('RGB'))
        im = cv2.resize(im, (768, round(768 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
        lin = bake.to_linear(im.astype(np.float32) / 255)
        if k == 0:      # expose as a camera does: dark skin is lifted some of the way
            h, w = lin.shape[:2]; mid = lin[int(.42 * h):int(.62 * h), int(.35 * w):int(.65 * w)] @ np.array([.2126, .7152, .0722])
            gain = .40 * (np.median(mid) / .3) ** .4 / np.median(mid)
        Image.fromarray((bake.srgb(lin * gain) * 255).clip(0, 255).astype(np.uint8)).save(OUT / f'{f.stem}-{k}.jpg', quality=94)
    print(f.stem, [np.round(at[c]).astype(int).tolist() for c in pick], im.shape, 'gain', round(float(gain), 2))
(OUT / 'truth.json').write_text(json.dumps(truth, indent=1))
