#!/usr/bin/env python3
"""Collects training data from Ava-256: one neutral head and skin per person, into tmp/ava/people/<id>.npz

  .venv/bin/python scripts/scans/collect.py --part 0/3      (run the parts side by side; finished people are skipped)
The scans are only ever used to learn how faces and skin vary (learn.py). No person is shipped.
"""
import json
import sys
import time
import traceback

import cv2
import numpy as np
from PIL import Image

import ava
import bake
import shape

OUT = ava.CACHE / 'people'
SIZE = 2048
HAIR, CLOTH, LIPS = 1, 3, (6, 7)


def collect(subject, model):
    out = OUT / f'{subject[-6:]}.npz'
    if out.exists():
        return 'done'
    d = np.load(ava.mesh(subject))
    seq = {i: q for q, i in ava.frames(subject)}
    ids = [int(x) for x in d['frame_ids']]
    norm = np.linalg.norm(d['expression'], axis=1)
    calm = [k for k, i in enumerate(ids) if seq.get(i) == 'EXP_neutral_peak'] or range(len(ids))
    k = min(calm, key=lambda i: norm[i])
    V = d['vertices_world'][k].astype(float)
    rest, joints, info = shape.rest_shape(model, V / 1000)

    # Cameras that see the front half of the head, seen in the head's own axes
    cams = ava.cameras(subject)
    pose = info['pose']
    R = shape.rodrigues(pose[:3]) @ shape.rodrigues(pose[3:6])
    centre = V.mean(0)
    ang = {}
    for c, v in cams.items():
        _, Rc, t, _, _ = bake.camera(v, 1)
        dirn = R.T @ (-Rc.T @ t - centre)
        ang[c] = np.degrees(np.arccos(dirn[2] / np.linalg.norm(dirn)))
    use = [c for c in sorted(ang, key=ang.get) if ang[c] < 125]
    use = use[:26] + use[26::2]

    half = bake.Baker(model, subject, ids[k], V, SIZE // 2, use)
    low, shine, seen = half.base(3, 6)
    small = lambda x: cv2.resize(half.image(x), (512, 512), interpolation=cv2.INTER_AREA)
    cover = cv2.resize(half.mask.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA)

    # What each texel is: share of the views that call it hair, cloth or lips
    segs = ava.photos(subject, ids[k], '4TB', use[::3], kind='segmentation_parts')
    votes = np.zeros((len(half.P), 3), np.float32); tot = np.zeros(len(half.P), np.float32)
    for c, p in segs.items():
        if c not in half.files:
            continue
        lab, w = half.view(c, np.asarray(Image.open(p)))
        for j, cls in enumerate(((0, HAIR), (CLOTH,), LIPS)):
            votes[:, j] += np.isin(lab, cls) * w
        tot += w
    votes /= np.maximum(tot, 1e-6)[:, None]

    full = bake.Baker(model, subject, ids[k], V, SIZE, use)
    hi = full.details(6, 6)
    OUT.mkdir(parents=True, exist_ok=True)
    f16 = lambda x: x.astype(np.float16)
    tmp = out.with_name(f'{out.stem}.part.npz')
    np.savez(tmp, rest=np.float32(rest), joints=np.float32(joints), rms=info['rms_mm'], frame=ids[k], subject=subject,
             low=f16(small(low * seen[:, None])), seen=f16(small(seen.astype(np.float32))), cover=f16(cover),
             shine=f16(small(shine * seen)), votes=f16(small(votes)), hi=f16(full.image(hi)))
    tmp.rename(out)
    return 'new'


if __name__ == '__main__':
    part, parts = map(int, sys.argv[sys.argv.index('--part') + 1].split('/')) if '--part' in sys.argv else (0, 1)
    m = shape.load_model()
    subs = sorted(json.loads((ava.CACHE / 'cameras.json').read_text()))
    only = [a for a in sys.argv[1:] if len(a) == 6 and a.isalnum()]
    todo = [x for x in subs if x[-6:] in only] if only else subs[part::parts]
    for s in (todo[::-1] if '--reverse' in sys.argv else todo):
        t = time.time()
        try:
            r = collect(s, m)
            if r == 'new':
                print(s, round(time.time() - t, 1), 's', flush=True)
        except Exception as e:
            print(s, 'FAILED', repr(e), flush=True)
            if only:
                traceback.print_exc()
