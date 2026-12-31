#!/usr/bin/env python3
"""The pores: discs of skin, 12 mm across, cut out of single photos and sewn together -> tmp/ava/pores.npz

  .venv/bin/python scripts/scans/pores.py          a minute when the photos are there; then learn_fine.py --grain

The baked maps are means of several cameras, which blurs a pore of a third of a millimetre away. So here every bit of
skin comes from the one camera that sees it most straight on, 0.2 mm a pixel. What is not bare, flat skin is left out:
hairs, spots, creases, shade. No disc is larger than a few pores across, and each lies among others from other people.
"""
import concurrent.futures as cf
import glob
import random
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

import ava
import bake
import shape
from learn_shape import HELD_OUT

SPOTS = (.042, .268), (.050, .284), (.022, .350), (.046, .250)      # cheek, cheekbone, forehead, lower cheek: x, y on the template
STEP = .0703e-3             # metres a texel: the square of grain is 1024 of them wide (GRAIN_WIDE in learn_fine.py)
WIDE = 340                  # texels a piece of a photo is wide
R = int(.0062 / STEP)       # radius of a disc
PEOPLE = 120
m = shape.load_model()
T = m['template_vertex_positions'].astype(float)
skin = m['vertex_groups'][[str(g) for g in m['vertex_group_names']].index('skin')] > .5
TRI = m['triangles'].astype(np.int32); TRI = TRI[skin[TRI].all(1)]
FRONT = np.flatnonzero((T[:, 2] > .05) & (T[:, 1] > .24))
GREY = np.array([.3, .6, .1], np.float32)
blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
y, x = np.mgrid[-R:R + 1, -R:R + 1]
far = np.hypot(x, y) / R; core = far < 1


def frame_of(pid, k=None):
    """The scanned head of one person in the room of the cameras (mm), at rest or in their k-th frame, and the turn from there
    to the head's own axes."""
    z = np.load(ava.CACHE / 'people' / f'{pid}.npz')
    subject, frame, rest = str(z['subject']), int(z['frame']), z['rest'].astype(float)
    d = np.load(ava.mesh(subject))
    if k is not None: frame = int(d['frame_ids'][k])
    V = d['vertices_world'][[int(i) for i in d['frame_ids']].index(frame)].astype(float)
    a, b = V[FRONT] - V[FRONT].mean(0), rest[FRONT] - rest[FRONT].mean(0)
    U, _, W = np.linalg.svd(a.T @ b)
    return subject, frame, V, W.T @ np.diag([1, 1, np.sign(np.linalg.det(W.T @ U.T))]) @ U.T


def cut(pid):
    """Pieces of one person's skin in log light, each from the camera that sees it straightest."""
    subject, frame, V, turn = frame_of(pid)
    N, cams = bake.normals(V, TRI), {c: bake.camera(v, .5) for c, v in ava.cameras(subject, '4TB').items()}
    eyes = {c: -k[1].T @ k[2] for c, k in cams.items()}
    for px, py in SPOTS:
        for side in (1, -1):
            near = np.argsort(np.hypot(T[:, 0] - side * px, T[:, 1] - py) + (T[:, 2] < .03))[:6]
            p, n = V[near].mean(0), N[near].mean(0); n /= np.linalg.norm(n)
            best = max(eyes, key=lambda c: n @ (eyes[c] - p) / np.linalg.norm(eyes[c] - p))
            file = ava.photo(subject, best, frame, '16TB')
            if not file: continue
            a = np.cross(turn.T @ [0, 1, 0.], n); a /= np.linalg.norm(a); b = np.cross(n, a); h = STEP * 1000 * WIDE / 2
            q, _, _ = bake.project(np.array([p - h * a + h * b, p + h * a + h * b, p + h * a - h * b, p - h * a - h * b]), cams[best])
            im = np.asarray(Image.open(file).convert('RGB'))
            lo = np.maximum(np.floor(q.min(0) - 6).astype(int), 0); hi = np.ceil(q.max(0) + 6).astype(int)
            bit = im[lo[1]:hi[1], lo[0]:hi[0]].astype(np.float32) / 255
            if min(bit.shape[:2]) < 20: continue
            # The light is reckoned before the piece is made larger, so that a dark pore stays as dark
            light = np.log(np.maximum(bake.to_linear(bit), 2e-3)).astype(np.float32)
            M = cv2.getPerspectiveTransform(np.float32(q - lo), np.float32([[0, 0], [WIDE, 0], [WIDE, WIDE], [0, WIDE]]))
            v = cv2.warpPerspective(light, M, (WIDE, WIDE), flags=cv2.INTER_CUBIC, borderValue=np.nan) @ GREY
            yield np.where(np.isfinite(v), v, np.nanmedian(v))


def discs(pid):
    """The discs of bare, flat skin: (how strong, how much its dark pores stand out, the grain)."""
    cv2.setNumThreads(1); out = []
    for v in cut(pid):
        g = v - blur(v, 28); g -= blur(g, 40); soft = blur(v, 8); gy, gx = np.gradient(blur(g, 1.5))
        for cy in range(R + 4, WIDE - R - 4, 46):
            for cx in range(R + 4, WIDE - R - 4, 46):
                at = np.s_[cy - R:cy + R + 1, cx - R:cx + R + 1]; q = g[at][core]; sd = q.std()
                lo, hi = np.percentile(soft[at][core], [2, 98]); X, Y = gx[at][core], gy[at][core]
                a, b, c = (X * X).mean(), (X * Y).mean(), (Y * Y).mean(); drawn = np.hypot(a - c, 2 * b) / (a + c)
                if hi - lo < .16 and drawn < .22 and -q.min() < 6.5 * sd and q.max() < 4.5 * sd:
                    out.append((sd, -((q - q.mean()) ** 3).mean() / sd ** 3, g[at].copy()))
    return out


def sew(pick, seed, size=1024):
    """A square that goes on into itself on all sides, of discs laid every way over each other, all as strong."""
    rng = np.random.default_rng(seed); acc, sq = np.zeros((2, size, size), np.float32); n = int(np.ceil(size / (.62 * R)))
    want = np.median([p[0] for p in pick]); order = np.concatenate([rng.permutation(len(pick)) for _ in range(n * n // len(pick) + 1)])
    for j, cell in enumerate(np.ndindex(n, n)):
        sd, _, v = pick[order[j]]; t, flip = rng.uniform(0, 2 * np.pi), rng.choice([-1, 1]); cs, sn = np.cos(t), np.sin(t)
        ragged = cv2.resize(rng.normal(size=(9, 9)).astype(np.float32), far.shape, interpolation=cv2.INTER_CUBIC)
        w = (np.clip(1 - far, 0, 1) * np.exp(.25 * ragged)) ** 3.5
        v = map_coordinates(v, [sn * x + cs * y + R, flip * (cs * x - sn * y) + R], order=3, mode='nearest') * np.clip(want / sd, .6, 1.6)
        cy, cx = ((np.array(cell) + rng.uniform(-.25, .25, 2)) * size / n).astype(int)
        to = np.ix_((cy + y[:, 0]) % size, (cx + x[0]) % size); acc[to] += w * v; sq[to] += w * w
    out = acc / np.sqrt(np.maximum(sq, 1e-20)); return out - out.mean()


def main():
    ids = [f[-10:-4] for f in sorted(glob.glob(str(ava.CACHE / 'people' / '??????.npz')))]
    ids = [i for i in ids if i not in HELD_OUT]; random.Random(4).shuffle(ids)
    with cf.ProcessPoolExecutor(10) as pool: every = [d for found in pool.map(discs, ids[:PEOPLE]) for d in found]
    a, b, c, d = np.quantile([d[0] for d in every], [.10, .45, .80, .97])
    fine = [p for p in every if a < p[0] < b]; coarse = [p for p in every if c < p[0] < d and p[1] > .15]
    even, pores = sew(fine, 1), sew(coarse, 2)
    print(len(every), 'discs;', len(fine), 'fine, sd', even.std().round(4), ';', len(coarse), 'coarse, sd', pores.std().round(4))
    np.savez(ava.CACHE / 'pores.npz', even=even, pores=pores)


if __name__ == '__main__':
    main()
