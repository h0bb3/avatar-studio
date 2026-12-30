#!/usr/bin/env python3
"""How far hair lifts the registered heads off the skull: tmp/ava/hair_lift.npz

  .venv/bin/python scripts/scans/hair_lift.py [--again]      after learn_shape.py, before export_shape.py

No camera sees a scalp through hair, and the registration lays the mesh a little way into the hair. The few men who are
bald say how far: their mesh, with a face of the same size, stands 3 mm further in at the temples and on the upper
sides of the head than that of men with hair, a little on top, and not at all at the back, on the forehead or on the
cheeks. Short-haired men lie halfway. Everybody else has hair, so the average head carried nearly all of it, and every
avatar was 6 mm too wide above the ears. export_shape.py takes it out of the average head.

Who is bald is read from each person's front photo: how far the outline of the person, hair and all, stands over the
top of their mesh and beside it above the ears. That says something about each person, so it stays in the cache
(tmp/ava/hair.json), like who is a woman and who a man (looks.json), which this needs as well.
"""
import concurrent.futures as cf
import json
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import ava
import bake
import shape
from learn_shape import HELD_OUT, people

HAIR, PERSON = 1, (1, 2, 4, 5, 6, 7, 8, 9, 10)     # part labels of the scanner's photos: hair; hair and skin
BALD = 3, 4           # mm of hair over the top and beside the head: less than both is bald
SHORT = 10            # mm over the top: less is short hair
SMOOTH = .020         # metres over which the field is evened out: seven bald men are few
FRONT, LOW = (-.040, -.060), (-.040, -.060)   # metres behind and below the root of the nose where hair begins to cover

m = shape.load_model()
T = m['template_vertex_positions'].astype(float)
mir = m['mirror_indices']
names = [str(g) for g in m['vertex_group_names']]
group = lambda n: m['vertex_groups'][names.index(n)] > .5
ext = group('skin_exterior')
TRI = m['triangles'].astype(np.int32)
SKIN = TRI[ext[TRI].all(1)]
face = ext & (T[:, 2] > .03) & (T[:, 1] > .19)
core = np.flatnonzero((T[:, 2] > .05) & (T[:, 1] > .24))
# On the line down the middle: the nearest vertex to a point lies 10 mm beside it
MID = np.flatnonzero((mir == np.arange(len(T))) & ext)
at = lambda p: int(MID[np.argmin(np.linalg.norm(T[MID] - p, axis=1))])
NOSE, CHIN = at([0, .312, .105]), at([0, .178, .085])
smooth = lambda t: t * t * (3 - 2 * t)


def seen(pid):
    """mm that the person in the front photo, hair and all, stands over the top of their mesh and beside it above the ears."""
    z = np.load(ava.CACHE / 'people' / f'{pid}.npz')
    subject, frame, rest = str(z['subject']), int(z['frame']), z['rest'].astype(float)
    d = np.load(ava.mesh(subject))
    V = d['vertices_world'][[int(i) for i in d['frame_ids']].index(frame)].astype(float)
    a, b = V[core] - V[core].mean(0), rest[core] - rest[core].mean(0)
    U, _, W = np.linalg.svd(a.T @ b)
    R = W.T @ np.diag([1, 1, np.sign(np.linalg.det(W.T @ U.T))]) @ U.T                   # world to head
    cams = ava.cameras(subject, '4TB')

    def off(c):                                                                          # degrees from straight ahead
        _, Rc, t, _, _ = bake.camera(cams[c], 1)
        n = R @ (-Rc.T @ t - V[core].mean(0))
        return np.hypot(*np.degrees([np.arctan2(n[0], n[2]), np.arcsin(n[1] / np.linalg.norm(n))]))
    c = min(cams, key=off)
    if off(c) > 14:
        return None
    lab = np.asarray(Image.open(ava.photo(subject, c, frame, '4TB', kind='segmentation_parts')))
    lab = lab[..., 0] if lab.ndim == 3 else lab
    h, w = lab.shape
    p, depth, _ = bake.project(V, bake.camera(cams[c], w / 2668))
    buf = bake.zbuffer(np.ascontiguousarray(p[:, :2], np.float32), np.ascontiguousarray(depth, np.float32), SKIN, w, h)
    # Both outlines on a frame of 1 px a mm: the root of the nose in the middle, the line from there to the chin upright
    a, b = p[NOSE, :2], p[CHIN, :2]
    px = np.linalg.norm(b - a) / (np.linalg.norm(V[NOSE] - V[CHIN]) * (1000 if np.abs(V).max() < 5 else 1))
    down = (b - a) / np.linalg.norm(b - a); right = np.array([down[1], -down[0]])
    ys, xs = np.mgrid[-150:40, -160:161]
    q = np.round(a + (xs[..., None] * right + ys[..., None] * down) * px).astype(int)
    ok = (q[..., 0] >= 0) & (q[..., 0] < w) & (q[..., 1] >= 0) & (q[..., 1] < h)
    lay = lambda mask: np.where(ok, mask[q[..., 1].clip(0, h - 1), q[..., 0].clip(0, w - 1)], False)
    person, mesh = lay(np.isin(lab, PERSON)), lay(np.isfinite(buf) & (buf < 1e8))
    tops = [np.flatnonzero(x[:, 160]) for x in (person, mesh)]
    if not len(tops[0]) or not len(tops[1]):
        return None
    side = []
    for up in (55, 45, 35, 25):                                                          # mm above the root of the nose
        a, e = np.flatnonzero(person[150 - up]), np.flatnonzero(mesh[150 - up])
        if len(a) > 5 and len(e) > 5:
            side.append((np.ptp(a) - np.ptp(e)) / 2)
    return [float(tops[1].min() - tops[0].min()), float(np.median(side)) if side else None]


def measure(ids, again):
    f = ava.CACHE / 'hair.json'
    known = {} if again or not f.exists() else json.loads(f.read_text())
    todo = [i for i in ids if i not in known]

    def one(i):
        try:
            return i, seen(i)
        except Exception as e:
            print('skip', i, repr(e)[:120]); return i, None
    with cf.ThreadPoolExecutor(8) as ex:
        known.update(dict(ex.map(one, todo)))
    f.write_text(json.dumps(known))
    return known


def normals(V):
    n = np.zeros_like(V)
    f = np.cross(V[TRI[:, 1]] - V[TRI[:, 0]], V[TRI[:, 2]] - V[TRI[:, 0]])
    for k in range(3):
        np.add.at(n, TRI[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def main():
    X, _, ids = people(m)
    X = np.array([x for x, i in zip(X, ids) if i not in HELD_OUT]); ids = [i for i in ids if i not in HELD_OUT]
    X = (X + X[:, mir] * [-1, 1, 1]) / 2
    hair = measure(ids, '--again' in sys.argv)
    looks = json.loads((ava.CACHE / 'looks.json').read_text())
    top = np.array([(hair.get(i) or [np.nan, np.nan])[0] for i in ids], float)
    side = np.array([(hair.get(i) or [np.nan, np.nan])[1] or np.nan for i in ids], float)
    man = np.array([i in looks['men'] for i in ids]) & np.isfinite(top)
    bald = man & (top < BALD[0]) & (side < BALD[1]); short = man & ~bald & (top < SHORT)
    # The size of each face against the average: a large face comes with a large skull
    a = X[:, face] - X[:, face].mean(1, keepdims=True)
    size = np.sqrt((a * a).sum((1, 2))); size = size / size.mean()
    N = normals(X.mean(0))
    out = ((X[man] - X[man].mean(0)) * N).sum(-1)                                        # metres out along the normal
    x, behind, below = np.abs(T[:, 0]), T[:, 2] - T[NOSE, 2], T[:, 1] - T[NOSE, 1]
    where = {'temples': ext & (below > 0) & (below < .04) & (behind < -.04) & (behind > -.09), 'upper sides': ext & (below > .04) & (below < .07) & (x > .045),
             'top': ext & (below > .08), 'back': ext & (behind < -.15) & (below > 0), 'forehead': ext & (below > .015) & (below < .04) & (behind > -.03),
             'cheeks': ext & (below < -.03) & (below > -.06) & (behind > -.05) & (x > .03)}
    sides = where['temples'] | where['upper sides']
    ones, big = np.ones(man.sum()), size[man] - 1
    each = -np.linalg.lstsq(np.c_[ones, big, bald[man], short[man]], out, rcond=None)[0][2:]      # bald, short: metres hair lifts
    half = float(np.clip(np.median(each[1][sides]) / np.median(each[0][sides]), 0, 1))
    # Five bald men are few: the short-haired say the same with the part of the lift they lack
    D = np.c_[ones, big, bald[man] + (1 - half) * short[man]]
    raw = -np.linalg.lstsq(D, out, rcond=None)[0][2]
    rng = np.random.default_rng(1); again = []
    for _ in range(500):                                                                 # the men drawn anew, for the spread
        j = rng.integers(0, len(D), len(D))
        if D[j, 2].sum() > 2:
            again.append(-np.linalg.lstsq(D[j], out[j], rcond=None)[0][2])
    again = np.array(again)
    print(f'{int(man.sum())} men: {int(bald.sum())} bald, {int(short.sum())} with short hair, which lifts {half:.2f} as much. Hair lifts the mesh, mm (the bald alone):')
    for k, w in where.items():
        print(f'  {k:12s} {np.median(raw[w]) * 1000:+5.1f} ± {np.median(again[:, w], 1).std() * 1000:.1f}  ({np.median(each[0][w]) * 1000:+.1f})')
    E = np.flatnonzero(ext); lift = np.zeros(len(T))
    for i, near in zip(E, cKDTree(T[E]).query_ball_point(T[E], SMOOTH)):
        lift[i] = raw[E[near]].mean()
    covered = smooth(np.clip((FRONT[0] - behind) / (FRONT[0] - FRONT[1]), 0, 1)) * smooth(np.clip((below - LOW[1]) / (LOW[0] - LOW[1]), 0, 1))
    # So much of it the average head carries: everybody but the bald, and the short-haired with their part
    share = 1 - (bald.sum() + (1 - half) * short.sum()) / np.isfinite(top).sum()
    lift = np.maximum(lift, 0) * covered * share
    print(f'the average head carries {share:.2f} of it: up to {lift.max() * 1000:.1f} mm, {np.median(lift[sides]) * 1000:.1f} at the sides,'
          f' {np.median(lift[where["top"]]) * 1000:.1f} on top')
    assert ((N * (T - T[E].mean(0))).sum(1)[sides] > 0).all(), 'the normals point inwards'
    np.savez(ava.CACHE / 'hair_lift.npz', lift=np.float32(lift), move=np.float32(-lift[:, None] * N))


if __name__ == '__main__':
    main()
