#!/usr/bin/env python3
"""A scanned person's photo beside the same person's head and skin in our rig, seen by the same camera in light as even as
the scanner's dome. What differs then is what the rig does wrong, not who the person is or how they were lit.

  .venv/bin/python scripts/scans/twins.py HOS732,AEY864 [0,42] [--light 1.7] [--shut]     -> tmp/twins/sheet.png (yaw in degrees)
  .venv/bin/python scripts/scans/twins.py --measure                              -> tmp/ava/photo_fix.npy, two minutes

`--measure` compares 24 men without lashes and brows and adds nine tenths of the median difference round the eyes to the
skin's mean colour (learn_skin.py --export writes it into the picture). Run both twice or three times: the light bounces.
Pictures of people and their twins stay in tmp/: they never go into the repo or on a page anyone else can open.
"""
import json
import struct
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

import ava
import bake
import learn_skin as LS
from pores import T, TRI, frame_of, m

OUT = ava.ROOT / 'tmp' / 'twins'
MEN = ('AEY864 AJR151 ANX726 BJM420 BLY735 BPM833 CDR970 CMS162 CPA784 CRV122 CYQ521 DAT749 DHA971 DUA525 EJG940 ENU192 '
       'EPP420 EVY126 FGK870 GZL442 HAZ933 HOS732 HVO722 IBX730').split()
names = [str(g) for g in m['vertex_group_names']]
group = lambda n: m['vertex_groups'][names.index(n)] > .5
SKIN, EYE = group('skin_exterior'), np.flatnonzero(group('left_eye'))
FACE = np.flatnonzero(SKIN & (T[:, 2] > .02) & (T[:, 1] > .19))
step = lambda v, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))


def model():
    """The average head and the modes of the rig, as gnmModel.js reads them."""
    b = (ava.ROOT / 'public' / 'assets' / 'gnm_identity.bin').read_bytes(); K, N = struct.unpack('<II', b[:8]); at = 8 + K * 52
    size = np.frombuffer(b, '<f4', K, 8); mj = np.frombuffer(b, '<f4', 13, at); at += 52
    mean = np.frombuffer(b, '<i2', N * 3, at).reshape(N, 3) * (mj[12] / 32767); at += N * 6 + 2 * (N % 2)
    return T + mean, np.frombuffer(b, '<i2', K * N * 3, at).reshape(K, N, 3) * (size[:, None, None] / 32767)


def turned(a, b):
    """The turn that lays the points a (about their middle) on b."""
    U, _, Vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def person(pid, zones):
    """Their head laid as the rig has it (metres), its numbers in the rig, and those of their skin."""
    file = OUT / f'{pid}.npz'
    if file.exists(): return dict(np.load(file))
    M, Q = model(); K = len(Q); i = FACE
    X = np.load(ava.CACHE / 'people' / f'{pid}.npz')['rest'].astype(float)
    lips = ava.CACHE / 'lips' / f'{pid}.npz'
    if lips.exists(): X = X + np.load(lips)['move']
    w = np.sqrt(1. + 6 * (np.hypot(np.abs(T[i, 0]) - .032, T[i, 1] - .3) < .028)); head = np.zeros(K)
    A = (Q[:, i] * w[None, :, None]).reshape(K, -1).T
    for _ in range(4):
        Y = M + np.tensordot(head, Q, 1); laid = (X - X[i].mean(0)) @ turned(X[i], Y[i]) + Y[i].mean(0)
        head = np.linalg.solve(A.T @ A + 3e-8 * len(i) * np.eye(K), A.T @ ((laid - M)[i] * w[:, None]).ravel())
    z = np.load(ava.CACHE / 'skin_model.npz'); px = z['px']; maps = z['maps']; k = len(maps)
    d = LS.load([pid], shaded=False)[pid]; known = np.repeat(LS.bare(d, zones)[0][px], 3)
    y = (np.log(np.clip(d['low'], 2e-3, 1.5))[px] - z['mean']).reshape(-1)[known]; B = maps.reshape(k, -1).T[known]
    skin = np.linalg.solve(B.T @ B + 30 * np.eye(k), B.T @ y)
    np.savez(file, laid=laid, head=head, skin=skin)
    return dict(laid=laid, head=head, skin=skin)


def shut(pid):
    """The frame where this person shuts both eyes and does least else (of those collect_expressions.py read)."""
    d = np.load(ava.CACHE / 'moves' / f'{pid}.npz'); x = d['moves'].astype(np.float32); t = T[SKIN]
    near = lambda a, b, r: (np.hypot(np.abs(t[:, 0]) - a, t[:, 1] - b) < r) & (t[:, 2] > .05)
    lid = x[:, near(.0315, .3075, .0025) & (t[:, 0] > 0), 1].mean(1); calm = sum(np.abs(x[:, near(*q)]).mean((1, 2)) for q in ((.0245, .2355, .003), (.030, .320, .004), (.034, .275, .005)))
    if not (lid < -5).any(): raise SystemExit(f'{pid} never shuts the left eye')
    return int(np.argmin(np.where(lid < -5, calm, np.inf)))


def views(ids, yaws, w, h, mm, light=1., bare=False, closed=False):
    """[{photo, twin and where the camera stood}] of the left eye, `mm` high."""
    OUT.mkdir(parents=True, exist_ok=True); zones = LS.zones()[0]; out = []; tiles = []
    for pid in ids:
        p = person(pid, zones); X = p['laid']; subject, frame, V, turn = frame_of(pid, shut(pid) if closed else None)
        G = turned(X[FACE], V[FACE]); a, b = X[FACE].mean(0) * 1000, V[FACE].mean(0); cams = ava.cameras(subject, '4TB')
        stands = {}
        for c, v in cams.items():
            _, R, t, _, _ = bake.camera(v, 1); n = turn @ (-R.T @ t - b); stands[c] = np.degrees([np.arctan2(n[0], n[2]), np.arcsin(n[1] / np.linalg.norm(n))])
        middle = X[EYE].mean(0) + ([0, .002, .009] if mm < 80 else [.005, -.012, .009])
        for yaw in yaws:
            near = sorted(stands, key=lambda c: np.hypot(stands[c][0] - yaw, .8 * stands[c][1]))[:4]
            cam, file = next((c, f) for c in near if (f := ava.photo(subject, c, frame, '16TB')))
            im = np.asarray(Image.open(file).convert('RGB')); C = bake.camera(cams[cam], im.shape[1] / 2668)
            im = (bake.srgb(bake.to_linear(im.astype(np.float32) / 255) * light) * 255).clip(0, 255).astype(np.uint8)
            eye = ((-C[1].T @ C[2] - b) @ G.T + a) / 1000
            # The photo as a camera in the same place sees it that looks straight at the eye
            fw = middle - eye; fw /= np.linalg.norm(fw); rt = np.cross(fw, [0, 1, 0]); rt /= np.linalg.norm(rt); up = np.cross(rt, fw)
            quad = np.array([middle + mm / 2000 * (x * w / h * rt + y * up) for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
            q, _, _ = bake.project((quad * 1000 - a) @ G + b, C)
            photo = cv2.warpPerspective(im, cv2.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [w, 0], [w, h], [0, h]])), (w, h), flags=cv2.INTER_CUBIC)
            tiles.append(dict(detail=p['head'].tolist(), look=dict(skin=p['skin'].tolist()), hair=dict(lashLength=1), expr=dict(eyes_closed_l=1, eyes_closed_r=1) if closed else {}, pos=eye.tolist(), target=middle.tolist(), mm=mm, file=str(OUT / f'{pid}-{yaw:g}.png')))
            out.append(dict(pid=pid, X=X, eye=eye, fw=fw, rt=rt, up=up, scale=np.linalg.norm(middle - eye) * 1000 * h / mm, photo=photo))
    (OUT / 'spec.json').write_text(json.dumps(dict(w=w, h=h, bare=bare, env=1.35, side=.3, tiles=tiles)))
    subprocess.check_call(['node', 'scripts/scans/twins.mjs', str(OUT / 'spec.json')], cwd=ava.ROOT)
    for v, t in zip(out, tiles): v['twin'] = np.asarray(Image.open(t['file']).convert('RGB'))
    return out


def differ(v, mm):
    """How much lighter the photo is than the twin at every point of the head (log), less what the direction of the light explains."""
    h, w = v['photo'].shape[:2]; X = v['X']; N = bake.normals(X, TRI); d = X - v['eye']; z = d @ v['fw']
    p = np.stack([w / 2 + d @ v['rt'] * v['scale'] / z, h / 2 - d @ v['up'] * v['scale'] / z], 1)
    buf = bake.zbuffer(p.astype(np.float32), z.astype(np.float32), TRI, w, h)
    i = np.flatnonzero(SKIN & (-(N * d).sum(1) / np.linalg.norm(d, axis=1) > .35) & (p > 4).all(1) & (p < [w - 5, h - 5]).all(1))
    i = i[z[i] < buf[p[i, 1].astype(int), p[i, 0].astype(int)] + .003]
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), h / mm)      # one millimetre
    a, b = (blur(np.log(np.maximum(bake.to_linear(v[n].astype(np.float32) / 255), .004))) for n in ('photo', 'twin'))
    q = p[i].astype(np.float32)[:, None]; at = lambda x: cv2.remap(x, q, None, cv2.INTER_LINEAR)[:, 0]
    r = np.full((len(T), 3), np.nan); r[i] = at(a - b); r[i[at(blur((v['photo'].max(2) > 250).astype(np.float32))).ravel() > .05]] = np.nan
    S = np.stack([np.ones(len(T)), *N.T, N[:, 0] * N[:, 1], N[:, 0] * N[:, 2], N[:, 1] * N[:, 2], N[:, 0] ** 2 - N[:, 1] ** 2], 1)
    away = np.hypot(np.abs(T[:, 0]) - .032, T[:, 1] - .3) > .026
    use = fit = np.isfinite(r[:, 0]) & (away & (T[:, 1] < .3) | (T[:, 1] > .335))
    for _ in range(4):
        c = np.linalg.solve(S[use].T @ S[use] + .5 * np.eye(8), S[use].T @ r[use]); e = np.abs((r - S @ c)[:, 1]); use = fit & (e < 2.5 * np.median(e[fit]))
    return r - S @ c


def measure():
    shots = views(MEN, (0, 42), 1000, 1100, 110., bare=True); R = np.stack([differ(v, 110.) for v in shots])
    n = np.isfinite(R[..., 1]).sum(0); r = np.nanmedian(np.where(n[None, :, None] > 0, R, 0), 0)
    for what, (x, y) in dict(below=(.032, .288), inner=(.020, .291), outer=(.044, .290), corner=(.050, .299), beyond=(.055, .297), above=(.048, .311), cheek=(.045, .265)).items():
        i = np.argsort(np.hypot(T[:, 0] - x, T[:, 1] - y) + (T[:, 2] < .03))[:12]; print(f'{what:8s}', np.nanmean(r[i], 0).round(2))
    # On to the map of the skin: only round the eye, not where lids, brows, lips or nostrils are, the same on both sides
    tri, tid, bary = LS.texels(); Z, P, _ = LS.zones(); ok = tid >= 0; x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    good = (n >= 16).astype(np.float32); f = np.zeros((*ok.shape, 3), np.float32); w = np.zeros(ok.shape, np.float32)
    f[ok] = np.einsum('nk,nkj->nj', bary[ok], np.nan_to_num(r * good[:, None])[tri[tid[ok]]]); w[ok] = np.einsum('nk,nk->n', bary[ok], good[tri[tid[ok]]])
    lid = ((x - .0315) / .0195) ** 2 + ((y - .302) / .0125) ** 2 < 1; brow = (y > .309) & (y < .342) & (x > .004) & (x < .066)
    lips = cv2.dilate(Z['lips'].astype(np.uint8), np.ones((15, 15))) > 0; nostrils = (x < .02) & (y > .248) & (y < .262) & (z > .085)
    use = (ok & (w > .99) & (z > .035) & ~lid & ~brow & ~lips & ~nostrils & Z['skin'] & (x < .068)).astype(np.float32)
    f *= use[..., None]; both = use + use[:, ::-1]; f = (f + f[:, ::-1]) / np.maximum(both, 1)[..., None]
    f = np.where(both[..., None] > 0, f, LS.spread(f, both > 0))
    reach = ok * (1 - step(np.hypot(x - .036, y - .292), .024, .038)) * step(y, .260, .268)
    f = cv2.GaussianBlur((f * reach[..., None]).astype(np.float32), (0, 0), 2.5); f = np.clip(f - np.median(f[Z['cheek'] | Z['forehead']], 0), -.35, .35)
    # The colour cast is half believed, and nothing is where the cheek turns away
    grey = f.mean(-1, keepdims=True); f = grey * (1 - step(x, .056, .066))[..., None] + np.clip((f - grey) / 2, -.03, .03) * (1 - step(x, .044, .056))[..., None]
    file = ava.CACHE / 'photo_fix.npy'; before = np.load(file) if file.exists() else 0
    np.save(file, (before + .9 * f).astype(np.float32)); print('largest change', np.abs(f).max().round(3))


if __name__ == '__main__':
    if '--measure' in sys.argv: measure()
    else:
        light = float(sys.argv[sys.argv.index('--light') + 1]) if '--light' in sys.argv else 1.7
        yaws = [float(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 and sys.argv[2][0] != '-' else [0.]
        shots = views(sys.argv[1].split(','), yaws, 1120, 920, 60., light, closed='--shut' in sys.argv)
        Image.fromarray(np.concatenate([np.concatenate([v['photo'], v['twin']], 1) for v in shots])).save(OUT / 'sheet.png')
