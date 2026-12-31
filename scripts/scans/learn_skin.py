#!/usr/bin/env python3
"""Learns how real skin varies in colour, from the collected scans.

  .venv/bin/python scripts/scans/learn_skin.py      writes tmp/ava/skin_model.npz, public/assets/skin/ and contact
                                                    sheets in tmp/ava/learn/; --export only the assets, from the last run

Colour lives in log space, where pigment and blood add up. Hair, brows, beards and lashes are holes in the
data, filled by the model itself (EM), so the learned skin is bare. Named controls (tone, redness ...) are
measured on every person, and their directions are found together, so moving one leaves the others alone.
"""
import concurrent.futures as cf
import json
import sys

import cv2
import numpy as np
from PIL import Image

import ava
import bake
from learn_shape import HELD_OUT

S = 512
K = 19
SCALP = .11, .19, .21   # how much lighter a scalp is than the face, in log colour: as bald men between crown and top
GAIN = 1.15          # exposure of the dome photos: light skin lands at the reflectance of light skin
OUT = ava.CACHE / 'learn'


def texels():
    """Which triangle each texel of the skin map lies on, and where in it."""
    m = np.load(ava.ROOT / 'raw_models' / 'gnm_openxr_head.npz')
    skin = m['vertex_groups'][list(m['vertex_group_names']).index('skin')] > .5
    keep = skin[m['triangles']].all(1)
    tri = m['triangles'][keep]
    return (tri, *bake.raster_uv(tri, m['triangle_uvs'][keep].astype(np.float64), S))


def zones():
    """Soft masks (S x S) of the parts of the face, from the rest position of every texel."""
    m = np.load(ava.ROOT / 'raw_models' / 'gnm_openxr_head.npz')
    names = list(m['vertex_group_names'])
    tri, tid, bary = texels()
    ok = tid >= 0
    P = np.zeros((S, S, 3), np.float32)
    P[ok] = np.einsum('nk,nkj->nj', bary[ok], m['template_vertex_positions'][tri[tid[ok]]])
    sock = np.zeros((S, S), np.float32)
    g = m['vertex_groups'][names.index('skin_exterior')].astype(np.float32)
    sock[ok] = 1 - np.einsum('nk,nk->n', bary[ok], g[tri[tid[ok]]])
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    box = lambda cx, cy, rx, ry: ok & (z > .05) & (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1)
    lip = np.asarray(Image.open(ava.ROOT / 'public/assets/textures/skin_masks.png').resize((S, S), Image.BILINEAR), np.float32)[..., 0] / 255
    Z = dict(
        skin=ok & (sock < .3),
        cheek=box(.045, .270, .016, .014), forehead=box(0, .345, .035, .012), nose=box(0, .272, .010, .012),
        chin=box(0, .205, .016, .008), upperlip=box(.012, .247, .010, .0035), jaw=box(.045, .222, .014, .010),
        under=box(.031, .287, .012, .0045), lid=box(.031, .311, .012, .0035),
        brow=ok & (z > .05) & (y > .311) & (y < .338) & (x > .006) & (x < .064),
        eyes=box(.031, .302, .021, .0115),
        beard=ok & (y < .262 + .050 * np.clip((x - .050) / .012, 0, 1)) & (y > .165) & (z > .0) & (lip < .1),   # with the sideburns
        lips=lip > .5, mouth=box(0, .235, .031, .011),
        neck=ok & (y < .19) & (z > .03),
    )
    for q in ('lips', 'mouth', 'under', 'lid', 'cheek', 'nose', 'neck'):
        Z[q] = Z[q] & Z['skin']
    Z['beard'] &= ~box(.045, .275, .018, .018)
    return Z, P, ok


def load(ids=None, hi=False, shaded=True):
    """The scans; `shaded` False takes the shade of the scanner's lamps out of the colours (shade.py)."""
    shade = None if shaded else np.exp(-np.load(ava.CACHE / 'shade.npz')['shade'])

    def one(f):
        z = np.load(f)
        seen = z['seen'].astype(np.float32)
        d = dict(low=z['low'].astype(np.float32) / np.maximum(seen, 1e-3)[..., None] * GAIN, seen=seen,
                 cover=z['cover'].astype(np.float32), votes=z['votes'].astype(np.float32),
                 shine=z['shine'].astype(np.float32) / np.maximum(seen, 1e-3) * GAIN)
        if shade is not None:
            d['low'] = d['low'] * shade
        if hi:
            d['hi'] = z['hi'].astype(np.float32) * GAIN
        return f.stem, d
    with cf.ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, [f for f in sorted((ava.CACHE / 'people').glob('??????.npz')) if ids is None or f.stem in ids]))


LUM = np.array([.2126, .7152, .0722], np.float32)


def bare(d, Z):
    """Where this person shows bare skin: not hair, cloth, brows, lashes or a real beard."""
    v = d['votes'] / np.maximum(d['cover'], 1e-3)[..., None]
    hair = cv2.dilate((v[..., 0] > .12).astype(np.uint8), np.ones((9, 9))) > 0
    ok = Z['skin'] & (d['seen'] > .95 * d['cover']) & (d['cover'] > .5) & ~hair & (v[..., 1] < .1)
    L = np.log(np.maximum(d['low'] @ LUM, 1e-3))
    ref = np.median(L[(Z['cheek'] | Z['forehead']) & ok]) if (ok & Z['cheek']).any() else np.nan
    # Brow hair darkens its zone; the skin around it does not
    dark = cv2.dilate(((L < cv2.GaussianBlur(np.where(ok, L, ref), (0, 0), 14) - .10) & Z['brow']).astype(np.uint8), np.ones((5, 5))) > 0
    core = Z['brow'] & cv2.erode(Z['brow'].astype(np.uint8), np.ones((9, 9))).astype(bool)
    ok &= ~(dark | core)
    # A headband or a cap: no skin is that much greener or bluer than the same person's face
    if np.isfinite(ref):
        X = np.log(np.clip(d['low'], 2e-3, 2)); face = np.median(X[(Z['cheek'] | Z['forehead']) & ok], 0)
        odd = (np.abs((X - face) @ np.array([1, -1, 0], np.float32)) > .45) & ~Z['lips'] & (cv2.GaussianBlur(Z['lips'].astype(np.float32), (0, 0), 4) < .01)
        ok &= ~cv2.dilate(cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))), np.ones((9, 9))).astype(bool)
    beard = ref - np.median(L[Z['chin']]) if np.isfinite(ref) else 9
    lip = ref - np.median(L[Z['upperlip']]) if np.isfinite(ref) else 9
    bearded = max(beard, lip) > .62
    if bearded:
        ok &= ~cv2.dilate(Z['beard'].astype(np.uint8), np.ones((7, 7))).astype(bool)
    return ok, float(ref), bearded


def measure(X, Z):
    """Named properties of a filled log-colour map (…, S, S, 3)."""
    med = lambda n: np.median(X[Z[n]], 0)
    lum = lambda c: float(c @ np.array([.3, .5, .2]))
    red = lambda c: float(c[0] - c[1])
    face, ck, ns, fh = med('cheek') * .5 + med('forehead') * .5, med('cheek'), med('nose'), med('forehead')
    return dict(
        tone=lum(face),
        warmth=float(face[1] - face[2]),
        rosy=red(face),
        redness=red(ck) * .5 + red(ns) * .5 - red(fh),
        underEye=lum(med('under')) - lum(ck),
        lidShade=lum(med('lid')) - lum(fh),
        beardShadow=.5 * lum(med('chin')) + .5 * lum(med('upperlip')) - lum(ck),
        lipDepth=lum(med('lips')) - lum(face),
        lipRed=red(med('lips')) - red(face),
        neck=lum(med('neck')) - lum(face),
    )


def spread(x, known):
    """Carries values into the holes, smoother the further in (push-pull), so a hole has no edge."""
    w = known.astype(np.float32)
    acc, tot = x * w[..., None], w
    out, lead = acc.copy(), w.copy()
    for s in (2, 4, 8, 16, 32, 64):
        g = cv2.GaussianBlur(tot, (0, 0), s); f = cv2.GaussianBlur(acc, (0, 0), s) / np.maximum(g, 1e-5)[..., None]
        a = np.clip(g * 4, 0, 1) * (1 - lead)
        out += f * a[..., None]; lead += a
    far = acc.sum((0, 1)) / max(tot.sum(), 1)
    return out + far * (1 - np.clip(lead, 0, 1))[..., None]


def without_tail(v, P, px, reach=(.0088, .0040)):
    """Lashes and the end of the fold left a dark tail beyond the outer corner of the eye. Both are drawn as they are, so the skin gets the colour round it."""
    d = np.hypot((np.abs(P[..., 0]) - .0496) / reach[0], (P[..., 1] - .3015) / reach[1]) + 9 * (P[..., 2] < .02)
    far = spread(v, px & (d > 1.15)); w = .8 * np.clip((1.3 - d) / .8, 0, 1)[..., None]
    return v + (far - v) * (w * w * (3 - 2 * w))


def without_edges(v, Z, P, px):
    """Where the beards of bearded people are left out others are averaged, and the tone jumped there: a line across every
    cheek. Another ran above the eyes, where the skin under the brows is filled in, and shows when the lids are shut."""
    beard = cv2.dilate(Z['beard'].astype(np.uint8), np.ones((7, 7))); hole = (~px).astype(np.uint8); one = np.ones((3, 3))
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]; rim = lambda q: cv2.dilate(q, one) != cv2.erode(q, one)
    edge = rim(beard) & (x > .028) | rim(hole) & (y > .3085) & (y < .345) & (x < .072) & (z > .02)
    w = np.exp(-(cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5) / 6.) ** 2)
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.5)[..., None]
    return v * (1 - w) + w * cv2.GaussianBlur(v.astype(np.float32), (0, 0), 4.)


def main():
    OUT.mkdir(exist_ok=True)
    Z, P, cover = zones()
    data = load(shaded=False)
    rows, mask, ids, beards = [], [], [], []
    for pid, d in data.items():
        ok, ref, bearded = bare(d, Z)
        if not np.isfinite(ref) or ok[Z['cheek']].mean() < .6:
            print('skip', pid); continue
        rows.append(np.log(np.clip(d['low'], 2e-3, 1.5))); mask.append(ok); ids.append(pid); beards.append(bearded)
    ids = np.array(ids); train = np.array([i not in HELD_OUT for i in ids])
    print(len(ids), 'people,', int(np.sum(beards)), 'with a beard')
    px = Z['skin'] | cv2.dilate(Z['skin'].astype(np.uint8), np.ones((3, 3))).astype(bool) & cover
    px &= px[:, ::-1]
    both = lambda v: np.concatenate([v[train][:, px], v[train][:, :, ::-1][:, px]])      # mirrored too: the space is symmetric
    seen = np.stack(mask)[train].sum(0); seen = seen + seen[:, ::-1]
    px &= seen >= max(6, .06 * train.sum())                       # elsewhere the skin around is carried in
    Z = {k: v & px for k, v in Z.items()}
    A, B = both(np.stack(rows)), both(np.stack(mask))
    # start: every person's own overall colour plus the mean map
    w = B[..., None].astype(np.float32)
    own = (A * w).sum(1) / w.sum(1)
    dev = A - own[:, None]
    mean = (dev * w).sum(0) / np.maximum(w.sum(0), 1)
    F = np.where(w > 0, A, own[:, None] + mean[None])
    k = min(40, len(A) - 2)
    for it in range(14):
        mu = F.mean(0)
        D = (F - mu).reshape(len(F), -1)
        val, vec = np.linalg.eigh(D @ D.T)
        o = np.argsort(-val)[:k]; val, vec = val[o], vec[:, o]
        shrink = np.maximum(val - val[-1] * .9, 0) / np.maximum(val, 1e-9)
        R = ((vec * shrink) @ (vec.T @ D)).reshape(F.shape) + mu
        step = np.abs(R - F)[~B].mean() if (~B).any() else 0
        F = np.where(w > 0, A, R)
    # What the model misses at the edge of a hole fades out into it
    for i in range(len(F)):
        F[i] = np.where(w[i] > 0, A[i], R[i] + spread(unmask(A[i] - R[i], px), unmask(B[i], px) > 0)[px])
    mu = F.mean(0); D = (F - mu).reshape(len(F), -1)
    val, vec = np.linalg.eigh(D @ D.T); o = np.argsort(-val)[:k]; val, vec = val[o], vec[:, o]
    print('fill settled at', round(float(step), 4))
    n = len(F)
    print('variance held by 8/16/32:', [round(float(val[:j].sum() / np.trace(D @ D.T)), 3) for j in (8, 16, 32) if j <= k])

    img = lambda v, fill=0: np.where(px[..., None], 0, fill).astype(np.float32) + unmask(v, px)
    att = [measure(img(f), Z) for f in F]
    keys = list(att[0])
    T = np.array([[a[q] for q in keys] for a in att]); tm, ts = T.mean(0), T.std(0)
    N = ((T - tm) / ts).astype(np.float32); D = F - mu
    # A map per control, all found together: what the skin does when one moves and the others hold still
    C = np.tensordot(np.linalg.solve(N.T @ N + .01 * n * np.eye(len(keys)), N.T).astype(np.float32), D, 1)
    for i, q in enumerate(keys):
        up, dn = measure(img(mu + 1.5 * C[i]), Z), measure(img(mu - 1.5 * C[i]), Z)
        moved = np.array([up[c] - dn[c] for c in keys]) / ts / 3
        print(f'{q:12s} moves itself {moved[i]:.2f} and others at most {np.abs(np.delete(moved, i)).max():.2f} ({keys[int(np.argmax(np.abs(np.delete(moved, i))))]})')
    # What is left is how two people with the same settings differ
    E = (D - np.tensordot(N, C, 1)).reshape(n, -1)
    val, vec = np.linalg.eigh(E @ E.T); o = np.argsort(-val)[:K]; vec = (vec[:, o] * np.sqrt(n)).astype(np.float32)
    basis = np.tensordot(vec.T, E.reshape(D.shape), 1) / n
    maps = np.concatenate([C, basis])
    # What the maps cannot hold, person by person, for learn_fine.py: the uneven tone of real skin
    m = int(train.sum())
    left = E[:m].reshape(m, -1, 3) - np.tensordot(vec[:m], basis, 1)
    np.savez(ava.CACHE / 'uneven.npz', ids=ids[train], left=np.stack([unmask(v, px) for v in left]).astype(np.float16),
             known=np.stack([unmask(v.astype(np.float32), px) > .5 for v in B[:m]]))
    # Few show bare skin on the scalp: what varies there is chance. And where a beard begins there is no line.
    few = cv2.GaussianBlur(np.where(px, seen, 0).astype(np.float32) / (2 * train.sum()), (0, 0), 5) / np.maximum(cv2.GaussianBlur(px.astype(np.float32), (0, 0), 5), .01)
    trust = np.clip((few - .12) / .35, 0, 1)[..., None]
    b = Z['beard'].astype(np.float32); ker = lambda s: np.ones((s, s), np.uint8)
    edge = cv2.dilate(b, ker(25)) - cv2.erode(b, ker(25))
    edge *= 1 - cv2.dilate((Z['lips'] | Z['nose']).astype(np.float32), ker(21))
    edge = cv2.GaussianBlur(edge, (0, 0), 5)[..., None]
    soft = lambda v: cv2.GaussianBlur(v, (0, 0), 9) / np.maximum(cv2.GaussianBlur(px.astype(np.float32), (0, 0), 9), .01)[..., None]
    def calm(m):
        v = unmask(m, px); v = v * (1 - edge) + soft(v) * edge
        return (v * trust + cv2.GaussianBlur(v, (0, 0), 40) * (1 - trust))[px]
    maps = np.stack([calm(m) for m in maps]).astype(np.float32)
    np.savez(ava.CACHE / 'skin_model.npz', mean=np.float32(mu), maps=np.float32(maps), px=px, controls=keys, tm=tm, ts=ts, attributes=T, ids=ids[train])
    shine = shine_map([data[i] for i in ids[train]], px); np.save(ava.CACHE / 'shine.npy', shine)
    export(mu, maps, px, keys, T, shine, Z, zones()[1])

    show = lambda v: (bake.srgb(np.exp(img(v, -9)))[70:440, 60:452] * 255).astype(np.uint8)
    sheet = np.concatenate([np.concatenate([show(mu + s * c)[90:300:2, 80:312:2] for s in (-2.5, -1.2, 0, 1.2, 2.5)], 1) for c in C])
    Image.fromarray(sheet).save(OUT / 'controls.png')
    rng = np.random.default_rng(4)
    Image.fromarray(np.concatenate([np.concatenate([show(mu + np.tensordot(rng.normal(size=len(maps)).astype(np.float32) * .8, maps, 1))[::2, ::2] for _ in range(6)], 1) for _ in range(3)])).save(OUT / 'random.png')


def shine_map(people, px):
    """How oily each part of a face is: the usual gain in brightness towards the light, .5 on average."""
    v = np.stack([p['shine'] for p in people]); v = v if v.ndim == 3 else v @ LUM
    v = np.median(v / np.median(v[:, px], 1)[:, None, None], 0).astype(np.float32); v = (v + v[:, ::-1]) / 2
    v = spread(np.repeat(np.clip(v, 0, 4)[..., None], 3, 2), px)[..., 0]
    print('shine 5/50/95 %:', np.percentile(v[px], (5, 50, 95)).round(2))
    return cv2.GaussianBlur(np.clip(.5 + .3 * np.log(np.maximum(v, .05)), 0, 1), (0, 0), 2)


def lip_red(v, Z):
    """The mean with its red back. No two lips end in quite the same place, so the mean has less red in them (.32) than
    each person has (.41); without it thin lips fade into the skin and look sucked in."""
    red = v[..., 0] - v[..., 1]
    more = np.clip(red - np.median(red[Z['chin']]), 0, None) * (.41 / .32 - 1)
    more *= cv2.GaussianBlur(cv2.dilate(Z['lips'].astype(np.float32), np.ones((9, 9))), (0, 0), 3)
    return v + more[..., None] * np.float32([.5, -.5, -.2])


def export(mu, maps, px, keys, T, shine, Z, P):
    """The browser's copy: the mean as a picture and one sheet with a map per control and per variation."""
    import back
    dst = ava.ROOT / 'public' / 'assets' / 'skin'; dst.mkdir(parents=True, exist_ok=True)
    cols = 6; rows = -(-len(maps) // cols)
    def save(x, n, q):      # quality 100 is without loss
        Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)).save(dst / n, quality=q, method=6, lossless=q == 100)
    # Every map carries on over the back of the head and settles at what it does to the forehead, so the whole head
    # takes the tone of the face whatever the settings. The cheeks are redder than a scalp
    face = lambda v: np.median(v[Z['cheek']], 0) * .2 + np.median(v[Z['forehead']], 0) * .8
    whole = lambda v, rest: back.gutter(back.carry(v, rest))
    v = without_tail(without_edges(spread(lip_red(unmask(mu, px), Z), px), Z, P, px), P, px)
    # Where the photos are lighter or darker than the rig drawn from the same camera. twins.py measures it on this very
    # map, so the first build is without
    fix = ava.CACHE / 'photo_fix.npy'
    if fix.exists(): v += np.load(fix)
    # Without loss, or the two sides of the seam come out up to 3.5 % apart; it costs 30 kB
    save(bake.srgb(np.exp(whole(v, lambda V: face(v) + back.smooth(.24, .32, V[:, 1:2]) * np.array(SCALP)))), 'mean.webp', 100)
    sheet = np.zeros((rows * S, cols * S, 3), np.float32) + .5; scales = []
    every = np.concatenate([without_edges(spread(unmask(b, px), px), Z, P, px) for b in maps], -1); every = whole(every, face(every))
    for i, b in enumerate(np.split(every, len(maps), -1)):
        s = float(np.percentile(np.abs(b[px]), 99.9)); scales.append(round(s, 5))
        r, c = divmod(i, cols); sheet[r * S:(r + 1) * S, c * S:(c + 1) * S] = .5 + .5 * np.clip(b / s, -1, 1)
    save(sheet, 'maps.webp', 90)
    # Oily parts, and how open to the light. Outside the edge of the map both go on, or the seam is a dark line
    lit = back.gutter(np.load(ava.CACHE / 'shade.npz')['open'])
    save(np.stack([whole(shine[..., None], face(shine[..., None]))[..., 0], lit, lit * 0], -1), 'shine.webp', 90)
    stats = {k: dict(mean=round(float(T[:, i].mean()), 4), sd=round(float(T[:, i].std()), 4)) for i, k in enumerate(keys)}
    (dst / 'skin.json').write_text(json.dumps(dict(cols=cols, rows=rows, scales=scales, controls=stats, variations=len(maps) - len(keys),
                                                      # how the properties go together in people
                                                      together=np.corrcoef(T.T).round(3).tolist())))


def unmask(v, px):
    out = np.zeros(px.shape + v.shape[1:], np.float32)
    out[px] = v
    return out


if __name__ == '__main__':
    if '--export' in sys.argv:
        z = np.load(ava.CACHE / 'skin_model.npz'); px = z['px']
        export(z['mean'], z['maps'], px, [str(k) for k in z['controls']], z['attributes'], np.load(ava.CACHE / 'shine.npy'), {k: v & px for k, v in zones()[0].items()}, zones()[1])
    else:
        main()
