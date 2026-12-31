"""The skin that hardly anybody shows: the scalp, behind the ears, the nape and the upper back.

The scans hold hair, collars and straps there, and learned as skin they made the back of every head look dirty.
Trusted skin (the face, the ears, the front of the neck) therefore carries on over the rest of the head:

  carry   colours: every map runs on from the trusted skin and settles at the tone of the face
  sew     fine layers: small patches of trusted skin, laid on the surface itself and not in the map
  gutter  what lies outside the edge of the map: the skin on the other side of the seam

All three work on the head in three dimensions, so nothing shows where the map is cut open, down the middle of the back.
"""
import functools

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

import ava
import bake

REACH = .045           # metres over which a colour carried on turns into that of the face
BARE = .55, .80        # share of the people who show bare skin at a point: hair below, trusted above
OPEN = .78, .88        # the same on the shoulders and the chest, where straps and collars leave stripes
BEARDED = .62          # that share where beards grow is this much of what it would be: the shaven are skin too
GRAIN = .00018         # metres
STEP = .37 / 1000       # metres between the points a sewn patch is read at, in a map of 1024 texels
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s).reshape(x.shape)


@functools.cache
def head(size):
    """Position and normal of every texel, whether the map covers it, and its triangle."""
    m = np.load(ava.ROOT / 'raw_models' / 'gnm_openxr_head.npz')
    names = list(m['vertex_group_names'])
    skin = m['vertex_groups'][names.index('skin')] > .5
    keep = skin[m['triangles']].all(1)
    tri = m['triangles'][keep]
    V = m['template_vertex_positions'].astype(np.float64)
    tid, bary = bake.raster_uv(tri, m['triangle_uvs'][keep].astype(np.float64), size)
    ok = tid >= 0
    P, N = np.zeros((size, size, 3), np.float32), np.zeros((size, size, 3), np.float32)
    n = bake.normals(V, m['triangles'])
    P[ok] = np.einsum('nk,nkj->nj', bary[ok], V[tri[tid[ok]]]); N[ok] = np.einsum('nk,nkj->nj', bary[ok], n[tri[tid[ok]]])
    ears = m['vertex_groups'][names.index('ears')].astype(np.float32)
    outer = m['vertex_groups'][names.index('skin_exterior')].astype(np.float32)
    on = lambda g: np.where(ok, np.einsum('...k,...k->...', bary, g[tri[tid]]), 0)
    return dict(P=P, N=N, ok=ok, tid=tid, bary=bary, tri=tri, V=V, ears=on(ears), outer=on(outer))


@functools.cache
def trust():
    """How much the scans say about the skin at each texel (512 x 512, 0 to 1), counted over everybody."""
    import learn_skin as L
    Z, P, ok = L.zones()
    few = np.load(ava.CACHE / 'uneven.npz')['known'].mean(0).astype(np.float32)
    few = (few + few[:, ::-1]) / 2
    beard = cv2.dilate(Z['beard'].astype(np.uint8), np.ones((7, 7))) > 0          # as learn_skin.bare leaves it out
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    few = np.where(beard, few / BEARDED, few); low = smooth(.180, .160, y)
    t = smooth(*BARE, few) * (1 - low) + smooth(*OPEN, few) * low
    h = head(few.shape[0])
    t = np.maximum(t, smooth(.08, .22, few) * (y > .2) * (h['ears'] > .5))                   # ears are seen or hidden, never collars
    # Brows, eyes, nostrils and lips are holes in the count, and well known. Slowly less towards the temples, or the
    # forehead ends in a straight edge there
    t = np.maximum(t, ((z > .055) & (y > .2)) * smooth(.352, .338, y) * smooth(.070, .044, x))
    # Softened on the outside only. In the map the mouth lies close to the crown, on one side: the other side knows
    skin = (ok & (h['outer'] > .5)).astype(np.float32)
    t = np.where(skin > 0, blur((t * skin).astype(np.float32), 5) / np.maximum(blur(skin, 5), 1e-3), ok)
    return np.where(ok & ok[:, ::-1], np.minimum(t, t[:, ::-1]), t)


def carry(x, rest):
    """x (512, 512, channels) with the skin nobody shows carried on from the trusted skin; far from it, it is
    `rest`: a colour, or one for every vertex, from their positions."""
    h, T = head(512), trust()
    tri, V, ok = h['tri'], h['V'], h['ok']
    # Colours at the vertices, from trusted texels only
    n = len(V); hold = T > .97
    near = blur(x * hold[..., None].astype(np.float32), 3) / np.maximum(blur(hold.astype(np.float32), 3), 1e-3)[..., None]
    num, den = np.zeros((n, x.shape[-1])), np.zeros(n)
    at, b = tri[h['tid'][ok & hold]], h['bary'][ok & hold]
    for k in range(3):
        np.add.at(num, at[:, k], near[ok & hold] * b[:, k, None]); np.add.at(den, at[:, k], b[:, k])
    fixed = den > .2
    # Smooth over the surface: the Laplacian of the mesh, with a pull towards `rest`
    L = sp.csr_matrix((n, n)); area = np.zeros(n)
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        e, f = V[tri[:, i]] - V[tri[:, k]], V[tri[:, j]] - V[tri[:, k]]
        twice = np.maximum(np.linalg.norm(np.cross(e, f), axis=1), 1e-12); cot = np.clip((e * f).sum(1) / twice, .02, 20) / 2
        L = L + sp.csr_matrix((cot, (tri[:, i], tri[:, j])), (n, n)); np.add.at(area, tri[:, k], twice / 6)
    L = L + L.T; L = sp.diags(np.asarray(L.sum(1)).ravel()) - L
    used = area > 0; free = np.flatnonzero(used & ~fixed); hold_v = np.flatnonzero(fixed)
    M = sp.diags(area / REACH ** 2)
    v = np.zeros((n, x.shape[-1])); v[hold_v] = num[hold_v] / den[hold_v, None]
    A = (L + M).tocsr()
    rest = np.broadcast_to(rest(V) if callable(rest) else np.asarray(rest, float), v.shape)
    v[free] = splu(A[free][:, free].tocsc()).solve(M.diagonal()[free, None] * rest[free] - A[free][:, hold_v] @ v[hold_v])
    on = np.zeros(x.shape, np.float32); on[ok] = np.einsum('nk,nkj->nj', h['bary'][ok], v[tri[h['tid'][ok]]])
    return np.where(ok[..., None], x * T[..., None] + on * (1 - T[..., None]), x)


@functools.cache
def across(size, reach):
    """Texels outside the edge of the map, and where the skin that belongs there lies: as far inside the edge as they are
    outside, on the other side of the seam. The two sides of the seam are each other's mirror image in the map. The
    inside of the mouth, which lies close to the crown there, does not count."""
    m = np.load(ava.ROOT / 'raw_models' / 'gnm_openxr_head.npz')
    skin = m['vertex_groups'][list(m['vertex_group_names']).index('skin_exterior')] > .5
    on = skin[m['triangles']].all(1); uv = m['triangle_uvs'][on].astype(np.float64); V = m['template_vertex_positions'][m['triangles'][on]]
    # The seam: sides of triangles that no other triangle shares, in the middle of the head but not in the face or the mouth
    a, b = np.concatenate([uv[:, k] for k in range(3)]), np.concatenate([uv[:, (k + 1) % 3] for k in range(3)])
    mid = (np.abs(V[..., 0]) < 1e-4) & ((V[..., 2] < .03) | (V[..., 1] > .35)); mid = np.concatenate([mid[:, k] & mid[:, (k + 1) % 3] for k in range(3)])
    key = np.sort(np.round(np.stack([a, b], 1) * 1e5).astype(np.int64) @ np.array([1 << 20, 1]), 1)
    _, first, times = np.unique(key, axis=0, return_index=True, return_counts=True)
    lone = first[times == 1]; lone = lone[mid[lone]]; a, b = a[lone], b[lone]
    t = np.linspace(0, 1, 200)[:, None, None]
    edge = (a + (b - a) * t).reshape(-1, 2) * size
    rr, cc = np.nonzero(~head(size)['ok'])
    here = np.stack([cc + .5, size - rr - .5], 1)
    d, i = cKDTree(edge).query(here, workers=8, distance_upper_bound=reach * size)
    near = np.isfinite(d)
    there = 2 * edge[i[near]] - here[near]; there[:, 0] = size - there[:, 0]
    return rr[near], cc[near], np.stack([size - there[:, 1] - .5, there[:, 0] - .5])


def gutter(x, reach=1 / 32):
    """Fills the map outside its edge with what follows on the head, so that nothing else mixes in at the seam, neither
    between two texels nor in the smaller copies of the map."""
    size = x.shape[0]; h = head(size); ok = h['ok'] & (h['outer'] > .5)
    far, near = distance_transform_edt(~ok, return_indices=True)
    out = np.atleast_3d(np.where(h['ok'].reshape(ok.shape + (1,) * (x.ndim - 2)), x, x[tuple(near)])).astype(np.float32)
    r, c, there = across(size, reach)
    good = far[tuple(np.clip(there.round().astype(int), 0, size - 1))] < 1.5      # not where the way across misses the map
    r, c, there = r[good], c[good], there[:, good]
    # A texel right on the edge is made of the skin on both sides, and so is its twin across: over again until they agree
    edge = far[r, c] < 1.5; some = np.flatnonzero(edge)
    for k in range(out.shape[2]):
        for _ in range(80):
            out[r[some], c[some], k] = (out[r[some], c[some], k] + map_coordinates(out[..., k], there[:, some], order=1, mode='nearest')) / 2
        out[r, c, k] = np.where(edge, out[r, c, k], map_coordinates(out[..., k], there, order=1, mode='nearest'))
    return out.reshape(x.shape)


def frames(N, turn):
    """Two directions along the surface for every normal, turned by an angle."""
    a = np.cross(N, [0., 1, 0]); a = np.where(np.linalg.norm(a, axis=1, keepdims=True) < .2, np.cross(N, [1., 0, 0]), a)
    a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(N, a)
    c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
    return a * c + b * s, b * c - a * s


def spaced(P, gap, rng):
    """Points of P at least `gap` apart."""
    order = rng.permutation(len(P)); tree = cKDTree(P); left = np.ones(len(P), bool); out = []
    for i in order:
        if left[i]:
            out.append(i); left[tree.query_ball_point(P[i], gap)] = False
    return np.array(out)


def pieces(layers, radius, rng, many, step, grain):
    """Round pieces of clean skin (`radius` in metres) from the forehead, the cheeks and the front of the neck, read `step`
    metres apart on the surface: [(of the neck, piece, how much of it is there), ...]"""
    import learn_skin as L
    size = len(next(iter(layers.values()))[0]); h = head(size)
    T = cv2.resize(trust(), (size, size), interpolation=cv2.INTER_LINEAR)
    P, N = h['P'].reshape(-1, 3), h['N'].reshape(-1, 3)
    names = list(layers); stack = [np.atleast_3d(layers[n][0]) for n in names]
    keep = np.concatenate([[layers[n][1]] * s.shape[2] for n, s in zip(names, stack)]); stack = np.concatenate(stack, 2).astype(np.float32)
    Z, _, _ = L.zones(); big = lambda m: cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    y, z = h['P'][..., 1], h['P'][..., 2]
    face, neck = big(Z['cheek']) | big(Z['forehead']), big(Z['neck']) & (y < .165) & (y > .10) & (np.abs(h['P'][..., 0]) < .045)
    clean = (T > .97) & h['ok'] & ~(blur(big(Z['beard'] | Z['brow'] | Z['lips'] | Z['eyes']).astype(np.float32), 6 * size / 2048) > .02)
    known = np.flatnonzero((clean & (z > .02)).ravel()); tree = cKDTree(P[known])
    m = int(radius / step); gy, gx = np.mgrid[-m:m + 1, -m:m + 1] * step; disc = np.hypot(gx, gy) / radius
    source = []
    def soft(v, s):
        w = blur(v, s); return .75 * w * v[disc < 1].std(0) / np.maximum(w[disc < 1].std(0), 1e-9)
    for where, n in zip((face, neck), many):
        ids = np.flatnonzero((where & clean).ravel())
        for i in rng.permutation(ids[spaced(P[ids][::3], .005, rng) * 3])[:n]:
            (a,), (b,) = frames(N[i][None], np.zeros(1))
            q = P[i] + gx[..., None] * a + gy[..., None] * b
            # Onto the surface, and into the map between the texels nearest there
            d, k = tree.query(q.reshape(-1, 3), 4, workers=8)
            flat = lambda v: np.stack([(v - P[i]) @ a, (v - P[i]) @ b], -1)
            to, near = flat(q.reshape(-1, 3)), flat(P[known[k]])
            ry, rx = np.divmod(known[k], size)
            w = 1 / (np.linalg.norm(near - to[:, None], axis=-1) + 2e-5) ** 2; w /= w.sum(1, keepdims=True)
            off = np.linalg.norm(near - to[:, None], axis=-1).min(1).reshape(gx.shape)
            v = np.stack([(stack[ry, rx, c] * w).sum(1).reshape(gx.shape) for c in range(stack.shape[2])], -1)
            # The map is skewed at the back: finer grain than this it draws as strokes, that turn at the seam
            v = np.where(keep, soft(v, grain / step), v - v[disc < .7].mean(0))      # and the rest is uneven, not darker
            on = off < max(3.3 * step, .00045)
            if on[disc < 1].mean() > .6:
                source.append((where is neck, v, np.clip(blur(on.astype(np.float32), .0014 / step) * 2 - 1, 0, 1)))
    return source, disc


def sew(layers, radius=.017, seed=5):
    """layers: maps (square, or with channels) of one kind of skin each, as {name: (map, energy)}. Where the scans
    are not trusted they get patches (`radius` in metres) of the forehead, the cheeks and the front of the neck. `energy` keeps the contrast
    of grain that does not match where patches meet; without it they are averaged."""
    size = len(next(iter(layers.values()))[0]); step = STEP * 1024 / size; h = head(size); rng = np.random.default_rng(seed)
    T = cv2.resize(trust(), (size, size), interpolation=cv2.INTER_LINEAR)
    todo = np.flatnonzero((h['ok'] & (T < .995) & (h['outer'] > .5)).ravel())
    P, N = h['P'].reshape(-1, 3), h['N'].reshape(-1, 3)
    names = list(layers); stack = [np.atleast_3d(layers[n][0]) for n in names]; width = [s.shape[2] for s in stack]
    stack = np.concatenate(stack, 2).astype(np.float32); keep = np.concatenate([[layers[n][1]] * w for n, w in zip(names, width)])
    source, disc = pieces(layers, radius, rng, (26, 26), step, GRAIN); m = len(disc) // 2
    acc = np.zeros((len(todo), stack.shape[2]), np.float32); tot, sq = np.zeros(len(todo), np.float32), np.zeros(len(todo), np.float32)
    Q, M = P[todo], N[todo]; reach = cKDTree(Q)
    mid = spaced(Q[::3], .6 * radius, rng) * 3
    A, B = frames(M[mid], rng.uniform(0, 2 * np.pi, len(mid)))
    for j, i in enumerate(mid):
        t = np.array(reach.query_ball_point(Q[i], radius), int); t = t[M[t] @ M[i] > .35]
        rel = Q[t] - Q[i]; u, v = rel @ A[j], rel @ B[j]
        pick = [s for s in source if s[0] == (rng.random() > smooth(.17, .24, Q[i, 1]))]; _, tex, hold = pick[rng.integers(len(pick))]
        flip = rng.choice([-1, 1]); at = np.stack([v / step + m, flip * u / step + m])
        ragged = cv2.resize(rng.normal(size=(7, 7)).astype(np.float32), disc.shape[::-1], interpolation=cv2.INTER_CUBIC)
        win = np.clip(1 - disc, 0, 1) * np.exp(.5 * ragged) * hold
        w = map_coordinates(win, at, order=1).astype(np.float32) ** 4
        for c in range(acc.shape[1]):
            acc[t, c] += w * map_coordinates(tex[..., c], at, order=3 if keep[c] else 1).astype(np.float32)
        tot[t] += w; sq[t] += w * w
    print(sum(not s[0] for s in source), 'pieces of the face and', sum(s[0] for s in source), 'of the neck in', len(mid), 'patches over', len(todo), 'texels;', int((tot < 1e-9).sum()), 'without any')
    sewn = np.where(keep, acc / np.maximum(np.sqrt(sq), 1e-9)[:, None], acc / np.maximum(tot, 1e-9)[:, None])
    t = T.ravel()[todo][:, None]
    full = stack.reshape(-1, stack.shape[2]).copy()
    full[todo] = np.where(keep, full[todo] * np.sqrt(t) + sewn * np.sqrt(1 - t), full[todo] * t + sewn * (1 - t))
    full = full.reshape(stack.shape); at = np.cumsum([0] + width)
    return {n: full[..., a:b] if layers[n][0].ndim == 3 else full[..., a] for n, a, b in zip(names, at, at[1:])}


def streaks(v):
    """How far grain is from looking the same in all directions and all over: pores do, smeared photos and hairs do not."""
    v = v - blur(v, 4); gy, gx = np.gradient(v); s = v.shape[0] / 12
    a, b, c = (blur(q, s) for q in (gx * gx, gx * gy, gy * gy)); e = a + c + 1e-12
    y, x = np.mgrid[:v.shape[0], :v.shape[0]] - v.shape[0] / 2; r = np.hypot(x, y) < v.shape[0] * .4
    return np.percentile(np.sqrt((a - c) ** 2 + 4 * b * b)[r] / e[r], 80) + e[r].std() / e[r].mean() + .05 * np.percentile(np.abs(v[r]), 99.9) / v[r].std()


def tile(maps, across, size, radius=.008, seed=3):
    """A square of skin, `across` metres wide, that goes on into itself on all sides: {name: map} -> (size, size, layers).
    From the pieces of the maps where the grain is the least drawn out, turned every way and all as strong."""
    rng = np.random.default_rng(seed); step = across / size; out = []
    source, disc = pieces({k: (v, True) for k, v in maps.items()}, radius, rng, (300, 0), step, .00005); m = len(disc) // 2
    dy, dx = np.mgrid[-m:m + 1, -m:m + 1]
    for c in range(len(maps)):
        best = sorted((s[1:] for s in source), key=lambda s: streaks(s[0][..., c]))[:30]
        print(list(maps)[c], 'drawn out: used up to', round(float(streaks(best[-1][0][..., c])), 2), 'of', round(float(max(streaks(s[1][..., c]) for s in source)), 2))
        usual = np.median([v[..., c][disc < 1].std() for _, v, _ in source]) / .75      # as strong as in the face (`pieces` calms it)
        acc, sq = np.zeros((2, size, size), np.float32)
        n = int(np.ceil(across / (.55 * radius)))
        for gy, gx in np.ndindex(n, n):
            v, hold = best[rng.integers(len(best))]; v = v[..., c] * usual / v[..., c][disc < 1].std()
            ragged = cv2.resize(rng.normal(size=(7, 7)).astype(np.float32), disc.shape, interpolation=cv2.INTER_CUBIC)
            win = np.clip(1 - disc, 0, 1) * np.exp(.5 * ragged) * hold
            turn, flip = rng.uniform(0, 2 * np.pi), rng.choice([-1, 1]); cs, sn = np.cos(turn), np.sin(turn)
            at = np.stack([sn * dx + cs * dy + m, flip * (cs * dx - sn * dy) + m])
            w = map_coordinates(win, at, order=1).astype(np.float32) ** 4
            r, k = (((np.array([gy, gx]) + rng.uniform(-.3, .3, 2)) * size / n)).astype(int)
            to = np.ix_((r + dy[:, 0]) % size, (k + dx[0]) % size)
            acc[to] += w * map_coordinates(v, at, order=3); sq[to] += w * w
        out.append(alike(acc / np.sqrt(np.maximum(sq, 1e-12)), rng))
    return np.stack(out, -1)


def alike(x, rng, rounds=12):
    """Noise made into grain like x (Heeger & Bergen 1995): at every scale the same spread of dark and light, but no
    direction and nothing of the skin it came from."""
    f = np.hypot(np.fft.fftfreq(len(x))[:, None], np.fft.fftfreq(len(x))[None])
    edges = [0, .008, .016, .032, .064, .128, 1]
    bands = [(f >= a) & (f < b) for a, b in zip(edges, edges[1:])]
    def match(v, like):
        out = np.empty(v.size, np.float32); out[np.argsort(v, axis=None)] = np.sort(like, axis=None); return out.reshape(v.shape)
    F = np.fft.fft2(x); want = [np.fft.ifft2(F * b).real for b in bands]
    y = rng.normal(size=x.shape)
    for _ in range(rounds):
        y = match(y, x); G = np.fft.fft2(y)
        y = sum(match(np.fft.ifft2(G * b).real, w) for b, w in zip(bands, want))
    return y.astype(np.float32)


def lines(across, size, seed=4):
    """The net of fine lines that skin is parted into, finer than any scan shows: furrows between cells about half a
    millimetre wide, here deeper, there gone. Goes on into itself like `tile`."""
    rng = np.random.default_rng(seed); out = np.zeros((size, size), np.float32)
    y, x = (np.mgrid[:size, :size] + .5) * across / size
    waves = lambda n, lo: sum(rng.normal() * np.cos(2 * np.pi * (rng.integers(-lo, lo + 1) * x + rng.integers(-lo, lo + 1) * y) / across + rng.uniform(0, 7)) for _ in range(n)) / np.sqrt(n / 2)
    for cell, part in ((.00062, .65), (.00036, .35)):
        n = int(across / cell); g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing='ij'), -1).reshape(-1, 2)
        wrap = lambda v: np.where((v := v % across) < across, v, 0.)      # (the remainder of a tiny negative number is `across` itself)
        pts = wrap((g + rng.uniform(-.1, 1.1, g.shape)) * across / n)
        q = np.stack([y + .22 * cell * waves(24, 50), x + .22 * cell * waves(24, 50)], -1)
        d, _ = cKDTree(pts, boxsize=across).query(wrap(q.reshape(-1, 2)), 2, workers=8)
        furrow = 1 - smooth(0, .30, (d[:, 1] - d[:, 0]).reshape(size, size) / cell)
        out -= part * furrow * (.45 + .55 * smooth(-1.5, 1.5, waves(24, 9)))
    return out - out.mean()
