"""Ears that are whole. GNM's template has a clean ear, but the registrations of the scans lay its 500 points on photos
where hair and shade hide most of an ear, and set them a few millimetres wrong, the same way in everybody: a fold along the
top of the rim, the back of the ear showing in front of it, a torn lower edge of the lobe. The average head carried all
of it, and the modes more. So the scans decide only how large an ear is, where it sits and how it is turned, and the form
comes from an ear that is well made: GNM's own, laid on that of ICT-FaceKit's neutral head (MIT), which has a real bowl,
tragus and lobe, with the ridges and hollows drawn that both are too coarse or too smooth to have.
"""
import hashlib

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline, RBFInterpolator
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

import ava

ICT = 'https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/da5f95a607f5e6b37755b38d3385d7f2853732e5/FaceXModel/generic_neutral_mesh.obj'
ICT_SHA256 = 'eedbc2576d8e5ea57f55255b8f98263213a1efb5431d8bfceed1d7aef10271f9'
ICT_HEAD = 11248          # its first vertices are face, head and neck; teeth, eyes and lashes come after

WHOLE, UNTOUCHED = .006, .016     # metres along the skin from the ear: wholly the smooth field up to the first, none beyond the second
AROUND = .026             # so much of the head is counted in, or a fold comes up where the ear begins
SMOOTH = 1e-2             # how stiff that field is: at 1e-4 the folds stay, at 3e-3 a sharp flap does where the lobe meets the cheek
LOBE, EVEN = .011, 20     # metres round the lowest point of the lobe where the net is evened out, and how much: the lobe runs into the cheek
RIM = .15, .0025, .006    # radians and metres: points so near the outline keep their place, if they are so far from where the ear is fast
ZONE, THICK = .008, 15.   # metres beyond the ear to where its skin is that of the head; mm from which an ear is as good as solid
SHELTER = .05             # metres round the ear within which skin takes light from it
# Ridges (+) and hollows (-) of an ear seen straight from the side: the line they follow (mm backwards and up from the
# head's origin, on the template), height and half width in mm. Drawn after side photos of twenty scanned people, and no
# narrower than the net, whose points lie 2 to 3 mm apart
RELIEF = [
    ([(-13.5, 291.5), (-10, 288), (-8.6, 284), (-8.6, 279.5), (-8.2, 275), (-9, 270.5), (-10.9, 266), (-13, 262), (-16.5, 258)], -1.2, 2.5),     # between rim and inner ridge (scapha)
    ([(-12.6, 284), (-12.8, 279), (-12.9, 274), (-13.8, 269), (-16, 264.5), (-19.5, 261), (-24, 259.2)], 1.1, 2.3),                 # the inner ridge (antihelix) down to the antitragus
    ([(-12.6, 283), (-14, 287.5), (-17, 291)], .6, 2.5),                                                                            # its upper leg
    ([(-20, 290), (-17, 286.5)], -.9, 2.6),                                                                                          # the hollow between its two legs
    ([(-28, 260.3), (-25, 260)], .7, 2.5),                                                                                           # the antitragus
]
# The flap in front of the ear canal (tragus): on the net only a straight edge. Its middle as above, how far back and out
# it goes in mm, and its half width up and down
TRAGUS = (-32.3, 270.5), (2.0, .7), 3.2

step = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1))


def group(m, name):
    return m['vertex_groups'][[str(g) for g in m['vertex_group_names']].index(name)] > .5


def normals(V, F):
    n = np.zeros_like(V); c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


class Ears:
    def __init__(self, m):
        self.T = T = m['template_vertex_positions'].astype(float); self.mirror = m['mirror_indices']
        skin = group(m, 'skin'); tri = m['triangles'].astype(int); self.F = F = tri[skin[tri].all(1)]
        self.ear = group(m, 'ears') & skin
        self.edges = e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
        long = np.linalg.norm(T[e[:, 0]] - T[e[:, 1]], axis=1)
        way = lambda start: dijkstra(sp.coo_matrix((long, (e[:, 0], e[:, 1])), (len(T),) * 2).tocsr(), directed=False, indices=np.flatnonzero(start), min_only=True, limit=.05)
        far = way(self.ear); self.far = np.where(np.isfinite(far) & skin, far, 1.)      # metres along the skin from the ear
        self.free = way(skin & ~self.ear)                                               # and from the head, out on the ear

    def smooth(self, fields):
        """Lets each field move the ears only as one soft piece: a smooth function of where a point lies in space, not of
        which point it is, so front and back of the thin ear go together and cannot cross."""
        for side in (-1, 1):
            use = np.flatnonzero((self.far < AROUND) & (self.T[:, 0] * side > 0)); X = self.T[use] * 100
            S = RBFInterpolator(X, np.eye(len(use)), kernel='linear', smoothing=SMOOTH * len(use), degree=1)(X)
            share = 1 - step((self.far[use] - WHOLE) / (UNTOUCHED - WHOLE))
            for f in fields:
                f[use] += share[:, None] * (S @ f[use] - f[use])

        self.even_lobes(fields)

    def of(self, head):
        """The average head with well-made ears where its own were, as large as they were. On photos of ears the outline of the
        registered ones lies within a millimetre of the skin's, all the way round; only what is inside it is wrong."""
        T = self.T; way = head - T; self.smooth([way]); X = self.formed() + way
        near = np.flatnonzero(self.far < UNTOUCHED); X[near] = (X[near] + X[self.mirror[near]] * [-1, 1, 1]) / 2        # the template's two sides differ by half a millimetre
        left = np.flatnonzero(self.ear & (T[:, 0] > 0)); q = np.c_[-T[left, 2], T[left, 1]]; q = q - q.mean(0); turn = np.arctan2(q[:, 1], q[:, 0])
        r = np.hypot(*q.T); near = np.abs((turn[:, None] - turn + np.pi) % (2 * np.pi) - np.pi) < RIM[0]
        rim = left[(r > np.where(near, r, 0).max(1) - RIM[1]) & (self.free[left] > RIM[2])]           # the outermost points, seen from the side
        was = np.linalg.norm(X[rim] - head[rim], axis=1).mean()
        for side in (rim, self.mirror[rim]):
            use = np.flatnonzero(self.ear & (T[:, 0] * T[side[0], 0] > 0))
            f = RBFInterpolator(T[side] * 100, (head - X)[side], kernel='linear', smoothing=1, degree=1)
            X[use] += step(self.free[use] / RIM[2] / 2)[:, None] * f(T[use] * 100)
        print(f'ears: the rim lay {was * 1000:.1f} mm from the registered one, now {np.linalg.norm(X[rim] - head[rim], axis=1).mean() * 1000:.1f}')
        return X

    def skin(self, head):
        """What the studio needs to light the skin of an ear: where it is (1 on the ear, 0 from ZONE beyond it), how thick the
        ear is there in mm, straight through, and which way it lies open, the middle of all directions nothing stands in. Of
        the left ear; the right one is its mirror."""
        use = np.flatnonzero((self.far < ZONE) & (self.T[:, 0] > 0)); n = normals(head, self.F)[use]
        F = self.F[(self.far[self.F] < SHELTER).all(1) & (self.T[self.F][:, :, 0] > 0).all(1)]; A, E1, E2 = head[F[:, 0]], head[F[:, 1]] - head[F[:, 0]], head[F[:, 2]] - head[F[:, 0]]
        thick, way = np.full(len(use), THICK), np.zeros((len(use), 3))
        k = np.arange(200) + .5; z, turn = 1 - 2 * k / 200, k * np.pi * (1 + 5 ** .5); all_ways = np.c_[np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z]

        def meets(p, d):        # how far off the skin is along lines from p
            h = np.cross(d[:, None], E2); det = (E1 * h).sum(2); ok = np.abs(det) > 1e-14; det = np.where(ok, det, 1); s = p - A
            u = (s * h).sum(2) / det; q = np.cross(s, E1); v = d @ q.T / det; t = (E2 * q).sum(1) / det
            return np.where(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 4e-4), t, np.inf).min(1)
        for k, (p, d) in enumerate(zip(head[use], n)):
            if self.ear[use[k]]: thick[k] = min(THICK, meets(p, -d[None])[0] * 1000)        # the head is solid
            out = all_ways[all_ways @ d > .05]; way[k] = out[meets(p + d * 3e-4, out) > SHELTER].sum(0)
        A = self.net(use, lambda e: np.ones(len(e))) + sp.identity(len(use)); A = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for _ in range(3): thick, way = A @ thick, A @ way
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        ring = np.unique(self.edges[self.ear[self.edges].sum(1) == 1]); ring = ring[self.ear[ring] & (self.T[ring, 0] > 0)]
        on = self.ear[use]; print(f'ears: {np.percentile(thick[on], [10, 50, 90]).round(1)} mm thick')
        return {'points': use.tolist(), 'share': (1 - step(self.far[use] / ZONE)).round(3).tolist(), 'thick': thick.round(2).tolist(), 'open': way.round(2).ravel().tolist(),
                'fold': int(ring[head[ring, 1].argmax()])}            # the top of the fold where the ear grows out of the head: a temple rests there

    def even_lobes(self, fields):
        """Evens the net where the lobe runs into the cheek. Linear, so it holds for a head and for what is added to it."""
        T, left = self.T, np.flatnonzero(self.ear & (self.T[:, 0] > 0)); low = T[left[np.argmin(T[left, 1])]] + [0, .003, .001]
        for side in (-1, 1):
            d = np.where(self.far < 1, np.linalg.norm(T - low * [side, 1, 1], axis=1), 1); use = np.flatnonzero(d < 1.6 * LOBE)
            A = self.net(use, lambda e: np.ones(len(e))); L = sp.identity(len(use)) - sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
            k = step((LOBE - d[use]) / (.7 * LOBE)); held = 1 + 1e3 * (1 - k)
            solve = splu((sp.diags(held) + EVEN * L.T @ sp.diags(k) @ L).tocsc())
            for f in fields:
                f[use] = np.stack([solve.solve(held * f[use, q]) for q in range(3)], 1)

    def net(self, use, weigh):
        """The edges between the points `use` as a matrix."""
        at = np.full(len(self.T), -1); at[use] = np.arange(len(use)); e = at[self.edges]; e = e[(e >= 0).all(1)]; w = weigh(use[e])
        return sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(use),) * 2).tocsr()

    def formed(self):
        """The template with well-made ears: their form, not yet their size."""
        T, F = self.T, self.F
        V, G = reference(); near = (V[:, 0] > .055) & (np.abs(V[:, 1]) < .05) & (np.abs(V[:, 2]) < .045); G = G[near[G].all(1)]; n = normals(V, G)
        # Its surface as many points
        w = np.array([(12 - i - j, i, j) for i in range(13) for j in range(13 - i)]) / 12
        S, N = (np.einsum('wk,fkd->wfd', w, a[G]).reshape(-1, 3) for a in (V, n)); N /= np.linalg.norm(N, axis=1, keepdims=True); tree = cKDTree(S)

        def nearest(X, way, alike):
            """the nearest point of that surface that faces the same way"""
            d, i = tree.query(X, k=40); d = np.where((N[i] * way[:, None]).sum(2) > alike, d, 9); j = d.argmin(1)
            return S[i[np.arange(len(X)), j]], d.min(1)
        # As one piece first: turn, size and place
        left = np.flatnonzero(self.ear & (T[:, 0] > 0)); own = normals(T, F); c = T[left].mean(0)
        R, s, t = np.eye(3), 1., V[near & (V[:, 0] > .078)].mean(0) - c
        for k in range(60):
            Q, d = nearest(s * (T[left] - c) @ R.T + c + t, own[left] @ R.T, .3); g = d < max(.02 * .92 ** k, .004)
            a, b = T[left][g], Q[g]; U, D, W = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
            same = np.array([1, 1, np.sign(np.linalg.det(W.T @ U.T))])
            R = W.T @ np.diag(same) @ U.T; s = (D * same).sum() / ((a - a.mean(0)) ** 2).sum(); t = b.mean(0) - c - s * (a.mean(0) - c) @ R.T
        S, N = ((S - c - t) @ R) / s + c, N @ R; tree = cKDTree(S)
        # Then point by point, softer and softer, held where the head begins
        use = np.flatnonzero((self.far < .012) & (T[:, 0] > 0))
        A = self.net(use, lambda e: 1e-3 / np.maximum(np.linalg.norm(T[e[:, 0]] - T[e[:, 1]], axis=1), 3e-4)); L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
        held = step((self.far[use] - .0005) / .004); move = np.zeros((len(use), 3))
        for stiff in (30, 10, 5, 3, 2, 1.2, .8):
            for _ in range(6):
                X = T.copy(); X[use] += move; Q, d = nearest(X[use], normals(X, F)[use], .5)
                w = (d < .005) * (1 - held) * self.ear[use] * np.exp(-(d / .003) ** 2)
                solve = splu((sp.diags(w + 1e3 * held + 1e-4) + stiff * L.T @ L).tocsc())
                move = np.stack([solve.solve(w * (Q - T[use])[:, k]) for k in range(3)], 1)
        print(f'ears: {len(left)} points a side, laid on the reference within {(d * w).sum() / w.sum() * 1000:.2f} mm, moved {np.linalg.norm(move, axis=1)[self.ear[use]].mean() * 1000:.1f}')
        X = T.copy(); X[use] += move
        # And the ridges, straight out from the plane of the ear, on its front
        n = normals(X, F)[left]; out = np.linalg.svd(X[left] - X[left].mean(0), full_matrices=False)[2][2]; out = out * np.sign(out[0])
        q = np.c_[-X[left, 2], X[left, 1]] * 1000; high = np.zeros(len(left))
        for line, mm, half in RELIEF:
            p = np.array(line, float); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; v = np.linspace(0, u[-1], 100)
            p = CubicSpline(u, p)(v) if len(p) > 2 else p[0] + v[:, None] / u[-1] * (p[1] - p[0])
            d = np.linalg.norm(q[:, None] - p, axis=2); k = d.argmin(1) / 99
            high += mm * np.exp(-d.min(1) ** 2 / 2 / half ** 2) * (step(np.minimum(k, 1 - k) / .22) if len(line) > 2 else 1)
        X[left] += (high * step((n @ out - .1) / .4) / 1000)[:, None] * out
        at, way, half = TRAGUS; near = np.exp(-((q[:, 1] - at[1]) / half) ** 2 / 2) * np.exp(-((q[:, 0] - at[0]) / 2.2) ** 2 / 2) * step((X[left] @ out - np.median(X[left] @ out) + .004) / .004)
        X[left] += near[:, None] * np.array([way[1], 0, -way[0]]) / 1000
        X[self.mirror[use]] = X[use] * [-1, 1, 1]
        self.even_lobes([X])
        return X


def reference():
    """ICT-FaceKit's neutral head in metres: points and triangles of face, head and neck."""
    path = ava.cached(ICT, 'ict/neutral.obj'); data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == ICT_SHA256, f'{path} is not the file it should be'
    V, F = [], []
    for line in data.decode().splitlines():
        p = line.split()
        if p[:1] == ['v']:
            V.append([float(x) / 100 for x in p[1:4]])
        elif p[:1] == ['f']:
            i = [int(x.split('/')[0]) - 1 for x in p[1:]]; F += [(i[0], i[k], i[k + 1]) for k in range(1, len(i) - 1)]
    F = np.array(F)
    return np.array(V), F[(F < ICT_HEAD).all(1)]
