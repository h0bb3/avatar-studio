#!/usr/bin/env python3
"""
Build-time groomer for the scalp hair of Avatar Studio.

Grows every hairstyle from the GNM scalp itself instead of retargeting a sculpted
shell: strands start at roots inside a drawn hairline, follow a combing field over a
signed distance field of head + ears + neck + shoulders, fall with gravity once they
leave the skull, clump, wave and taper. Each strand becomes one narrow alpha card
(a lock of some twenty hairs from the procedural atlas in src/rig/hairSystem.js).

Baked per point: position, card side, volume normal, width, and the visibility of the
hair and head in six directions (soft self-shadow for any light, at no runtime cost).

Also writes how much of the scalp each style hides (`<style>.png`), which tints the skin
under it, and what lies inside the hairline (R of textures/hairline_mask.png).

Run with:
  .venv/bin/python scripts/build_hair_grooms.py [style ...]
"""

import json
import re
import struct
import sys
from pathlib import Path

import numba as nb
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "public" / "assets"
OUT = ASSETS / "hair"
CACHE = ROOT / "tmp" / "groom_cache"

# Distance field grid (metres)
LO = np.array([-0.18, 0.03, -0.18])
HI = np.array([0.18, 0.50, 0.21])
VOX = 0.002
DIM = np.round((HI - LO) / VOX).astype(int) + 1

HEAD_C = np.array([0.0, 0.315, 0.022])


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def lerp(a, b, t):
    return a + (b - a) * t


# ---------------------------------------------------------------------------
# Head mesh and distance field
# ---------------------------------------------------------------------------
def load_head():
    meta = json.loads((ASSETS / "gnm_meta.json").read_text())
    raw = (ASSETS / "gnm_mesh.bin").read_bytes()

    def rd(i):
        return np.frombuffer(raw, dtype=i["dtype"], count=i["count"], offset=i["offset"])

    verts = rd(meta["canonical"]["positions"]).reshape(-1, 3).astype(np.float64)
    skin = meta["parts"]["skin"]
    r2o = rd(skin["renderToOrig"]).astype(int)
    uv = rd(skin["uvs"]).reshape(-1, 2).astype(np.float64)
    tri = rd(skin["indices"]).reshape(-1, 3).astype(int)
    sock = rd(skin["attrs"]["mouthSock"])
    cap = meta["bustCap"]
    cap_v = rd(cap["positions"]).reshape(-1, 3).astype(np.float64)
    cap_t = rd(cap["indices"]).reshape(-1, 3).astype(int)
    outer = sock[tri].max(1) < 0.5
    return dict(verts=verts, r2o=r2o, uv=uv, tri=tri, tri_outer=tri[outer], cap_v=cap_v, cap_t=cap_t)


def tri_samples(p, t, spacing, rng):
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    n = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(n, axis=1)
    k = np.maximum(1, np.ceil(area / spacing**2)).astype(int)
    idx = np.repeat(np.arange(len(t)), k)
    r1, r2 = np.sqrt(rng.random(len(idx))), rng.random(len(idx))
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    pts = a[idx] * w[:, :1] + b[idx] * w[:, 1:2] + c[idx] * w[:, 2:]
    return pts, unit(n)[idx], idx, w


def vertex_normals(p, t):
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    out = np.zeros_like(p)
    for k in range(3):
        np.add.at(out, t[:, k], n)
    return unit(out)


def build_sdf(head):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "sdf.npz"
    if f.exists():
        z = np.load(f)
        return z["sdf"]
    rng = np.random.default_rng(1)
    v = head["verts"]
    t = head["r2o"][head["tri_outer"]]
    vn = vertex_normals(v, t)
    s1, _, i1, w1 = tri_samples(v, t, 0.0012, rng)
    n1 = unit((vn[t[i1]] * w1[..., None]).sum(1))
    cv, ct = head["cap_v"], head["cap_t"]
    cn = vertex_normals(cv, ct)
    s2, _, i2, w2 = tri_samples(cv, ct, 0.002, rng)
    n2 = unit((cn[ct[i2]] * w2[..., None]).sum(1))
    pts, nrm = np.vstack([s1, s2]), np.vstack([n1, n2])
    tree = cKDTree(pts)
    g = np.stack(np.meshgrid(*[LO[i] + VOX * np.arange(DIM[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    d, j = tree.query(g, k=6, workers=-1)
    signed = ((g[:, None] - pts[j]) * nrm[j]).sum(-1).mean(1)
    sd = np.where(d[:, 0] < 0.004, signed, np.sign(signed) * d[:, 0])
    sdf = sd.reshape(DIM).astype(np.float32)
    sdf = gaussian_filter(sdf, 0.6)
    np.savez(f, sdf=sdf)
    return sdf


class Field:
    """Trilinear sampler of a scalar grid and its gradient."""

    def __init__(self, grid):
        self.g = grid
        self.d = np.gradient(grid, VOX)

    def _c(self, p):
        q = (p.reshape(-1, 3) - LO) / VOX
        return np.clip(q, 0, DIM - 1.001).T

    def val(self, p):
        return map_coordinates(self.g, self._c(p), order=1, mode="nearest").reshape(p.shape[:-1])

    def grad(self, p):
        c = self._c(p)
        return unit(np.stack([map_coordinates(k, c, order=1, mode="nearest") for k in self.d], -1).reshape(p.shape))


# ---------------------------------------------------------------------------
# Hairline (one for all styles): height of the hair's edge around the head
# ---------------------------------------------------------------------------
_HL = PchipInterpolator(
    #  front ............ temple ....... sideburn ... over the ear ....... behind it ... nape
    [0, 14, 26, 36, 46, 55, 62, 67, 71, 78, 83, 89, 100, 106, 110, 114, 119, 130, 145, 160, 180],
    [0.3650, 0.3665, 0.3685, 0.3630, 0.3500, 0.3325, 0.3100, 0.2820, 0.2740, 0.2745, 0.2920, 0.3055, 0.3065, 0.3035,
     0.2920, 0.2680, 0.2520, 0.2410, 0.2340, 0.2290, 0.2280],
)


# Hair worn long grows from another hairline: the one above is a man's, low over the forehead and with bare temples,
# and under long hair it left a low, square forehead as wide as the face. This one is where hair begins on the
# registered heads of 118 scanned women, seen from the front: 10 mm higher in the middle, 11 to 17 mm further down at
# the temples.
_HL_ROUND = PchipInterpolator(
    [0, 9, 15, 21, 27, 33, 39, 45, 51, 57, 62, 67, 71, 78, 83, 89, 100, 106, 110, 114, 119, 130, 145, 160, 180],
    [0.3745, 0.3745, 0.3735, 0.3710, 0.3665, 0.3585, 0.3490, 0.3370, 0.3270, 0.3100, 0.2970, 0.2820, 0.2740, 0.2745, 0.2920,
     0.3055, 0.3065, 0.3035, 0.2920, 0.2680, 0.2520, 0.2410, 0.2340, 0.2290, 0.2280],
)


def azimuth(p):
    return np.degrees(np.arctan2(np.abs(p[..., 0]), p[..., 2] - HEAD_C[2]))


def edge_noise(p):
    a = np.arctan2(p[..., 0], p[..., 2] - HEAD_C[2])
    return 0.0011 * np.sin(a * 23 + 1.3) + 0.0009 * np.sin(a * 41 + 4.0) + 0.0006 * np.sin(a * 97 + 0.7)


def inside(p, hairline=_HL):
    """Metres inside the hairline (negative outside)."""
    return p[..., 1] - hairline(azimuth(p)) + edge_noise(p)


# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------
def scalp_samples(head, rng, count=260000, hairline=_HL, out=0.0):
    v = head["verts"]
    t = head["r2o"][head["tri_outer"]]
    cen = v[t].mean(1)
    keep = (cen[:, 1] > 0.222) & (inside(cen, hairline) > -0.012)
    t = t[keep]
    vn = vertex_normals(v, head["r2o"][head["tri_outer"]])
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(t), count, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    p = (v[t[idx]] * w[..., None]).sum(1)
    n = unit((vn[t[idx]] * w[..., None]).sum(1))
    vi = t[idx, np.argmax(w, 1)]
    ins = inside(p, hairline)
    # The ears have hair-free skin: drop samples that sit on the auricle.
    ax = np.abs(p[:, 0])
    ear = (ax > 0.079) & (p[:, 1] < 0.318) & (p[:, 2] > -0.035) & (p[:, 2] < 0.055)
    ok = (ins > -out) & ~ear
    return p[ok], n[ok], vi[ok], ins[ok], area.sum()


def poisson(p, n_want, rng, weight=None, area=0.052):
    """Even random subset: random order, rejecting neighbours nearer than an adaptive radius (area: of the skin, m2)."""
    tree = cKDTree(p)
    order = rng.permutation(len(p))
    if weight is not None:
        order = order[rng.random(len(p))[order] < weight[order]]
    r = np.sqrt(area / n_want) * 0.86
    for _ in range(14):
        alive = np.ones(len(p), bool)
        out = []
        for i in order:
            if not alive[i]:
                continue
            out.append(i)
            alive[tree.query_ball_point(p[i], r)] = False
            if len(out) >= n_want:
                break
        if len(out) >= n_want * 0.985:
            return np.array(out)
        r *= 0.93
    return np.array(out)


def noise3(p, freq, seed):
    """Cheap smooth vector noise (sum of sines), one value per axis in [-1, 1]."""
    r = np.random.default_rng(seed)
    out = np.zeros(p.shape)
    for _ in range(5):
        k = r.normal(size=(3, 3)) * freq * 2 * np.pi / 1.7
        ph = r.random(3) * 2 * np.pi
        out += np.sin(p @ k.T + ph)
    return out / 2.6


# ---------------------------------------------------------------------------
# Strand growth
# ---------------------------------------------------------------------------
STEPS = 64


def grow(f, fs, root, nrm, length, comb, rise, lam, lay, lift, stiff=0.35, hug=0.5, gravity=None, face_guard=0.0, free_y=None, h0=0.0008, body=None, cushion=None, front=None, lie=None):
    """
    Integrate strands from the scalp.
      comb(p, u)  desired direction (need not be tangent)
      rise, lam   the hair under a strand lifts it: offset = rise * (1 - exp(-s / lam))
      lay         per strand 0..1 offset inside the body of hair
      lift        starting angle off the scalp (0 lies flat, 1 straight out)
      hug         how hard strands above their offset are pulled back to it
      free_y      below this height nothing pulls inwards: the hair hangs
      body(p)     how thick the hair is at a place, times rise
      cushion(p)  metres that the hair stands off the scalp at a place, from the roots on
      lie(p)      0..1: how firmly hair that stands off its place there is laid back on the head
    """
    n = len(root)
    p = root + nrm * h0
    ds = (length / STEPS)[:, None]
    g = fs.grad(p)
    d0 = comb(p, np.zeros(n))
    d0 = unit(d0 - g * (d0 * g).sum(-1, keepdims=True))
    t = unit(d0 * (1 - lift[:, None]) + nrm * lift[:, None])
    path = [p.copy()]
    s = np.zeros(n)
    for k in range(1, STEPS + 1):
        u = k / STEPS
        want = comb(p, np.full(n, u))
        if gravity is not None:
            want = want + np.array([0, -1.0, 0]) * gravity(p, s, u)[:, None]
        g = fs.grad(p)
        d = f.val(p)
        s = s + length / STEPS
        thick = rise if body is None else rise * body(p)
        target = h0 + thick * (1 - np.exp(-s / lam)) * (0.35 + 0.65 * lay) + 0.0012 * lay
        # The cushion is reached at once: hair that takes centimetres to rise leaves a wide valley along a parting.
        # It lies under the thickness, not on top of it: added, the two made 4 cm of hair beside the top of the head
        cush = 0 if cushion is None else cushion(p) * (1 - np.exp(-s / 0.003)) * (0.7 + 0.3 * lay)
        rising = target
        target = np.maximum(target, cush)
        # Remove the part of the wish that goes into the body, keep strands gliding along it
        into = np.minimum((want * g).sum(-1, keepdims=True), 0)
        near = smoothstep(0.012, 0.0, d - target)[:, None]
        want = unit(want - g * into * near)
        held = 0 if lie is None else lie(p) * smoothstep(0.0, 0.006, d - target)
        if lie is not None:
            # Hair lies on the head above the ears. A lock that left the top sideways kept its way while the skull
            # curved off under it, and hung three centimetres outside the temples
            want = unit(want - g * (np.maximum((want * g).sum(-1, keepdims=True), 0) + 0.5) * held[:, None])
        t = unit(t * (1 - stiff) + want * stiff)
        p = p + t * ds
        d = f.val(p)
        g2 = fs.grad(p)
        push = np.maximum(np.maximum(rising * smoothstep(0, 0.012, s), cush) - d, 0) * 0.7
        pull = np.maximum(d - target, 0)
        if free_y is not None:
            pull = pull * smoothstep(free_y - 0.012, free_y + 0.02, p[:, 1])
        p = p + g2 * (push - pull * lerp(hug * 0.25, 0.6, held))[:, None]
        if face_guard > 0:
            p = guard_face(p, 0.22 * face_guard, front)
        path.append(p.copy())
    return np.stack(path, 1)


def guard_face(p, amt, front=None):
    """Keep parted hair off the face: beside the cheeks, never in front of eyes, nose and mouth, or of front(y)."""
    ax = np.abs(p[..., 0])
    sgn = np.where(p[..., 0] >= 0, 1.0, -1.0)
    low = smoothstep(0.362, 0.322, p[..., 1])
    near = smoothstep(0.040, 0.062, p[..., 2]) * low * amt
    keep = lerp(0.066, 0.073, smoothstep(0.33, 0.27, p[..., 1]))
    keep = lerp(keep, 0.060, smoothstep(0.20, 0.15, p[..., 1]))
    out = p.copy()
    out[..., 0] = sgn * np.maximum(ax, lerp(ax, keep, near))
    zmax = lerp(0.078, 0.110, smoothstep(0.20, 0.13, p[..., 1])) if front is None else front(p[..., 1])
    out[..., 2] = np.minimum(p[..., 2], lerp(p[..., 2], zmax, low * amt))
    return out


def stray(P, hairline=_HL):
    """Strands that still cross the face or the throat."""
    ax, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    face = (z > 0.088) & (ax < 0.058) & (y < 0.343) & (y > 0.17)
    throat = (y < 0.205) & (ax < 0.046) & (z > 0.0)
    # Locks that slip out over the forehead below the hairline
    brow = (inside(P, hairline) < -0.0022) & (z > 0.062) & (y > 0.325)
    return (face | throat | brow).any(1)


def arclen(P):
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    s = np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)
    return s


def resample_bent(P, k):
    """k points along each lock, closer where it bends."""
    s = arclen(P)
    ds = np.maximum(np.diff(s, axis=1), 1e-6)
    T = unit(np.diff(P, axis=1))
    bend = np.zeros(s.shape)
    bend[:, 1:-1] = np.linalg.norm(np.diff(T, axis=1), axis=-1) / (0.5 * (ds[:, 1:] + ds[:, :-1]))
    bend = gaussian_filter1d(bend, 1.5, axis=1)
    w = np.concatenate([np.zeros((len(P), 1)), np.cumsum((1 + 0.5 * (bend[:, 1:] + bend[:, :-1]) / 20) * ds, 1)], 1)
    w /= w[:, -1:]
    want = np.linspace(0, 1, k)
    return np.stack([np.stack([np.interp(want, w[i], P[i, :, a]) for a in range(3)], -1) for i in range(len(P))])


def resample(P, k, power=1.2):
    s = arclen(P)
    u = s / s[:, -1:]
    want = np.linspace(0, 1, k) ** power
    out = np.empty((len(P), k, 3))
    for i in range(len(P)):
        for a in range(3):
            out[i, :, a] = np.interp(want, u[i], P[i, :, a])
    return out


def clump(P, root, n_clump, amount, power, rng, spread=0.0):
    """Pull strands towards the strand nearest their clump's centre, more towards the tip."""
    c = poisson(root, n_clump, rng)
    _, own = cKDTree(root[c]).query(root)
    lead = P[c][own]
    u = np.linspace(0, 1, P.shape[1])[None, :, None]
    amt = np.asarray(amount)
    amt = amt[:, None, None] if amt.ndim else amt
    w = amt * u**power
    offs = P - lead
    fan = 1 + spread * u**2
    return lead + offs * (1 - w) * fan, own


def push_out(P, f, fs, dmin, iters=4):
    for _ in range(iters):
        d = f.val(P)
        need = np.maximum(dmin - d, 0)
        P = P + fs.grad(P) * need[..., None]
    return P


def smooth_path(P, iters=2):
    for _ in range(iters):
        P = P.copy()
        P[:, 1:-1] = 0.25 * P[:, :-2] + 0.5 * P[:, 1:-1] + 0.25 * P[:, 2:]
    return P


# ---------------------------------------------------------------------------
# Self-shadow: visibility through the hair's density and the head, six directions
# ---------------------------------------------------------------------------
@nb.njit(parallel=True, fastmath=True, cache=True)
def march(P, dirs, dens, sdf, lo, inv, sigma, step, nstep):
    n, m = len(P), len(dirs)
    out = np.zeros((n, m), np.float32)
    sx, sy, sz = dens.shape
    for i in nb.prange(n):
        for j in range(m):
            tau = 0.0
            blocked = 1.0
            for k in range(1, nstep + 1):
                r = step * (k - 0.35)
                x = (P[i, 0] + dirs[j, 0] * r - lo[0]) * inv
                y = (P[i, 1] + dirs[j, 1] * r - lo[1]) * inv
                z = (P[i, 2] + dirs[j, 2] * r - lo[2]) * inv
                ix, iy, iz = int(x + 0.5), int(y + 0.5), int(z + 0.5)
                if ix < 0 or iy < 0 or iz < 0 or ix >= sx or iy >= sy or iz >= sz:
                    break
                tau += dens[ix, iy, iz] * step
                if k > 2 and sdf[ix, iy, iz] < -0.0015:
                    blocked = 0.0
                    break
            out[i, j] = blocked * np.exp(-sigma * tau)
    return out


def bake_visibility(P, width, sdf, sigma=0.34, at=None):
    """P: (n, k, 3) card centres, width: (n, k) metres. Returns (n, k, 6) in +x -x +y -y +z -z, for `at` when it is given."""
    n, k, _ = P.shape
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    # Splat card area into the grid
    sub = 4
    t = (np.arange(sub) + 0.5) / sub
    mid = (P[:, :-1, None] * (1 - t)[None, None, :, None] + P[:, 1:, None] * t[None, None, :, None]).reshape(-1, 3)
    area = np.repeat((seg * 0.5 * (width[:, :-1] + width[:, 1:]) / sub).reshape(-1), sub)
    ij = np.round((mid - LO) / VOX).astype(int)
    ok = np.all((ij >= 0) & (ij < DIM), 1)
    dens = np.zeros(DIM, np.float32)
    np.add.at(dens, tuple(ij[ok].T), area[ok] / VOX**3)
    dens = gaussian_filter(dens, 1.0)
    # Fibonacci sphere
    m = 96
    i = np.arange(m) + 0.5
    ph = np.arccos(1 - 2 * i / m)
    th = np.pi * (1 + 5**0.5) * i
    dirs = np.stack([np.cos(th) * np.sin(ph), np.cos(ph), np.sin(th) * np.sin(ph)], 1)
    P = P if at is None else at
    n, k, _ = P.shape
    vis = march(P.reshape(-1, 3), dirs, dens, sdf, LO, 1 / VOX, sigma * 0.5, 0.002, 60)
    out = np.empty((n * k, 6), np.float32)
    for a in range(6):
        ax = np.zeros(3)
        ax[a // 2] = 1 if a % 2 == 0 else -1
        w = np.maximum(dirs @ ax, 0) ** 2.5
        out[:, a] = vis @ (w / w.sum())
    # Neighbours share light: without this a short lock that happens to lie free shines like a patch
    q = P.reshape(-1, 3)
    near, idx = cKDTree(q).query(q, k=24, workers=8)
    w = np.exp(-((near / 0.005) ** 2))[..., None]
    around = (out[idx] * w).sum(1) / w.sum(1)
    return np.minimum(lerp(out, around, 0.6), around * 1.25).reshape(n, k, 6)


# ---------------------------------------------------------------------------
# Styles. Each returns a list of layers: dict(P, width, tile, rank)
#   tiles in the atlas: 0-2 dense lock, 3-5 airy lock, 6 wisps, 7 single hairs / buzz
# ---------------------------------------------------------------------------
class Groomer:
    def __init__(self, head, hairline=_HL, like=None):
        self.head = head
        self.hairline = hairline
        self.sdf = like.sdf if like else build_sdf(head)
        self.f = like.f if like else Field(self.sdf)
        self.fs = like.fs if like else Field(gaussian_filter(self.sdf, 3.0))  # 6 mm: combing ignores ears' folds
        rng = np.random.default_rng(77)
        self.p, self.n, self.vi, self.ins, _ = scalp_samples(head, rng, hairline=hairline)
        self._round = self._rim = None

    @property
    def round(self):
        """The same head with the rounder hairline of hair worn long."""
        if self._round is None:
            self._round = Groomer(self.head, _HL_ROUND, like=self)
        return self._round

    @property
    def rim(self):
        """The skin on both sides of the hairline: points, normals, vertices, and how far inside each is in metres.

        `ins` is the height over the hairline, which behind the ears, where it runs nearly upright, is many times the
        distance to it.
        """
        if self._rim is None:
            p, n, vi, ins, _ = scalp_samples(self.head, np.random.default_rng(78), 200000, self.hairline, out=0.012)
            to = lambda a: cKDTree(p[a]).query(p, workers=8)[0]
            self._rim = p, n, vi, np.where(ins > 0, to(ins <= 0), -to(ins > 0))
        return self._rim

    def roots(self, count, seed, where=None, edge=0.005, edge_min=0.40):
        rng = np.random.default_rng(seed)
        w = edge_min + (1 - edge_min) * smoothstep(0, edge, self.ins)
        if where is not None:
            w = w * where(self.p)
        i = poisson(self.p, count, rng, weight=w)
        return i, rng


def card_width(k, base, root=0.75, tip=0.45, belly=0.35):
    u = np.linspace(0, 1, k)
    prof = lerp(root, 1.0, smoothstep(0, belly, u)) * lerp(1.0, tip, smoothstep(0.55, 1.0, u))
    return np.asarray(base)[:, None] * prof[None]


def pick_tiles(rng, n, probs):
    return rng.choice(8, n, p=np.array(probs) / np.sum(probs))


def soften_edge(gr, i, rng, width, tile, reach=0.021):
    """Locks that start at the hairline are finer and airier than those behind them."""
    e = smoothstep(0.24 * reach, reach, gr.ins[i])
    fine = rng.random(len(i)) > e
    tile = np.where(fine, rng.choice([5, 6, 6, 6, 6], len(i)), tile)
    width = width * lerp(0.35, 1.0, e)[:, None]
    # and start as a point, so the hairline is no row of blunt ends
    width[:, 0] *= lerp(0.30, 1.0, e)
    width[:, 1] *= lerp(0.75, 1.0, e)
    return width, tile


RIM = dict(dense=1.7e6, far=0.024, long=(0.005, 0.018), burn=(0.004, 0.010), nape=(0.004, 0.011), thick=(0.024, 0.066), up=0.0, stray=0.17, bent=42, tuft=0.25, wander=1.0, down=(0.0025, 0.0070), curl=None)


def walk(gr, p, n, L, comb, turn, bend, rise, steps=12):
    """Single hairs from their roots: along the combing, each turned and bent its own way, and lifted off the skin."""
    m = len(p)
    ds = (L / steps)[:, None]
    g = n
    t = comb(p, np.zeros(m))
    t = unit(t - g * (t * g).sum(-1, keepdims=True))
    t = unit(t * np.cos(turn)[:, None] + np.cross(g, t) * np.sin(turn)[:, None])
    path, s = [p + n * 0.0001], np.zeros(m)
    for j in range(steps):
        want = comb(path[-1], np.full(m, (j + 1) / steps))
        a = (bend * L / steps)[:, None]
        t = unit(t + np.cross(g, t) * a + 0.05 * unit(want))
        x = path[-1] + t * ds
        s = s + L / steps
        g = gr.f.grad(x)
        x = x + g * (0.0002 + rise * (1 - np.exp(-s / 0.007)) - gr.f.val(x))[:, None]
        t = unit(x - path[-1])
        path.append(x)
    return np.stack(path, 1)


def skin_each(p, r=0.004):
    """Square metres of skin that each of the evenly strewn points stands for."""
    return np.pi * r**2 / cKDTree(p).query_ball_point(p, r, workers=8, return_length=True)


def rim_hairs(gr, seed, comb, **own):
    """The hairs of the hairline, each on its own: from down on the forehead to full hair 17 mm in.

    Measured on photos of 100 people (0.2 mm a pixel): the tone goes from skin to hair over 11 mm, and no single hair
    stands out by more than a twentieth of that step. So there are many of them, thin, nearly parallel to their
    neighbours and bent in even arcs, and they get closer, longer and thicker inwards all at once.
    """
    o = RIM | own
    rng = np.random.default_rng(seed)
    p, n, vi, d = gr.rim
    # The line itself wanders, by a millimetre or two over one to three centimetres
    e = d + o["wander"] * lerp(1, 1.6, smoothstep(0.0, -0.02, p[:, 2])) * (0.0022 * noise3(p, 40, seed)[:, 0] + 0.0013 * noise3(p, 110, seed + 1)[:, 1])
    e = e + lerp(0.0022, 0.0034, smoothstep(0.0, -0.02, p[:, 2])) * noise3(p, 18, seed + 9)[:, 2]  # and over the whole forehead: an even arc is a wig's
    dens = np.interp(e, [-0.0075, -0.0045, -0.002, 0.001, 0.005, 0.009, 0.7 * o["far"], o["far"]], [0, 0.05, 0.22, 0.54, 0.92, 1, 0.9, 0.2]) * (e < o["far"])
    # Thicker here and thinner there
    dens = dens * (1 + 0.7 * o["wander"] * noise3(p, 130, seed + 6)[:, 0] * smoothstep(0.012, 0.004, e) * smoothstep(-0.005, 0.003, e)).clip(0.25, 1.6)
    # A sideburn is so narrow that these hairs are all it has
    dens = dens * lerp(1, 1.7, in_front_of_ear(p) * smoothstep(-0.001, 0.004, e))
    area = skin_each(p[::10])
    # Hair grows in groups of one to three out of the same pore, at the very edge one by one
    many = smoothstep(-0.002, 0.008, e)
    # Among them down: short, fine and pale, and it lies every way. There is most of it where the others end
    share = lambda e: np.interp(e, [-0.004, 0.002, 0.008, 0.014], [0.62, 0.45, 0.22, 0.0])
    dens = dens / (1 + 0.95 * many) / (1 - 0.8 * share(e))
    i = poisson(p, int((area * dens[::10]).sum() * o["dense"]), rng, weight=dens)
    i = np.repeat(i, 1 + (rng.random(len(i)) < 0.60 * many[i]) + (rng.random(len(i)) < 0.35 * many[i]))
    p, n, vi, e, m = p[i], n[i], vi[i], e[i], len(i)
    side = rng.normal(0, 0.00012, (m, 3))
    p = p + side - n * (side * n).sum(1, keepdims=True)
    into = smoothstep(-0.005, 0.009, e)
    burn, back = in_front_of_ear(p), smoothstep(0.0, -0.02, p[:, 2])
    L = lerp(*(lerp(lerp(f, b, burn), a, back) for f, b, a in zip(o["long"], o["burn"], o["nape"])), into) * rng.uniform(0.35, 1.3, m)
    thick = lerp(*o["thick"], into) * rng.uniform(0.75, 1.25, m) * 1e-3
    fuzz = rng.random(m) < share(e)
    L, thick = np.where(fuzz, rng.uniform(*o["down"], m), L), np.where(fuzz, rng.uniform(0.016, 0.032, m) * 1e-3, thick)
    # Neighbours lean and bend alike. Only the finest, out on the skin, go their own way
    turn = 0.30 * noise3(p, 45, seed + 2)[:, 0] + rng.normal(0, 1, m) * lerp(0.40, o["stray"], smoothstep(-0.004, 0.005, e)) * (1 + 0.5 * burn)
    bend = 26 * noise3(p, 38, seed + 3)[:, 1] + rng.normal(0, o["bent"], m)
    turn, bend = turn + fuzz * rng.normal(0, 0.55, m), bend + fuzz * rng.normal(0, 150, m)
    rise = lerp(0.0004, 0.0024, smoothstep(-0.002, 0.009, e)) * rng.uniform(0.3, 1.3, m) + o["up"] * L
    P, k = walk(gr, p, n, L, comb, turn, bend, rise), 4
    # Some draw together in small tufts, more in one place than in the next: a comb leaves them all apart
    tuft = rng.choice(m, m // 16, replace=False)
    _, own = cKDTree(p[tuft]).query(p, workers=8)
    own = tuft[own]
    u = np.linspace(0, 1, P.shape[1])[None, :, None]
    near = P[own] + (p - p[own])[:, None]           # as the middle one goes, each from its own root
    hold = (o["tuft"] * smoothstep(-0.2, 0.7, noise3(p, 70, seed + 5)[:, 0]) * rng.uniform(0.3, 1, m) * (1 - 0.85 * back) * ~fuzz)[:, None, None]
    near = near - (p - p[own])[:, None] * 0.75 * u
    P = push_out(lerp(P, near, hold * u ** 1.2 * (L[own] / L).clip(0, 1)[:, None, None]), gr.f, gr.fs, 0.0002)
    if o["curl"]:
        # Curly hair is curly from the skin on, neighbours together
        k, (wide, wave) = 9, o["curl"]
        P = resample(P, 24, 1.0)
        s, T, G = arclen(P), unit(np.gradient(P, axis=1)), gr.fs.grad(P)
        ph = s * 2 * np.pi / wave + 5 * noise3(p, 60, seed + 4)[:, :1] + rng.normal(0, 0.5, (m, 1))
        a = wide * rng.uniform(0.5, 1.3, (m, 1)) * smoothstep(0.0, 0.006, s)
        P = push_out(P + (unit(np.cross(T, G)) * np.sin(ph)[..., None] + G * (1 + np.cos(ph))[..., None] * 0.7) * a[..., None], gr.f, gr.fs, 0.0002)
    P = resample(P, k, 1.0)
    return dict(P=P, width=np.repeat(thick[:, None], k, 1), tile=np.full(m, 7), vi=vi, root=i, roll=0.0, rim=True)


def hang_free(comb):
    """In front of the ear the short hairs hang down and bend back towards it, too short to be drawn into a knot."""
    return lambda q, u: unit(lerp(comb(q, u), v3(0.0 * u, -1.0, -0.15 - 0.9 * u), in_front_of_ear(q)[:, None]))


LOW = 0.25


def crown_patch(gr, seed, at, way, length, k, rise, reach=0.019, lam=0.016, body=None, low=None, cushion=None):
    """Locks laid one way over the spot where the flow parts, so no bare star shows on the crown."""
    rng = np.random.default_rng(seed)
    i = poisson(gr.p, 150, rng, weight=(np.linalg.norm(gr.p - at, axis=1) < reach) * 1.0)
    m = len(i)
    P = grow(gr.f, gr.fs, gr.p[i], gr.n[i], length * rng.uniform(0.7, 1.1, m), lambda q, u: way + noise3(q, 20, seed) * 0.22,
             rise * (low(gr.p[i]) if low else np.ones(m)), lam, rng.uniform(0.2, 0.9, m), np.full(m, 0.08), stiff=0.14, hug=0.5, body=body, cushion=cushion)
    return dict(P=resample(P, k), width=card_width(k, rng.uniform(0.0045, 0.0072, m), root=0.3, tip=0.4), tile=pick_tiles(rng, m, MIXED), root=i, roll=0.25)


def trim_at_ears(P):
    """Short locks are cut where they would lie on the ear."""
    ax, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    on = (ax > 0.0775) & (y < 0.306) & (y > 0.235) & (z > -0.004) & (z < 0.043)
    P = P.copy()
    for i in np.flatnonzero(on.any(1)):
        cut = max(int(np.argmax(on[i])), 8)
        u = np.linspace(0, cut, P.shape[1])
        P[i] = np.stack([np.interp(u, np.arange(P.shape[1]), P[i, :, a]) for a in range(3)], -1)
    return P


DENSE = [3, 3, 3, 1, 1, 0, 0, 0]
MIXED = [2, 2, 2, 2, 2, 2, 0.6, 0]
AIRY = [0, 0, 0, 2, 2, 2, 2, 0]


def v3(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), -1).astype(float)


def tangent_noise(gr, p, amp, freq, seed):
    return noise3(p, freq, seed) * amp


WHORL = np.array([0.012, 0.398, -0.036])


def region(p):
    """Soft masks: top (above the parietal ridge), side, back, front."""
    top = smoothstep(0.358, 0.386, p[..., 1] + 0.10 * np.clip(0.01 - p[..., 2], 0, 1))
    nape = smoothstep(0.30, 0.25, p[..., 1]) * smoothstep(0.0, -0.03, p[..., 2])
    return top, nape


def style_buzz(gr):
    i, rng = gr.roots(11500, 11, edge=0.012, edge_min=0.05)
    p, n = gr.p[i], gr.n[i]
    L = rng.uniform(0.0055, 0.0085, len(i)) * lerp(0.65, 1, smoothstep(0, 0.012, gr.ins[i]))

    stray_dir = rng.normal(0, 0.16, (len(i), 3))  # clipped hair has no locks: every tuft leans its own way

    def comb(q, u):
        d = q - WHORL
        sw = np.cross(gr.fs.grad(q), d) * 0.5
        return unit(d + sw) + noise3(q, 60, 5) * 0.25 + stray_dir

    P = grow(gr.f, gr.fs, p, n, L, comb, 0.0016, 0.004, rng.random(len(i)), rng.uniform(0.35, 0.6, len(i)), hug=0.2)
    w = card_width(3, rng.uniform(0.0034, 0.0056, len(i)) * lerp(0.45, 1, smoothstep(0.001, 0.012, gr.ins[i])), root=1, tip=1)
    # A whole tuft by itself on the skin is a crumb: the tufts begin behind the hairline, and single hairs lead up to them
    far = rng.random(len(i)) < smoothstep(0.003, 0.011, gr.ins[i])
    P = resample(P, 3)
    P[:, 1] = lerp(P[:, 1], (P[:, 0] + P[:, 2]) / 2, 0.6)  # clipped hair is too short to bend much
    tufts = dict(P=P[far], width=w[far], tile=np.full(far.sum(), 7), root=i[far], roll=0.15)
    return [tufts, rim_hairs(gr, 13, lambda q, u: unit(np.cross(gr.fs.grad(q), q - WHORL) * 0.5 + q - WHORL) + noise3(q, 60, 5) * 0.25,
                             long=(0.0025, 0.0062), burn=(0.0025, 0.0055), nape=(0.0025, 0.0055), thick=(0.022, 0.058), dense=2.3e6, far=0.026, up=0.45, stray=0.20, bent=40, tuft=0.0, wander=0.45, down=(0.0015, 0.0040))]


# ---------------------------------------------------------------------------
# Beards: the same locks, grown from the face
# ---------------------------------------------------------------------------
def beard_field(p, kind):
    """How densely a full beard grows here, 0..1, and which part of it: moustache, chin, the rest."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    wob = 0.0016 * (np.sin(p[:, 0] * 610 + 1.3) + np.sin(p[:, 1] * 470 + p[:, 0] * 390)) / 2
    # Upper edge: from the sideburn in front of the ear in a bow to the corner of the mouth
    top = np.interp(x, [0.024, 0.030, 0.040, 0.052, 0.062, 0.068, 0.076], [0.238, 0.241, 0.2425, 0.248, 0.262, 0.285, 0.314]) + wob
    cheek = smoothstep(-0.002, lerp(0.013, 0.034, smoothstep(0.060, 0.073, x)), top - y) * smoothstep(0.020, 0.027, x + 0.3 * np.maximum(0.232 - y, 0) * (y < 0.232))
    back = np.interp(y, [0.205, 0.240, 0.254, 0.262, 0.300], [0.022, 0.024, 0.026, 0.030, 0.031])  # in front of the ear, below it behind the jaw
    front = smoothstep(back, back + 0.008, z + wob)
    # Lower edge: from the ear lobe down behind the angle of the jaw to the throat
    low = np.interp(z, [0.010, 0.022, 0.036, 0.055, 0.080], [0.226, 0.208, 0.194, 0.184, 0.181])
    neck = smoothstep(0, 0.015, y + 2 * wob - low)
    chin = smoothstep(0.2305, 0.2255, y + 0.30 * np.maximum(x - 0.012, 0)) * (z > 0.03)
    soul = smoothstep(0.0075, 0.0035, x) * smoothstep(0.234, 0.231, y) * (z > 0.10)
    # The moustache ends on the lip, below the turn to the nose
    tache = smoothstep(-0.001, 0.002, y - np.interp(x, [0, 0.008, 0.018, 0.027, 0.034], [0.2400, 0.2415, 0.2390, 0.2320, 0.2250])) \
        * smoothstep(0.0, 0.003, np.interp(x, [0, 0.008, 0.014, 0.020, 0.029, 0.036], [0.2535, 0.2550, 0.2546, 0.2550, 0.2475, 0.2380]) - y) * smoothstep(0.036, 0.029, x) * (z > 0.09)
    tache = tache * lerp(0.55, 1, smoothstep(0.0, 0.005, x))
    around = smoothstep(0.036, 0.028, x)
    if kind == "mustache":
        return tache, tache
    if kind == "goatee":
        return np.maximum(tache, np.maximum(np.maximum(chin * around, soul), cheek * around) * neck * front), tache
    return np.maximum(tache, np.maximum(np.maximum(cheek, chin), soul) * neck * front), tache


def beard_skin(gr, kind, stubble=False):
    """Points of the skin where a beard grows, in a copy of gr: ins is how densely. Then moustache or not, and its share of a full beard."""
    rng = np.random.default_rng(40)
    h = gr.head
    v, t = h["verts"], h["r2o"][h["tri_outer"]]
    cen = v[t].mean(1)
    t = t[(cen[:, 1] > 0.17) & (cen[:, 1] < 0.32) & (cen[:, 2] > 0.0)]
    vn = vertex_normals(v, h["r2o"][h["tri_outer"]])
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(t), 220000, p=area / area.sum())
    w = rng.dirichlet((1, 1, 1), len(idx))
    p = (v[t[idx]] * w[..., None]).sum(1)
    dens, tache = beard_field(p, kind)
    lips = LIPS(p)
    up = unit((vn[t[idx]] * w[..., None]).sum(1))[:, 1]
    if stubble:  # right down to the red of the lip, but not into the nostrils
        x, y = np.abs(p[:, 0]), p[:, 1]
        dens = np.maximum(dens, 0.8 * smoothstep(0.034, 0.026, x) * smoothstep(0.236, 0.240, y + 0.08 * x) * (y < 0.250) * (p[:, 2] > 0.09))
    dens = dens * lerp(1, smoothstep(-0.40, -0.10, up), (p[:, 1] > 0.247) * 1.0)  # nor on the underside of the nose
    # Clear of the red of the lips, and more so at the corners of the mouth, where they fold
    red = p[lips > 0.5]
    corner = red[np.argmax(np.abs(red[:, 0]))]
    dens = dens * smoothstep(*((0.0004, 0.0012) if stubble else (0.0008, 0.0026)), cKDTree(red).query(p)[0])
    dens = dens * smoothstep(*((0.0020, 0.0045) if stubble else (0.0035, 0.0070)), np.hypot(np.abs(p[:, 0]) - abs(corner[0]), p[:, 1] - corner[1]))
    # Not on the ears, but on all of the cheek up to them: cut sooner, a bare step stood between beard and sideburn
    dens = dens * (1 - lips) * ~((np.abs(p[:, 0]) > 0.0735) & (p[:, 1] > 0.232) & (p[:, 2] < np.interp(p[:, 1], [0.250, 0.260], [0.034, 0.030])))
    ok = dens > 0.02
    g = object.__new__(Groomer)
    g.__dict__.update(gr.__dict__)
    g.p, g.n, g.vi = p[ok], unit((vn[t[idx]] * w[..., None]).sum(1))[ok], t[idx, np.argmax(w, 1)][ok]
    g.ins = dens[ok] * 0.014
    g.mouths = mouths(h, t[idx][lips > 0.5], w[lips > 0.5])
    return g, tache[ok], dens.sum() / (beard_field(p, 'full')[0] * (1 - lips)).sum()


def mouths(head, tri, w):
    """The mouth at rest, smiling, laughing and open: how far each point of the skin has moved, then the red of the lips
    and the opening between them as points with their normals. A beard is cut against all of them."""
    meta = json.loads((ASSETS / "gnm_meta.json").read_text())
    raw = np.frombuffer((ASSETS / "gnm_expressions.bin").read_bytes(), np.int16).reshape(-1, 4)
    source = (ROOT / "src" / "anim" / "blendshapeMap.js").read_text()
    faces = {m[1]: {k: float(x) for k, x in re.findall(r"(\w+): ([\d.]+)", m[2])}
             for m in re.finditer(r"id: '(\w+)',\s*label: '[^']*',\s*expressions: \{([^}]*)\}", source)}
    rows = json.loads((ASSETS / "semantic_sliders.json").read_text())["lips"]
    upper, lower = np.array(rows["upper"][0]), np.array(rows["lower"][0])
    v, skin, out = head["verts"], head["r2o"][head["tri_outer"]], []
    for face in ({}, faces["warmSmile"], faces["laugh"], dict(jaw_drop=0.6), dict(jaw_drop=1.0)):
        move = np.zeros_like(v)
        for e in meta["expressions"]:
            if e["name"] in face:
                d = raw[e["offset"]:e["offset"] + e["count"]]
                move[d[:, 0].view(np.uint16)] += face[e["name"]] * d[:, 1:] * (e["scale"] / 32767)
        now = v + move
        vn = vertex_normals(now, skin)
        pts, nrm = (now[tri] * w[..., None]).sum(1), unit((vn[tri] * w[..., None]).sum(1))
        # The opening: from the inner edge of one lip to that of the other, where they are apart
        a, b = now[upper], now[lower]
        apart = np.linalg.norm(a - b, axis=1) > 0.002
        u = np.linspace(0, 1, 28)[:, None, None]
        gap = (a[apart] * (1 - u) + b[apart] * u).reshape(-1, 3)
        ahead = np.tile(unit(vn[upper[apart]] + vn[lower[apart]]), (28, 1))
        out.append((move, cKDTree(np.r_[pts, gap]), np.r_[nrm, ahead]))
    return out


def style_stubble(gr, count=17000, length=0.0034):
    """Every hair on its own, short and nearly straight, leaning the way it grows. The studio cuts it shorter still."""
    g, tache, _ = beard_skin(gr, "full", stubble=True)
    rng = np.random.default_rng(47)
    i = beard_roots(g, count, rng)
    q, n, m = g.p[i], g.n[i], len(i)
    sx = np.sign(q[:, 0])
    down = v3(0.10 * sx, -1.0, 0.15 + 0.0 * sx)
    under = smoothstep(0.205, 0.19, q[:, 1])[:, None]
    d = lerp(down, v3(-0.15 * sx, -0.45, 1.0), under * 0.6)
    d = np.where((tache[i] > 0.3)[:, None], v3(sx * lerp(0.1, 0.7, smoothstep(0.001, 0.014, np.abs(q[:, 0]))), -1.0 + 0.0 * sx, 0.10), d)
    d = unit(d) + noise3(q, 60, 47) * 0.35 + rng.normal(0, 0.30, (m, 3))
    d = unit(d - n * (d * n).sum(1, keepdims=True))
    lift = rng.uniform(0.35, 1.0, m)[:, None]
    L = (length * rng.uniform(0.75, 1.1, m))[:, None]
    mid = q + unit(d + n * lift) * L * 0.5
    P = np.stack([q - n * 0.0001, mid, mid + unit(d + n * lift * 0.6) * L * 0.5], 1)
    return [dict(P=P, width=np.full((m, 3), 0.0003), tile=np.full(m, 7), vi=g.vi[i], root=i, roll=0.5)]


def beard_way(q, tache):
    """Which way a beard grows: down, forward under the jaw, and to the sides above the lip."""
    sx, ax = np.sign(q[:, 0]), np.abs(q[:, 0])
    under = smoothstep(0.205, 0.19, q[:, 1])[:, None]
    d = lerp(v3(0.10 * sx, -1.0, 0.15 + 0.0 * ax), v3(-0.15 * sx, -0.45, 1.0), under * 0.6)
    must = v3(sx * lerp(0.25, 1.0, smoothstep(0.001, 0.010, ax)), -0.75 + 0.0 * ax, 0.10)
    return unit(np.where(tache[:, None], must, d))


def beard_rim(gr, g, tache, seed, length):
    """The edge of a beard, each hair on its own as in `rim_hairs`. Its locks begin where these stand close: a lock that
    starts out on the cheek is a tuft of grass."""
    rng = np.random.default_rng(seed)
    d = g.ins / 0.014 * (1 + 0.5 * noise3(g.p, 120, seed)[:, 0]) + 0.10 * noise3(g.p, 45, seed + 1)[:, 1]
    dens = np.interp(d, [0.02, 0.15, 0.40, 0.70, 0.95, 1.10], [0.03, 0.20, 0.60, 1, 0.9, 0.25])
    dens = np.where(tache > 0.3, np.maximum(dens, 0.7 * smoothstep(0.1, 0.5, d)), dens)  # a moustache is so low that it is all edge
    each = skin_each(g.p[::10]) * dens[::10]
    i = poisson(g.p, int(each.sum() * 1.3e6), rng, weight=dens, area=each.sum())
    p, n, vi, e, tm, m = g.p[i], g.n[i], g.vi[i], d[i].clip(0, 1), tache[i] > 0.3, len(i)
    L = length * lerp(0.35, 1.0, smoothstep(0.05, 0.8, e)) * rng.uniform(0.5, 1.2, m)
    thick = lerp(0.030, 0.072, smoothstep(0.0, 0.7, e)) * rng.uniform(0.75, 1.25, m) * 1e-3
    P = walk(gr, p, n, L, lambda q, u: beard_way(q, tm), 0.35 * noise3(p, 60, seed + 2)[:, 0] + rng.normal(0, 0.28, m),
             rng.normal(0, 60, m), rng.uniform(0.0004, 0.0016, m) + 0.18 * L)
    P, whole, _ = trim_at_lips(P, g.mouths, vi)
    return dict(P=resample(P, 4, 1.0)[whole], width=np.repeat(thick[whole, None], 4, 1), tile=np.full(whole.sum(), 7), vi=vi[whole], root=i[whole], roll=0.0, rim=True)


def style_beard(gr, kind, layers, length, chin_length, curl, rise):
    g, tache, share = beard_skin(gr, kind)
    if kind != "full":
        share *= 1.8
    out = []
    for seed, count, lay, probs, wid, k, scale in layers:
        count = int(count * share)
        rng = np.random.default_rng(seed)
        i = beard_roots(g, count, rng)
        i = i[(rng.random(len(i)) < smoothstep(0.62, 1.0, g.ins[i] / 0.014)) | (tache[i] > 0.5)]
        q0, m = g.p[i], len(i)
        x, tm = np.abs(q0[:, 0]), tache[i] > 0.3
        chin = smoothstep(0.045, 0.015, x) * smoothstep(0.236, 0.215, q0[:, 1])
        L = lerp(length, chin_length, chin) * rng.uniform(0.6, 1.2, m) * lerp(0.45, 1, g.ins[i] / 0.014) * scale
        L = np.where(tm, np.minimum(L, lerp(0.007, 0.013, smoothstep(0, 0.02, x))) , L)
        bend = rng.normal(0, curl, (m, 3))
        phase = rng.uniform(0, 6.28, m)

        def comb(q, u):
            wave = np.sin(phase + u * 7.0)[:, None] * bend
            return beard_way(q, tm) + wave + noise3(q, 45, seed) * 0.30

        P = grow(gr.f, gr.fs, q0, g.n[i], L, comb, rise * lerp(0.6, 1.2, chin) * np.where(tm, 0.6, 1), 0.007, rng.uniform(*lay, m),
                 rng.uniform(0.22, 0.55, m), stiff=0.12, hug=0.15)
        P, whole, room = trim_at_lips(push_out(P, gr.f, gr.fs, 0.0005), g.mouths, g.vi[i])
        P, i, chin, m = P[whole], i[whole], chin[whole], int(whole.sum())
        # The hairs of a lock stand half its width to either side: near the lips a lock is no wider than its room
        width = np.minimum(rng.uniform(*wid, m) * lerp(0.35, 1, g.ins[i] / 0.014), 2 * (room[whole] - 0.0008))
        width = card_width(k, width, root=0.7, tip=0.7)
        out.append(dict(P=resample(P, k), width=width, tile=pick_tiles(rng, m, probs), vi=g.vi[i], root=i, roll=0.5))
    return [*out, beard_rim(gr, g, tache, 46, 0.8 * length)]


def trim_at_lips(P, mouths, vi, gap=0.0026):
    """Beard hairs are cut where they would lie on the lips or hang in front of them or of the open mouth; those with too
    little left are dropped. A hair goes where the skin at its root goes, so one that is clear of the resting lips can
    hang across the corner of a laughing mouth: every mouth in `mouths` counts. Also how near each lock still comes."""
    on, room = np.zeros(P.shape[:2], bool), np.full(P.shape[:2], 1.0)
    for move, red, normals in mouths:
        far, j = red.query(P + move[vi][:, None])
        off = P + move[vi][:, None] - red.data[j]
        aside = np.linalg.norm(off - normals[j] * (off * normals[j]).sum(-1, keepdims=True), axis=-1)
        on |= (far < gap) | ((far < 0.012) & (aside < 0.0022))
        room = np.minimum(room, far)
    last = P.shape[1] - 1
    cut = np.where(on.any(1), np.argmax(on, 1) - 1, last)  # the last point that is clear
    P = P.copy()
    for i in np.flatnonzero((cut < last) & (cut > 0)):
        u = np.linspace(0, cut[i], P.shape[1])
        P[i] = np.stack([np.interp(u, np.arange(P.shape[1]), P[i, :, a]) for a in range(3)], -1)
    room = np.where(np.arange(last + 1) <= cut[:, None], room, 1.0).min(1)
    return P, cut > 0.25 * last, room


def beard_roots(g, count, rng):
    """Roots by density: thin at the edges, so the beard has no outline."""
    d = g.ins / 0.014
    pick = np.flatnonzero(rng.random(len(d)) < d**1.4)
    pick = rng.permutation(pick)
    tree, r = cKDTree(g.p[pick]), 0.00042 * np.sqrt(4000 / count)
    alive = np.ones(len(pick), bool)
    out = []
    for j in range(len(pick)):
        if alive[j]:
            out.append(pick[j])
            alive[tree.query_ball_point(g.p[pick[j]], r)] = False
            if len(out) >= count:
                break
    return np.array(out)


_LIP_UV = None


def LIPS(p):
    """Red of the lips at points of the skin, from the painted mask."""
    global _LIP_UV
    if _LIP_UV is None:
        head = load_head()
        img = np.array(Image.open(ASSETS / "skin" / "zones.webp").convert("RGB")).astype(float)[..., 1] / 255
        s, uv = img.shape[0], head["uv"]
        val = img[np.clip(((1 - uv[:, 1]) * s).astype(int), 0, s - 1), np.clip((uv[:, 0] * s).astype(int), 0, s - 1)]
        _LIP_UV = cKDTree(head["verts"][head["r2o"]]), val
    tree, val = _LIP_UV
    d, i = tree.query(p, k=3)
    w = 1 / (d + 1e-5)
    return smoothstep(0.15, 0.5, (val[i] * w).sum(1) / w.sum(1))


SHORT = [(41, 13500, (0.0, 0.7), [0, 0, 0, 0, 0, 0, 0, 1], (0.0030, 0.0046), 4, 1.25), (42, 11000, (0.3, 1.2), [0, 0, 0, 0, 1, 1, 3, 1], (0.0014, 0.0028), 4, 1.35)]
FULL = [(43, 8600, (0.0, 0.6), [0, 0, 0, 1, 1, 1, 1, 5], (0.0038, 0.0060), 6, 0.8), (44, 7900, (0.4, 1.2), [0, 0, 0, 1, 1, 1, 6, 6], (0.0018, 0.0040), 6, 1.0)]
BEARDS = {
    "stubble": ("Stubble", style_stubble),
    "shortBoxed": ("Short Boxed", lambda gr: style_beard(gr, "full", SHORT, 0.0075, 0.0105, 0.22, 0.0024)),
    "fullBeard": ("Full Beard", lambda gr: style_beard(gr, "full", FULL, 0.0150, 0.0300, 0.34, 0.0065)),
    "goatee": ("Goatee", lambda gr: style_beard(gr, "goatee", SHORT, 0.0075, 0.0150, 0.24, 0.0030)),
    "mustache": ("Mustache", lambda gr: style_beard(gr, "mustache", SHORT, 0.0100, 0.0100, 0.20, 0.0026)),
}


def short_side_len(p, top_len, side_len, nape_len):
    top, nape = region(p)
    # Taper: the lower on the sides and the back, the shorter
    side = lerp(side_len * 0.62, side_len, smoothstep(0.285, 0.350, p[:, 1]))
    side = lerp(side, nape_len, nape)
    return lerp(side, top_len, top)


def in_front_of_ear(q):
    return smoothstep(0.330, 0.300, q[:, 1]) * smoothstep(0.012, 0.030, q[:, 2])


def sideburn(q, d):
    """In front of the ear short hair grows down, whatever the rest is combed like."""
    return lerp(d, v3(0.0 * q[:, 0], -0.92, -0.38), in_front_of_ear(q)[:, None])


def side_undercoat(gr, seed, k, count=2100):
    """Short close hair on the sides, the nape and in front of the ears, so the scalp does not show between the locks."""
    def where(q):
        return (1 - 0.92 * region(q)[0]) * (1 + 1.6 * in_front_of_ear(q))

    i, rng = gr.roots(count, seed, where=where, edge=0.004, edge_min=0.55)
    p, n = gr.p[i], gr.n[i]
    m = len(i)
    L = lerp(0.016, 0.009, in_front_of_ear(p)) * rng.uniform(0.8, 1.2, m) * lerp(0.6, 1, smoothstep(0, 0.008, gr.ins[i]))

    def comb(q, u):
        return sideburn(q, unit(v3(0.0 * q[:, 0], -1.0, -0.45 * smoothstep(-0.07, -0.02, q[:, 2])))) + noise3(q, 24, seed) * 0.22

    P = push_out(grow(gr.f, gr.fs, p, n, L, comb, np.full(m, 0.0026), 0.008, rng.uniform(0, 0.8, m), np.full(m, 0.14), stiff=0.10, hug=0.5),
                 gr.f, gr.fs, 0.0007)
    w, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(0.0052, 0.0074, m), root=0.9, tip=0.55), pick_tiles(rng, m, DENSE))
    return dict(P=resample(P, k), width=w, tile=tile, root=i, roll=0.15, under=True)


def style_shortTextured(gr):
    out = []
    for seed, cnt, lay_lo, lay_hi, probs, wid in [
        (21, 1900, 0.0, 0.45, DENSE, (0.0062, 0.0082)),
        (22, 2300, 0.35, 1.0, MIXED, (0.0038, 0.0062)),
        (23, 700, 0.7, 1.25, AIRY, (0.0028, 0.0044)),
        (27, 1100, 0.0, 0.9, MIXED, (0.0034, 0.0056)),  # the fringe, seen from the front, needs more than the rest
    ]:
        i, rng = gr.roots(cnt, seed, where=(lambda q: smoothstep(0.055, 0.075, q[:, 2]) * region(q)[0] + 1e-4) if seed == 27 else None)
        i = i[(gr.ins[i] > 0.0045) | (gr.p[i, 2] < 0.05)]  # the outermost row is fine hair only
        p, n = gr.p[i], gr.n[i]
        top, nape = region(p)
        front = smoothstep(0.05, 0.10, p[:, 2]) * top
        m = len(i)
        L = short_side_len(p, 0.050, 0.024, 0.016) * rng.uniform(0.78, 1.15, m)
        L = L * lerp(1, 1.12, front) * lerp(0.6, 1, smoothstep(0, 0.010, gr.ins[i])) * lerp(1, 0.7, in_front_of_ear(p))
        lay = rng.uniform(lay_lo, lay_hi, m)

        def comb(q, u):
            d = unit(q - WHORL)
            g = gr.fs.grad(q)
            sw = np.cross(g, d) * 0.35
            tp, _ = region(q)
            fr = smoothstep(0.045, 0.085, q[:, 2]) * smoothstep(0.322, 0.350, q[:, 1])
            # The fringe goes up and to one side, the crown radiates from the whorl
            side = v3(-0.80, 0.60, -0.25) * fr[:, None] * 1.5
            return sideburn(q, unit(d + sw)) * (1 - fr[:, None]) + side + noise3(q, 19, 31) * (0.12 + 0.28 * tp[:, None])

        rise = lerp(0.0045, 0.0150, top) * lerp(1, 1.25, front)
        lift = lerp(0.16, 0.42, top) + 0.14 * front + rng.uniform(-0.05, 0.08, m)
        P = grow(gr.f, gr.fs, p, n, L, comb, rise, lerp(0.010, 0.016, top), lay, lift, stiff=0.10, hug=0.35)
        P, own = clump(P, p, 330, lerp(0.30, 0.72, top) * rng.uniform(0.6, 1.1, m), 1.25, rng)
        P = push_out(P, gr.f, gr.fs, 0.0009)
        k = 7
        w, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(*wid, m) * lerp(0.82, 1, top), tip=0.40), pick_tiles(rng, m, probs))
        out.append(dict(P=resample(trim_at_ears(P), k), width=w, tile=tile, root=i, roll=0.35))
    out.append(side_undercoat(gr, 26, 7))
    out.append(rim_hairs(gr, 24, comb))
    out.append(crown_patch(gr, 25, WHORL, np.array([-0.45, 0.1, 1.0]), 0.034, 7, 0.0125))
    # A few stiff locks hanging alone on the forehead look drawn there
    for c in out:
        if c.get("rim"):
            continue
        P = c['P']
        ok = (gr.ins[c["root"]] > 0.0115) | (P[:, 0, 2] < 0.06) | (P[:, 0, 1] < 0.335) | (P[..., 1].min(1) > P[:, 0, 1] - 0.0015)
        for key in ('P', 'width', 'tile', 'root'):
            c[key] = c[key][ok]
    return out


def style_sweptBack(gr):
    out = []
    for seed, cnt, lay_lo, lay_hi, probs, wid in [
        (41, 1700, 0.0, 0.5, DENSE, (0.0068, 0.0092)),
        (42, 2000, 0.35, 1.0, MIXED, (0.0042, 0.0070)),
        (43, 520, 0.75, 1.2, AIRY, (0.0026, 0.0042)),
    ]:
        i, rng = gr.roots(cnt, seed)
        p, n = gr.p[i], gr.n[i]
        top, nape = region(p)
        m = len(i)
        front = smoothstep(0.045, 0.105, p[:, 2]) * smoothstep(0.34, 0.37, p[:, 1])
        L = short_side_len(p, 0.112, 0.052, 0.024) * rng.uniform(0.82, 1.1, m)
        L = L * lerp(1, 0.55, smoothstep(0.0, -0.06, p[:, 2]) * top) * lerp(0.62, 1, smoothstep(0, 0.009, gr.ins[i]))
        L = L * lerp(1, 0.34, in_front_of_ear(p))
        lay = rng.uniform(lay_lo, lay_hi, m)

        def comb(q, u):
            back = smoothstep(0.03, -0.055, q[:, 2])
            low = smoothstep(0.36, 0.30, q[:, 1])
            d = v3(q[:, 0] * 1.2, -0.05 - 0.55 * low - 1.7 * back, -1.0)
            return sideburn(q, unit(d)) + noise3(q, 15, 44) * 0.10

        rise = lerp(0.0050, 0.0125, top) + 0.0075 * front
        lift = lerp(0.10, 0.20, top) + 0.42 * front
        P = grow(gr.f, gr.fs, p, n, L, comb, rise, lerp(0.016, 0.020, top), lay, lift, stiff=0.13, hug=0.5)
        P, own = clump(P, p, 230, rng.uniform(0.30, 0.75, m), 1.4, rng)
        P = push_out(P, gr.f, gr.fs, 0.0009)
        k = 9
        w, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(*wid, m), tip=0.42), pick_tiles(rng, m, probs))
        out.append(dict(P=resample(trim_at_ears(P), k), width=w, tile=tile, root=i, roll=0.25))
    out.append(side_undercoat(gr, 46, 9, 1300))
    out.append(rim_hairs(gr, 49, comb))
    return out


def style_sidePart(gr):
    out = []
    part_x = 0.034

    def part_side(q):
        # The parting runs back from the hairline and dissolves at the crown
        return np.tanh((q[:, 0] - part_x) / lerp(0.0016, 0.030, smoothstep(0.005, -0.040, q[:, 2])))

    for seed, cnt, lay_lo, lay_hi, probs, wid in [
        (51, 1800, 0.0, 0.5, DENSE, (0.0066, 0.0088)),
        (52, 2200, 0.35, 1.0, MIXED, (0.0040, 0.0066)),
        (53, 560, 0.75, 1.2, AIRY, (0.0026, 0.0042)),
    ]:
        i, rng = gr.roots(cnt, seed)
        p, n = gr.p[i], gr.n[i]
        top, nape = region(p)
        m = len(i)
        side0 = part_side(p)
        front = smoothstep(0.05, 0.10, p[:, 2]) * top
        L = short_side_len(p, 0.092, 0.034, 0.019) * rng.uniform(0.82, 1.1, m)
        L = np.where(side0 > 0, np.minimum(L, lerp(0.034, 0.052, top)), L)
        L = L * lerp(1, 0.55, smoothstep(0.0, -0.05, p[:, 2]) * top) * lerp(0.62, 1, smoothstep(0, 0.009, gr.ins[i]))
        L = L * lerp(1, 0.45, in_front_of_ear(p))
        lay = rng.uniform(lay_lo, lay_hi, m)

        def comb_across(q, side0=None):
            side0 = part_side(q) if side0 is None else side0
            back = smoothstep(0.01, -0.05, q[:, 2])
            down = smoothstep(0.375, 0.33, q[:, 1])
            fr = smoothstep(0.05, 0.10, q[:, 2])
            d = v3(side0 * (1.0 - 0.55 * down), -0.15 - 1.5 * down - 1.3 * back, -0.42 - 0.30 * fr * (side0 < 0) - 0.25 * down)
            # At the mouth of the parting neither side has them: they go back
            d = d + (1 - side0**2)[:, None] * np.array([0.0, 0.55, -0.55])
            return sideburn(q, unit(d)) + noise3(q, 15, 54) * 0.10

        def comb(q, u):
            return comb_across(q, side0)

        across = top * (side0 < 0)
        rise = lerp(0.0048, 0.0105, top) + 0.0065 * across * lerp(0.55, 1, front)
        nearpart = np.exp(-(((p[:, 0] - part_x) / 0.010) ** 2)) * smoothstep(-0.03, 0.02, p[:, 2]) * top
        lift = lerp(0.12, 0.22, top) + 0.26 * front * (side0 < 0) + 0.18 * nearpart * (side0 < 0)
        P = grow(gr.f, gr.fs, p, n, L, comb, rise, lerp(0.012, 0.016, top), lay, lift, stiff=0.13, hug=0.5)
        P, own = clump(P, p + side0[:, None] * np.array([0.05, 0, 0]), 240, rng.uniform(0.30, 0.72, m), 1.4, rng)
        P = push_out(P, gr.f, gr.fs, 0.0009)
        k = 9
        w, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(*wid, m), tip=0.42), pick_tiles(rng, m, probs))
        out.append(dict(P=resample(trim_at_ears(P), k), width=w, tile=tile, root=i, roll=0.25))
    out.append(side_undercoat(gr, 57, 9, 1500))
    out.append(rim_hairs(gr, 49, lambda q, u: comb_across(q)))
    out.append(crown_patch(gr, 56, np.array([part_x * 0.8, 0.400, -0.022]), np.array([-0.55, -0.3, -1.0]), 0.052, 9, 0.0100))
    return out


FRONT = 1.5  # times the loft just behind the hairline in front


# How locks that frame the face fall on the left side, metres: over the corner of the forehead, along the cheekbone,
# in towards the jaw and out again
CURTAIN = np.array([(0.040, 0.3790, 0.096), (0.0560, 0.352, 0.092), (0.0660, 0.322, 0.0875), (0.0720, 0.292, 0.0830), (0.0755, 0.262, 0.0740), (0.0750, 0.235, 0.0680),
                    (0.0810, 0.205, 0.0660), (0.0850, 0.176, 0.0740), (0.0760, 0.148, 0.0870)])


def curtain(gr, seed, line, count, k, reach=(0.62, 1.0), wide=0.017, clumps=26, wid=(0.0034, 0.0066), deep=0.0075, tight=(0.35, 0.8), start=0.0015, swing=0.0, bangs=0.0):
    """Locks from behind the hairline in front that fall over the corners of the forehead and frame the face.

    `start` is how far from the parting they begin. `swing` bends them like hair that has been up: a thin lock that
    hangs straight looks like a wire. Such locks lie close to the head until the temple, or they start as small arches.
    `bangs` is how far in over the forehead they fall before they reach the cheekbone, metres.
    """
    from scipy.interpolate import CubicSpline
    i, rng = gr.roots(count, seed, where=lambda q: smoothstep(wide, 0.6 * wide, inside(q, gr.hairline)) * (q[:, 1] > 0.362) * (q[:, 2] > 0.045) * (np.abs(q[:, 0] - line(q)) > start))
    p, n, m = gr.p[i], gr.n[i], len(i)
    side = np.where(p[:, 0] >= line(p), 1.0, -1.0)
    # Those from the hairline itself run in front, the others behind them: one sheet, not a tangle
    v = np.clip(1 - inside(p, gr.hairline) / (0.44 * wide), -1, 1) + rng.normal(0, 0.18, m)
    out = np.abs(p[:, 0]) * np.sign(p[:, 0]) * side
    way = CURTAIN[None] * np.stack([side, side * 0 + 1, side * 0 + 1], 1)[:, None]
    along = np.linspace(0, 1, len(CURTAIN))[None, :]
    way[..., 0] -= side[:, None] * (0.0045 * v[:, None])
    way[..., 2] += np.where(v > 0, v, v * deep / 0.0075)[:, None] * lerp(0.003, 0.0075, along)
    way[..., 1] += v[:, None] * -0.003
    if bangs:
        in_ = np.interp(along, [0, 1 / 8, 2 / 8, 3 / 8, 4.5 / 8, 1], [0.5, 1, 1, 0.65, 0, 0]) * bangs * rng.uniform(0.35, 1.0, m)[:, None]
        way[..., 0] -= side[:, None] * in_
        way[..., 2] += 0.35 * in_
    way += rng.normal(0, 0.0011, way.shape) * (0.4 + along[..., None])
    knots = [np.concatenate([p[j][None], (p[j] + n[j] * (0.0022 if swing or bangs else 0.0055) + np.array([side[j] * 0.006, 0, 0.001]))[None], way[j][(way[j][:, 0] * side[j] > out[j] + 0.009)]]) for j in range(m)]
    P = np.stack([CubicSpline(arclen(q[None])[0], q)(np.linspace(0, arclen(q[None])[0, -1] * lerp(*reach, r), 60)) for q, r in zip(knots, rng.random(m))])
    P, _ = clump(P, p + side[:, None] * np.array([0.05, 0, 0]), clumps, rng.uniform(*tight, m), 1.3, rng)
    s = arclen(P)
    P = P + noise3(P, 13, seed + 1) * (0.0016 * smoothstep(0.02, 0.16, s))[..., None]
    P = P + rng.normal(0, 0.0016, (m, 1, 3)) * np.sin(np.minimum(s / 0.16, 1) * np.pi)[..., None]  # no two go quite the same way
    if swing or bangs:
        q = (0.300 - P[..., 1]) * 2 * np.pi / 0.085 + side[:, None] * 0.6 + 2.5 * noise3(P, 7, seed + 2)[..., 0]
        P = P + np.stack([side[:, None] * np.sin(q), 0 * q, 0.9 * np.cos(q)], -1) * ((swing or 0.0032) * smoothstep(0.335 if swing else 0.365, 0.250 if swing else 0.290, P[..., 1]))[..., None]
    P = push_out(P, gr.f, gr.fs, (0.0012 + (0.0030 + 0.0030 * rng.random((m, 1))) * smoothstep(0.0, 0.015, s) * (smoothstep(0.345, 0.315, P[..., 1]) if swing or bangs else 1)))
    wd, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(*wid, m), tip=0.35), pick_tiles(rng, m, MIXED), reach=0.021)
    # Over the temple they swing in one wide arc: a sharp bend there is a wire's
    # A bend where it meets the skin is a wire's too, so it is smoothed again clear of it
    wide_arc = smoothstep(0.255, 0.300, P[..., 1])[..., None] if swing else smoothstep(0.200, 0.255, P[..., 1])[..., None]
    P = lerp(smooth_path(P, 4), smooth_path(P, 30 if swing else 120), wide_arc)
    for _ in range(0 if swing else 4):
        P = push_out(P, gr.f, gr.fs, 0.0010 + 0.0020 * smoothstep(0.01, 0.04, arclen(P)))
        P = lerp(smooth_path(P, 2), smooth_path(P, 30), wide_arc)
    P = push_out(P, gr.f, gr.fs, 0.0008)
    # The foremost would hang alone before the others, with a wedge of bare skin behind it: the further forward, at any
    # height along the temple, the fewer are kept. At one fixed depth they would end along a ruler
    ok = np.ones(m, bool)
    if bangs:
        # Smoothed into one arc they hang like the strings of a harp, so each gets a slow wave of its own along the skin
        P, s = smooth_path(P, 12), arclen(P)
        own = rng.uniform(0.0010, 0.0026, (m, 1)) * np.sin(s * 2 * np.pi / rng.uniform(0.045, 0.085, (m, 1)) + rng.uniform(0, 2 * np.pi, (m, 1))) + rng.normal(0, 0.020, (m, 1)) * np.clip(s - 0.01, 0, 0.09)
        P = P + unit(np.cross(unit(np.gradient(P, axis=1)), gr.fs.grad(P))) * (own * smoothstep(0.005, 0.045, s) * smoothstep(0.372, 0.345, P[..., 1]))[..., None]
        P = push_out(P, gr.f, gr.fs, 0.0010)
        luck = rng.random(m)
        for y in (0.360, 0.335, 0.310, 0.290):
            at = np.abs(P[..., 1] - y).argmin(1)
            ahead = P[np.arange(m), at, 2] - 0.8 * np.abs(P[np.arange(m), at, 0])
            for sd in (-1, 1):
                ok &= (side != sd) | (luck > smoothstep(*np.quantile(ahead[side == sd], (0.10, 0.70)), ahead))
                row = np.flatnonzero(ok & (side == sd))
                row = row[np.argsort(-ahead[row])]
                while len(row) > 9 and ahead[row[0]] - ahead[row[6]] > 0.0035:
                    ok[row[0]], row = False, row[1:]
    return dict(falls=True, P=resample_bent(P, k)[ok], width=wd[ok], tile=tile[ok], root=i[ok], roll=0.25)


# Where hair that parts on the shoulder hangs, metres by height: height, then the edge towards the shoulder and the far
# edge. Behind, it falls straight from the widest point of the back of the head and just clears the back. Left to
# itself it bent in to the neck, landed on the slope behind the shoulder and slid out along it: a tail that kicked
# backwards in profile. In front, the edge towards the shoulder passes before it, or the locks end on top of it as
# bristles
BEHIND = np.array([(0.090, -0.094, -0.097), (0.108, -0.091, -0.101), (0.127, -0.080, -0.104), (0.140, -0.067, -0.105), (0.150, -0.057, -0.106), (0.160, -0.050, -0.106),
                   (0.175, -0.042, -0.107), (0.190, -0.035, -0.107), (0.205, -0.030, -0.106), (0.220, -0.027, -0.104), (0.265, -0.025, -0.100)])
BEFORE = np.array([(0.085, 0.072), (0.100, 0.064), (0.115, 0.055), (0.130, 0.049), (0.145, 0.040), (0.160, 0.028), (0.175, 0.012), (0.190, -0.004), (0.205, -0.016), (0.220, -0.024), (0.265, -0.025)])


def hang(P, m, sheet):
    """Lay the locks `m` into the sheet, in the order they have from front to back at each height."""
    y, z = P[m][..., 1], P[m][..., 2]
    at = np.linspace(0.07, 0.27, 41)
    row = [z[np.abs(y - a) < 0.006] for a in at]
    ends = np.array([np.percentile(q, [2, 98]) if len(q) > 60 else [np.nan, np.nan] for q in row])
    good = ~np.isnan(ends[:, 0])
    if not good.any():  # short locks end above it
        return P
    behind = sheet.shape[1] == 3
    near, far = (np.interp(y, at[good], ends[good, c]) for c in ((1, 0) if behind else (0, 1)))
    t = np.clip((z - near) / np.where(np.abs(far - near) < 0.005, 0.005 * np.sign(far - near), far - near), 0, None)
    want = lerp(np.interp(y, sheet[:, 0], sheet[:, 1]), np.interp(y, sheet[:, 0], sheet[:, 2]), np.minimum(t, 1) ** 1.5) if behind else lerp(np.maximum(np.interp(y, sheet[:, 0], sheet[:, 1]), near), far, t)
    out = P.copy()
    out[m, :, 2] = lerp(z, want, smoothstep(0.268, 0.215, y))
    return out


def long_style(gr, *, seed, part_x, part_bend, layers, ylen, rise, wave=None, clumps=170, k=14, curl_under=0.0,
               sweep=0.80, guard=1.0, tip=0.45, free_y=0.315, clump_amt=(0.35, 0.8), noise=0.10,
               drape=0.0, split=84, inward=0.22, crown=0.62, loft=0.011, together=None, flare=None, frame=0.0, bangs=0.0):
    """Hair that is parted, falls over the ears and hangs: bob, wavy, long.

    Hair lies on the head down to the ears and hangs from there. Measured on the outlines of 85 scanned women with
    their hair down, from the front and from the side, it stands 13 mm over the top of the skull, 13 to 19 mm beside
    the head from the crown down to the eyes, 27 at the nose and 44 at the mouth (medians, on the hair labels of their photos; the
    drawn hair is 5 mm wider than the locks, which the numbers here allow for). Ours hung 25 to 40 mm outside the
    temples in every version, wider than the hair of 85 women in a hundred: a box round the head, which is what made
    the women look deformed. A lock left the top sideways and kept its way while the skull curved off under it.
    So `lie` lays it back, `rise` is the thickness beside the ears, `crown` times that over the top, and `loft` is
    what the hair stands off the scalp from its roots on, half as much again just behind the hairline in front.

    Their hair also leans back as it falls: from the side its front edge is 4 mm behind the corner of the eye, 13 at
    the cheek and 25 at the mouth and jaw (those who wear it over the cheek at all). Ours hung straight down from the
    corner of the eye and hid the side of the face like the cheek pieces of a helmet.

    Waves set with a brush or an iron: `together` = (how far neighbours are out of step, how much of the wave goes in
    and out from the head). `flare(y)` is how far the hanging hair stands out from the neck, in metres, and `frame`
    lets the hair beside the face come that much further forward. `bangs`: see `curtain`.
    """
    out = []
    gr = gr.round

    def cushion(q):
        # most just behind the hairline in front, where hair rises before it is combed aside
        return loft * smoothstep(0.350, 0.392, q[:, 1]) * smoothstep(0.0, 0.012, inside(q, gr.hairline)) * lerp(1, FRONT, smoothstep(0.035, 0.065, q[:, 2]))

    def lie(q):
        return smoothstep(0.300, 0.330, q[:, 1])

    def front(y):
        return np.interp(y, [0.130, 0.185, 0.212, 0.236, 0.275, 0.300, 0.330], [0.110, 0.060, 0.044, 0.042, 0.055, 0.064, 0.072]) + frame * smoothstep(0.340, 0.290, y)

    def raised(P, lay):
        # Smoothing a lock flattens its start, so it is lifted again at the end: hair that takes centimetres to
        # reach the cushion leaves a valley five centimetres wide along the parting
        return push_out(P, gr.f, gr.fs, cushion(P.reshape(-1, 3)).reshape(P.shape[:2]) * (1 - np.exp(-arclen(P) / 0.003)) * (0.7 + 0.3 * lay))

    def line(q):
        # A parting drawn with a comb wanders a little: a straight one looks like a seam
        z = q[:, 2]
        return part_x + part_bend * np.sin(z * 45) + 0.0011 * np.sin(z * 210 + seed) + 0.0006 * np.sin(z * 520 + 2 * seed)

    def part_side(q):
        return np.tanh((q[:, 0] - line(q)) / lerp(0.0014, 0.045, smoothstep(0.056, 0.016, q[:, 2])))

    # The parting ends before the crown, where hair falls back over it: open all the way it cuts the head in two
    def off_part(q, gap):
        # No roots on the line itself: locks from both sides would close it like a zip
        d = np.abs(q[:, 0] - line(q))
        return ((d > gap * smoothstep(0.022, 0.050, q[:, 2])) | (q[:, 1] < 0.355)) * 1.0

    def where_it_parts(q):
        # Above the ear some falls forward and some back: more grows there, or the scalp shows in a stripe
        return 0.55 + 0.45 * np.exp(-(((q[:, 2] - 0.022) / 0.024) ** 2))

    def behind_part(q):
        return smoothstep(0.030, 0.012, np.abs(q[:, 0] - line(q))) * smoothstep(0.045, 0.028, q[:, 2]) * smoothstep(-0.040, -0.015, q[:, 2]) * (q[:, 1] > 0.38)

    def at_part(q):
        return off_part(q, 0.0006) * (np.abs(q[:, 0] - line(q)) < 0.0075) * (q[:, 1] > 0.355) * smoothstep(0.034, 0.048, q[:, 2])

    def at_edge(q):
        # Closest to the line, or its edge is ragged
        return at_part(q) * np.exp(-np.abs(q[:, 0] - line(q)) / 0.0018)

    # A close row of roots along the parting, and short ones below: a long lock is bare for its first centimetre
    layers = layers + [(1700, 0.0, 0.7, [1, 1, 1, 0, 0, 0, 0, 0], (0.0028, 0.0046)), (1700, 0.0, 0.35, [1, 1, 1, 0, 0, 0, 0, 0], (0.0026, 0.0040))]

    def body(q):
        # `rise` beside the head at the ears, `crown` of that over the top: hair from above lies over what grows below
        up = np.clip((q[:, 1] - 0.310) / 0.075, 0, 1)
        # Where the parting ends it rises slowly, or a tuft stands there
        off = smoothstep(0.004, 0.030, np.abs(q[:, 0] - line(q)))
        low = np.clip((q[:, 2] - lerp(-0.034, 0.006, off)) / lerp(0.056, 0.052, off), 0, 1)
        return lerp(1, lerp(crown, lerp(0.25, 0.40, off), low * low * (3 - 2 * low)), up)

    def lay_down(P):
        # Nothing stands out of the hair above the ears
        q = P.reshape(-1, 3)
        over = np.maximum(gr.f.val(q) - (0.0010 + np.maximum(cushion(q), rise * body(q)) + (0.5 * wave[0] if wave else 0)), 0) * lie(q)
        return smooth_path((q - gr.fs.grad(q) * over[:, None]).reshape(P.shape), 6)

    def combing(side0, fore):
        def comb(q, u):
            tp = smoothstep(0.340, 0.392, q[:, 1])
            fr = smoothstep(0.02, 0.09, q[:, 2])
            bk = lerp(smoothstep(0.0, -0.05, q[:, 2]), smoothstep(0.040, -0.035, q[:, 2]), 0.4 + 0.6 * tp)
            up = smoothstep(0.30, 0.34, q[:, 1])
            low = smoothstep(0.275, 0.200, q[:, 1])
            mid = smoothstep(0.045, 0.015, np.abs(q[:, 0]))
            # Over the forehead: sideways along the hairline until it is past the temple
            brow = fr * smoothstep(0.072, 0.050, np.abs(q[:, 0])) * smoothstep(0.325, 0.345, q[:, 1])
            d = v3(side0 * (1.15 * np.maximum(tp, brow) + 0.10) * (1 - 0.65 * bk),
                   (-0.55 - 1.2 * (1 - tp) - 0.9 * bk) * (1 - 0.62 * brow),
                   -(sweep * fr * up) - np.maximum((0.45 + 0.95 * mid) * bk, 1.4 * (1 - np.abs(side0)) ** 2) * tp + (fore(q) if callable(fore) else fore) * low)
            d[:, 0] -= np.sign(q[:, 0]) * inward * low * smoothstep(0.050, 0.075, np.abs(q[:, 0]))
            return unit(d) + noise3(q, 9, seed + 7) * noise * (0.4 + 0.6 * u[:, None])

        return comb

    for li, (cnt, lay_lo, lay_hi, probs, wid) in enumerate(layers):
        i, rng = gr.roots(cnt, seed + li, where=at_edge if li == len(layers) - 1 else at_part if li == len(layers) - 2 else lambda q: off_part(q, 0.0032) * where_it_parts(q))
        p, n = gr.p[i], gr.n[i]
        top, _ = region(p)
        m = len(i)
        side0 = part_side(p)
        parting, short = li >= len(layers) - 2, li == len(layers) - 1
        if parting:
            side0 = np.where(side0 >= 0, 1.0, -1.0)
        # In front of the crown the layers lie close: no hair comes from the front to cover the first locks of the
        # upper ones, and they stood over the rest as loose bows
        lay = rng.uniform(lay_lo, lay_hi, m) * lerp(1, 0.5, smoothstep(-0.035, 0.015, p[:, 2]) * (p[:, 1] > 0.38))
        # Locks from the end of the parting run back across those that fall to the side: they lie under them
        lay = lay * (1 - 0.6 * (1 - np.abs(side0)) ** 2 * smoothstep(0.0, 0.02, p[:, 2]) * (p[:, 1] > 0.38))
        yend = ylen(p, rng, m)
        # Length: over the scalp to where it leaves the head, then down to its end
        az = np.radians(azimuth(p))
        over = np.linalg.norm(p - np.stack([p[:, 0] * 0 + np.sign(side0) * 0.078, np.full(m, 0.31), p[:, 2]], 1), axis=1) * 1.12
        over = np.where(p[:, 1] < 0.315, 0, lerp(over, np.maximum(p[:, 1] - 0.31, 0) * 1.35, smoothstep(1.9, 2.6, az)))
        L = over + np.maximum(np.minimum(p[:, 1], 0.315) - yend, 0.012)
        baby = smoothstep(0, 0.008, gr.ins[i])
        # Below the jaw the front locks fall before the shoulder, the others behind it
        fore = np.where(np.degrees(az) < split, 0.80, -0.60) * drape
        L = L * lerp(0.55, 1, baby ** 0.5) * (1 + 0.14 * drape)
        if short:
            L = rng.uniform(0.020, 0.034, m)

        if frame:
            # The top of the shoulder runs across at z = -0.025. Hair parts there early, or it lands on it and lies down sideways
            fore = lambda q: drape * np.where(q[:, 2] > -0.025, 1.0, -0.30) * np.exp(-(((q[:, 2] + 0.025) / 0.040) ** 2))
        comb = combing(side0, fore)

        # Off the parting it stands up within a centimetre; short pieces there stay low
        lift = (0.10 if short else 0.06 + 0.42 * top * smoothstep(0.4, 0.9, np.abs(side0))) + rng.uniform(-0.03, 0.05, m)
        # Behind the end of the parting no hair lies in front of the roots. Seen from the front, hair that rises there
        # within a centimetre is a tuft of small loops, so it leans back and rises over five
        bare = behind_part(p)
        lift = lift * (1 - 0.8 * bare)
        P = grow(gr.f, gr.fs, p, n, L, comb, np.full(m, rise * (0.4 if short else 1)), lerp(lerp(0.020, 0.012, smoothstep(0.3, 0.8, np.abs(side0))), 0.050, bare), lay, lift, body=body, stiff=0.16, hug=0.55,
                 gravity=lambda q, s, u: 0.9 * smoothstep(0.34, 0.30, q[:, 1]), face_guard=guard, free_y=free_y, cushion=cushion, front=front, lie=lie)
        P = smooth_path(P, 30)
        key = p + side0[:, None] * np.array([0.05, 0, 0])
        P, own = clump(P, key, clumps, rng.uniform(*clump_amt, m) * (0.0 if parting else 1.0), 1.3, rng)
        s = arclen(P)
        if wave:
            amp, wl, start = wave
            T = unit(np.gradient(P, axis=1))
            G = gr.fs.grad(P)
            S = unit(np.cross(T, G))
            # The wave follows the height, not the length of each lock: neighbours swing together
            apart, out_and_in = together or (4.6, 0.35)
            ph = apart * noise3(P * np.array([1.0, 0.35, 1.0]), 9, seed + 9)[..., 0] + rng.normal(0, 0.35 if together is None else 0.16, (m, 1))
            a = amp * smoothstep(start, start + 0.09, s) * rng.uniform(0.75, 1.2, (m, 1))
            q = 2 * np.pi * (0.40 - P[..., 1]) / wl + ph
            P = P + S * (a * np.sin(q))[..., None] + G * (a * out_and_in * (1 + np.cos(q)))[..., None]
        if curl_under:
            u = s / s[:, -1:]
            hor = P - np.array([0, 0, 0.012])
            hor[..., 1] = 0
            P = P - unit(hor) * (curl_under * smoothstep(0.72, 1.0, u) ** 1.4)[..., None]
        if flare:
            away = unit((P - np.array([0, 0, 0.004])) * [1, 0, 1])
            # not in front, where it would open a gap beside the cheek and show the ear
            P = P + away * (flare(P[..., 1]) * smoothstep(0.03, 0.12, s) * (0.25 + 0.75 * lay[:, None]) * lerp(1, 0.15, smoothstep(0.015, 0.050, P[..., 2])))[..., None]
        P = P + noise3(P, 13, seed + li + 60) * (0.0018 * smoothstep(0.02, 0.16, s))[..., None]
        P = guard_face(P, 1.0, front) if guard else P
        P = push_out(P, gr.f, gr.fs, 0.0010 + 0.0014 * rng.random((m, 1)) * smoothstep(0, 0.02, s))
        P = lay_down(P)
        if frame:
            # The front edge falls in against the cheek. Hanging as far out as the ear, it leaves a gap where the ear shows
            q = P.reshape(-1, 3)
            near = smoothstep(0.026, 0.050, q[:, 2]) * smoothstep(0.325, 0.295, q[:, 1]) * smoothstep(0.185, 0.225, q[:, 1])
            over = np.maximum(gr.f.val(q) - 0.0025, 0) * 0.75 * near
            P = smooth_path((q - gr.fs.grad(q) * over[:, None]).reshape(P.shape), 8)
            back = P[np.arange(m), np.abs(P[..., 1] - 0.205).argmin(1), 2] < -0.025
            P = smooth_path(hang(hang(P, back, BEHIND), ~back, BEFORE), 6)
            # Hair that still lands on top of the shoulder ends well above it, inside the rest. Laid out over the
            # shoulder, or cut where it meets it, it was a row of bristles
            q = P.reshape(-1, 3)
            on = ((gr.f.val(q) < 0.0045) & (q[:, 1] < 0.180) & (np.abs(q[:, 0]) > 0.055) & (q[:, 2] < 0.045)).reshape(P.shape[:2])
            stop = np.where(on.any(1), np.maximum(on.argmax(1), 8) * rng.uniform(0.50, 0.78, m), P.shape[1] - 1)
            # and none hangs below its own length, or turns up on the chest
            low = P[..., 1] < yend[:, None]
            low[:, 1:] |= (np.diff(P[..., 1], axis=1) > -0.35 * np.linalg.norm(np.diff(P, axis=1), axis=-1)) & (P[:, 1:, 1] < 0.170) & (P[:, 1:, 2] > 0)
            stop = np.where(low.any(1), np.minimum(stop, np.maximum(low.argmax(1), 8)), stop)
            at = np.linspace(0, 1, P.shape[1])[None] * stop[:, None]
            lo = np.minimum(at.astype(int), P.shape[1] - 2)
            row = np.arange(m)[:, None]
            P = lerp(P[row, lo], P[row, lo + 1], (at - lo)[..., None])
        wd, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(*wid, m), tip=tip), pick_tiles(rng, m, probs), reach=0.008 if parting else 0.021)
        # Nor may a single lock stand up out of the parting
        over_part = (np.abs(P[..., 0] - part_x) < 0.016) & (P[..., 1] > 0.39) & (P[..., 2] > 0.040) & (gr.f.val(P.reshape(-1, 3)).reshape(P.shape[:2]) > 0.0050 + cushion(P.reshape(-1, 3)).reshape(P.shape[:2]) + 0.9 * np.abs(P[..., 0] - part_x))
        # nor run along it
        D, mid = np.diff(P, axis=1), (P[:, 1:] + P[:, :-1]) / 2
        step = np.linalg.norm(D, axis=-1)
        along = (np.abs(mid[..., 0] - part_x) < 0.028) & (mid[..., 1] > 0.385) & (mid[..., 2] > 0.040) & (np.abs(D[..., 0]) < 0.6 * step)
        ok = ~stray(P, gr.hairline) & ~over_part.any(1) & ((step * along).sum(1) < 0.012)
        out.append(dict(P=raised(resample(smooth_path(P, 4), k), lay[:, None])[ok], width=wd[ok], tile=tile[ok], root=i[ok], roll=0.28))

    # An undercoat where no hair comes from in front to cover the roots: behind the hairline, beside the parting and
    # where it ends. The locks above stand off the scalp there, and between them the scalp showed through a few dark
    # strands: a hairline going bald. These lie flat under them
    def bare(q):
        near = np.abs(q[:, 0] - line(q))
        return off_part(q, 0.0016) * np.maximum.reduce([
            smoothstep(0.026, 0.012, inside(q, gr.hairline)), smoothstep(0.018, 0.006, near) * (q[:, 1] > 0.355) * smoothstep(-0.045, -0.020, q[:, 2]),
            np.exp(-((near / 0.030) ** 2)) * smoothstep(0.045, 0.020, q[:, 2]) * smoothstep(-0.050, -0.025, q[:, 2]) * (q[:, 1] > 0.38)])

    i, rng = gr.roots(2000, seed + 14, where=bare)
    p, m = gr.p[i], len(i)
    P = grow(gr.f, gr.fs, p, gr.n[i], rng.uniform(0.026, 0.048, m), combing(part_side(p), 0), np.full(m, 0.0030), 0.010, 0.5 * rng.random(m), rng.uniform(0.02, 0.08, m), stiff=0.16, hug=0.55)
    P = push_out(smooth_path(P, 6), gr.f, gr.fs, 0.0007)
    ok = ~stray(P, gr.hairline)
    wd, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(0.0030, 0.0050, m), tip=0.5), pick_tiles(rng, m, DENSE), reach=0.012)
    out.append(dict(P=resample(P, k)[ok], width=wd[ok], tile=tile[ok], root=i[ok], roll=0.25))

    def edge(q, u):
        # At the mouth of the parting they go back, some to this side and some to that: combed straight apart they
        # leave a clean gap with a row of spikes on either side
        sd = np.tanh((q[:, 0] - line(q)) / 0.008 + 0.6 * noise3(q, 60, seed + 72)[:, 0] + 0.5 * noise3(q, 400, seed + 73)[:, 0]) * smoothstep(-0.02, 0.02, q[:, 2]) + part_side(q) * smoothstep(0.02, -0.02, q[:, 2])
        bk, mid = smoothstep(0.0, -0.05, q[:, 2]), np.exp(-(((q[:, 0] - line(q)) / 0.016) ** 2)) * smoothstep(0.02, 0.05, q[:, 2])
        return v3(sd * (1 - 0.35 * mid), lerp(-0.35 - bk, 0.35, mid), -0.55 - 0.5 * mid) + noise3(q, 30, seed + 71) * 0.35

    out.append(rim_hairs(gr, seed + 8, edge))
    if frame:
        out.append(curtain(gr, seed + 20, line, 900, k, reach=(0.86, 1.0), wide=0.024, clumps=60, wid=(0.0040, 0.0076), deep=0.020, tight=(0.1, 0.45), bangs=bangs))

    # Single hairs from the parting itself, to either side: without them its edge is a row of teeth
    i, rng = gr.roots(2000, seed + 12, where=lambda q: at_part(q) * (np.abs(q[:, 0] - line(q)) < 0.0035) * (inside(q, gr.hairline) > 0.013))
    m = len(i)
    way = np.where(gr.p[i, 0] - line(gr.p[i]) + rng.normal(0, 0.0022, m) >= 0, 1.0, -1.0)
    own = rng.normal(0, 0.22, (m, 3))
    P = grow(gr.f, gr.fs, gr.p[i], gr.n[i], rng.uniform(0.010, 0.024, m), lambda q, u: v3(way * 1.0, -0.15, -0.35) + own, np.full(m, 0.0016), 0.008, rng.random(m), rng.uniform(0.02, 0.10, m), stiff=0.15, hug=0.5)
    out.append(dict(P=resample(push_out(P, gr.f, gr.fs, 0.0008), k), width=card_width(k, rng.uniform(0.0008, 0.0017, m), root=1, tip=0.6), tile=np.full(m, 6), root=i, roll=0.2))
    # It lies in the hair around it and rises as slowly: standing on top it was a comb of small loops seen from the front
    # Laid out 10 to 14 mm off the scalp, where the hair around it has 1 to 9, it got four times the light and showed
    # from behind as pale streaks that ended in the middle of the head
    patch = crown_patch(gr, seed + 9, np.array([part_x * 0.6, 0.406, -0.004]), np.array([0.0, -0.4, -1.0]), 0.095, k, 0.35 * rise, reach=0.024, lam=0.045, body=body,
                        cushion=lambda q: 0.35 * cushion(q),
                        low=lambda q: lerp(LOW, 1, smoothstep(0.010, -0.014, q[:, 2])))  # its front row stands against the sky: those locks lie down at once
    P = lay_down(patch['P'])
    out.append(patch | dict(P=push_out(P, gr.f, gr.fs, 0.0012)))
    return [l if "vi" in l else l | dict(vi=gr.vi[l['root']]) for l in out]  # the roots are those of the round hairline


def style_classicBob(gr):
    def ylen(p, rng, m):
        # Even line at the jaw, a touch longer in front
        return 0.196 - 0.010 * smoothstep(-0.02, 0.08, p[:, 2]) + rng.normal(0, 0.0022, m) + 0.010 * (rng.random(m) < 0.12) * rng.random(m)

    return long_style(gr, seed=71, part_x=0.022, part_bend=0.0015, ylen=ylen, rise=0.0130, curl_under=0.010, k=12, tip=0.62,
                      clump_amt=(0.15, 0.55), noise=0.05, clumps=210,
                      layers=[(1700, 0.0, 0.5, DENSE, (0.0085, 0.0115)), (1500, 0.4, 1.0, MIXED, (0.0055, 0.0085)),
                              (420, 0.7, 1.15, AIRY, (0.0030, 0.0050))])


def style_mediumWavy(gr):
    def ylen(p, rng, m):
        return 0.142 + 0.030 * rng.random(m) ** 2 + 0.014 * smoothstep(0.03, 0.10, p[:, 2]) * rng.random(m)

    return long_style(gr, seed=81, part_x=0.010, part_bend=0.0030, ylen=ylen, rise=0.0120, wave=(0.0105, 0.078, 0.050), k=20, inward=0.30,
                      clumps=95, clump_amt=(0.50, 0.90), layers=[
                          (1600, 0.0, 0.5, DENSE, (0.0085, 0.0115)), (1500, 0.4, 1.0, MIXED, (0.0055, 0.0085)),
                          (480, 0.6, 1.0, AIRY, (0.0028, 0.0048))])


def style_longLayered(gr):
    def ylen(p, rng, m):
        # Layers: shorter pieces frame the face, the longest lie behind
        fr = smoothstep(0.02, 0.09, p[:, 2])
        base = 0.076 + 0.045 * rng.random(m) ** 2.2
        return lerp(base, 0.082 + 0.085 * rng.random(m) ** 1.4, fr * 0.8)

    return long_style(gr, seed=91, part_x=-0.004, part_bend=0.0020, ylen=ylen, rise=0.0130, wave=(0.0045, 0.120, 0.110), k=18, drape=1.0, inward=0.50,
                      clumps=150, clump_amt=(0.35, 0.85), tip=0.36, layers=[
                          (1700, 0.0, 0.5, DENSE, (0.0088, 0.0120)), (1700, 0.4, 1.0, MIXED, (0.0056, 0.0088)),
                          (520, 0.6, 1.0, AIRY, (0.0028, 0.0048))])




def style_softWaves(gr):
    def ylen(p, rng, m):
        # Long, with shorter pieces beside the face
        fr = smoothstep(0.02, 0.09, p[:, 2])
        return lerp(0.072 + 0.040 * rng.random(m) ** 2, 0.100 + 0.060 * rng.random(m) ** 1.3, fr * 0.7)

    def flare(y):
        # Fullest at the ears
        return np.interp(y, [0.10, 0.16, 0.20, 0.235, 0.275, 0.310, 0.345], [-0.012, -0.008, -0.003, 0.010, 0.022, 0.017, 0.002])

    return long_style(gr, seed=121, part_x=0.024, part_bend=0.0020, ylen=ylen, rise=0.0140, wave=(0.0110, 0.092, 0.070), k=22, drape=1.9, inward=0.45, free_y=0.262,
                      together=(1.5, 0.75), flare=flare, frame=0.012, bangs=0.006, clumps=120, clump_amt=(0.45, 0.88), tip=0.20, layers=[
                          (1700, 0.0, 0.5, DENSE, (0.0088, 0.0120)), (1700, 0.4, 1.0, MIXED, (0.0056, 0.0088)),
                          (420, 0.6, 1.0, AIRY, (0.0028, 0.0048))])


def style_highBun(gr):
    out = []
    knot = np.array([0.0, 0.402, -0.024])
    for _ in range(6):
        knot = knot - gr.f.val(knot[None])[0] * gr.fs.grad(knot[None])[0]
    BUN_AX = gr.fs.grad(knot[None])[0]
    knot = knot + BUN_AX * 0.004
    BUN_C = knot + BUN_AX * 0.0125
    for seed, cnt, lay_lo, lay_hi, probs, wid in [
        (101, 1500, 0.0, 0.5, DENSE, (0.0066, 0.0090)),
        (102, 1700, 0.35, 1.0, MIXED, (0.0040, 0.0066)),
    ]:
        # Hair drawn back shows how it thins out towards the skin: a full edge looks like a fringe
        i, rng = gr.roots(cnt, seed, edge=0.014, edge_min=0.03)
        p, n = gr.p[i], gr.n[i]
        m = len(i)
        base = p - knot
        dist = np.linalg.norm(base, axis=1)
        L = np.maximum(dist * 1.12 - 0.006, 0.012) * rng.uniform(0.93, 1.0, m)
        lay = rng.uniform(lay_lo, lay_hi, m)

        def comb(q, u):
            return unit(knot - q) + noise3(q, 16, 104) * 0.05

        P = grow(gr.f, gr.fs, p, n, L, comb, np.full(m, 0.0046), 0.030, lay, np.full(m, 0.10), stiff=0.2, hug=0.8)
        P, own = clump(P, p, 240, rng.uniform(0.15, 0.5, m), 1.5, rng)
        P = push_out(P, gr.f, gr.fs, 0.0008)
        k = 9
        w, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(*wid, m), root=0.7, tip=0.7), pick_tiles(rng, m, probs))
        out.append(dict(P=resample(P, k), width=w, tile=tile, root=i, roll=0.15))

    # A close row of fine locks along the hairline, where pulled-back hair shows every root
    i, rng = gr.roots(1500, 110, where=lambda q: (inside(q) < 0.020) * 1.0, edge=0.011, edge_min=0.10)
    m = len(i)
    p, n = gr.p[i], gr.n[i]
    L = np.maximum(np.linalg.norm(p - knot, axis=1) * 1.05 - 0.010, 0.012) * rng.uniform(0.45, 0.95, m)
    P = grow(gr.f, gr.fs, p, n, L, comb, np.full(m, 0.0034), 0.030, rng.random(m), np.full(m, 0.06), stiff=0.2, hug=0.8)
    out.append(dict(P=resample(push_out(P, gr.f, gr.fs, 0.0007), 9), width=card_width(9, rng.uniform(0.0024, 0.0042, m), root=0.25, tip=0.5),
                    tile=pick_tiles(rng, m, [0, 0, 0, 0, 1, 1, 2, 0]), root=i, roll=0.12))
    out.append(rim_hairs(gr, 109, hang_free(comb), wander=1.9, tuft=0.12, bent=14, long=(0.008, 0.034), burn=(0.005, 0.014), nape=(0.005, 0.013)))

    # Loose hair along the hairline and at the nape
    near = lambda q: (inside(q) < 0.012) * (q[:, 2] < 0.070) * 1.0
    i, rng = gr.roots(110, 105, where=near, edge=0.003, edge_min=0.6)
    p, n = gr.p[i], gr.n[i]
    m = len(i)

    def loose(q, u):
        bk = smoothstep(0.0, -0.04, q[:, 2])[:, None]
        return unit(knot - q) * (0.8 - 0.4 * bk) + v3(np.sign(q[:, 0]) * 0.3, -0.75, 0.0) + noise3(q, 30, 107) * 0.8

    P = grow(gr.f, gr.fs, p, n, rng.uniform(0.012, 0.034, m), loose, np.full(m, 0.005), 0.012, rng.random(m), rng.uniform(0.2, 0.5, m), stiff=0.12, hug=0.1)
    out.append(dict(P=resample(push_out(P, gr.f, gr.fs, 0.0008), 7), width=card_width(7, rng.uniform(0.0024, 0.0040, m), tip=0.4),
                    tile=np.full(m, 6), root=i, roll=0.4))

    # The bun: locks wound round an oblate knot, in crossing turns
    e1 = unit(np.cross(BUN_AX, [1.0, 0, 0]))
    e2 = np.cross(BUN_AX, e1)
    rng = np.random.default_rng(108)
    for cnt, r_lo, r_hi, probs, wid in [(210, 0.70, 0.93, DENSE, (0.0085, 0.0115)), (330, 0.93, 1.06, MIXED, (0.0050, 0.0085)), (70, 1.04, 1.14, AIRY, (0.0026, 0.004))]:
        m = cnt
        a0 = rng.random(m) * 2 * np.pi
        turn = rng.uniform(1.3, 2.6, m)
        lat0 = np.arcsin(rng.uniform(-0.75, 0.98, m))
        tilt = rng.normal(0.30, 0.16, m)
        u = np.linspace(0, 1, 11)[None]
        ang = a0[:, None] + turn[:, None] * u
        lat = lat0[:, None] + tilt[:, None] * np.sin(u * np.pi * 1.1 - 0.4)
        lat = np.clip(lat, -1.0, 1.45)
        # Three broad twisted ropes give the knot its relief
        rope = 1 + 0.060 * np.sin(3 * lat + 1.0 * ang + 0.6) + 0.018 * np.sin(9 * lat + 2 * ang)
        r = rng.uniform(r_lo, r_hi, m)[:, None] * rope
        rad = 0.0295 * np.cos(lat) * r
        hgt = 0.0215 * np.sin(lat) * r
        P = BUN_C + rad[..., None] * (np.cos(ang)[..., None] * e1 + np.sin(ang)[..., None] * e2) + hgt[..., None] * BUN_AX
        crown = np.argmin(((gr.p - knot) ** 2).sum(1))
        out.append(dict(P=P, width=card_width(11, rng.uniform(*wid, m), root=0.6, tip=0.55), tile=pick_tiles(rng, m, probs),
                        root=np.full(m, crown), roll=0.12, center=BUN_C))
    return out


def knot_of_hair(gr, seed, at, axis, size, k=11, layers=((210, 0.70, 0.93, "DENSE", (0.0085, 0.0115)), (330, 0.93, 1.06, "MIXED", (0.0050, 0.0085)), (90, 1.02, 1.16, "AIRY", (0.0026, 0.004)))):
    """Locks wound round an oblate knot `size` = (radius, height), in crossing turns."""
    e1 = unit(np.cross(axis, [1.0, 0, 0]))
    e2 = np.cross(axis, e1)
    rng = np.random.default_rng(seed)
    near = np.argmin(((gr.p - at) ** 2).sum(1))
    out = []
    for m, r_lo, r_hi, probs, wid in layers:
        u = np.linspace(0, 1, k)[None]
        ang = rng.random(m)[:, None] * 2 * np.pi + rng.uniform(1.3, 2.6, m)[:, None] * u
        lat = np.clip(np.arcsin(rng.uniform(-0.75, 0.98, m))[:, None] + rng.normal(0.30, 0.16, m)[:, None] * np.sin(u * np.pi * 1.1 - 0.4), -1.0, 1.45)
        r = rng.uniform(r_lo, r_hi, m)[:, None] * (1 + 0.075 * np.sin(2 * lat + 1.0 * ang + 0.6) + 0.018 * np.sin(9 * lat + 2 * ang))
        rad, hgt = size[0] * np.cos(lat) * r, size[1] * np.sin(lat) * r
        P = at + rad[..., None] * (np.cos(ang)[..., None] * e1 + np.sin(ang)[..., None] * e2) + hgt[..., None] * axis
        out.append(dict(P=P, width=card_width(k, rng.uniform(*wid, m), root=0.6, tip=0.55), tile=pick_tiles(rng, m, globals()[probs]), root=np.full(m, near), roll=0.12, center=at))
    return out


def style_lowBun(gr):
    """Parted in the middle, drawn softly over the ears into a knot in the neck, with loose locks beside the face."""
    out, gr = [], gr.round
    # The knot sits under the back of the head
    at = np.array([0.0, 0.262, -0.075])
    for _ in range(8):
        at = at - gr.f.val(at[None])[0] * gr.fs.grad(at[None])[0]
    axis = unit(gr.fs.grad(at[None])[0] * [0, 1, 1])
    at = at + axis * 0.016
    k = 12

    def line(q):
        z = q[:, 2]
        # It wanders less than one under hair that rises: seen from the front the length of the line is foreshortened
        return 0.004 + 0.0006 * np.sin(z * 150 + 3) + 0.0003 * np.sin(z * 520 + 6)

    def side_of(q):
        return np.tanh((q[:, 0] - line(q)) / lerp(0.0014, 0.030, smoothstep(0.030, -0.030, q[:, 2])))

    def body(q):
        # Full over the top and behind, close at the temples
        return lerp(0.42, 1.05, smoothstep(0.322, 0.375, q[:, 1]) * smoothstep(0.090, 0.040, q[:, 2])) * lerp(1, lerp(0.58, 1, smoothstep(0.001, 0.034, np.abs(q[:, 0] - line(q)))), smoothstep(-0.020, 0.030, q[:, 2]))

    def comb(q, u):
        # Down beside the parting first, then back over the top of the ear to the knot
        to = unit(at - q)
        sd = np.where(np.abs(side_of(q)) > 0.05, np.sign(side_of(q)), 1.0)
        front = smoothstep(-0.040, 0.055, q[:, 2])
        # Combed straight out from the parting, then back: a lock starts with an edge across its own way, and forty
        # degrees askew each made a tooth of a saw along the line
        at_part = smoothstep(0.012, 0.003, np.abs(q[:, 0] - line(q))) * (q[:, 1] > 0.355) * smoothstep(0.004, 0.018, inside(q, gr.hairline))
        down = v3(sd * (0.85 * smoothstep(0.345, 0.395, q[:, 1]) + 0.12), -0.95 * np.ones(len(q)), -0.72 * (1 - at_part))
        above = smoothstep(0.300, 0.330, q[:, 1])
        return unit(lerp(to, unit(down), (front * above)[:, None])) + noise3(q, 12, 134) * 0.07

    def off(q):
        # In front of the ear mostly the hairs of `rim_hairs`: long ones from there lay across the ear
        burn = smoothstep(0.306, 0.290, q[:, 1]) * smoothstep(0.012, 0.030, q[:, 2])
        return ((np.abs(q[:, 0] - line(q)) > 0.0005 * smoothstep(-0.030, 0.0, q[:, 2])) | (q[:, 1] < 0.355)) * (1 - 0.85 * burn)

    def length(p):
        d = np.linalg.norm(p - at, axis=1)
        return np.maximum(d * lerp(1.10, 1.34, smoothstep(0.0, 0.09, p[:, 2])) - 0.012, 0.012)

    for seed, cnt, lay_lo, lay_hi, probs, wid, where in [
        (131, 1900, 0.0, 0.5, DENSE, (0.0066, 0.0092), off), (132, 1900, 0.35, 1.0, MIXED, (0.0042, 0.0070), off),
        (133, 1300, 0.0, 0.5, MIXED, (0.0026, 0.0042), lambda q: off(q) * np.maximum(np.exp(-np.abs(q[:, 0] - line(q)) / 0.004) * (q[:, 1] > 0.355), smoothstep(0.014, 0.006, inside(q, gr.hairline)))),
        (134, 2200, 0.0, 0.3, [1, 1, 1, 0, 0, 0, 0, 0], (0.0013, 0.0022), lambda q: off(q) * np.exp(-np.abs(q[:, 0] - line(q)) / 0.0014) * (q[:, 1] > 0.355) * smoothstep(-0.050, -0.020, q[:, 2]))]:
        # The last row is short: each hair of a long lock starts somewhere in its first centimetre and leaves the line bare
        short = seed == 134
        i, rng = gr.roots(cnt, seed, where=where, edge=0.009, edge_min=0.12)
        p, n, m = gr.p[i], gr.n[i], len(i)
        P = grow(gr.f, gr.fs, p, n, rng.uniform(0.016, 0.026, m) if short else length(p) * rng.uniform(0.94, 1.0, m), comb, np.full(m, 0.0098), 0.024, rng.uniform(lay_lo, lay_hi, m), rng.uniform(0.06, 0.22, m), stiff=0.2, hug=0.7, body=body)
        # None starts on the parting: `strandHair.js` spreads the roots of a lock back by up to a third of its width, so
        # a wide one must begin further out, or the line is broken by hairs that cross it
        wide = rng.uniform(*wid, m)
        d = np.abs(p[:, 0] - line(p))
        gap = np.maximum(0.0010 + (0.0005 if short else 0.24 * wide) + 0.0003 * rng.random(m) - d, 0) * (p[:, 1] > 0.355) * smoothstep(-0.045, -0.030, p[:, 2])
        P[..., 0] += (np.sign(p[:, 0] - line(p)) * gap)[:, None] * np.exp(-arclen(P) / 0.010)
        # The ends run into the knot
        u = np.linspace(0, 1, P.shape[1])[None, :, None]
        if not short:
            P = P + (at + rng.normal(0, 0.007, (m, 1, 3)) - P[:, -1:]) * smoothstep(0.72, 1.0, u) * 0.9
        # Locks at the parting keep apart: gathered in tufts they open it into a row of teeth
        P, _ = clump(P, p, 200, rng.uniform(0.15, 0.55, m) * (1 if seed < 133 else 0) * smoothstep(0.002, 0.014, np.abs(p[:, 0] - line(p)) + (p[:, 1] < 0.355)), 1.4, rng)
        s = arclen(P)
        P = P + unit(np.cross(unit(np.gradient(P, axis=1)), gr.fs.grad(P))) * (0.0016 * np.sin(s * 2 * np.pi / 0.055 + 5 * noise3(p, 14, seed)[:, :1]) * smoothstep(0.01, 0.05, s))[..., None]
        # Tucked behind the ear: it passes over the top of it and goes down behind
        # and each at its own distance behind it: together they ended in an upright wall
        off_ear = 0.022 - 0.013 * rng.random((m, 1))
        ear = smoothstep(0.058, 0.068, np.abs(P[..., 0])) * smoothstep(-0.016 - off_ear, -off_ear, P[..., 2]) * smoothstep(0.045, 0.022, P[..., 2])
        # not all at one height behind it, or the hair ends there in a straight line
        P[..., 1] += ear * np.maximum(0.3150 - 0.022 * rng.random((m, 1)) * smoothstep(-0.006, -0.026, P[..., 2]) - P[..., 1], 0)
        P = smooth_path(P, 10)
        q = P.reshape(-1, 3)
        close = smoothstep(0.345, 0.325, q[:, 1]) * smoothstep(-0.060, -0.035, q[:, 2])
        P = (q - gr.fs.grad(q) * (np.maximum(gr.f.val(q) - 0.0035, 0) * close)[:, None]).reshape(P.shape)
        P = push_out(smooth_path(P, 4), gr.f, gr.fs, 0.0008)
        w, tile = soften_edge(gr, i, rng, card_width(k, wide, root=0.7, tip=0.7), pick_tiles(rng, m, probs), reach=0.015)
        if short:
            w[:, 0] *= 0.3  # as hairline: each hair has its own start, or every lock is a tooth
        # None slips out over the forehead: that is for the loose locks
        ok = ~((inside(P, gr.hairline) < -0.0012) & (P[..., 2] > 0.050) & (P[..., 1] > 0.325)).any(1)
        out.append(dict(P=resample(P, k)[ok], width=w[ok], tile=tile[ok], root=i[ok], roll=0.15))

    def fine(q, u):
        # At the mouth of the parting they go back a little: straight to the side they stand on end there
        mouth = np.exp(-(((q[:, 0] - line(q)) / 0.022) ** 2)) * smoothstep(0.02, 0.05, q[:, 2])
        return comb(q, u) + mouth[:, None] * np.array([0.0, 0.22, -0.25]) + noise3(q, 30, 139) * 0.18

    out.append(rim_hairs(gr, 135, hang_free(fine), bent=22, tuft=0.15, burn=(0.005, 0.014), nape=(0.005, 0.013)))
    # Single hairs beside the parting, to either side: its edge is soft, or it looks like a zip from the front. They are
    # drawn out to a point, which `strandHair.js` takes as hairline: light at the root, each with its own start
    i, rng = gr.roots(3400, 141, where=lambda q: (np.abs(q[:, 0] - line(q)) < 0.0036) * (q[:, 1] > 0.355) * smoothstep(-0.050, -0.030, q[:, 2]))
    m = len(i)
    x = gr.p[i, 0] - line(gr.p[i])
    way = np.where(x >= 0, 1.0, -1.0)
    own = rng.normal(0, 0.20, (m, 3))
    P = grow(gr.f, gr.fs, gr.p[i], gr.n[i], rng.uniform(0.010, 0.020, m), lambda q, u: v3(way * 1.0, -0.2, -0.30) + own, np.full(m, 0.0016), 0.008, rng.random(m), rng.uniform(0.02, 0.10, m), stiff=0.15, hug=0.5)
    P[..., 0] += (way * np.maximum(0.0007 + 0.0011 * rng.random(m) - np.abs(x), 0))[:, None]
    ok = (inside(P, gr.hairline) > 0).all(1)
    fine_w = card_width(k, rng.uniform(0.0009, 0.0018, m), root=1, tip=0.6)
    fine_w[:, 0] *= 0.3
    out.append(dict(P=resample(push_out(P, gr.f, gr.fs, 0.0008), k)[ok], width=fine_w[ok], tile=np.full(m, 6)[ok], root=i[ok], roll=0.2))
    # Loose: a thin lock from behind the hairline on either side
    out.append(curtain(gr, 136, line, 420, k, reach=(0.42, 0.80), wide=0.014, clumps=24, wid=(0.0030, 0.0052), tight=(0.10, 0.45), start=0.026, swing=0.0045))
    knot = knot_of_hair(gr, 140, at + axis * 0.004, axis, (0.036, 0.024), k)
    return [l if "vi" in l else l | dict(vi=gr.vi[l["root"]]) for l in out + knot]


def style_curls(gr):
    """Natural curls worn free: springs that grow out from the head and hang under their own weight, fullest at the ears."""
    out, gr = [], gr.round
    k = 30
    ball = np.array([0.0, 0.318, -0.008])

    def full(q):
        # How far the outline stands off the scalp: less over the top, most from the ears to the jaw
        return np.interp(q[:, 1], [0.20, 0.26, 0.31, 0.36, 0.40], [0.044, 0.052, 0.050, 0.042, 0.034]) * lerp(1, 0.62, smoothstep(0.045, 0.090, q[:, 2]))

    def off(q):
        return 1.0

    for li, (cnt, lay_lo, lay_hi, probs, wid, turn, wl) in enumerate([
        (1500, 0.05, 0.45, DENSE, (0.0066, 0.0090), (0.0030, 0.0050), (0.020, 0.028)),
        (1900, 0.35, 0.85, MIXED, (0.0046, 0.0070), (0.0036, 0.0062), (0.019, 0.028)),
        (1300, 0.75, 1.05, MIXED, (0.0032, 0.0054), (0.0034, 0.0062), (0.017, 0.026))]):
        i, rng = gr.roots(cnt, 151 + li, edge=0.008, edge_min=0.35)
        p, n, m = gr.p[i], gr.n[i], len(i)
        lay = rng.uniform(lay_lo, lay_hi, m)
        out_way = unit((p - ball) * [1.0, 0.9, 1.0])
        # Beside the face it falls back and out, not over the eyes
        fr = smoothstep(0.050, 0.095, p[:, 2])
        out_way = unit(out_way + v3(np.sign(p[:, 0]) * smoothstep(0.004, 0.030, np.abs(p[:, 0])) * 0.9 * fr, 0.35 * fr, -0.55 * fr))
        far = full(p) * lay
        fall = rng.uniform(0.030, 0.070, m) * lerp(1.0, 0.45, smoothstep(0.35, 0.40, p[:, 1])) * lerp(1, 0.8, fr) + 0.012
        u = np.linspace(0, 1, 60)[None, :]
        side = unit(out_way * [1, 0, 1])
        rise = np.sin(np.minimum(u * 1.9, 1) * np.pi / 2)
        P = p[:, None] + n[:, None] * (0.004 * np.minimum(u * 8, 1))[..., None] + out_way[:, None] * (far[:, None] * rise)[..., None] \
            + np.array([0, -1.0, 0]) * (fall[:, None] * smoothstep(0.15, 1.0, u) ** 1.15)[..., None] + side[:, None] * (0.010 * u ** 2)[..., None]
        P, own = clump(P, P[:, 40], 330, rng.uniform(0.55, 0.92, m), 0.7, rng)
        P = guard_face(P, 1.0, lambda y: np.interp(y, [0.13, 0.20, 0.25, 0.30, 0.34], [0.075, 0.056, 0.052, 0.062, 0.078]))
        s = arclen(P)
        # The spring: neighbours of a tuft share its phase, so tufts read as curls
        T = unit(np.gradient(P, axis=1))
        A = unit(np.cross(T, np.array([0.31, 0.22, 0.92])))
        B = np.cross(T, A)
        ph = (np.random.default_rng(9).random(4000) * 2 * np.pi)[own] + rng.normal(0, 0.30, m)
        way = np.where(np.random.default_rng(10).random(4000)[own] < 0.5, 1.0, -1.0)
        q = way[:, None] * 2 * np.pi * s / rng.uniform(*wl, m)[:, None] + ph[:, None]
        a = rng.uniform(*turn, m)[:, None] * smoothstep(0.002, 0.016, s)
        P = P + (A * (np.cos(q))[..., None] + B * (np.sin(q))[..., None]) * a[..., None]
        P = push_out(P, gr.f, gr.fs, 0.0008 + 0.0010 * rng.random((m, 1)))
        w, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(*wid, m), tip=0.5), pick_tiles(rng, m, probs), reach=0.010)
        ok = ~stray(P, gr.hairline)
        out.append(dict(P=resample(P, k, 1.0)[ok], width=w[ok], tile=tile[ok], root=i[ok], roll=0.5))

    def edge(q, u):
        # Not to either side from the very middle: that leaves a bare spot with hair all round it
        return v3(np.tanh(q[:, 0] / 0.025 + 0.9 * noise3(q, 25, 162)[:, 0]) * 0.6, 0.6, -0.7) + noise3(q, 60, 161) * 1.2

    out.append(rim_hairs(gr, 160, edge, curl=(0.0016, 0.0095), dense=1.35e6, far=0.018))
    return [l if "vi" in l else l | dict(vi=gr.vi[l['root']]) for l in out]


STYLES = {
    "buzz": ("Buzz Cut", style_buzz),
    "shortTextured": ("Short Textured", style_shortTextured),
    "sweptBack": ("Swept Back", style_sweptBack),
    "sidePart": ("Side Part", style_sidePart),
    "mediumWavy": ("Medium Wavy", style_mediumWavy),
    "classicBob": ("Classic Bob", style_classicBob),
    "longLayered": ("Long Layered", style_longLayered),
    "highBun": ("High Bun", style_highBun),
    "softWaves": ("Soft Waves", style_softWaves),
    "lowBun": ("Low Bun", style_lowBun),
    "curls": ("Natural Curls", style_curls),
}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def oct8(v):
    v = v / np.abs(v).sum(-1, keepdims=True)
    x, y = v[..., 0], v[..., 1]
    neg = v[..., 2] < 0
    sx, sy = np.where(x >= 0, 1, -1), np.where(y >= 0, 1, -1)
    ox = np.where(neg, (1 - np.abs(y)) * sx, x)
    oy = np.where(neg, (1 - np.abs(x)) * sy, y)
    return np.round(np.clip(np.stack([ox, oy], -1), -1, 1) * 127).astype(np.int8)


def write_rim(gr, sid, l, P, W):
    """The hairs of the hairline, in a file of their own: they are drawn one by one, whatever the computer."""
    p, k = l["P"], l["P"].shape[1]
    T = unit(np.gradient(p, axis=1))
    G = gr.fs.grad(p)
    G = unit(G - T * (G * T).sum(-1, keepdims=True))
    # In the shade of the style and of each other, or they end in a pale band before the darker hair behind them
    over = bake_visibility(P, W * 0.62, gr.sdf, at=p)
    vis = over * bake_visibility(p, l["width"], gr.sdf, at=p)
    if sid in BEARDS:
        vis = vis / (1 + 0.5 * vis)
    # Under long hair, behind the ears and at the nape, nobody sees them
    seen = over.max((1, 2)) > 0.08
    print(f"{sid:14s} rim {1 - seen.mean():.0%} under the hair")
    p, vis, T, G, l = p[seen], vis[seen], T[seen], G[seen], {**l, "width": l["width"][seen], "vi": l["vi"][seen]}
    lo, hi, wmax = p.reshape(-1, 3).min(0), p.reshape(-1, 3).max(0), float(l["width"].max())
    q = np.round((p - lo) / (hi - lo) * 65535).astype(np.uint16)
    # In random order, so that fewer of them are still spread evenly
    o = np.random.default_rng(6).permutation(len(p))
    # Everything but the points once for a hair: it is short, and there are many
    buf = b"AGH1" + struct.pack("<II", len(p), k) + struct.pack("<7f", *lo, *hi, wmax)
    buf += q[o].tobytes() + l["vi"][o].astype(np.uint16).tobytes() + oct8(unit(np.cross(T, G))[:, 1:2])[o].tobytes() + oct8(G[:, 1:2])[o].tobytes()
    buf += np.round(l["width"][o, 0] / wmax * 255).astype(np.uint8).tobytes() + np.round(np.clip(vis.mean(1), 0, 1) * 255).astype(np.uint8)[o].tobytes()
    (OUT / f"{sid}-rim.bin").write_bytes(buf)
    print(f"{sid:14s} rim {len(p)} hairs, {len(buf) / 1024:.0f} KB")
    return len(buf)


def write_style(gr, sid, label, layers, kind="groom"):
    rng = np.random.default_rng(5)
    rim = next((l for l in layers if l.get("rim")), None)
    layers = [l for l in layers if not l.get("rim")]
    if rim and kind == "groom":
        # The locks begin where the hairs of the hairline stand close
        sk, _, _, dd = (gr.round if sid in LONG else gr).rim
        out_of = cKDTree(sk)
        for l in layers:
            r = l["P"][:, 0]
            far, at = out_of.query(r, workers=8)
            # (of long hair nearly all stay: they are what frames the face)
            keep = (rng.random(len(r)) < smoothstep(*((0.001, 0.008) if sid in LONG else (0.003, 0.010) if sid in ("buzz", "highBun") else (0.003, 0.017)), dd[at])) | (far > 0.004)
            # and none of the short, airy ones that used to veil a bare edge: over the fine hairs they are twigs
            L = np.linalg.norm(np.diff(l["P"], axis=1), axis=-1).sum(1)
            off, by = out_of.query(l["P"].reshape(-1, 3), workers=8)
            inner = np.where(off < 0.006, dd[by], 1.0).reshape(l["P"].shape[:2])
            over = (inner < 0.004).any(1)
            # `strandHair.js` spreads short hair to twice the width of its lock: not out over the edge
            l["width"] = np.minimum(l["width"], np.maximum((inner + 0.001) / 2.1, 0.0009))
            # They come in thin and soft from under the fine ones. (`strandHair.js` reads it from how they widen)
            soft = np.where(far < 0.006, smoothstep(0.012, 0.030, dd[at]), 1.0)
            if not l.get("falls"):
                l["width"][:, 0] = np.minimum(l["width"][:, 0], l["width"][:, 1] * lerp(0.36, 0.72, soft))
            if sid != "buzz":
                # Hair combed to the side or back does not hang over the forehead
                if sid in ("sidePart", "sweptBack"):
                    keep &= ~((inner < 0.004) & (l["P"][..., 2] > 0.06)).any(1)
                keep &= ~((l["tile"] >= 5) & (L < 0.028) & (dd[at] < 0.024) & (far < 0.004)) & ~(over & (L < 0.030))
            if l.get("falls"):  # locks that are meant to fall over it
                keep[:] = True
            for key in ("P", "width", "tile", "root", "vi"):
                if key in l and not np.isscalar(l[key]):
                    l[key] = l[key][keep]
    k = max(l["P"].shape[1] for l in layers)
    P, W, tile, root, side, nrm, rank = [], [], [], [], [], [], []
    for li, l in enumerate(layers):
        p, w = l["P"], l["width"]
        if p.shape[1] != k:
            p2 = resample(p, k)
            u0, u1 = np.linspace(0, 1, p.shape[1]), np.linspace(0, 1, k)
            w = np.stack([np.interp(u1, u0, r) for r in w])
            p = p2
        T = unit(np.gradient(p, axis=1))
        if "center" in l:
            G = unit(p - l["center"])
        else:
            G = gr.fs.grad(p)
        G = unit(G - T * (G * T).sum(-1, keepdims=True) * 0.85)
        S = unit(np.cross(T, G))
        a = rng.normal(0, l["roll"], len(p))[:, None, None] + 0.25 * l["roll"] * np.sin(np.linspace(0, 4, k))[None, :, None] * rng.normal(size=(len(p), 1, 1))
        S = unit(S * np.cos(a) + G * np.sin(a))
        P.append(p); W.append(w); tile.append(l["tile"]); root.append(l["vi"] if "vi" in l else gr.vi[l["root"]]); side.append(S); nrm.append(G)
        # Draw order: the undercoat first, so Density thins the top layers and never bares the scalp
        rank.append(rng.random(len(p)) + (0 if li == 0 or l.get("under") else 0.55))
    P, W, side, nrm = map(np.concatenate, (P, W, side, nrm))
    tile, root, rank = map(np.concatenate, (tile, root, rank))
    o = np.argsort(rank)
    P, W, side, nrm, tile, root = P[o], W[o], side[o], nrm[o], tile[o], root[o]
    vis = bake_visibility(P, W * 0.62, gr.sdf)
    if sid in BEARDS:
        # Out at its edge a beard stood in full light, and its first hairs looked white beside the rest
        vis = vis / (1 + 0.5 * vis)
    if rim:
        rim_bytes = write_rim(gr, sid, rim, P, W)
    n = len(P)
    d = gr.f.val(P[:, 1:])
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    q = np.round((P - lo) / (hi - lo) * 65535).astype(np.uint16)
    wmax = float(W.max())
    buf = b"AGR1" + struct.pack("<II", n, k) + struct.pack("<7f", *lo, *hi, wmax)
    buf += q.tobytes() + root.astype(np.uint16).tobytes()
    buf += oct8(side).tobytes() + oct8(nrm).tobytes()
    buf += np.round(W / wmax * 255).astype(np.uint8).tobytes()
    buf += np.round(np.clip(vis, 0, 1) * 255).astype(np.uint8).tobytes()
    buf += tile.astype(np.uint8).tobytes()
    file = f"{sid}.bin" if kind == "groom" else f"beard-{sid}.bin"
    (OUT / file).write_bytes(buf)
    info = dict(id=sid, kind=kind, label=label, bin=file, numCards=n, pointsPerCard=k, numTris=n * (k - 1) * 2,
                binBytes=len(buf), inHeadPct=round(float((d < 0).mean() * 100), 3), author="Avatar Studio", license="Apache-2.0",
                source="scripts/build_hair_grooms.py")
    if rim:
        info |= dict(rim=f"{sid}-rim.bin", rimBytes=rim_bytes)
    if kind == "groom":
        # The hairs of a full lock
        info["hairs"] = max(4, round((90000 if k > 11 else 120000) / sum(len(l["P"]) for l in layers)))
        info["shade"] = write_shade(gr, sid, P, tile, info["hairs"], rim)
    print(f"{sid:14s} cards {n:5d} x {k:2d}  tris {info['numTris']:6d}  {len(buf)/1024:6.0f} KB  in head {info['inHeadPct']}%  "
          f"y {lo[1]:.3f}..{hi[1]:.3f}  vis {vis.mean():.2f}")
    return info


# ---------------------------------------------------------------------------
# Hairline mask in UV space
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def raster(uv, tri, val, size):
    img = np.zeros((size, size, 3), np.float32)
    hit = np.zeros((size, size), np.uint8)
    for t in range(len(tri)):
        a, b, c = tri[t]
        x0, y0 = uv[a, 0] * size - 0.5, (1 - uv[a, 1]) * size - 0.5
        x1, y1 = uv[b, 0] * size - 0.5, (1 - uv[b, 1]) * size - 0.5
        x2, y2 = uv[c, 0] * size - 0.5, (1 - uv[c, 1]) * size - 0.5
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        for y in range(max(0, int(min(y0, y1, y2)) - 1), min(size - 1, int(max(y0, y1, y2)) + 2) + 1):
            for x in range(max(0, int(min(x0, x1, x2)) - 1), min(size - 1, int(max(x0, x1, x2)) + 2) + 1):
                w0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
                w1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
                w2 = 1 - w0 - w1
                e = -0.6 if hit[y, x] == 0 else 0.0
                if w0 >= e and w1 >= e and w2 >= e:
                    for k in range(3):
                        img[y, x, k] = w0 * val[a, k] + w1 * val[b, k] + w2 * val[c, k]
                    hit[y, x] = 1
    return img, hit


class ScalpMap:
    """The skin of the head as the texture sees it: where each texel lies, and how a value is written there."""

    def __init__(self, head, size):
        v, r2o = head["verts"], head["r2o"]
        vn = vertex_normals(v, r2o[head["tri_outer"]])
        pos, hit = raster(head["uv"], head["tri_outer"], v[r2o], size)
        self.n = unit(raster(head["uv"], head["tri_outer"], vn[r2o], size)[0].astype(np.float64))
        self.p = pos.astype(np.float64)
        ax = np.abs(self.p[..., 0])
        ear = smoothstep(0.0775, 0.0800, ax) * (self.p[..., 1] < 0.318) * (self.p[..., 2] > -0.035) * (self.p[..., 2] < 0.055)
        self.ok = (hit > 0) * (self.p[..., 1] > 0.2) * (1 - ear)
        # Outside the edge of the map it goes on as it is at the edge: faded to nothing there, it drew a pale line where
        # the two sides of the map meet, from the top of the head down to the nape
        self.away, self.near = distance_transform_edt(hit == 0, return_indices=True)
        self.blur = 1.8 * size / 1024
        self.share = np.maximum(gaussian_filter((hit > 0).astype(np.float64), self.blur), 1e-3)

    def even(self, v):
        v = np.clip(gaussian_filter(v * self.ok, self.blur) / self.share, 0, 1)
        return np.round(np.where(self.away < 18 * self.blur, v[tuple(self.near)], 0) * 255)


def write_hairline_mask(head):
    """R: inside the hairline of short hair. The photo fit keeps the skin of photos off it."""
    f = ASSETS / "textures" / "hairline_mask.png"
    img = np.array(Image.open(f).convert("RGBA"))
    scalp = ScalpMap(head, img.shape[0])
    img[..., 0] = scalp.even(smoothstep(-0.0030, 0.013, inside(scalp.p)))
    img[..., 1] = 0
    Image.fromarray(img, "RGBA").save(f, optimize=True)


def rim_cover(rim):
    """How much of the skin the hairs of the hairline cover."""
    at = _SCALP.ok > 0
    skin = _SCALP.p[at]
    P = resample(rim["P"], 6, 1.0)
    each = np.repeat(np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(1) * rim["width"][:, 0] * 0.6 / 6, 6)
    far, j = cKDTree(skin).query(P.reshape(-1, 3), workers=8)
    own = np.zeros(len(skin))
    np.add.at(own, j, each)
    img, room = np.zeros(at.shape), np.zeros(at.shape)
    img[at] = own
    # square metres of skin a texel has
    dx, dy = np.gradient(_SCALP.p, axis=1), np.gradient(_SCALP.p, axis=0)
    room[at] = np.minimum(np.linalg.norm(np.cross(dx, dy), axis=-1)[at], 4e-6)
    return 1 - np.exp(-gaussian_filter(img, 1.5) / np.maximum(gaussian_filter(room, 1.5), 1e-9))


def write_shade(gr, sid, P, tile, hairs, rim):
    """How dark the skin is under the hair of a style: R of `<style>.png`, from how much its hairs hide it, seen from
    straight outside. The skin is darkened by this and by nothing else. A tone that followed the hairline instead lay bare as a dark patch
    wherever the hair is combed away from its edge: at the sideburns, behind the ears and in the neck.

    G: well inside the hairline, for the test that no scalp shows there.
    B: how much the hairs of the hairline cover, for a GLB, which has none of them.
    """
    global _SCALP
    _SCALP = _SCALP or ScalpMap(gr.head, 512)
    # The single hairs `strandHair.js` grows from the locks: how many, and how thick
    hairs = hairs * np.where(tile < 3, 1.0, np.where(tile < 6, 0.55, np.where(tile < 7, 0.22, 1.0)))
    t = (np.arange(4) + 0.5) / 4
    mid = P[:, :-1, None] * (1 - t)[None, None, :, None] + P[:, 1:, None] * t[None, None, :, None]
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    area = np.repeat((seg * hairs[:, None] * 0.000078 * 0.87 * 0.87 / 4).reshape(-1), 4)
    ij = np.round((mid.reshape(-1, 3) - LO) / VOX).astype(int)
    ok = np.all((ij >= 0) & (ij < DIM), 1)
    dens = np.zeros(DIM, np.float32)
    np.add.at(dens, tuple(ij[ok].T), area[ok] / VOX**3)
    dens = Field(gaussian_filter(dens, 1.0))
    # Behind a square metre of skin lies that many square metres of hair
    at = _SCALP.ok > 0
    p, n = _SCALP.p[at], _SCALP.n[at]
    depth = sum(dens.val(p + n * (r * 0.001)) for r in range(0, 26)) * 0.001
    cover = np.zeros(_SCALP.ok.shape)
    ins = inside(_SCALP.p, gr.round.hairline if sid in LONG else gr.hairline)
    # Against what the style has where it is full: clipped hair lets half of the skin through everywhere
    cover[at] = 1 - np.exp(-depth)
    cover /= np.median(cover[at & (ins > 0.025)])
    img = np.zeros((*cover.shape, 3), np.uint8)
    # Locks and gaps are for the hairs to show. And it begins inside the hairline: its first centimetre is single hairs on skin
    wide = 2.5 * _SCALP.blur
    cover = gaussian_filter(np.minimum(cover, 1) * at, wide) / np.maximum(gaussian_filter(at * 1.0, wide), 1e-3)
    skin = _SCALP.p[at]
    deep = np.zeros(at.shape)
    deep[at] = cKDTree(skin[ins[at] <= 0]).query(skin, workers=8)[0]
    shade = smoothstep(0.30, 0.90, cover) * smoothstep(0.0, 0.0170, deep)
    # Out where the hairs of the hairline grow, they are the tone. Behind them, and over the forehead and along a parting,
    # it goes by the distance from the edge, not by how the locks happen to lie
    x, z = np.abs(_SCALP.p[..., 0]), _SCALP.p[..., 2]
    close = np.maximum(smoothstep(0.018, 0.030, deep), smoothstep(0.056, 0.034, x) * smoothstep(0.050, 0.070, z))
    shade = lerp(shade, smoothstep(0.004, 0.020, deep), close) * (0.85 if sid == "buzz" else 0.62)
    # Where the hair lies thick hardly any light gets down to the skin. Phones draw a quarter of the hairs, and with the
    # tone of the edge the scalp shone through them. Partings stay, since hardly any hair covers them. Clipped hair shows skin
    if sid != "buzz":
        shade = lerp(shade, 0.96, smoothstep(0.25, 0.80, cover) * smoothstep(0.004, 0.022, deep))
    img[..., 0] = _SCALP.even(shade)
    img[..., 1] = _SCALP.even(smoothstep(0.0060, 0.0130, ins))
    img[..., 2] = _SCALP.even(rim_cover(rim))
    Image.fromarray(img, "RGB").save(OUT / f"{sid}.png", optimize=True)
    return f"{sid}.png"


_SCALP = None
LONG = {"mediumWavy", "classicBob", "longLayered", "softWaves", "lowBun", "curls"}  # grown from `_HL_ROUND`


def cage_vertices(head, count=600):
    """Evenly spread skin vertices (farthest point sampling) that carry the hair when the head changes shape."""
    ids = np.unique(head["r2o"][head["tri_outer"]])
    p = head["verts"][ids]
    out = [int(np.argmax(p[:, 1]))]
    d = np.linalg.norm(p - p[out[0]], axis=1)
    for _ in range(count - 1):
        i = int(np.argmax(d))
        out.append(i)
        d = np.minimum(d, np.linalg.norm(p - p[i], axis=1))
    return ids[out]


def main():
    head = load_head()
    gr = Groomer(head)
    want = [a for a in sys.argv[1:] if a in STYLES or a in BEARDS] or [*STYLES, *BEARDS]
    write_hairline_mask(head)
    mf = OUT / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else dict(version=2, hair=[], beards=[])
    have = {e["id"]: e for e in man["hair"] + man["beards"]}
    for sid in want:
        label, fn = (STYLES | BEARDS)[sid]
        have[sid] = write_style(gr, sid, label, fn(gr), "groom" if sid in STYLES else "beard")
    man["version"] = 2
    man["cage"] = cage_vertices(head).tolist()
    man["hair"] = [have[s] for s in STYLES if s in have]
    man["beards"] = [have[s] for s in BEARDS if s in have]
    man["totalBytes"] = sum(e["binBytes"] + e.get("rimBytes", 0) for e in man["hair"] + man["beards"])
    mf.write_text(json.dumps(man, indent=1) + "\n")


if __name__ == "__main__":
    main()
