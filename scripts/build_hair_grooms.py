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

Also rewrites the R/G channels (hairline, buzz) of textures/hairline_mask.png so the
tint of the scalp follows the same hairline as the roots.

Run with:
  .venv/bin/python scripts/build_hair_grooms.py [style ...]
"""

import json
import struct
import sys
from pathlib import Path

import numba as nb
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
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


def azimuth(p):
    return np.degrees(np.arctan2(np.abs(p[..., 0]), p[..., 2] - HEAD_C[2]))


def edge_noise(p):
    a = np.arctan2(p[..., 0], p[..., 2] - HEAD_C[2])
    return 0.0011 * np.sin(a * 23 + 1.3) + 0.0009 * np.sin(a * 41 + 4.0) + 0.0006 * np.sin(a * 97 + 0.7)


def inside(p):
    """Metres inside the hairline (negative outside)."""
    return p[..., 1] - _HL(azimuth(p)) + edge_noise(p)


# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------
def scalp_samples(head, rng, count=260000):
    v = head["verts"]
    t = head["r2o"][head["tri_outer"]]
    cen = v[t].mean(1)
    keep = (cen[:, 1] > 0.222) & (inside(cen) > -0.012)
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
    ins = inside(p)
    # The ears have hair-free skin: drop samples that sit on the auricle.
    ax = np.abs(p[:, 0])
    ear = (ax > 0.079) & (p[:, 1] < 0.318) & (p[:, 2] > -0.035) & (p[:, 2] < 0.055)
    ok = (ins > 0) & ~ear
    return p[ok], n[ok], vi[ok], ins[ok], area.sum()


def poisson(p, n_want, rng, weight=None):
    """Even random subset: random order, rejecting neighbours nearer than an adaptive radius."""
    tree = cKDTree(p)
    order = rng.permutation(len(p))
    if weight is not None:
        order = order[rng.random(len(p))[order] < weight[order]]
    r = np.sqrt(0.052 / n_want) * 0.86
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


def grow(f, fs, root, nrm, length, comb, rise, lam, lay, lift, stiff=0.35, hug=0.5, gravity=None, face_guard=0.0, free_y=None, h0=0.0008):
    """
    Integrate strands from the scalp.
      comb(p, u)  desired direction (need not be tangent)
      rise, lam   the hair under a strand lifts it: offset = rise * (1 - exp(-s / lam))
      lay         per strand 0..1 offset inside the body of hair
      lift        starting angle off the scalp (0 lies flat, 1 straight out)
      hug         how hard strands above their offset are pulled back to it
      free_y      below this height nothing pulls inwards: the hair hangs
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
        target = h0 + rise * (1 - np.exp(-s / lam)) * (0.35 + 0.65 * lay) + 0.0012 * lay
        # Remove the part of the wish that goes into the body, keep strands gliding along it
        into = np.minimum((want * g).sum(-1, keepdims=True), 0)
        near = smoothstep(0.012, 0.0, d - target)[:, None]
        want = unit(want - g * into * near)
        t = unit(t * (1 - stiff) + want * stiff)
        p = p + t * ds
        d = f.val(p)
        g2 = fs.grad(p)
        push = np.maximum(target * smoothstep(0, 0.012, s) - d, 0) * 0.7
        pull = np.maximum(d - target, 0)
        if free_y is not None:
            pull = pull * smoothstep(free_y - 0.012, free_y + 0.02, p[:, 1])
        p = p + g2 * (push - pull * hug * 0.25)[:, None]
        if face_guard > 0:
            p = guard_face(p, 0.22 * face_guard)
        path.append(p.copy())
    return np.stack(path, 1)


def guard_face(p, amt):
    """Keep parted hair off the face: beside the cheeks, never in front of eyes, nose and mouth."""
    ax = np.abs(p[..., 0])
    sgn = np.where(p[..., 0] >= 0, 1.0, -1.0)
    low = smoothstep(0.362, 0.322, p[..., 1])
    near = smoothstep(0.040, 0.062, p[..., 2]) * low * amt
    keep = lerp(0.066, 0.073, smoothstep(0.33, 0.27, p[..., 1]))
    keep = lerp(keep, 0.060, smoothstep(0.20, 0.15, p[..., 1]))
    out = p.copy()
    out[..., 0] = sgn * np.maximum(ax, lerp(ax, keep, near))
    zmax = lerp(0.078, 0.110, smoothstep(0.20, 0.13, p[..., 1]))
    out[..., 2] = np.minimum(p[..., 2], lerp(p[..., 2], zmax, low * amt))
    return out


def stray(P):
    """Strands that still cross the face or the throat."""
    ax, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    face = (z > 0.088) & (ax < 0.058) & (y < 0.343) & (y > 0.17)
    throat = (y < 0.205) & (ax < 0.046) & (z > 0.0)
    # Locks that slip out over the forehead below the hairline
    brow = (inside(P) < -0.0035) & (z > 0.062) & (y > 0.325)
    return (face | throat | brow).any(1)


def arclen(P):
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    s = np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)
    return s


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


def bake_visibility(P, width, sdf, sigma=0.34):
    """P: (n, k, 3) card centres, width: (n, k) metres. Returns (n, k, 6) in +x -x +y -y +z -z."""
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
    def __init__(self, head):
        self.head = head
        self.sdf = build_sdf(head)
        self.f = Field(self.sdf)
        self.fs = Field(gaussian_filter(self.sdf, 3.0))  # 6 mm: combing ignores ears' folds
        rng = np.random.default_rng(77)
        self.p, self.n, self.vi, self.ins, _ = scalp_samples(head, rng)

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


def soften_edge(gr, i, rng, width, tile):
    """Locks that start at the hairline are finer and airier than those behind them."""
    e = smoothstep(0.002, 0.014, gr.ins[i])
    fine = rng.random(len(i)) > e
    tile = np.where(fine, rng.choice([3, 4, 5, 5, 6], len(i)), tile)
    width = width * lerp(0.50, 1.0, e)[:, None]
    # and start as a point, so the hairline is no row of blunt ends
    width[:, 0] *= lerp(0.30, 1.0, e)
    width[:, 1] *= lerp(0.75, 1.0, e)
    return width, tile


def baby_hair(gr, seed, count, comb, length=(0.008, 0.021), lift=(0.08, 0.32)):
    """Short fine hairs along the hairline, thinning out onto the skin."""
    rng = np.random.default_rng(seed)
    w = np.exp(-(((gr.ins - 0.0025) / 0.0040) ** 2))
    i = poisson(gr.p, count, rng, weight=w)
    m = len(i)
    P = grow(gr.f, gr.fs, gr.p[i], gr.n[i], rng.uniform(*length, m), comb, np.full(m, 0.0022), 0.008, rng.random(m), rng.uniform(*lift, m), stiff=0.15, hug=0.3)
    return dict(P=resample(push_out(P, gr.f, gr.fs, 0.0006), 5), width=card_width(5, rng.uniform(0.0022, 0.0042, m), root=1, tip=0.5),
                tile=np.full(m, 6), root=i, roll=0.3)


def crown_patch(gr, seed, at, way, length, k, rise, reach=0.019):
    """Locks laid one way over the spot where the flow parts, so no bare star shows on the crown."""
    rng = np.random.default_rng(seed)
    i = poisson(gr.p, 150, rng, weight=(np.linalg.norm(gr.p - at, axis=1) < reach) * 1.0)
    m = len(i)
    P = grow(gr.f, gr.fs, gr.p[i], gr.n[i], length * rng.uniform(0.7, 1.1, m), lambda q, u: way + noise3(q, 20, seed) * 0.22,
             np.full(m, rise), 0.016, rng.uniform(0.2, 0.9, m), np.full(m, 0.16), stiff=0.14, hug=0.5)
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
    i, rng = gr.roots(9500, 11, edge=0.007, edge_min=0.10)
    p, n = gr.p[i], gr.n[i]
    L = rng.uniform(0.0055, 0.0085, len(i)) * lerp(0.65, 1, smoothstep(0, 0.012, gr.ins[i]))

    stray_dir = rng.normal(0, 0.28, (len(i), 3))  # clipped hair has no locks: every tuft leans its own way

    def comb(q, u):
        d = q - WHORL
        sw = np.cross(gr.fs.grad(q), d) * 0.5
        return unit(d + sw) + noise3(q, 60, 5) * 0.25 + stray_dir

    P = grow(gr.f, gr.fs, p, n, L, comb, 0.0016, 0.004, rng.random(len(i)), rng.uniform(0.35, 0.6, len(i)), hug=0.2)
    w = card_width(3, rng.uniform(0.0034, 0.0056, len(i)), root=1, tip=1)
    return [dict(P=resample(P, 3), width=w, tile=np.full(len(i), 7), root=i, roll=0.15)]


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
    ]:
        i, rng = gr.roots(cnt, seed)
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
            fr = smoothstep(0.045, 0.10, q[:, 2]) * tp
            # The fringe goes up and to one side, the crown radiates from the whorl
            side = v3(-0.75, 0.25, 0.35) * fr[:, None] * 1.3
            return sideburn(q, unit(d + sw)) * (1 - 0.45 * fr[:, None]) + side + noise3(q, 19, 31) * (0.12 + 0.28 * tp[:, None])

        rise = lerp(0.0045, 0.0150, top) * lerp(1, 1.25, front)
        lift = lerp(0.16, 0.42, top) + 0.14 * front + rng.uniform(-0.05, 0.08, m)
        P = grow(gr.f, gr.fs, p, n, L, comb, rise, lerp(0.010, 0.016, top), lay, lift, stiff=0.10, hug=0.35)
        P, own = clump(P, p, 330, lerp(0.30, 0.72, top) * rng.uniform(0.6, 1.1, m), 1.25, rng)
        P = push_out(P, gr.f, gr.fs, 0.0009)
        k = 7
        w, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(*wid, m) * lerp(0.82, 1, top), tip=0.40), pick_tiles(rng, m, probs))
        out.append(dict(P=resample(trim_at_ears(P), k), width=w, tile=tile, root=i, roll=0.35))
    out.append(side_undercoat(gr, 26, 7))
    out.append(baby_hair(gr, 24, 1000, comb))
    out.append(crown_patch(gr, 25, WHORL, np.array([-0.45, 0.1, 1.0]), 0.034, 7, 0.0125))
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
    out.append(baby_hair(gr, 49, 1050, comb))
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
    out.append(baby_hair(gr, 49, 1050, lambda q, u: comb_across(q)))
    out.append(crown_patch(gr, 56, np.array([part_x * 0.8, 0.400, -0.022]), np.array([-0.55, -0.3, -1.0]), 0.052, 9, 0.0100))
    return out


def long_style(gr, *, seed, part_x, part_bend, layers, ylen, rise, wave=None, clumps=170, k=14, curl_under=0.0,
               sweep=0.80, guard=1.0, tip=0.45, free_y=0.315, clump_amt=(0.35, 0.8), noise=0.10,
               drape=0.0, split=84, inward=0.22):
    """Hair that is parted, falls over the ears and hangs: bob, wavy, long."""
    out = []

    def part_side(q):
        return np.tanh((q[:, 0] - part_x - part_bend * np.sin(q[:, 2] * 45)) / lerp(0.0014, 0.032, smoothstep(0.000, -0.046, q[:, 2])))

    def at_part(q):
        return (np.abs(part_side(q)) < 0.86) * (q[:, 1] > 0.36) * (q[:, 2] > -0.045) * 1.0

    layers = layers + [(460, 0.3, 0.9, [1, 1, 1, 0, 0, 0, 0, 0], (0.0040, 0.0060))]  # a close row of roots along the parting

    for li, (cnt, lay_lo, lay_hi, probs, wid) in enumerate(layers):
        i, rng = gr.roots(cnt, seed + li, where=at_part if li == len(layers) - 1 else None)
        p, n = gr.p[i], gr.n[i]
        top, _ = region(p)
        m = len(i)
        side0 = part_side(p)
        parting = li == len(layers) - 1
        if parting:
            side0 = np.where(side0 >= 0, 1.0, -1.0)
        lay = rng.uniform(lay_lo, lay_hi, m)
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

        def comb(q, u):
            tp = smoothstep(0.340, 0.392, q[:, 1])
            fr = smoothstep(0.02, 0.09, q[:, 2])
            bk = smoothstep(0.0, -0.05, q[:, 2])
            up = smoothstep(0.30, 0.34, q[:, 1])
            low = smoothstep(0.275, 0.200, q[:, 1])
            # Over the forehead: sideways along the hairline until it is past the temple
            brow = fr * smoothstep(0.072, 0.050, np.abs(q[:, 0])) * smoothstep(0.325, 0.345, q[:, 1])
            d = v3(side0 * (1.15 * np.maximum(tp, brow) + 0.10) * (1 - 0.65 * bk),
                   (-0.55 - 1.2 * (1 - tp) - 0.9 * bk) * (1 - 0.62 * brow),
                   -(sweep * fr * up) - 0.45 * bk * tp + fore * low)
            d[:, 0] -= np.sign(q[:, 0]) * inward * low * smoothstep(0.050, 0.075, np.abs(q[:, 0]))
            return unit(d) + noise3(q, 9, seed + 7) * noise * (0.4 + 0.6 * u[:, None])

        lift = 0.10 + 0.24 * top + rng.uniform(-0.03, 0.05, m)
        P = grow(gr.f, gr.fs, p, n, L, comb, np.full(m, rise), 0.045, lay, lift, stiff=0.16, hug=0.55,
                 gravity=lambda q, s, u: 0.9 * smoothstep(0.34, 0.30, q[:, 1]), face_guard=guard, free_y=free_y)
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
            ph = 4.6 * noise3(P * np.array([1.0, 0.35, 1.0]), 9, seed + 9)[..., 0] + rng.normal(0, 0.35, (m, 1))
            a = amp * smoothstep(start, start + 0.09, s) * rng.uniform(0.75, 1.2, (m, 1))
            q = 2 * np.pi * (0.40 - P[..., 1]) / wl + ph
            P = P + S * (a * np.sin(q))[..., None] + G * (a * 0.35 * (1 + np.cos(q)))[..., None]
        if curl_under:
            u = s / s[:, -1:]
            hor = P - np.array([0, 0, 0.012])
            hor[..., 1] = 0
            P = P - unit(hor) * (curl_under * smoothstep(0.72, 1.0, u) ** 1.4)[..., None]
        P = P + noise3(P, 13, seed + li + 60) * (0.0018 * smoothstep(0.02, 0.16, s))[..., None]
        P = guard_face(P, 1.0) if guard else P
        P = push_out(P, gr.f, gr.fs, 0.0010 + 0.0014 * rng.random((m, 1)) * smoothstep(0, 0.02, s))
        wd, tile = soften_edge(gr, i, rng, card_width(k, rng.uniform(*wid, m), tip=tip), pick_tiles(rng, m, probs))
        # Nor may a single lock stand up out of the parting
        over_part = (np.abs(P[..., 0] - part_x) < 0.016) & (P[..., 1] > 0.39) & (gr.f.val(P.reshape(-1, 3)).reshape(P.shape[:2]) > 0.0068)
        # nor run along it
        D, mid = np.diff(P, axis=1), (P[:, 1:] + P[:, :-1]) / 2
        step = np.linalg.norm(D, axis=-1)
        along = (np.abs(mid[..., 0] - part_x) < 0.028) & (mid[..., 1] > 0.385) & (mid[..., 2] > 0) & (np.abs(D[..., 0]) < 0.6 * step)
        ok = ~stray(P) & ~over_part.any(1) & ((step * along).sum(1) < 0.012)
        out.append(dict(P=resample(smooth_path(P, 4), k)[ok], width=wd[ok], tile=tile[ok], root=i[ok], roll=0.28))

    def fringe(q, u):
        sd = part_side(q)
        bk = smoothstep(0.0, -0.05, q[:, 2])
        return v3(sd * 1.0, -0.35 - bk, -0.55) + noise3(q, 30, seed + 71) * 0.35

    out.append(baby_hair(gr, seed + 8, 950, fringe))
    out.append(crown_patch(gr, seed + 9, np.array([part_x * 0.6, 0.40, -0.032]), np.array([0.0, -0.4, -1.0]), 0.075, k, 0.0050, reach=0.014))
    return out


def style_classicBob(gr):
    def ylen(p, rng, m):
        # Even line at the jaw, a touch longer in front
        return 0.196 - 0.010 * smoothstep(-0.02, 0.08, p[:, 2]) + rng.normal(0, 0.0022, m) + 0.010 * (rng.random(m) < 0.12) * rng.random(m)

    return long_style(gr, seed=71, part_x=0.022, part_bend=0.0015, ylen=ylen, rise=0.0135, curl_under=0.010, k=12, tip=0.62,
                      clump_amt=(0.15, 0.55), noise=0.05, clumps=210,
                      layers=[(1300, 0.0, 0.5, DENSE, (0.0085, 0.0115)), (1500, 0.4, 1.0, MIXED, (0.0055, 0.0085)),
                              (420, 0.7, 1.15, AIRY, (0.0030, 0.0050))])


def style_mediumWavy(gr):
    def ylen(p, rng, m):
        return 0.142 + 0.030 * rng.random(m) ** 2 + 0.014 * smoothstep(0.03, 0.10, p[:, 2]) * rng.random(m)

    return long_style(gr, seed=81, part_x=0.010, part_bend=0.0030, ylen=ylen, rise=0.0165, wave=(0.0105, 0.078, 0.050), k=20, inward=0.30,
                      clumps=95, clump_amt=(0.50, 0.90), layers=[
                          (1200, 0.0, 0.5, DENSE, (0.0085, 0.0115)), (1500, 0.4, 1.0, MIXED, (0.0055, 0.0085)),
                          (480, 0.6, 1.0, AIRY, (0.0028, 0.0048))])


def style_longLayered(gr):
    def ylen(p, rng, m):
        # Layers: shorter pieces frame the face, the longest lie behind
        fr = smoothstep(0.02, 0.09, p[:, 2])
        base = 0.076 + 0.045 * rng.random(m) ** 2.2
        return lerp(base, 0.082 + 0.085 * rng.random(m) ** 1.4, fr * 0.8)

    return long_style(gr, seed=91, part_x=-0.004, part_bend=0.0020, ylen=ylen, rise=0.0150, wave=(0.0045, 0.120, 0.110), k=18, drape=1.0, inward=0.50,
                      clumps=150, clump_amt=(0.35, 0.85), tip=0.36, layers=[
                          (1300, 0.0, 0.5, DENSE, (0.0088, 0.0120)), (1700, 0.4, 1.0, MIXED, (0.0056, 0.0088)),
                          (520, 0.6, 1.0, AIRY, (0.0028, 0.0048))])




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
        i, rng = gr.roots(cnt, seed, edge=0.005, edge_min=0.2)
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
    i, rng = gr.roots(1700, 110, where=lambda q: (inside(q) < 0.016) * 1.0, edge=0.003, edge_min=0.6)
    m = len(i)
    p, n = gr.p[i], gr.n[i]
    L = np.maximum(np.linalg.norm(p - knot, axis=1) * 1.05 - 0.010, 0.012) * rng.uniform(0.45, 0.95, m)
    P = grow(gr.f, gr.fs, p, n, L, comb, np.full(m, 0.0034), 0.030, rng.random(m), np.full(m, 0.06), stiff=0.2, hug=0.8)
    out.append(dict(P=resample(push_out(P, gr.f, gr.fs, 0.0007), 9), width=card_width(9, rng.uniform(0.0024, 0.0042, m), root=0.25, tip=0.5),
                    tile=pick_tiles(rng, m, [0, 0, 0, 1, 1, 1, 1, 0]), root=i, roll=0.12))
    out.append(baby_hair(gr, 109, 1100, comb))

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


STYLES = {
    "buzz": ("Buzz Cut", style_buzz),
    "shortTextured": ("Short Textured", style_shortTextured),
    "sweptBack": ("Swept Back", style_sweptBack),
    "sidePart": ("Side Part", style_sidePart),
    "mediumWavy": ("Medium Wavy", style_mediumWavy),
    "classicBob": ("Classic Bob", style_classicBob),
    "longLayered": ("Long Layered", style_longLayered),
    "highBun": ("High Bun", style_highBun),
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


def write_style(gr, sid, label, layers):
    rng = np.random.default_rng(5)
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
        P.append(p); W.append(w); tile.append(l["tile"]); root.append(gr.vi[l["root"]]); side.append(S); nrm.append(G)
        # Draw order: the undercoat first, so Density thins the top layers and never bares the scalp
        rank.append(rng.random(len(p)) + (0 if li == 0 or l.get("under") else 0.55))
    P, W, side, nrm = map(np.concatenate, (P, W, side, nrm))
    tile, root, rank = map(np.concatenate, (tile, root, rank))
    o = np.argsort(rank)
    P, W, side, nrm, tile, root = P[o], W[o], side[o], nrm[o], tile[o], root[o]
    vis = bake_visibility(P, W * 0.62, gr.sdf)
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
    (OUT / f"{sid}.bin").write_bytes(buf)
    info = dict(id=sid, kind="groom", label=label, bin=f"{sid}.bin", numCards=n, pointsPerCard=k, numTris=n * (k - 1) * 2,
                binBytes=len(buf), inHeadPct=round(float((d < 0).mean() * 100), 3), author="Avatar Studio", license="Apache-2.0",
                source="scripts/build_hair_grooms.py")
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


def write_hairline_mask(head):
    """R: how much hair roots colour the scalp. G: scalp well inside the hairline (the coverage test looks there)."""
    f = ASSETS / "textures" / "hairline_mask.png"
    img = np.array(Image.open(f).convert("RGBA"))
    pos, hit = raster(head["uv"], head["tri_outer"], head["verts"][head["r2o"]], img.shape[0])
    ins = inside(pos.astype(np.float64))
    ax = np.abs(pos[..., 0])
    ear = smoothstep(0.0775, 0.0800, ax) * (pos[..., 1] < 0.318) * (pos[..., 2] > -0.035) * (pos[..., 2] < 0.055)
    ok = (hit > 0) * (pos[..., 1] > 0.2) * (1 - ear)
    img[..., 0] = np.round(gaussian_filter(smoothstep(-0.0030, 0.013, ins) * ok, 1.8) * 255)
    img[..., 1] = np.round(gaussian_filter(smoothstep(0.006, 0.010, ins) * ok, 0.6) * 255)
    Image.fromarray(img, "RGBA").save(f, optimize=True)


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
    want = [a for a in sys.argv[1:] if a in STYLES] or list(STYLES)
    write_hairline_mask(head)
    mf = OUT / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else dict(version=2, hair=[], beards=[])
    have = {e["id"]: e for e in man["hair"]}
    for sid in want:
        label, fn = STYLES[sid]
        have[sid] = write_style(gr, sid, label, fn(gr))
    man["version"] = 2
    man["cage"] = cage_vertices(head).tolist()
    man["hair"] = [have[s] for s in STYLES if s in have]
    man["totalBytes"] = sum(e["binBytes"] + e.get("texBytes", 0) for e in man["hair"] + man["beards"])
    mf.write_text(json.dumps(man, indent=1) + "\n")


if __name__ == "__main__":
    main()
