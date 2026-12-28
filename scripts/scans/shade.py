#!/usr/bin/env python3
"""The shade that the scanner's dome of lamps leaves on a face, so it can be taken out of the skin colours.

  .venv/bin/python scripts/scans/shade.py       after learn_shape.py -> tmp/ava/shade.npz

`open` is how much of the surroundings each texel sees (1 on a cheek, little beside the eye). `shade` is the
logarithm of the light that reaches it in the dome, light from skin to skin included, 0 on the cheeks.
"""
import numba
import numpy as np

import ava
import bake

S = 512
N = 384         # directions
D = 512         # depth picture, pixels


@numba.njit(cache=True)
def depth_map(P, F, size):
    z = np.full((size, size), -1e9)
    for t in range(len(F)):
        a, b, c = P[F[t, 0]], P[F[t, 1]], P[F[t, 2]]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        for y in range(max(0, int(np.ceil(min(a[1], b[1], c[1])))), min(size - 1, int(max(a[1], b[1], c[1]))) + 1):
            for x in range(max(0, int(np.ceil(min(a[0], b[0], c[0])))), min(size - 1, int(max(a[0], b[0], c[0]))) + 1):
                u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / d
                v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / d
                if u >= 0 and v >= 0 and u + v <= 1:
                    w = u * a[2] + v * b[2] + (1 - u - v) * c[2]
                    if w > z[y, x]:
                        z[y, x] = w
    return z


def visibility(V, F, normal):
    """(vertices, directions) of what each vertex sees, weighted by the cosine."""
    i = np.arange(N) + .5
    phi, up = np.pi * (1 + 5 ** .5) * i, 1 - 2 * i / N
    dirs = np.stack([np.cos(phi) * np.sqrt(1 - up * up), up, np.sin(phi) * np.sqrt(1 - up * up)], 1)
    lo = V.mean(0); size = np.linalg.norm(V - lo, axis=1).max() * 2.05
    out = np.zeros((len(V), N), np.float32)
    for k, d in enumerate(dirs):
        a = np.cross(d, [0, 1, 0] if abs(d[1]) < .9 else [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(d, a)
        q = np.stack([(V - lo) @ a, (V - lo) @ b, (V - lo) @ d], 1)
        p = np.stack([(q[:, 0] / size + .5) * (D - 1), (q[:, 1] / size + .5) * (D - 1), q[:, 2]], 1)
        z = depth_map(p, F, D)
        cos = normal @ d
        s = p + np.stack([normal @ a, normal @ b, normal @ d], 1) * np.array([D / size, D / size, 1]) * .0012     # start just off the skin
        x, y = np.clip(s[:, 0], 0, D - 2), np.clip(s[:, 1], 0, D - 2); xi, yi = x.astype(int), y.astype(int); fx, fy = x - xi, y - yi
        free = lambda i, j: (z[j, i] < s[:, 2] + .0012 + .5 * size / D * np.sqrt(np.maximum(1 - cos * cos, 0)) / np.maximum(cos, .15)).astype(float)
        see = (free(xi, yi) * (1 - fx) + free(xi + 1, yi) * fx) * (1 - fy) + (free(xi, yi + 1) * (1 - fx) + free(xi + 1, yi + 1) * fx) * fy
        out[:, k] = np.maximum(cos, 0) * see
    return dirs, out


def main():
    import learn_skin as L
    m = np.load(ava.ROOT / 'raw_models' / 'gnm_openxr_head.npz')
    V = np.load(ava.CACHE / 'shape_model.npz')['mean'].astype(float); F = m['triangles'].astype(np.int64)
    n = np.zeros_like(V); c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for q in range(3):
        np.add.at(n, F[:, q], c)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    dirs, see = visibility(V, F, n)
    Z, P, cover = L.zones()
    tri, tid, bary = L.texels(); ok = tid >= 0
    tex = np.zeros((S, S, N), np.float32); tex[ok] = np.einsum('nk,nkj->nj', bary[ok], see[tri[tid[ok]]])
    openness = tex.sum(-1) * 4 / N      # 1 when nothing is in the way
    # The lamps of the dome: brightness by direction, a plain gradient, found from the average person
    data = L.load(); total = np.zeros((S, S)); count = np.zeros((S, S))
    for d in data.values():
        good, ref, _ = L.bare(d, Z)
        if np.isfinite(ref):
            v = np.log(np.maximum(d['low'] @ L.LUM, 2e-3)) - ref; good = good & np.isfinite(v)
            total += np.where(good, v, 0); count += good
    mean = total / np.maximum(count, 1)
    use = (count > 25) & Z['skin'] & ~Z['lips'] & ~Z['brow'] & ~Z['under']
    basis = np.concatenate([np.ones((N, 1)), dirs], 1)      # overall, and towards x, y, z
    E = (tex @ basis.astype(np.float32)) * 4 / N
    rho = .38
    bounce = lambda e: e / (1 - rho * (1 - np.clip(openness, 0, 1)))        # what is hidden is skin, which shines back
    y = np.exp(mean[use]); w = np.ones(use.sum()); X = bounce(np.moveaxis(E, -1, 0))[:, use].T
    for _ in range(12):
        g = np.linalg.solve((X * w[:, None]).T @ X + 1e-3 * len(y) * np.diag([0, 1, 1, 1]), (X * w[:, None]).T @ y)
        r = (y - X @ g) / y; w = 1 / (1 + (r / .12) ** 2) / y ** 2
    print('dome', (g[1:] / g[0]).round(2), 'left unexplained (log)', np.std(np.log(y) - np.log(np.maximum(X @ g, .02))).round(3), 'of', np.std(np.log(y)).round(3))
    light = np.maximum(E @ g, .02)
    skin = np.exp(np.log(.30) + np.array([.25, -.12, -.45]))                # red comes back more than blue
    rgb = np.stack([light / (1 - q * (1 - np.clip(openness, 0, 1))) for q in skin], -1)
    shade = np.log(np.maximum(rgb, .02)); shade -= np.median(shade[Z['cheek']], 0)
    shade = np.clip(np.where(cover[..., None], shade, 0), -.6, .3); shade = (shade + shade[:, ::-1]) / 2; openness = (openness + openness[:, ::-1]) / 2
    np.savez(ava.CACHE / 'shade.npz', open=np.float32(np.clip(openness, 0, 1)), shade=np.float32(shade))
    for k in ('cheek', 'forehead', 'nose', 'under', 'lid', 'chin', 'upperlip', 'neck'):
        print(f'{k:9s} open {np.median(openness[Z[k]]):.2f} shade {np.median(shade[Z[k]], 0).round(2)} seen {np.median(mean[Z[k]]):.2f}')
    from PIL import Image
    Image.fromarray(np.concatenate([np.clip(openness, 0, 1), np.clip(np.exp(shade[..., 1]) * .6, 0, 1), np.clip(np.exp(mean) * .6, 0, 1), np.clip(np.exp(mean - shade[..., 1]) * .6, 0, 1)], 1).__mul__(255).astype(np.uint8)).save(L.OUT / 'shade.png')


if __name__ == '__main__':
    main()
