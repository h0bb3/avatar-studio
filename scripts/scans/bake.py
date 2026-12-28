"""Bakes one person's skin from the 80 calibrated Ava-256 photos of one frame into the rig's UV map.

The photos are taken in even dome light, so colour across views splits by itself: what every view agrees
on is the skin's own colour, what only some views see is shine.
  low frequencies: robust mean over all views that see the point (no shine, no seams)
  high frequencies: the few views that see the point straight on (sharp pores)
"""
import concurrent.futures as cf

import numba as nb
import numpy as np
from PIL import Image
import cv2

import ava

# Camera colours to linear sRGB: (raw ** 1.4) @ CCM.T, fitted against RealDenseFace-Ava256's converted photos
CCM_GAMMA = 1.4
CCM = np.array([[1.139, 0.129, -0.285], [-0.013, 0.916, 0.034], [-0.058, 0.367, 0.802]], np.float32)


def to_linear(raw):
    return np.maximum((raw ** CCM_GAMMA) @ CCM.T, 0)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


@nb.njit(cache=True)
def raster_uv(tris, uvs, size):
    tid = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    for t in range(len(tris)):
        ax, ay = uvs[t, 0, 0] * size - .5, (1 - uvs[t, 0, 1]) * size - .5
        bx, by = uvs[t, 1, 0] * size - .5, (1 - uvs[t, 1, 1]) * size - .5
        cx, cy = uvs[t, 2, 0] * size - .5, (1 - uvs[t, 2, 1]) * size - .5
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-12:
            continue
        for y in range(max(0, int(np.floor(min(ay, by, cy)))), min(size - 1, int(np.ceil(max(ay, by, cy)))) + 1):
            for x in range(max(0, int(np.floor(min(ax, bx, cx)))), min(size - 1, int(np.ceil(max(ax, bx, cx)))) + 1):
                u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / d
                v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / d
                w = 1 - u - v
                if u >= -1e-3 and v >= -1e-3 and w >= -1e-3:
                    tid[y, x] = t
                    bary[y, x, 0] = u; bary[y, x, 1] = v; bary[y, x, 2] = w
    return tid, bary


@nb.njit(cache=True, nogil=True)
def zbuffer(P, z, tris, w, h):
    buf = np.full((h, w), 1e9, np.float32)
    for t in range(len(tris)):
        a, b, c = tris[t]
        ax, ay, bx, by, cx, cy = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-9:
            continue
        for y in range(max(0, int(np.floor(min(ay, by, cy)))), min(h - 1, int(np.ceil(max(ay, by, cy)))) + 1):
            for x in range(max(0, int(np.floor(min(ax, bx, cx)))), min(w - 1, int(np.ceil(max(ax, bx, cx)))) + 1):
                u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / d
                v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / d
                q = 1 - u - v
                if u >= -1e-3 and v >= -1e-3 and q >= -1e-3:
                    zz = u * z[a] + v * z[b] + q * z[c]
                    if zz < buf[y, x]:
                        buf[y, x] = zz
    return buf


def camera(c, scale):
    # Stored for row vectors: x @ K, X @ R + t
    K, T = np.array(c['K'], float).T, np.array(c['T'], float)
    R = T[:3, :3].T
    t = T[3, :3] if T.shape[0] == 4 else T[:3, 3]
    return K, R, t, np.array(c['distortion'], float), scale


def project(X, cam):
    K, R, t, k, s = cam
    x = X @ R.T + t
    a, b = x[:, 0] / x[:, 2], x[:, 1] / x[:, 2]
    r2 = a * a + b * b
    rad = 1 + k[0] * r2 + k[1] * r2 * r2
    xd = a * rad + 2 * k[2] * a * b + k[3] * (r2 + 2 * a * a)
    yd = b * rad + k[2] * (r2 + 2 * b * b) + 2 * k[3] * a * b
    p = np.stack([(xd * K[0, 0] + K[0, 2]) * s, (yd * K[1, 1] + K[1, 2]) * s], 1)
    return p, x[:, 2], -R.T @ t


def normals(V, F):
    n = np.zeros_like(V)
    f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


class Baker:
    def __init__(self, model, subject, frame, V, size=2048, cams=None):
        self.subject, self.frame, self.size = subject, frame, size
        names = list(model['vertex_group_names'])
        skin = model['vertex_groups'][names.index('skin')] > 0.5
        self.F = model['triangles']
        keep = skin[self.F].all(1)
        tris, uvs = self.F[keep], model['triangle_uvs'][keep]
        self.V = V
        self.N = normals(V, self.F)
        tid, bary = raster_uv(tris, uvs.astype(np.float64), size)
        self.mask = tid >= 0
        t = tris[tid[self.mask]]
        b = bary[self.mask].astype(np.float64)
        self.P = np.einsum('nk,nkj->nj', b, V[t])
        n = np.einsum('nk,nkj->nj', b, self.N[t])
        self.n = n / np.linalg.norm(n, axis=1, keepdims=True)
        self.files = ava.photos(subject, frame, cams=cams)
        cams = ava.cameras(subject)
        self.cams = {c: cams[c] for c in self.files}

    def view(self, c, labels=None):
        """Linear colour and weight of every covered texel, seen from camera c.
        With labels (a segmentation image) the texels' class numbers instead of colour."""
        img = np.asarray(Image.open(self.files[c]).convert('RGB'), np.float32) / 255 if labels is None else labels
        h, w = img.shape[:2]
        cam = camera(self.cams[c], w / 2668)
        p, _, centre = project(self.P, cam)
        d = centre - self.P
        dist = np.linalg.norm(d, axis=1)
        cos = np.einsum('nj,nj->n', d, self.n) / dist
        s = 0.5
        pv, zv, _ = project(self.V, cam)
        z = zbuffer(pv * s, zv, self.F, int(w * s), int(h * s))
        xz = (self.P @ cam[1].T + cam[2])[:, 2].astype(np.float32)
        ix = np.clip((p * s + .5).astype(int), 0, [int(w * s) - 1, int(h * s) - 1])
        vis = (xz < z[ix[:, 1], ix[:, 0]] + 2.5) & (cos > 0.12)
        vis &= (p[:, 0] > 2) & (p[:, 0] < w - 3) & (p[:, 1] > 2) & (p[:, 1] < h - 3)
        m = lambda k: p[:, k].astype(np.float32).reshape(-1, 1)
        if labels is not None:
            q = np.clip(p.round().astype(int), 0, [w - 1, h - 1])
            return img[q[:, 1], q[:, 0]], np.where(vis, cos, 0).astype(np.float32)
        # remap takes at most 32767 rows
        col = np.concatenate([cv2.remap(img, m(0)[a:a + 32000], m(1)[a:a + 32000], cv2.INTER_CUBIC) for a in range(0, len(p), 32000)])[:, 0]
        return to_linear(np.clip(col, 0, 1)), np.where(vis, cos, 0).astype(np.float32)

    def blur(self, x, sigma):
        """Gaussian blur inside the covered texels."""
        img = np.zeros((self.size, self.size) + x.shape[1:], np.float32)
        img[self.mask] = x
        w = cv2.GaussianBlur(self.mask.astype(np.float32), (0, 0), sigma)
        b = cv2.GaussianBlur(img, (0, 0), sigma)[self.mask]
        w = w[self.mask]
        return b / (w[:, None] if x.ndim > 1 else w)

    def details(self, sigma, workers=8):
        """High frequencies from the views that see each point straight on."""
        n = len(self.P)
        hi = np.zeros((n, 3), np.float32); hw = np.zeros(n, np.float32)

        Pf, nf = self.P.astype(np.float32), self.n.astype(np.float32)

        def one(c):
            img = np.asarray(Image.open(self.files[c]).convert('RGB'), np.float32) / 255
            h, w = img.shape[:2]
            cam = camera(self.cams[c], w / 2668)
            centre = (-cam[1].T @ cam[2]).astype(np.float32)
            # Only what this camera sees nearly straight on
            d = centre - Pf
            cos = (d * nf).sum(1) / np.sqrt((d * d).sum(1))
            idx = np.flatnonzero(cos > .62)
            if not len(idx):
                return None
            P = self.P[idx]
            p, z, _ = project(P, cam)
            pv, zv, _ = project(self.V, cam)
            buf = zbuffer(pv * .5, zv, self.F, w // 2, h // 2)
            ix = np.clip((p * .5 + .5).astype(int), 0, [w // 2 - 1, h // 2 - 1])
            ok = (z < buf[ix[:, 1], ix[:, 0]] + 2.5) & (p > 2).all(1) & (p[:, 0] < w - 3) & (p[:, 1] < h - 3)
            idx, p = idx[ok], p[ok].astype(np.float32)
            lin = to_linear(img)
            # A photo pixel is about as large as a texel of the 2048 map, so the blur can be done in the photo
            det = lin - cv2.GaussianBlur(lin, (0, 0), sigma * w / 1334)
            m = lambda k, a: p[a:a + 32000, k].reshape(-1, 1)
            col = [cv2.remap(det, m(0, a), m(1, a), cv2.INTER_CUBIC)[:, 0] for a in range(0, len(p), 32000)]
            return (idx, np.concatenate(col), ((cos[idx] - .3) / .7) ** 24) if col else None

        with cf.ThreadPoolExecutor(workers) as ex:
            for r in ex.map(one, self.files):
                if r:
                    hi[r[0]] += r[2][:, None] * r[1]; hw[r[0]] += r[2]
        return hi / np.maximum(hw, 1e-9)[:, None]

    def base(self, sigma, workers=8):
        """Shine-free low frequencies, the strength of the shine, and which texels were seen."""
        n, cams = len(self.P), list(self.files)
        lum_w = np.array([.2126, .7152, .0722], np.float32)
        lums = np.zeros((len(cams), n), np.float16); ws = np.zeros((len(cams), n), np.float32)
        lows = np.zeros((len(cams), n, 3), np.float16)

        def one(i):
            col, w = self.view(cams[i])
            low = self.blur(col, sigma)
            lows[i] = low; ws[i] = np.where(w > .3, w, 0); lums[i] = low @ lum_w

        with cf.ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, range(len(cams))))
        # Weighted lower-middle quantiles over the views: shine only ever adds light
        order = np.argsort(np.where(ws > 0, lums, 99), axis=0)
        sw = np.take_along_axis(ws, order, 0)
        q = np.cumsum(sw, 0); tot = q[-1]; q = q / np.maximum(tot, 1e-6)
        sel = np.where((q > .15) & (q < .6), sw, 0)
        sel[0] += 1e-6 * (sw[0] > 0)
        acc = np.zeros((n, 3), np.float32); col = np.arange(n)
        for i in range(len(cams)):
            acc += sel[i][:, None] * lows[order[i], col]
        low = acc / np.maximum(sel.sum(0), 1e-9)[:, None]
        at = lambda f: lums[order[np.argmax(q > f, axis=0), col], col].astype(np.float32)
        return low, np.maximum(at(.95) - at(.4), 0), tot > 0.4

    def image(self, x, fill=0):
        out = np.full((self.size, self.size) + x.shape[1:], fill, np.float32)
        out[self.mask] = x
        return out
